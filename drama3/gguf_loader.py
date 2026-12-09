"""Native PyTorch GGUF reader & dequantizing loader for audio.cpp `fish_drama3` GGUFs (e.g. Drama3-Small-ASMR)."""
import json
import logging
import math
import os
import struct
from dataclasses import dataclass

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from .codec import Drama3Codec
from .config import AUDIO_HEAD_KEY, LINE_HEAD_IDS, LINE_HEAD_KEY, parse_config
from .loader import Codec, Drama3, LINE_HEAD_PATH, TOKENIZER_PATH
from .model import Drama3Model, SecondGPU

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_SCALAR_FMTS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

_LAYER_PREFIX = "model.language_model.layers."
_TOWER_PREFIXES = (
    ("audio_decoder_mtp_shared.layers.", "tower.shared_layers."),
    ("audio_decoder_mtp.layers.", "tower.residual_layers."),
    ("audio_decoder_mtp.heads.", "tower.heads."),
)
_TOWER_RENAMES = (
    ("semantic_embedding.", "embedding."),
    ("codebook_embedding.", "embedding."),
    ("transformer_layer.", ""),
)

_IQ3_TABLES: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _iq3_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, -1 if device.index is None else int(device.index))
    cached = _IQ3_TABLES.get(key)
    if cached is not None:
        return cached
    if gguf.quants.IQ3_XXS.grid is None:
        gguf.quants.IQ3_XXS.init_grid()
    grid_np = np.asarray(gguf.quants.IQ3_XXS.grid, dtype=np.float32).reshape(256, 4)
    ksigns_u8 = np.frombuffer(gguf.quants.IQ2_XXS.ksigns, dtype=np.uint8)
    bits = ((ksigns_u8[:, None] >> np.arange(8, dtype=np.uint8)[None, :]) & 1)
    sign_np = np.where(bits == 0, np.float32(1.0), np.float32(-1.0))
    with torch.inference_mode(False):
        grid_t = torch.from_numpy(grid_np).to(device=device, dtype=torch.float32)
        sign_t = torch.from_numpy(sign_np).to(device=device, dtype=torch.float32)
        shifts_t = torch.tensor([0, 7, 14, 21], device=device, dtype=torch.int64).view(1, 1, 4)
    _IQ3_TABLES[key] = (grid_t, sign_t, shifts_t)
    return _IQ3_TABLES[key]


@dataclass
class GGUFTensorInfo:
    name: str
    pt_shape: tuple[int, ...]
    qtype: int
    rel_offset: int
    nbytes: int


@dataclass
class GGUFHeader:
    kvs: dict
    tensors: list[GGUFTensorInfo]
    data_start: int
    embedded_files: dict[str, bytes]


def read_gguf_header(path: str) -> GGUFHeader:
    """Fast binary parser for GGUF v3 headers and audiocpp.embedded_files without iterating multi-MB byte arrays."""
    with open(path, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"{os.path.basename(path)} is not a GGUF file (magic={magic!r})")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {os.path.basename(path)}")

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(vt: int, key: str = ""):
            if vt == 8:
                return read_str()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    return [read_str() for _ in range(cnt)]
                raw = f.read(_SCALAR_SIZES[et] * cnt)
                if key == "audiocpp.embedded_files.data":
                    return raw
                return list(struct.unpack(f"<{cnt}{_SCALAR_FMTS[et]}", raw))
            return struct.unpack(f"<{_SCALAR_FMTS[vt]}", f.read(_SCALAR_SIZES[vt]))[0]

        kvs = {}
        for _ in range(n_kv):
            k = read_str()
            (vt,) = struct.unpack("<I", f.read(4))
            kvs[k] = read_val(vt, k)

        tmap = kvs.get("audiocpp.tensor_names")
        tensors = []
        for _ in range(n_tensors):
            pname = read_str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            lname = tmap[int(pname.split(".", 1)[1])] if (tmap is not None and pname.startswith("_audiocpp.")) else pname
            pt_shape = tuple(reversed(dims))
            qt = gguf.GGMLQuantizationType(ttype)
            bshape = gguf.quant_shape_to_byte_shape(pt_shape, qt)
            nbytes = int(math.prod(bshape))
            tensors.append(GGUFTensorInfo(name=lname, pt_shape=pt_shape, qtype=ttype, rel_offset=offset, nbytes=nbytes))

        align = int(kvs.get("general.alignment", 32) or 32)
        data_start = ((f.tell() + align - 1) // align) * align

    embedded_files: dict[str, bytes] = {}
    emb_names = kvs.get("audiocpp.embedded_files.names") or []
    emb_offsets = kvs.get("audiocpp.embedded_files.offsets") or []
    emb_data = kvs.get("audiocpp.embedded_files.data") or b""
    for idx, fname in enumerate(emb_names):
        if idx + 1 < len(emb_offsets):
            embedded_files[fname] = emb_data[emb_offsets[idx]:emb_offsets[idx + 1]]

    return GGUFHeader(kvs=kvs, tensors=tensors, data_start=data_start, embedded_files=embedded_files)


def dequantize_q8_0(raw_u8: torch.Tensor, out_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    blocks = raw_u8.reshape(-1, 34)
    d = blocks[:, :2].contiguous().view(torch.float16).to(torch.float32)
    qs = blocks[:, 2:].contiguous().view(torch.int8).to(torch.float32)
    return (d * qs).reshape(out_shape).to(dtype)


def dequantize_iq3_xxs(raw_u8: torch.Tensor, out_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    blocks = raw_u8.reshape(-1, 98)
    n_blocks = blocks.shape[0]
    d = blocks[:, :2].contiguous().view(torch.float16).to(torch.float32)
    qs = blocks[:, 2:66].to(torch.long)
    s_bytes = blocks[:, 66:98].reshape(n_blocks, 8, 4).to(torch.int64)
    scales = s_bytes[..., 0] | (s_bytes[..., 1] << 8) | (s_bytes[..., 2] << 16) | (s_bytes[..., 3] << 24)
    db = (d * (0.5 + (scales >> 28).to(torch.float32)) * 0.5).reshape(n_blocks, 8, 1, 1)

    grid_t, sign_t, shifts_t = _iq3_tables(raw_u8.device)
    sign_idx = (scales.unsqueeze(-1) >> shifts_t) & 0x7F
    signs = sign_t[sign_idx]  # [n_blocks, 8, 4, 8]
    grid = grid_t[qs].reshape(n_blocks, 8, 4, 8)
    return (db * grid * signs).reshape(out_shape).to(dtype)


def dequantize_gguf_tensor(raw_u8: torch.Tensor, out_shape: tuple[int, ...], qtype: int, dtype: torch.dtype) -> torch.Tensor:
    if qtype == int(gguf.GGMLQuantizationType.F32):
        return raw_u8.contiguous().view(torch.float32).reshape(out_shape).to(dtype)
    if qtype == int(gguf.GGMLQuantizationType.F16):
        return raw_u8.contiguous().view(torch.float16).reshape(out_shape).to(dtype)
    if qtype == int(gguf.GGMLQuantizationType.BF16):
        return raw_u8.contiguous().view(torch.bfloat16).reshape(out_shape).to(dtype)
    if qtype == int(gguf.GGMLQuantizationType.Q8_0):
        return dequantize_q8_0(raw_u8, out_shape, dtype)
    if qtype == int(gguf.GGMLQuantizationType.IQ3_XXS):
        return dequantize_iq3_xxs(raw_u8, out_shape, dtype)
    qt = gguf.GGMLQuantizationType(qtype)
    bshape = gguf.quant_shape_to_byte_shape(out_shape, qt)
    arr = gguf.quants.dequantize(raw_u8.detach().cpu().numpy().reshape(bshape), qt)
    return torch.from_numpy(np.array(arr, copy=True)).to(device=raw_u8.device, dtype=dtype)


class GGUFExperts(nn.Module):
    """Routed MoE experts stored as raw quantized GGUF uint8 blocks and dequantized per active expert on GPU."""

    def __init__(self, num_experts: int, hidden: int, intermediate: int, device=None, dtype=None):
        super().__init__()
        self.num_experts = num_experts
        self.hidden = hidden
        self.intermediate = intermediate
        self.dtype = dtype or torch.bfloat16
        self.qtype_gate = int(gguf.GGMLQuantizationType.IQ3_XXS)
        self.qtype_up = int(gguf.GGMLQuantizationType.IQ3_XXS)
        self.qtype_down = int(gguf.GGMLQuantizationType.IQ3_XXS)
        for name in ("gate_qdata", "up_qdata", "down_qdata"):
            self.register_parameter(name, nn.Parameter(torch.empty((0,), dtype=torch.uint8, device=device), requires_grad=False))

    def sync_free(self, device) -> bool:
        return False

    def _dequant(self, param: torch.Tensor, ids: torch.Tensor, rows: int, cols: int, qtype: int, out_dtype: torch.dtype) -> torch.Tensor:
        idx = ids.to(param.device)
        selected = param.index_select(0, idx).to(ids.device, non_blocking=True)
        return dequantize_gguf_tensor(selected, (len(ids), rows, cols), qtype, out_dtype)

    def forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        compute_dtype = x.dtype
        if x.shape[0] == 1:
            ids = topk_idx[0]
            k = ids.shape[0]
            w_gate = self._dequant(self.gate_qdata, ids, self.intermediate, self.hidden, self.qtype_gate, compute_dtype)
            w_up = self._dequant(self.up_qdata, ids, self.intermediate, self.hidden, self.qtype_up, compute_dtype)
            w_down = self._dequant(self.down_qdata, ids, self.hidden, self.intermediate, self.qtype_down, compute_dtype)
            x_exp = x.unsqueeze(0).expand(k, 1, self.hidden)
            gate = torch.bmm(x_exp, w_gate.transpose(1, 2))
            up = torch.bmm(x_exp, w_up.transpose(1, 2))
            hidden = F.silu(gate) * up
            out = torch.bmm(hidden, w_down.transpose(1, 2)).squeeze(1)
            return (out * topk_weight[0].unsqueeze(-1).to(compute_dtype)).sum(dim=0, keepdim=True)

        flat_idx = topk_idx.reshape(-1)
        flat_w = topk_weight.reshape(-1).to(compute_dtype)
        order = torch.argsort(flat_idx)
        counts = torch.bincount(flat_idx, minlength=self.num_experts).tolist()
        sorted_x = x[order // topk_idx.shape[1]]
        sorted_out = torch.empty_like(sorted_x)
        offset = 0
        for expert, cnt in enumerate(counts):
            if cnt == 0:
                continue
            eid = torch.tensor([expert], device=x.device, dtype=torch.long)
            wg = self._dequant(self.gate_qdata, eid, self.intermediate, self.hidden, self.qtype_gate, compute_dtype)[0]
            wu = self._dequant(self.up_qdata, eid, self.intermediate, self.hidden, self.qtype_up, compute_dtype)[0]
            wd = self._dequant(self.down_qdata, eid, self.hidden, self.intermediate, self.qtype_down, compute_dtype)[0]
            xs = sorted_x[offset:offset + cnt]
            hs = F.silu(F.linear(xs, wg)) * F.linear(xs, wu)
            sorted_out[offset:offset + cnt] = F.linear(hs, wd)
            offset += cnt
        out = torch.zeros_like(x)
        out.index_add_(0, order // topk_idx.shape[1], sorted_out * flat_w[order].unsqueeze(1))
        return out


def _read_tensor_bytes(f, data_start: int, info: GGUFTensorInfo) -> torch.Tensor:
    f.seek(data_start + info.rel_offset)
    buf = f.read(info.nbytes)
    return torch.frombuffer(bytearray(buf), dtype=torch.uint8)


def _ensure_tokenizer(embedded_files: dict[str, bytes]) -> str:
    tok_bytes = embedded_files.get("tokenizer.json")
    if not tok_bytes:
        return TOKENIZER_PATH
    if os.path.isfile(TOKENIZER_PATH) and os.path.getsize(TOKENIZER_PATH) == len(tok_bytes):
        with open(TOKENIZER_PATH, "rb") as tf:
            if tf.read() == tok_bytes:
                return TOKENIZER_PATH
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    import hashlib
    digest = hashlib.sha256(tok_bytes).hexdigest()[:12]
    tok_path = os.path.join(cache_dir, f"tokenizer_{digest}.json")
    if not os.path.isfile(tok_path):
        with open(tok_path, "wb") as tf:
            tf.write(tok_bytes)
    return tok_path


def load_drama3_gguf(path: str, second_device=None, split: int = 0) -> tuple[Drama3, Codec | None]:
    """Load an audio.cpp `fish_drama3` GGUF directly into Drama3 (+ Codec if embedded)."""
    header = read_gguf_header(path)
    if "config.json" not in header.embedded_files:
        raise ValueError(f"{os.path.basename(path)} does not contain an embedded config.json")
    raw_config = json.loads(header.embedded_files["config.json"].decode("utf-8"))
    config = parse_config(raw_config)
    config.gguf_experts = True

    tok_path = _ensure_tokenizer(header.embedded_files)
    dtype = torch.bfloat16
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    vae_offload_device = comfy.model_management.vae_offload_device()

    model_state: dict[str, torch.Tensor] = {}
    codec_state: dict[str, torch.Tensor] = {}
    shared_parts: dict[str, torch.Tensor] = {}
    tower_mlp_parts: dict[str, torch.Tensor] = {}
    expert_qtypes: dict[tuple[int, str], int] = {}

    sorted_infos = sorted(header.tensors, key=lambda item: item.rel_offset)
    with open(path, "rb") as f:
        for info in sorted_infos:
            raw_u8 = _read_tensor_bytes(f, header.data_start, info)
            name = info.name
            if name.startswith("codec_weights/"):
                ckey = name[len("codec_weights/"):]
                codec_state[ckey] = dequantize_gguf_tensor(raw_u8, info.pt_shape, info.qtype, torch.float32)
                continue
            if not name.startswith("model_weights/"):
                continue
            mname = name[len("model_weights/"):]

            if mname == "lm_head.weight":
                head = dequantize_gguf_tensor(raw_u8, info.pt_shape, info.qtype, dtype)
                if head.shape[0] == 1 + (config.semantic_end_token_id - config.semantic_start_token_id + 1):
                    model_state[AUDIO_HEAD_KEY] = head
                else:
                    model_state[AUDIO_HEAD_KEY] = torch.cat((
                        head[config.eos_token_id:config.eos_token_id + 1],
                        head[config.semantic_start_token_id:config.semantic_end_token_id + 1],
                    )).clone()
                    model_state[LINE_HEAD_KEY] = head[list(LINE_HEAD_IDS)].clone()
                continue

            if mname.startswith("model.language_model."):
                key = "model." + mname[len("model.language_model."):]
                if ".mlp.experts." in key:
                    # e.g. model.layers.0.mlp.experts.gate_proj.weight -> qdata
                    parts = key.split(".")
                    layer_idx = int(parts[2])
                    proj = parts[5]  # gate_proj, up_proj, down_proj
                    short = proj.split("_", 1)[0]
                    param_key = f"model.layers.{layer_idx}.mlp.experts.{short}_qdata"
                    bshape = gguf.quant_shape_to_byte_shape(info.pt_shape, gguf.GGMLQuantizationType(info.qtype))
                    model_state[param_key] = raw_u8.reshape(bshape).contiguous()
                    expert_qtypes[(layer_idx, short)] = info.qtype
                    continue
                keep_f32 = key.endswith((".A_log", ".dt_bias")) and info.qtype == int(gguf.GGMLQuantizationType.F32)
                tensor = dequantize_gguf_tensor(raw_u8, info.pt_shape, info.qtype, torch.float32 if keep_f32 else dtype)
                if ".shared_expert.gate_proj." in key or ".shared_expert.up_proj." in key:
                    shared_parts[key] = tensor
                    base = key.rsplit(".", 2)[0]
                    gk, uk = f"{base}.gate_proj.weight", f"{base}.up_proj.weight"
                    if gk in shared_parts and uk in shared_parts:
                        model_state[f"{base}.gate_up_proj.weight"] = torch.cat((shared_parts.pop(gk), shared_parts.pop(uk)), dim=0)
                    continue
                model_state[key] = tensor
                continue

            if mname == "audio_decoder.codebook_embeddings.weight":
                model_state["tower.codebook_embeddings.weight"] = dequantize_gguf_tensor(raw_u8, info.pt_shape, info.qtype, dtype)
                continue

            matched = next(((s, t) for s, t in _TOWER_PREFIXES if mname.startswith(s)), None)
            if matched is None:
                logging.warning("Drama 3 GGUF: skipping unrecognized weight %s", name)
                continue
            source, target = matched
            key = target + mname[len(source):]
            for old, new in _TOWER_RENAMES:
                key = key.replace(old, new)
            tensor = dequantize_gguf_tensor(raw_u8, info.pt_shape, info.qtype, dtype)
            if ".feed_forward.w1." in key or ".feed_forward.w3." in key:
                tower_mlp_parts[key] = tensor
                base = key.rsplit(".", 2)[0]
                k1, k3 = f"{base}.w1.weight", f"{base}.w3.weight"
                if k1 in tower_mlp_parts and k3 in tower_mlp_parts:
                    model_state[f"{base}.w13.weight"] = torch.cat((tower_mlp_parts.pop(k1), tower_mlp_parts.pop(k3)), dim=0)
                continue
            model_state[key] = tensor

    if LINE_HEAD_KEY in model_state:
        line_head = model_state.pop(LINE_HEAD_KEY)
    else:
        line_head = comfy.utils.load_torch_file(LINE_HEAD_PATH)["weight"]

    model = Drama3Model(config, device=offload_device, dtype=dtype, operations=comfy.ops.manual_cast)
    for idx, layer in enumerate(model.model.layers):
        ex = layer.mlp.experts
        if isinstance(ex, GGUFExperts):
            ex.qtype_gate = expert_qtypes.get((idx, "gate"), ex.qtype_gate)
            ex.qtype_up = expert_qtypes.get((idx, "up"), ex.qtype_up)
            ex.qtype_down = expert_qtypes.get((idx, "down"), ex.qtype_down)
            for short in ("gate", "up", "down"):
                pkey = f"model.layers.{idx}.mlp.experts.{short}_qdata"
                if pkey in model_state:
                    t = model_state[pkey]
                    ex.register_parameter(
                        f"{short}_qdata",
                        nn.Parameter(torch.empty(t.shape, dtype=t.dtype, device="meta"), requires_grad=False),
                    )

    result = model.load_state_dict(model_state, strict=False, assign=True)
    del model_state
    if result.unexpected_keys or result.missing_keys:
        raise ValueError(f"Drama 3 GGUF keys: unexpected {result.unexpected_keys[:6]}, missing {result.missing_keys[:6]}")
    model.requires_grad_(False)
    comfy.model_management.archive_model_dtypes(model)

    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device, offload_device=offload_device)
    if second_device is None:
        drama3_obj = Drama3(model, patcher, line_head, tokenizer_path=tok_path)
    else:
        from .loader import auto_split
        first = split or auto_split(model, load_device, second_device)
        second = SecondGPU(model, first)
        second_patcher = comfy.model_patcher.CoreModelPatcher(second, load_device=second_device, offload_device=offload_device)
        logging.info("Drama 3 GGUF: layers 0-%d on %s, layers %d-%d, head and tower on %s",
                     first - 1, load_device, first, config.text.num_hidden_layers - 1, second_device)
        drama3_obj = Drama3(model, patcher, line_head, second, second_patcher, tokenizer_path=tok_path)

    codec_obj = None
    if codec_state:
        codec_model = Drama3Codec(dtype=torch.float32, device=vae_offload_device, operations=comfy.ops.manual_cast)
        codec_model.load_state_dict(codec_state, strict=True, assign=True)
        codec_model.requires_grad_(False)
        comfy.model_management.archive_model_dtypes(codec_model)
        codec_obj = Codec(codec_model, comfy.model_patcher.ModelPatcher(
            codec_model, load_device=load_device, offload_device=vae_offload_device))
        del codec_state

    return drama3_obj, codec_obj
