"""CPU unit tests for reForge-Drama3 (GGUF reader/dequantizers, MoE forward, audio I/O, UI & API)."""
import os
import struct
import sys
import tempfile

import gguf
import numpy as np
import torch
import torch.nn.functional as F

try:
    import pytest
except ImportError:
    pytest = None

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_REFORGE = os.path.abspath(os.path.join(EXT_ROOT, "..", ".."))
REFORGE_ROOT = os.environ.get("REFORGE_ROOT") or (
    _DEFAULT_REFORGE if os.path.isdir(os.path.join(_DEFAULT_REFORGE, "modules_forge")) else ""
)
GGUF_PATH = os.environ.get("DRAMA3_TEST_GGUF", "")

for p in (REFORGE_ROOT, EXT_ROOT):
    if p and p not in sys.path:
        sys.path.insert(0, p)

if not torch.cuda.is_available() and "comfy.cli_args" not in sys.modules:
    import comfy.options
    _saved_argv = sys.argv
    comfy.options.enable_args_parsing()
    try:
        sys.argv = [_saved_argv[0], "--cpu"]
        import comfy.cli_args  # noqa: F401
    finally:
        sys.argv = _saved_argv
        comfy.options.enable_args_parsing(False)

from drama3.config import Drama3Config, parse_config  # noqa: E402
from drama3.gguf_loader import (  # noqa: E402
    GGUFExperts,
    dequantize_iq3_xxs,
    dequantize_q8_0,
    read_gguf_header,
)
from drama3.io_audio import load_audio, save_audio, save_wav  # noqa: E402


def test_q8_0_and_iq3_xxs_dequantize_match_gguf_quants():
    # Synthetic Q8_0 (2 blocks = 64 floats)
    rng = np.random.default_rng(1234)
    q8_blocks = np.zeros((2, 34), dtype=np.uint8)
    q8_blocks[:, :2] = np.array([0.25, -0.5], dtype=np.float16).view(np.uint8).reshape(2, 2)
    q8_blocks[:, 2:] = rng.integers(-120, 121, size=(2, 32), dtype=np.int8).view(np.uint8)
    ref_q8 = gguf.quants.dequantize(q8_blocks, gguf.GGMLQuantizationType.Q8_0).reshape(2, 32)
    got_q8 = dequantize_q8_0(torch.from_numpy(q8_blocks.copy()), (2, 32), torch.float32).numpy()
    assert np.max(np.abs(ref_q8 - got_q8)) < 1e-6

    # Synthetic IQ3_XXS (3 blocks = 768 floats)
    iq_blocks = np.zeros((3, 98), dtype=np.uint8)
    iq_blocks[:, :2] = np.array([0.15, 0.3, -0.2], dtype=np.float16).view(np.uint8).reshape(3, 2)
    iq_blocks[:, 2:] = rng.integers(0, 256, size=(3, 96), dtype=np.uint8)
    ref_iq = gguf.quants.dequantize(iq_blocks, gguf.GGMLQuantizationType.IQ3_XXS).reshape(3, 256)
    got_iq = dequantize_iq3_xxs(torch.from_numpy(iq_blocks.copy()), (3, 256), torch.float32).numpy()
    assert np.max(np.abs(ref_iq - got_iq)) < 1e-5


if pytest is not None:
    @pytest.mark.skipif(not os.path.isfile(GGUF_PATH), reason="Drama3-Small-ASMR GGUF not present")
    def test_real_drama3_small_asmr_gguf_header_and_real_block_dequant():
        _run_real_gguf_test()
else:
    def test_real_drama3_small_asmr_gguf_header_and_real_block_dequant():
        if not os.path.isfile(GGUF_PATH):
            return
        _run_real_gguf_test()


def _run_real_gguf_test():
    hdr = read_gguf_header(GGUF_PATH)
    assert len(hdr.tensors) == 1380
    assert "config.json" in hdr.embedded_files
    import json
    cfg = parse_config(json.loads(hdr.embedded_files["config.json"].decode("utf-8")))
    assert cfg.text.num_hidden_layers == 40
    assert cfg.num_experts_for_layer(0) == 256
    assert cfg.num_experts_for_layer(3) == 100
    assert cfg.num_experts_for_layer(36) == 256

    codec_tensors = [t for t in hdr.tensors if t.name.startswith("codec_weights/")]
    assert len(codec_tensors) == 455

    # Read 1st expert of layer 3 gate_proj (IQ3_XXS) and verify exact match against gguf.quants
    target = next(t for t in hdr.tensors if t.name == "model_weights/model.language_model.layers.3.mlp.experts.gate_proj.weight")
    row_bytes = target.nbytes // target.pt_shape[0]
    with open(GGUF_PATH, "rb") as f:
        f.seek(hdr.data_start + target.rel_offset)
        raw_np = np.frombuffer(f.read(row_bytes), dtype=np.uint8).reshape(target.pt_shape[1], row_bytes // target.pt_shape[1])
    ref = gguf.quants.dequantize(raw_np, gguf.GGMLQuantizationType.IQ3_XXS)
    got = dequantize_iq3_xxs(torch.from_numpy(raw_np.copy()), target.pt_shape[1:], torch.float32).numpy()
    assert np.max(np.abs(ref - got)) < 1e-5


def test_gguf_experts_forward_decode_and_prefill_parity():
    torch.manual_seed(7)
    E, H, I = 6, 32, 64  # H divisible by 32 for Q8_0
    # Build synthetic Q8_0 expert banks for deterministic exact-quantized reference
    rng = np.random.default_rng(7)

    def make_q8_bank(rows, cols):
        arr = rng.integers(0, 256, size=(E, rows, (cols // 32) * 34), dtype=np.uint8)
        # Set scale bytes to positive fp16 ~0.05
        sc = np.array([0.05], dtype=np.float16).view(np.uint8)
        arr[..., 0::34] = sc[0]
        arr[..., 1::34] = sc[1]
        return torch.from_numpy(arr)

    mod = GGUFExperts(E, H, I, dtype=torch.float32)
    mod.qtype_gate = mod.qtype_up = mod.qtype_down = int(gguf.GGMLQuantizationType.Q8_0)
    mod.gate_qdata = torch.nn.Parameter(make_q8_bank(I, H), requires_grad=False)
    mod.up_qdata = torch.nn.Parameter(make_q8_bank(I, H), requires_grad=False)
    mod.down_qdata = torch.nn.Parameter(make_q8_bank(H, I), requires_grad=False)

    wg = dequantize_q8_0(mod.gate_qdata.data, (E, I, H), torch.float32)
    wu = dequantize_q8_0(mod.up_qdata.data, (E, I, H), torch.float32)
    wd = dequantize_q8_0(mod.down_qdata.data, (E, H, I), torch.float32)

    for T in (1, 5):
        x = torch.randn(T, H, dtype=torch.float32)
        idx = torch.randint(0, E, (T, 3))
        w = torch.softmax(torch.randn(T, 3), dim=-1)
        got = mod(x, idx, w)
        ref = torch.zeros_like(x)
        for t in range(T):
            for k_i in range(3):
                e = int(idx[t, k_i])
                h = F.silu(F.linear(x[t:t + 1], wg[e])) * F.linear(x[t:t + 1], wu[e])
                ref[t:t + 1] += w[t, k_i] * F.linear(h, wd[e])
        assert (got - ref).norm().item() / ref.norm().item() < 1e-5


def test_io_audio_wav_and_flac_roundtrip():
    sr = 44100
    t = torch.arange(sr // 2, dtype=torch.float32) / sr
    wav = (0.3 * torch.sin(2.0 * torch.pi * 440.0 * t)).unsqueeze(0)
    with tempfile.TemporaryDirectory() as tmp:
        p_wav = os.path.join(tmp, "out.wav")
        p_flac = os.path.join(tmp, "out.flac")
        save_wav(p_wav, wav, sr)
        save_audio(p_flac, wav, sr)
        w1, sr1 = load_audio(p_wav)
        w2, sr2 = load_audio(p_flac)
        assert sr1 == sr and sr2 == sr
        assert torch.max(torch.abs(w1 - wav)).item() < 5e-4
        assert torch.max(torch.abs(w2 - wav)).item() < 5e-4


def test_drama3_meta_model_variable_experts():
    import comfy.ops
    from drama3.model import Drama3Model
    cfg_dict = {
        "speech_template_version": "reference-bracket-v1",
        "eos_token_id": 248046,
        "semantic_start_token_id": 248099,
        "semantic_end_token_id": 252194,
        "text_config": {
            "vocab_size": 252288,
            "hidden_size": 256,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "max_position_embeddings": 1024,
            "rms_norm_eps": 1e-6,
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "num_experts_per_layer": [16, 16, 16, 8],
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        },
        "audio_decoder_config": {
            "dim": 256,
            "n_head": 4,
            "n_local_heads": 2,
            "head_dim": 64,
            "intermediate_size": 512,
            "norm_eps": 1e-6,
            "num_codebooks": 4,
            "vocab_size": 128,
            "shared_enrichment_layers": 2,
            "vq_backbone_codebooks": 1,
            "rope_base": 10000000.0,
            "rotary_percent": 0.25,
        },
    }
    cfg = parse_config(cfg_dict)
    cfg.gguf_experts = True
    model = Drama3Model(cfg, device="meta", dtype=torch.bfloat16, operations=comfy.ops.manual_cast)
    assert model.model.layers[0].mlp.gate.weight.shape[0] == 16
    assert model.model.layers[3].mlp.gate.weight.shape[0] == 8


def test_reforge_tab_and_api_registration():
    if not REFORGE_ROOT:
        if pytest is not None:
            pytest.skip("REFORGE_ROOT not set")
        return
    import subprocess
    code = f"""
import os, sys, tempfile, torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
ext_root = {EXT_ROOT!r}
reforge_root = {REFORGE_ROOT!r}
with tempfile.TemporaryDirectory() as tmpdata:
    sys.path.insert(0, reforge_root)
    sys.path.insert(0, ext_root)
    sys.argv = ["webui", "--always-cpu", "--skip-torch-cuda-test", "--data-dir", tmpdata]
    from modules_forge import bootstrap
    bootstrap.initialize()
    from modules import shared, shared_init
    shared_init.initialize()
    import scripts.drama3_tab as drama3_tab
    import json as _json
    from safetensors.torch import save_file as _st_save

    tabs = drama3_tab.on_ui_tabs()
    assert len(tabs) == 1
    ui_block, title, tab_id = tabs[0]
    assert title == "Fishaudio/Drama3" and tab_id == "drama3"
    drama3_tab.on_ui_settings()
    assert "drama3_extra_model_dirs" in shared.opts.data_labels
    assert "drama3_extra_asr_dirs" in shared.opts.data_labels
    assert shared.opts.data_labels["drama3_extra_model_dirs"].section == ("model-paths", "Extra model directories")

    # Verify sibling root discovery + custom extra_opt + .cache pruning
    sib_root = os.path.join(tmpdata, "sib_root")
    diff_dir = os.path.join(sib_root, "diffusion_models")
    drama_dir = os.path.join(sib_root, "drama3")
    asr_dir = os.path.join(sib_root, "asr")
    cache_dir = os.path.join(asr_dir, ".cache")
    custom_models = os.path.join(tmpdata, "custom_drama")
    for d in (diff_dir, drama_dir, asr_dir, cache_dir, custom_models):
        os.makedirs(d, exist_ok=True)
    _st_save(dict(w=torch.zeros(1)), os.path.join(drama_dir, "sib_drama.safetensors"), metadata=dict(drama3_format="fp8"))
    _st_save(dict(w=torch.zeros(1)), os.path.join(custom_models, "custom_drama.safetensors"), metadata=dict(drama3_format="int8_convrot"))
    _st_save(dict(w=torch.zeros(1)), os.path.join(custom_models, "custom_codec.safetensors"), metadata=dict(drama3_format="codec"))
    _st_save(dict(w=torch.zeros(1)), os.path.join(asr_dir, "sib_asr.safetensors"), metadata=dict(qwen3_asr_config=_json.dumps(dict(ok=True))))
    _st_save(dict(w=torch.zeros(1)), os.path.join(cache_dir, "ignored_asr.safetensors"), metadata=dict(qwen3_asr_config=_json.dumps(dict(ok=True))))

    shared.opts.data["extra_diffusion_models_dirs"] = diff_dir
    discovered_sib = drama3_tab.d3.discover_assets()
    assert "sib_drama.safetensors" in discovered_sib["models"], discovered_sib
    assert "sib_asr.safetensors" in discovered_sib["asr_models"], discovered_sib
    assert all("ignored_asr" not in k for k in discovered_sib["asr_models"]), discovered_sib

    shared.opts.data["drama3_extra_model_dirs"] = custom_models
    discovered_custom = drama3_tab.d3.discover_assets()
    assert any(k.endswith("custom_drama.safetensors") for k in discovered_custom["models"]), discovered_custom
    assert any(k.endswith("custom_codec.safetensors") for k in discovered_custom["codecs"]), discovered_custom

    app = FastAPI()
    drama3_tab.register_drama3_api(ui_block, app)
    client = TestClient(app)
    resp = client.get("/sdapi/v1/drama3/models")
    assert resp.status_code == 200
    body = resp.json()
    for key in ("models", "codecs", "asr_models", "voices", "gpus", "loaded"):
        assert key in body, key
    u_resp = client.post("/sdapi/v1/drama3/unload")
    assert u_resp.status_code == 200
    print("DRAMA3_TAB_API_OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0 and "DRAMA3_TAB_API_OK" in proc.stdout, proc.stdout + "\n" + proc.stderr


def test_gguf_experts_meta_assign_and_inference_mode():
    import torch.nn as nn
    import gguf
    from drama3.gguf_loader import GGUFExperts

    ex = GGUFExperts(num_experts=4, hidden=32, intermediate=64, device="cpu", dtype=torch.float32)
    ex.qtype_gate = int(gguf.GGMLQuantizationType.Q8_0)
    ex.qtype_up = int(gguf.GGMLQuantizationType.Q8_0)
    ex.qtype_down = int(gguf.GGMLQuantizationType.Q8_0)
    state = {
        "gate_qdata": torch.zeros((4, 64, 34), dtype=torch.uint8),
        "up_qdata": torch.zeros((4, 64, 34), dtype=torch.uint8),
        "down_qdata": torch.zeros((4, 32, 68), dtype=torch.uint8),
    }
    for key, t in state.items():
        ex.register_parameter(key, nn.Parameter(torch.empty(t.shape, dtype=t.dtype, device="meta"), requires_grad=False))
    res = ex.load_state_dict(state, strict=False, assign=True)
    assert not res.missing_keys and not res.unexpected_keys
    ex.requires_grad_(False)
    assert all(not p.requires_grad for p in ex.parameters())
    assert ex.gate_qdata.shape == (4, 64, 34)
    with torch.inference_mode():
        x = torch.randn(1, 32, dtype=torch.float32)
        idx = torch.tensor([[0, 1]], dtype=torch.long)
        w = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
        out = ex(x, idx, w)
        assert out.shape == (1, 32)
        assert torch.allclose(out, torch.zeros_like(out))


def test_sync_main_device_invokes_multigpu():
    import types
    import sys as _sys
    calls = []
    fake_mg = types.ModuleType("modules_forge.multigpu")
    fake_mg.sync_thread_device = lambda: calls.append("synced")
    fake_pkg = types.ModuleType("modules_forge")
    fake_pkg.multigpu = fake_mg
    fake_mod_pkg = types.ModuleType("modules")
    fake_shared = types.ModuleType("modules.shared")
    fake_mod_pkg.shared = fake_shared

    prev_pkg = _sys.modules.get("modules_forge")
    prev_mg = _sys.modules.get("modules_forge.multigpu")
    prev_mod = _sys.modules.get("modules")
    prev_shared = _sys.modules.get("modules.shared")
    try:
        _sys.modules["modules_forge"] = fake_pkg
        _sys.modules["modules_forge.multigpu"] = fake_mg
        _sys.modules["modules"] = fake_mod_pkg
        _sys.modules["modules.shared"] = fake_shared
        from drama3 import reforge_loader
        reforge_loader._sync_main_device()
        assert calls == ["synced"], calls
    finally:
        for k, v in (
            ("modules_forge", prev_pkg),
            ("modules_forge.multigpu", prev_mg),
            ("modules", prev_mod),
            ("modules.shared", prev_shared),
        ):
            if v is None:
                _sys.modules.pop(k, None)
            else:
                _sys.modules[k] = v


def test_iq3_xxs_cold_init_without_gguf_dequantize():
    if not REFORGE_ROOT:
        if pytest is not None:
            pytest.skip("REFORGE_ROOT not set")
        return
    import subprocess
    code = f"""
import sys, gguf, numpy as np, torch
assert gguf.quants.IQ3_XXS.grid is None
for p in ({REFORGE_ROOT!r}, {EXT_ROOT!r}):
    if p:
        sys.path.insert(0, p)
import comfy.options
comfy.options.enable_args_parsing()
sys.argv = ["cold", "--cpu"]
import comfy.cli_args
from drama3.gguf_loader import dequantize_iq3_xxs
rng = np.random.default_rng(7)
raw = np.zeros((1, 98), dtype=np.uint8)
raw[:, :2] = np.array([0.25], dtype=np.float16).view(np.uint8).reshape(1, 2)
raw[:, 2:] = rng.integers(0, 256, size=(1, 96), dtype=np.uint8)
out = dequantize_iq3_xxs(torch.from_numpy(raw), (1, 256), torch.float32)
assert out.shape == (1, 256) and torch.isfinite(out).all()
assert gguf.quants.IQ3_XXS.grid is not None
print("IQ3_COLD_OK")
"""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0 and "IQ3_COLD_OK" in proc.stdout, proc.stdout + "\n" + proc.stderr


CHECKS = [
    test_q8_0_and_iq3_xxs_dequantize_match_gguf_quants,
    test_real_drama3_small_asmr_gguf_header_and_real_block_dequant,
    test_gguf_experts_forward_decode_and_prefill_parity,
    test_io_audio_wav_and_flac_roundtrip,
    test_drama3_meta_model_variable_experts,
    test_gguf_experts_meta_assign_and_inference_mode,
    test_sync_main_device_invokes_multigpu,
    test_iq3_xxs_cold_init_without_gguf_dequantize,
    test_reforge_tab_and_api_registration,
]


def main() -> int:
    failed = []
    for fn in CHECKS:
        try:
            fn()
            print(f"ok   {fn.__name__}", flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            print(f"FAIL {fn.__name__}: {exc}", flush=True)
            failed.append(fn.__name__)
    if failed:
        print(f"FAILED: {failed}", flush=True)
        return 1
    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
