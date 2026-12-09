"""High-level loader, cache, voice cloning, ASR transcription, and generation pipeline for reForge-Drama3."""
import copy
import datetime
import gc
import json
import logging
import math
import os
import re
import struct
import threading
import time

import torch
from safetensors.torch import save_file

import comfy.audio
import comfy.model_management
import comfy.utils
from modules import shared

from .audio import cut_at_pause, tidy_clip, trim_pauses
from .chunking import CHUNK_BYTES, CHUNK_MAX_SPEAKERS, by_speaker, chunk_lines, split_text
from .codec import DECODE_CONTEXT, DECODE_FRAME_BYTES, DECODE_WINDOW, FRAME_LENGTH, SAMPLE_RATE
from .generate import generate, generate_lines, session_rows, unbatched
from .gguf_loader import load_drama3_gguf, read_gguf_header
from .io_audio import load_audio, save_audio
from .loader import Codec, load_codec, load_drama3
from .prompt import LINE_SEPARATOR, MAX_SPEAKER, as_speaker_0, build_prompt, retag, speaker_of, with_speaker_tag
from qwen3_asr.asr import LANGUAGES, load_qwen3_asr, transcribe

MAX_PROMPT_ROWS = 8192
AUTO_FRAMES = 150
AUTO_FRAMES_PER_BYTE = 4
TAKE_GAP = 0.3
MAX_PAUSE = 0.75

EMBEDDED_CODEC_LABEL = "Embedded (from GGUF)"
SPEAKER_MODES = [
    "one take per line",
    "one take per line, hearing the line before",
    "one take per speaker",
    "together",
]
GUIDED_MODES = ("one take per line, hearing the line before", "together")
REFERENCE_LENGTHS = {"5 s": 5.0, "10 s": 10.0, "15 s": 15.0, "20 s": 20.0, "30 s": 30.0}

_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")
_LOCK = threading.RLock()


def _sync_main_device():
    try:
        from modules_forge import multigpu
        multigpu.sync_thread_device()
    except Exception:
        pass
_CACHE = {
    "model_key": None,
    "model": None,
    "embedded_codec": None,
    "codec_key": None,
    "codec": None,
    "asr_key": None,
    "asr": None,
}


def _safetensors_metadata(path: str) -> dict:
    try:
        with open(path, "rb") as f:
            (hdr_len,) = struct.unpack("<Q", f.read(8))
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024:
                return {}
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        return hdr.get("__metadata__") or {}
    except Exception:
        return {}


def _is_drama3_gguf(path: str) -> bool:
    try:
        hdr = read_gguf_header(path)
        spec_raw = hdr.kvs.get("audiocpp.model_spec.json")
        if spec_raw and json.loads(spec_raw).get("family") == "fish_drama3":
            return True
        if "config.json" in hdr.embedded_files:
            return json.loads(hdr.embedded_files["config.json"].decode("utf-8")).get("model_type") == "fish_omni"
    except Exception:
        pass
    return False


def _models_roots(*subdirs: str, extra_opt: str | None = None, roles: tuple[str, ...] = ()) -> list[str]:
    try:
        from modules import model_dirs
        if hasattr(model_dirs, "extension_model_dirs"):
            return model_dirs.extension_model_dirs(*subdirs, extra_opt=extra_opt, roles=roles)
    except Exception:
        pass
    base = getattr(shared, "models_path", None) or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    roots = [os.path.join(base, sub) for sub in subdirs]
    if extra_opt:
        raw = getattr(getattr(shared, "opts", None), extra_opt, "") or ""
        for line in str(raw).splitlines():
            s = line.strip().strip('"').strip("'")
            if s and not s.startswith("#"):
                roots.append(os.path.normpath(os.path.expanduser(os.path.expandvars(s))))
    return [r for r in dict.fromkeys(roots) if os.path.isdir(r)]


def voices_dir() -> str:
    data_dir = getattr(shared, "data_path", ".")
    path = os.path.join(data_dir, "outputs", "drama3_voices")
    os.makedirs(path, exist_ok=True)
    return path


def output_audio_dir() -> str:
    base = getattr(getattr(shared, "opts", None), "outdir_samples", "") or os.path.join(getattr(shared, "data_path", "."), "outputs")
    path = os.path.join(base, "drama3")
    os.makedirs(path, exist_ok=True)
    return path


def _scan_files(roots: list[str], extensions: tuple[str, ...]) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    seen_real: set[str] = set()
    used_labels: set[str] = set()
    for root in roots:
        norm_root = os.path.normpath(root)
        root_tag = os.path.basename(norm_root)
        parent_tag = os.path.basename(os.path.dirname(norm_root))
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            dirnames[:] = sorted(d for d in dirnames if d not in (".cache", ".git"))
            for fname in sorted(filenames):
                if _SHARD_RE.search(fname):
                    continue
                if not fname.lower().endswith(extensions):
                    continue
                full = os.path.join(dirpath, fname)
                real = os.path.realpath(full)
                if real in seen_real:
                    continue
                seen_real.add(real)
                rel = os.path.relpath(full, root)
                label = rel if root_tag.lower() in ("drama3", "asr") else f"{root_tag}/{rel}"
                if label in used_labels and parent_tag:
                    label = f"{parent_tag}/{label}"
                used_labels.add(label)
                found.append((label, full))
    found.sort(key=lambda x: x[0])
    return found


def discover_assets() -> dict:
    """Discover Drama 3 checkpoints/GGUFs, Codec files, Qwen3-ASR files, saved voices, and CUDA GPUs."""
    drama3_roots = _models_roots("drama3", "diffusion_models", "unet", extra_opt="drama3_extra_model_dirs", roles=("diffusion_model",))
    drama3_files = _scan_files(drama3_roots, (".safetensors", ".gguf"))
    models: dict[str, str] = {}
    codecs: dict[str, str] = {}

    for label, full in drama3_files:
        low = full.lower()
        if low.endswith(".gguf"):
            if "drama3" in os.path.dirname(full).lower() or _is_drama3_gguf(full):
                models[label] = full
        else:
            meta = _safetensors_metadata(full)
            fmt = meta.get("drama3_format")
            if fmt == "codec":
                codecs[label] = full
            elif "drama3_config" in meta or fmt in ("fp8", "int8_convrot", "w6a8", "w4a8"):
                models[label] = full

    codec_roots = _models_roots("vae", "drama3", extra_opt="drama3_extra_model_dirs", roles=("vae",))
    for label, full in _scan_files(codec_roots, (".safetensors",)):
        meta = _safetensors_metadata(full)
        if meta.get("drama3_format") == "codec" or "drama3_codec" in os.path.basename(full).lower():
            codecs.setdefault(label, full)

    asr_models: dict[str, str] = {}
    asr_roots = _models_roots("asr", "audio_encoders", extra_opt="drama3_extra_asr_dirs", roles=("audio_encoder",))
    for label, full in _scan_files(asr_roots, (".safetensors",)):
        meta = _safetensors_metadata(full)
        if "qwen3_asr_config" in meta or "asr" in label.lower():
            asr_models[label] = full

    voices: dict[str, str] = {}
    for label, full in _scan_files([voices_dir()], (".safetensors",)):
        voices[label] = full

    gpus = ["none"]
    if torch.cuda.is_available():
        gpus.extend(f"cuda:{i}" for i in range(torch.cuda.device_count()))

    return {
        "models": models,
        "codecs": codecs,
        "asr_models": asr_models,
        "voices": voices,
        "gpus": gpus,
    }


def _resolve_path(name_or_path: str, mapping: dict[str, str], kind: str) -> str:
    if not name_or_path:
        raise ValueError(f"No {kind} selected")
    if name_or_path in mapping:
        return mapping[name_or_path]
    for label, path in mapping.items():
        if os.path.basename(path) == name_or_path or label.endswith(name_or_path):
            return path
    if os.path.isfile(name_or_path):
        return name_or_path
    raise FileNotFoundError(f"Drama 3 {kind} not found: {name_or_path!r} (available: {list(mapping)})")


def get_drama3_model(
    model_name: str,
    experts: str = "in RAM",
    expert_cache_gb: float = 0.0,
    second_gpu: str = "none",
    split_layer: int = 0,
    pin_experts: bool = True,
):
    _sync_main_device()
    assets = discover_assets()
    path = _resolve_path(model_name, assets["models"], "model")
    is_gguf = path.lower().endswith(".gguf")
    eff_experts = "in VRAM" if is_gguf else experts
    key = (path, eff_experts, float(expert_cache_gb), str(second_gpu), int(split_layer), bool(pin_experts))

    with _LOCK:
        if _CACHE["model_key"] == key and _CACHE["model"] is not None:
            return _CACHE["model"], _CACHE["embedded_codec"]

        # Unload any previously cached Drama 3 before dropping strong refs so active dynamic_pins detach cleanly
        comfy.model_management.unload_all_models()
        _CACHE["model"] = None
        _CACHE["model_key"] = None
        _CACHE["embedded_codec"] = None
        gc.collect()
        comfy.model_management.soft_empty_cache()

        second = None if not second_gpu or second_gpu == "none" else torch.device(second_gpu)
        main_dev = comfy.model_management.get_torch_device()
        if second is not None and second == main_dev:
            raise ValueError(f"Drama 3: second GPU ({second}) must differ from main GPU ({main_dev})")

        embedded_codec = None
        if is_gguf:
            model, embedded_codec = load_drama3_gguf(path, second_device=second, split=int(split_layer))
        else:
            model = load_drama3(
                path,
                second_device=second,
                split=int(split_layer),
                experts_in_ram=(eff_experts == "in RAM"),
                expert_cache_gb=float(expert_cache_gb),
                pin_experts=bool(pin_experts),
            )

        _CACHE["model_key"] = key
        _CACHE["model"] = model
        _CACHE["embedded_codec"] = embedded_codec
        return model, embedded_codec


def get_codec(codec_name: str, embedded_codec: Codec | None = None) -> Codec:
    _sync_main_device()
    if (not codec_name or codec_name == EMBEDDED_CODEC_LABEL) and embedded_codec is not None:
        return embedded_codec
    assets = discover_assets()
    if codec_name == EMBEDDED_CODEC_LABEL:
        if not assets["codecs"]:
            raise ValueError("Selected model has no embedded codec and no standalone Drama 3 codec .safetensors was found")
        codec_name = next(iter(assets["codecs"]))
    path = _resolve_path(codec_name, assets["codecs"], "codec")
    with _LOCK:
        if _CACHE["codec_key"] == path and _CACHE["codec"] is not None:
            return _CACHE["codec"]
        _CACHE["codec"] = load_codec(path)
        _CACHE["codec_key"] = path
        return _CACHE["codec"]


def get_asr(asr_name: str):
    _sync_main_device()
    assets = discover_assets()
    path = _resolve_path(asr_name, assets["asr_models"], "Qwen3-ASR model")
    with _LOCK:
        if _CACHE["asr_key"] == path and _CACHE["asr"] is not None:
            return _CACHE["asr"]
        _CACHE["asr"] = load_qwen3_asr(path)
        _CACHE["asr_key"] = path
        return _CACHE["asr"]


def unload_all() -> str:
    """Release all cached Drama 3, Codec, and Qwen3-ASR models and reclaim VRAM."""
    _sync_main_device()
    with _LOCK:
        had = any(_CACHE[k] is not None for k in ("model", "embedded_codec", "codec", "asr"))
        comfy.model_management.unload_all_models()
        for k in list(_CACHE):
            _CACHE[k] = None
        gc.collect()
        comfy.model_management.soft_empty_cache()
        return "Unloaded Drama 3 / Codec / Qwen3-ASR and released VRAM" if had else "VRAM cache cleared (no Drama 3 models loaded)"


def loaded_state_summary() -> dict:
    with _LOCK:
        return {
            "model_loaded": _CACHE["model_key"][0] if _CACHE["model_key"] else None,
            "codec_loaded": _CACHE["codec_key"] if _CACHE["codec_key"] else ("embedded" if _CACHE["embedded_codec"] else None),
            "asr_loaded": _CACHE["asr_key"],
        }


def transcribe_audio_file(asr_name: str, audio_path: str, language: str = "auto", context: str = "", max_new_tokens: int = 4096) -> tuple[str, str]:
    _sync_main_device()
    asr = get_asr(asr_name)
    waveform, sample_rate = load_audio(audio_path)
    with torch.inference_mode():
        return transcribe(asr, waveform, sample_rate, None if not language or language == "auto" else language, context or "", int(max_new_tokens))


def encode_voice_clip(codec: Codec, audio_path: str, transcript: str, trim: bool = True, length_label: str = "20 s") -> dict:
    _sync_main_device()
    comfy.model_management.load_models_gpu([codec.patcher])
    device = codec.patcher.load_device
    with torch.inference_mode():
        waveform, sample_rate = load_audio(audio_path)
        waveform = waveform.float().mean(0, keepdim=True)
        if sample_rate != SAMPLE_RATE:
            waveform = comfy.audio.resample(waveform, sample_rate, SAMPLE_RATE)
        if trim:
            waveform = cut_at_pause(waveform, SAMPLE_RATE, REFERENCE_LENGTHS.get(length_label, 20.0))
        waveform = tidy_clip(waveform)
        with comfy.model_management.cuda_device_context(device):
            codes = codec.model.encode(waveform.to(device))[0].cpu()
    return {"transcript": transcript, "codes": codes}


def save_voice_preset(voice: dict, name: str) -> str:
    clean = os.path.basename(name.strip() or "voice").removesuffix(".safetensors")
    out_dir = voices_dir()
    idx = 1
    while os.path.exists(os.path.join(out_dir, f"{clean}_{idx:05d}_.safetensors")):
        idx += 1
    path = os.path.join(out_dir, f"{clean}_{idx:05d}_.safetensors")
    save_file({"codes": voice["codes"].to(torch.int16).contiguous()}, path, metadata={"transcript": voice["transcript"]})
    return path


def load_voice_preset(voice_name: str) -> dict:
    assets = discover_assets()
    path = _resolve_path(voice_name, assets["voices"], "voice preset")
    tensors, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    if not metadata or "transcript" not in metadata or "codes" not in tensors:
        raise ValueError(f"{os.path.basename(path)} is not a Drama 3 voice file")
    return {"transcript": metadata["transcript"], "codes": tensors["codes"].long()}


def _chunk_prompt(model, text: str, references, history):
    for turns in (history, history[:1], []):
        prompt = build_prompt(model.tokenizer, model.config, text, references, turns)
        if len(prompt) <= MAX_PROMPT_ROWS:
            return prompt
    raise ValueError(f"Drama 3: the voice references alone make a prompt of {len(prompt)} rows; at most {MAX_PROMPT_ROWS} fit")


def _check_interrupted():
    if getattr(shared.state, "interrupted", False):
        raise InterruptedError("Drama 3 generation interrupted")
    comfy.model_management.throw_exception_if_processing_interrupted()


def run_generate_codes(
    model,
    text: str,
    references: list[tuple[str, torch.Tensor]],
    seed: int = 0,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 0,
    max_frames: int = 0,
    split_long_text: bool = True,
    speakers: str = "one take per line",
    voice_guidance: float = 0.0,
) -> dict:
    _sync_main_device()
    max_bytes = CHUNK_BYTES if split_long_text else math.inf
    together = speakers == "together"
    max_speakers = 1 if not together else CHUNK_MAX_SPEAKERS if split_long_text else MAX_SPEAKER + 1
    chunks = split_text(text, max_bytes, max_speakers) or [text]
    positions = None
    if speakers == "one take per speaker":
        chunks, positions = by_speaker(chunks, max_bytes)
    speakers_in_text = {speaker_of(line) for chunk in chunks for line in chunk.split(LINE_SEPARATOR)}
    cast_dialogue = len(speakers_in_text) > 1 and speakers_in_text <= {speaker_of(t) for t, _ in references}
    caps = [max_frames or AUTO_FRAMES + AUTO_FRAMES_PER_BYTE * len(chunk.encode("utf-8")) for chunk in chunks]
    comfy.model_management.load_models_gpu(model.patchers())
    config = model.config
    separator = model.tokenizer.token_to_id("<|audio_separator|>")
    taken, pieces = [], []
    longest = (
        sum(codes.shape[-1] for _, codes in references)
        + 4 * max(caps)
        + max(len(chunk.encode("utf-8")) for chunk in chunks)
        + 256
    )
    batch = model.lines_at_once if speakers == "one take per line" else 1

    def heard_speaker(index):
        if speakers == "one take per line, hearing the line before" and taken and speaker_of(taken[-1][0]) != speaker_of(chunks[index]):
            return speaker_of(taken[-1][0])
        return None

    def prompt_for(index, heard, voices=None):
        chunk, speaker = chunks[index], speaker_of(chunks[index])
        voices = voices or {}
        if together:
            said, own = chunk, [] if cast_dialogue else taken
            lent = {owner: spk for spk, owner in voices.items()}
            cast = [(retag(transcript, lent), codes) for transcript, codes in references]
        else:
            said = as_speaker_0(chunk, speaker)
            voice = voices.get(speaker, speaker)
            cast = [(as_speaker_0(transcript, voice), codes) for transcript, codes in references if speaker_of(transcript) == voice]
            own = [turn for turn in taken[:heard] if speaker_of(turn[0]) == speaker]
        history = own[:1] + own[1:][-1:]
        if heard_speaker(index) is not None:
            history.append(taken[-1])
        return _chunk_prompt(model, said, cast, [(turn if together else as_speaker_0(turn, speaker), frames) for turn, frames in history])

    def keep(index, chunk_frames):
        chunk, speaker = chunks[index], speaker_of(chunks[index])
        audio = chunk_frames[(chunk_frames[:, 0] >= config.semantic_start_token_id) & (chunk_frames[:, 0] <= config.semantic_end_token_id), 1:].T
        lines = chunk_lines(chunk, index, chunk_frames, 0, config, separator)
        if positions is None:
            pieces.append((index, lines, audio))
        else:
            if len(lines) < len(positions[index]):
                logging.warning(
                    "Drama 3: speaker %d's take marked %d of %d line breaks.",
                    speaker,
                    len(lines) - 1,
                    len(positions[index]) - 1,
                )
            pieces.extend(
                (position, [{**line, "start": 0, "end": line["end"] - line["start"]}], audio[:, line["start"]:line["end"]])
                for line, position in zip(lines, positions[index])
            )
        if len(chunk_frames):
            taken.append((chunk, chunk_frames))

    rows = min(longest, MAX_PROMPT_ROWS + max(caps))
    guidance = voice_guidance if speakers in GUIDED_MODES else 0.0
    width = 2 if guidance else min(batch, len(chunks))
    with torch.inference_mode(), model.session(session_rows(rows, width)):
        voiced = {speaker_of(transcript) for transcript, _ in references}
        reason = unbatched(model) if guidance else None
        if reason is not None:
            logging.warning("Drama 3: voice_guidance needs %s; generating without it.", reason)
            guidance = 0.0

        def waits(index, beside):
            speaker = speaker_of(chunks[index])
            return (
                speaker not in voiced
                and not any(speaker_of(turn) == speaker for turn, _ in taken)
                and any(speaker_of(chunks[other]) == speaker for other in beside)
            )

        def contrast_for(index):
            if not guidance:
                return None
            if together:
                cast = sorted({speaker_of(line) for line in chunks[index].split(LINE_SEPARATOR)} & voiced)
                voices = dict(zip(cast, cast[1:] + cast[:1])) if len(cast) > 1 else None
            else:
                voices = {speaker_of(chunks[index]): heard_speaker(index)} if heard_speaker(index) in voiced else None
            return voices and prompt_for(index, len(taken), voices)

        if batch > 1 and unbatched(model) is None:
            ahead, running = list(range(len(chunks))), set()

            def next_line():
                if not ahead or waits(ahead[0], running):
                    return None
                index = ahead.pop(0)
                running.add(index)
                return index, prompt_for(index, len(taken)), caps[index]

            def keep_line(index, chunk_frames):
                running.discard(index)
                keep(index, chunk_frames)

            generate_lines(model, min(batch, len(chunks)), rows, max(caps), next_line, keep_line,
                           temperature, top_k, top_p, seed, lambda step: _check_interrupted())
        else:
            first = 0
            while first < len(chunks):
                group = []
                for index in range(first, min(first + batch, len(chunks))):
                    if waits(index, group):
                        break
                    group.append(index)
                prompts = [prompt_for(index, len(taken)) for index in group]
                contrasts = [contrast_for(index) for index in group]
                for index, prompt, contrast in zip(group, prompts, contrasts):
                    def on_frame(step):
                        _check_interrupted()

                    keep(index, generate(model, prompt, caps[index], temperature, top_k, top_p, seed + index, on_frame,
                                         lines=LINE_SEPARATOR in chunks[index], contrast=contrast, guidance=guidance))
                first += len(group)

    pieces.sort(key=lambda piece: piece[0])
    lines, sound = [], 0
    for _, piece_lines, audio in pieces:
        lines += [{**line, "start": line["start"] + sound, "end": line["end"] + sound} for line in piece_lines]
        sound += audio.shape[-1]
    takes = [sound] if together else [audio.shape[-1] for _, _, audio in pieces]
    return {"codes": torch.cat([audio for _, _, audio in pieces], -1).contiguous(), "lines": lines, "takes": takes}


def decode_codes(codec: Codec, codes: dict, shorten_long_pauses: bool = True) -> torch.Tensor:
    _sync_main_device()
    takes = [take for take in codes["codes"].split(codes["takes"], -1) if take.shape[-1]]
    if not takes:
        return torch.zeros((1, FRAME_LENGTH))
    window = min(max(take.shape[-1] for take in takes), DECODE_CONTEXT + DECODE_WINDOW)
    comfy.model_management.load_models_gpu([codec.patcher], memory_required=window * DECODE_FRAME_BYTES)
    device = codec.patcher.load_device
    with torch.inference_mode():
        with comfy.model_management.cuda_device_context(device):
            audio = [codec.model.decode(take[None].to(device), torch.float32).float().cpu() for take in takes]
        silence = torch.zeros((1, round(TAKE_GAP * SAMPLE_RATE)))
        waveform = torch.cat([piece for take in audio for piece in (silence, take)][1:], -1)
        if shorten_long_pauses and codes["codes"].shape[-1]:
            waveform = trim_pauses(waveform, SAMPLE_RATE, MAX_PAUSE)
    return waveform


def generate_speech(
    *,
    model_name: str,
    codec_name: str = EMBEDDED_CODEC_LABEL,
    text: str,
    references_spec: list[dict] | None = None,
    seed: int = -1,
    temperature: float = 1.0,
    top_p: float = 0.9,
    top_k: int = 0,
    max_frames: int = 0,
    split_long_text: bool = True,
    speakers: str = "one take per line",
    voice_guidance: float = 0.0,
    shorten_long_pauses: bool = True,
    experts: str = "in RAM",
    expert_cache_gb: float = 0.0,
    pin_experts: bool = True,
    second_gpu: str = "none",
    split_layer: int = 0,
    lines_at_once: int = 1,
    repeatable_takes: bool = False,
    output_path: str | None = None,
) -> dict:
    """End-to-end Drama 3 synthesis: load model/codec, encode voice references, sample frames, decode WAV/FLAC."""
    _sync_main_device()
    t0 = time.perf_counter()
    if not text or not text.strip():
        raise ValueError("Drama 3: script text cannot be empty")
    if seed is None or int(seed) < 0:
        seed = int.from_bytes(os.urandom(4), "little")
    else:
        seed = int(seed)

    base_model, embedded_codec = get_drama3_model(
        model_name,
        experts=experts,
        expert_cache_gb=expert_cache_gb,
        second_gpu=second_gpu,
        split_layer=split_layer,
        pin_experts=pin_experts,
    )
    codec = get_codec(codec_name, embedded_codec=embedded_codec)

    encoded_refs: list[tuple[str, torch.Tensor]] = []
    for idx, spec in enumerate(references_spec or []):
        spk = int(spec.get("speaker", idx))
        if spec.get("preset"):
            v = load_voice_preset(spec["preset"])
        elif spec.get("audio_path"):
            transcript = (spec.get("transcript") or "").strip()
            if not transcript:
                raise ValueError(f"Voice reference for speaker {spk} requires a transcript")
            v = encode_voice_clip(
                codec,
                spec["audio_path"],
                transcript,
                trim=bool(spec.get("trim", True)),
                length_label=str(spec.get("length", "20 s")),
            )
        else:
            continue
        encoded_refs.append((with_speaker_tag(v["transcript"], spk), v["codes"]))

    model = copy.copy(base_model)
    model.lines_at_once = max(1, int(lines_at_once))
    model.repeatable = bool(repeatable_takes)

    codes = run_generate_codes(
        model=model,
        text=text,
        references=encoded_refs,
        seed=seed,
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        max_frames=int(max_frames),
        split_long_text=bool(split_long_text),
        speakers=speakers,
        voice_guidance=float(voice_guidance),
    )
    waveform = decode_codes(codec, codes, shorten_long_pauses=bool(shorten_long_pauses))

    if not output_path:
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = os.path.join(output_audio_dir(), f"drama3_{stamp}_seed{seed}.wav")
    save_audio(output_path, waveform, SAMPLE_RATE)

    frames = int(codes["codes"].shape[-1])
    samples = int(waveform.shape[-1])
    duration_s = samples / float(SAMPLE_RATE)
    rms = float(torch.sqrt(torch.mean(waveform.float().square())).item()) if samples else 0.0
    elapsed_s = time.perf_counter() - t0
    return {
        "audio_path": output_path,
        "sample_rate": SAMPLE_RATE,
        "frames": frames,
        "samples": samples,
        "duration_s": round(duration_s, 3),
        "rms": round(rms, 5),
        "seed": seed,
        "elapsed_s": round(elapsed_s, 2),
        "lines": codes["lines"],
        "takes": codes["takes"],
    }
