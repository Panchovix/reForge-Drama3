"""reForge-Drama3 Gradio 4.40.0 tab (`Fishaudio/Drama3`) and FastAPI REST endpoints."""
import base64
import json
import os
import sys
import tempfile

import gradio as gr
from fastapi import Body, HTTPException
from pydantic import BaseModel, Field

EXT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if EXT_ROOT not in sys.path:
    sys.path.insert(0, EXT_ROOT)

from modules import call_queue, script_callbacks, shared  # noqa: E402
from drama3 import reforge_loader as d3  # noqa: E402


class Drama3TranscribeRequest(BaseModel):
    asr_model: str = Field(..., description="Filename/label of converted Qwen3-ASR safetensors in models/asr")
    audio_path: str | None = Field(default=None, description="Path to reference audio on server")
    audio_base64: str | None = Field(default=None, description="Base64 encoded reference audio bytes")
    audio_ext: str = Field(default=".wav", description="Extension hint when using audio_base64")
    language: str = Field(default="auto")
    context: str = Field(default="")
    max_new_tokens: int = Field(default=4096)


class Drama3ReferenceSpec(BaseModel):
    speaker: int = 0
    audio_path: str | None = None
    audio_base64: str | None = None
    audio_ext: str = ".wav"
    transcript: str = ""
    preset: str | None = None
    trim: bool = True
    length: str = "20 s"


class Drama3GenerateRequest(BaseModel):
    model_name: str
    codec_name: str = d3.EMBEDDED_CODEC_LABEL
    text: str
    references: list[Drama3ReferenceSpec] = Field(default_factory=list)
    seed: int = -1
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 0
    max_frames: int = 0
    split_long_text: bool = True
    speakers: str = "one take per line"
    voice_guidance: float = 0.0
    shorten_long_pauses: bool = True
    experts: str = "in RAM"
    expert_cache_gb: float = 0.0
    pin_experts: bool = True
    second_gpu: str = "none"
    split_layer: int = 0
    lines_at_once: int = 1
    repeatable_takes: bool = False
    return_base64: bool = True


def _materialize_temp_audio(b64_data: str, ext: str = ".wav") -> str:
    raw = base64.b64decode(b64_data.split(",", 1)[-1])
    suffix = ext if ext.startswith(".") else f".{ext}"
    fd, path = tempfile.mkstemp(prefix="drama3_ref_", suffix=suffix)
    try:
        os.write(fd, raw)
    finally:
        os.close(fd)
    return path


def _ui_refresh():
    assets = d3.discover_assets()
    models = list(assets["models"])
    codecs = [d3.EMBEDDED_CODEC_LABEL] + list(assets["codecs"])
    asrs = ["None"] + list(assets["asr_models"])
    voices = ["None"] + list(assets["voices"])
    gpus = list(assets["gpus"])
    return (
        gr.update(choices=models, value=models[0] if models else None),
        gr.update(choices=codecs, value=codecs[0] if codecs else d3.EMBEDDED_CODEC_LABEL),
        gr.update(choices=asrs, value=asrs[1] if len(asrs) > 1 else "None"),
        gr.update(choices=voices, value="None"),
        gr.update(choices=voices, value="None"),
        gr.update(choices=gpus, value="none"),
        f"Discovered {len(models)} models, {len(assets['codecs'])} external codecs, {len(assets['asr_models'])} ASR, {len(assets['voices'])} voices.",
    )


def _ui_transcribe(asr_name, audio_path, language):
    if not asr_name or asr_name == "None":
        return gr.update(), "Select a Qwen3-ASR model first."
    if not audio_path:
        return gr.update(), "Upload or record reference audio for Speaker 0 first."
    with call_queue.queue_lock:
        text, detected = d3.transcribe_audio_file(asr_name, audio_path, language=language)
    return text, f"Transcribed ({detected or language}): {len(text)} chars"


def _ui_save_voice(model_name, codec_name, audio_path, transcript, trim, length, voice_name, experts, cache_gb, second_gpu, split_layer, pin_experts):
    if not audio_path or not (transcript or "").strip():
        return gr.update(), gr.update(), "Speaker 0 reference audio and transcript are both required to save a voice."
    with call_queue.queue_lock:
        _, emb_codec = d3.get_drama3_model(
            model_name, experts=experts, expert_cache_gb=cache_gb, second_gpu=second_gpu,
            split_layer=split_layer, pin_experts=pin_experts,
        ) if model_name else (None, None)
        codec = d3.get_codec(codec_name, embedded_codec=emb_codec)
        voice = d3.encode_voice_clip(codec, audio_path, transcript.strip(), trim=trim, length_label=length)
        saved_path = d3.save_voice_preset(voice, voice_name or "voice")
    assets = d3.discover_assets()
    voices = ["None"] + list(assets["voices"])
    rel = os.path.basename(saved_path)
    return gr.update(choices=voices, value=rel), gr.update(choices=voices), f"Saved voice preset: {saved_path}"


def _ui_generate(
    model_name, codec_name, experts, cache_gb, pin_experts, second_gpu, split_layer,
    text, speakers, voice_guidance, split_long_text, shorten_long_pauses,
    ref0_audio, ref0_text, ref0_trim, ref0_len, voice0_preset,
    ref1_audio, ref1_text, ref1_trim, ref1_len, voice1_preset,
    seed, temperature, top_p, top_k, max_frames, lines_at_once, repeatable_takes,
):
    refs = []
    if voice0_preset and voice0_preset != "None":
        refs.append({"speaker": 0, "preset": voice0_preset})
    elif ref0_audio and (ref0_text or "").strip():
        refs.append({"speaker": 0, "audio_path": ref0_audio, "transcript": ref0_text.strip(), "trim": ref0_trim, "length": ref0_len})

    if voice1_preset and voice1_preset != "None":
        refs.append({"speaker": 1, "preset": voice1_preset})
    elif ref1_audio and (ref1_text or "").strip():
        refs.append({"speaker": 1, "audio_path": ref1_audio, "transcript": ref1_text.strip(), "trim": ref1_trim, "length": ref1_len})

    with call_queue.queue_lock:
        res = d3.generate_speech(
            model_name=model_name,
            codec_name=codec_name or d3.EMBEDDED_CODEC_LABEL,
            text=text,
            references_spec=refs,
            seed=int(seed),
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            max_frames=int(max_frames),
            split_long_text=bool(split_long_text),
            speakers=speakers,
            voice_guidance=float(voice_guidance),
            shorten_long_pauses=bool(shorten_long_pauses),
            experts=experts,
            expert_cache_gb=float(cache_gb),
            pin_experts=bool(pin_experts),
            second_gpu=second_gpu or "none",
            split_layer=int(split_layer),
            lines_at_once=int(lines_at_once),
            repeatable_takes=bool(repeatable_takes),
        )
    status = (
        f"Saved: {res['audio_path']} | duration={res['duration_s']}s | frames={res['frames']} | "
        f"rms={res['rms']} | seed={res['seed']} | elapsed={res['elapsed_s']}s"
    )
    return res["audio_path"], status


def _ui_unload():
    with call_queue.queue_lock:
        msg = d3.unload_all()
    return msg


def build_drama3_ui():
    assets = d3.discover_assets()
    models = list(assets["models"])
    codecs = [d3.EMBEDDED_CODEC_LABEL] + list(assets["codecs"])
    asrs = ["None"] + list(assets["asr_models"])
    voices = ["None"] + list(assets["voices"])
    gpus = list(assets["gpus"])

    with gr.Blocks(analytics_enabled=False) as ui_block:
        gr.Markdown("### Fish Audio Drama 3 / Drama3-Small-ASMR TTS & Voice Cloning")
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Group():
                    with gr.Row():
                        model_dd = gr.Dropdown(
                            label="Drama 3 Model (.safetensors / .gguf)",
                            choices=models,
                            value=models[0] if models else None,
                            allow_custom_value=True,
                            scale=4,
                            elem_id="drama3_model",
                        )
                        codec_dd = gr.Dropdown(
                            label="Fish S2-Pro Codec",
                            choices=codecs,
                            value=codecs[0] if codecs else d3.EMBEDDED_CODEC_LABEL,
                            allow_custom_value=True,
                            scale=3,
                            elem_id="drama3_codec",
                        )
                        asr_dd = gr.Dropdown(
                            label="Qwen3-ASR Model",
                            choices=asrs,
                            value=asrs[1] if len(asrs) > 1 else "None",
                            allow_custom_value=True,
                            scale=3,
                            elem_id="drama3_asr",
                        )
                        refresh_btn = gr.Button("Refresh", elem_id="drama3_refresh", size="sm", scale=0, min_width=90)

                    with gr.Accordion("Device & Expert Offloading Options", open=False):
                        with gr.Row():
                            experts_dd = gr.Dropdown(
                                label="Experts Placement (GGUF always runs in VRAM)",
                                choices=["in RAM", "in VRAM"],
                                value="in RAM",
                                elem_id="drama3_experts",
                            )
                            cache_gb_num = gr.Slider(
                                label="Expert VRAM Cache (GiB, 0 = Auto)",
                                minimum=0.0,
                                maximum=128.0,
                                step=0.5,
                                value=0.0,
                                elem_id="drama3_cache_gb",
                            )
                            pin_experts_cb = gr.Checkbox(
                                label="Pin Host Experts (Fast CUDA Decode)",
                                value=True,
                                elem_id="drama3_pin_experts",
                            )
                        with gr.Row():
                            second_gpu_dd = gr.Dropdown(
                                label="Second GPU Split Target",
                                choices=gpus,
                                value="none",
                                allow_custom_value=True,
                                elem_id="drama3_second_gpu",
                            )
                            split_layer_sl = gr.Slider(
                                label="Split Layer (0 = Auto Balance)",
                                minimum=0,
                                maximum=39,
                                step=1,
                                value=0,
                                elem_id="drama3_split_layer",
                            )
                            unload_btn = gr.Button("Unload Drama 3 VRAM", elem_id="drama3_unload", variant="secondary")

                script_tb = gr.Textbox(
                    label="Script",
                    lines=7,
                    placeholder="<|speaker:0|> Hello! [laughs] Today we test Drama 3 inside reForge.",
                    elem_id="drama3_script",
                )
                with gr.Row():
                    cue_btns = []
                    for tag_label, insert_tok in (
                        ("[sighs]", "[sighs]"),
                        ("[laughs]", "[laughs]"),
                        ("[whispers]", "[whispers]"),
                        ("[gasps]", "[gasps]"),
                        ("Speaker 0", "<|speaker:0|>"),
                        ("Speaker 1", "<|speaker:1|>"),
                    ):
                        cue_btns.append((gr.Button(tag_label, size="sm", min_width=70), insert_tok))

                with gr.Row():
                    speakers_dd = gr.Dropdown(
                        label="Multi-Speaker / Context Mode",
                        choices=d3.SPEAKER_MODES,
                        value=d3.SPEAKER_MODES[0],
                        elem_id="drama3_speakers",
                    )
                    guidance_sl = gr.Slider(
                        label="Voice Guidance (Anti-Bleed)",
                        minimum=0.0,
                        maximum=3.0,
                        step=0.25,
                        value=0.0,
                        elem_id="drama3_voice_guidance",
                    )
                    split_long_cb = gr.Checkbox(label="Split Long Text", value=True, elem_id="drama3_split_long")
                    shorten_pauses_cb = gr.Checkbox(label="Shorten Long Pauses (<= 0.75s)", value=True, elem_id="drama3_shorten_pauses")

                with gr.Accordion("Voice Cloning & Qwen3-ASR Reference", open=False):
                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**Speaker 0 Reference**")
                            voice0_dd = gr.Dropdown(label="Saved Voice 0", choices=voices, value="None", allow_custom_value=True, elem_id="drama3_voice0")
                            ref0_audio = gr.Audio(label="Reference 0 Audio", sources=["upload"], type="filepath", elem_id="drama3_ref0_audio")
                            ref0_text = gr.Textbox(label="Reference 0 Transcript", lines=2, elem_id="drama3_ref0_text")
                            with gr.Row():
                                asr_lang_dd = gr.Dropdown(label="ASR Language", choices=["auto", *d3.LANGUAGES], value="auto", elem_id="drama3_asr_lang")
                                transcribe_btn = gr.Button("Transcribe with Qwen3-ASR", elem_id="drama3_transcribe_btn")
                            with gr.Row():
                                ref0_trim = gr.Checkbox(label="Trim Edges & Cap", value=True)
                                ref0_len = gr.Dropdown(label="Max Ref Length", choices=list(d3.REFERENCE_LENGTHS), value="20 s")
                            with gr.Row():
                                save_voice_name = gr.Textbox(label="Preset Name", value="voice_0", scale=2)
                                save_voice_btn = gr.Button("Save Voice Preset", scale=1)

                        with gr.Column():
                            gr.Markdown("**Speaker 1 Reference (Optional Dialogue)**")
                            voice1_dd = gr.Dropdown(label="Saved Voice 1", choices=voices, value="None", allow_custom_value=True, elem_id="drama3_voice1")
                            ref1_audio = gr.Audio(label="Reference 1 Audio", sources=["upload"], type="filepath", elem_id="drama3_ref1_audio")
                            ref1_text = gr.Textbox(label="Reference 1 Transcript", lines=2, elem_id="drama3_ref1_text")
                            with gr.Row():
                                ref1_trim = gr.Checkbox(label="Trim Edges & Cap", value=True)
                                ref1_len = gr.Dropdown(label="Max Ref Length", choices=list(d3.REFERENCE_LENGTHS), value="20 s")

            with gr.Column(scale=2):
                generate_btn = gr.Button("Generate Speech", variant="primary", elem_id="drama3_generate")
                output_audio = gr.Audio(label="Generated Output (44.1 kHz)", type="filepath", interactive=False, elem_id="drama3_output_audio")
                status_tb = gr.Textbox(label="Status / Metrics", lines=3, interactive=False, elem_id="drama3_status")
                with gr.Group():
                    seed_num = gr.Number(label="Seed (-1 = Random)", value=-1, precision=0, elem_id="drama3_seed")
                    with gr.Row():
                        temp_sl = gr.Slider(label="Temperature", minimum=0.0, maximum=2.0, step=0.05, value=1.0, elem_id="drama3_temp")
                        top_p_sl = gr.Slider(label="Top-P", minimum=0.05, maximum=1.0, step=0.05, value=0.9, elem_id="drama3_top_p")
                    with gr.Row():
                        top_k_num = gr.Slider(label="Top-K (0 = Off)", minimum=0, maximum=4096, step=1, value=0, elem_id="drama3_top_k")
                        max_frames_num = gr.Slider(label="Max Frames / Chunk (0 = Auto)", minimum=0, maximum=8192, step=16, value=0, elem_id="drama3_max_frames")
                    with gr.Row():
                        lines_once_num = gr.Slider(label="Lines at Once (Batch Decode)", minimum=1, maximum=8, step=1, value=1, elem_id="drama3_lines_at_once")
                        repeatable_cb = gr.Checkbox(label="Repeatable Takes (Disable CPU Split)", value=False, elem_id="drama3_repeatable")

        for btn, tok in cue_btns:
            btn.click(
                fn=lambda txt, t=tok: (f"{txt} {t} " if txt and not txt.endswith((" ", "\n")) else f"{txt}{t} "),
                inputs=[script_tb],
                outputs=[script_tb],
                show_progress=False,
            )

        refresh_btn.click(
            fn=_ui_refresh,
            inputs=[],
            outputs=[model_dd, codec_dd, asr_dd, voice0_dd, voice1_dd, second_gpu_dd, status_tb],
            show_progress=False,
        )
        transcribe_btn.click(
            fn=_ui_transcribe,
            inputs=[asr_dd, ref0_audio, asr_lang_dd],
            outputs=[ref0_text, status_tb],
        )
        save_voice_btn.click(
            fn=_ui_save_voice,
            inputs=[
                model_dd, codec_dd, ref0_audio, ref0_text, ref0_trim, ref0_len,
                save_voice_name, experts_dd, cache_gb_num, second_gpu_dd, split_layer_sl, pin_experts_cb,
            ],
            outputs=[voice0_dd, voice1_dd, status_tb],
        )
        unload_btn.click(fn=_ui_unload, inputs=[], outputs=[status_tb], show_progress=False)
        generate_btn.click(
            fn=_ui_generate,
            inputs=[
                model_dd, codec_dd, experts_dd, cache_gb_num, pin_experts_cb, second_gpu_dd, split_layer_sl,
                script_tb, speakers_dd, guidance_sl, split_long_cb, shorten_pauses_cb,
                ref0_audio, ref0_text, ref0_trim, ref0_len, voice0_dd,
                ref1_audio, ref1_text, ref1_trim, ref1_len, voice1_dd,
                seed_num, temp_sl, top_p_sl, top_k_num, max_frames_num, lines_once_num, repeatable_cb,
            ],
            outputs=[output_audio, status_tb],
        )

    return ui_block


def on_ui_settings():
    hide_ui = bool(getattr(getattr(shared, "cmd_opts", None), "hide_ui_dir_config", False))
    hide_dirs = {"visible": not hide_ui}
    shared.opts.add_option(
        "drama3_extra_model_dirs",
        shared.OptionInfo(
            "",
            "Additional Drama 3 directories",
            component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs},
            section=("model-paths", "Extra model directories"),
            category_id="sd",
            restrict_api=hide_ui,
        ).info("one folder per line, scanned in addition to models/drama3 and extra diffusion/VAE roots"),
    )
    shared.opts.add_option(
        "drama3_extra_asr_dirs",
        shared.OptionInfo(
            "",
            "Additional Qwen3-ASR directories",
            component_args={"lines": 2, "placeholder": "One directory path per line", **hide_dirs},
            section=("model-paths", "Extra model directories"),
            category_id="sd",
            restrict_api=hide_ui,
        ).info("one folder per line, scanned in addition to models/asr and extra audio encoder roots"),
    )


def on_ui_tabs():
    return [(build_drama3_ui(), "Fishaudio/Drama3", "drama3")]


def register_drama3_api(_demo, app):
    @app.get("/sdapi/v1/drama3/models")
    def drama3_list_models():
        assets = d3.discover_assets()
        return {
            "models": list(assets["models"]),
            "codecs": [d3.EMBEDDED_CODEC_LABEL, *assets["codecs"]],
            "asr_models": list(assets["asr_models"]),
            "voices": list(assets["voices"]),
            "gpus": assets["gpus"],
            "loaded": d3.loaded_state_summary(),
        }

    @app.post("/sdapi/v1/drama3/transcribe")
    def drama3_transcribe(req: Drama3TranscribeRequest = Body(...)):
        tmp_path = None
        try:
            audio_path = req.audio_path
            if not audio_path and req.audio_base64:
                tmp_path = _materialize_temp_audio(req.audio_base64, req.audio_ext)
                audio_path = tmp_path
            if not audio_path:
                raise HTTPException(status_code=400, detail="Either audio_path or audio_base64 must be provided")
            with call_queue.queue_lock:
                text, lang = d3.transcribe_audio_file(
                    req.asr_model, audio_path, language=req.language, context=req.context, max_new_tokens=req.max_new_tokens
                )
            return {"text": text, "language": lang}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @app.post("/sdapi/v1/drama3/generate")
    def drama3_generate(req: Drama3GenerateRequest = Body(...)):
        temp_files = []
        try:
            refs_spec = []
            for ref in req.references:
                spec = ref.model_dump()
                if not spec.get("audio_path") and spec.get("audio_base64"):
                    tmp = _materialize_temp_audio(spec["audio_base64"], spec.get("audio_ext") or ".wav")
                    temp_files.append(tmp)
                    spec["audio_path"] = tmp
                refs_spec.append(spec)
            with call_queue.queue_lock:
                res = d3.generate_speech(
                    model_name=req.model_name,
                    codec_name=req.codec_name,
                    text=req.text,
                    references_spec=refs_spec,
                    seed=req.seed,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    max_frames=req.max_frames,
                    split_long_text=req.split_long_text,
                    speakers=req.speakers,
                    voice_guidance=req.voice_guidance,
                    shorten_long_pauses=req.shorten_long_pauses,
                    experts=req.experts,
                    expert_cache_gb=req.expert_cache_gb,
                    pin_experts=req.pin_experts,
                    second_gpu=req.second_gpu,
                    split_layer=req.split_layer,
                    lines_at_once=req.lines_at_once,
                    repeatable_takes=req.repeatable_takes,
                )
            if req.return_base64 and os.path.isfile(res["audio_path"]):
                with open(res["audio_path"], "rb") as af:
                    res["audio_base64"] = base64.b64encode(af.read()).decode("ascii")
            return res
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
        finally:
            for path in temp_files:
                if os.path.exists(path):
                    os.unlink(path)

    @app.post("/sdapi/v1/drama3/unload")
    def drama3_unload():
        with call_queue.queue_lock:
            msg = d3.unload_all()
        return {"status": msg, "loaded": d3.loaded_state_summary()}


script_callbacks.on_ui_settings(on_ui_settings)
script_callbacks.on_ui_tabs(on_ui_tabs)
script_callbacks.on_app_started(register_drama3_api)
