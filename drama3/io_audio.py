"""Audio decoding/encoding helpers for reForge-Drama3 built on PyAV and stdlib wave."""
import io
import os
import wave

import av
import numpy as np
import torch


def _decode_av_container(container) -> tuple[torch.Tensor, int]:
    stream = next((s for s in container.streams if s.type == "audio"), None)
    if stream is None:
        raise ValueError("No audio stream found")
    sample_rate = int(stream.codec_context.sample_rate or 44100)
    resampler = av.AudioResampler(format="fltp", rate=sample_rate)
    chunks = []
    for frame in container.decode(stream):
        for rframe in resampler.resample(frame):
            chunks.append(np.array(rframe.to_ndarray(), dtype=np.float32, copy=True))
    for rframe in resampler.resample(None):
        chunks.append(np.array(rframe.to_ndarray(), dtype=np.float32, copy=True))
    if not chunks:
        raise ValueError("Decoded 0 audio samples")
    arr = np.concatenate(chunks, axis=-1)
    if arr.ndim == 1:
        arr = arr[None, :]
    return torch.from_numpy(arr).to(torch.float32).clamp(-1.0, 1.0), sample_rate


def load_audio(path: str) -> tuple[torch.Tensor, int]:
    """Load an audio/video file as float32 [channels, samples] in [-1, 1] and sample_rate."""
    with av.open(path) as container:
        return _decode_av_container(container)


def load_audio_bytes(raw: bytes, ext: str = ".wav") -> tuple[torch.Tensor, int]:
    """Load raw audio bytes (WAV, FLAC, MP3, OGG, ...) as float32 [channels, samples] and sample_rate."""
    fmt = ext.lstrip(".").lower() or None
    open_fmt = fmt if fmt in ("wav", "flac", "mp3", "ogg") else None
    with av.open(io.BytesIO(raw), format=open_fmt) as container:
        return _decode_av_container(container)


def save_wav(path: str, waveform: torch.Tensor, sample_rate: int = 44100) -> str:
    """Write [samples] or [channels, samples] float audio to a 16-bit PCM WAV file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wav = waveform.detach().cpu().float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    channels = wav.shape[0]
    pcm = (wav.clamp(-1.0, 1.0).transpose(0, 1).contiguous() * 32767.0).round().to(torch.int16)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.numpy().tobytes())
    return path


def save_audio(path: str, waveform: torch.Tensor, sample_rate: int = 44100) -> str:
    """Write audio to WAV (stdlib wave) or FLAC (PyAV)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav" or not ext:
        return save_wav(path, waveform, sample_rate)
    if ext != ".flac":
        raise ValueError(f"Unsupported output audio format: {ext}")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wav = waveform.detach().cpu().float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    layout = "mono" if wav.shape[0] == 1 else "stereo"
    pcm = (wav.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).numpy()
    with av.open(path, mode="w", format="flac") as container:
        stream = container.add_stream("flac", rate=int(sample_rate))
        stream.layout = layout
        frame = av.AudioFrame.from_ndarray(pcm, format="s16p", layout=layout)
        frame.sample_rate = int(sample_rate)
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path
