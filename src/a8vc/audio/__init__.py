"""Audio I/O, resampling, VAD segmentation, and local device streaming (lazy exports)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "crossfade_append": ("a8vc.audio.io", "crossfade_append"),
    "encode_wav_bytes": ("a8vc.audio.io", "encode_wav_bytes"),
    "float32_to_pcm16": ("a8vc.audio.io", "float32_to_pcm16"),
    "load_audio": ("a8vc.audio.io", "load_audio"),
    "load_audio_bytes": ("a8vc.audio.io", "load_audio_bytes"),
    "pad_to_multiple": ("a8vc.audio.io", "pad_to_multiple"),
    "pcm16_to_float32": ("a8vc.audio.io", "pcm16_to_float32"),
    "resample_audio": ("a8vc.audio.io", "resample_audio"),
    "save_wav": ("a8vc.audio.io", "save_wav"),
    "EnergyVAD": ("a8vc.audio.vad", "EnergyVAD"),
    "SileroVADOnnx": ("a8vc.audio.vad", "SileroVADOnnx"),
    "SpeechSegment": ("a8vc.audio.vad", "SpeechSegment"),
    "SpeechSegmenter": ("a8vc.audio.vad", "SpeechSegmenter"),
    "create_vad": ("a8vc.audio.vad", "create_vad"),
}

__all__ = sorted(_LAZY_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_name, attr_name = _LAZY_MAP[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
