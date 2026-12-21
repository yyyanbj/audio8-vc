"""Voice conversion & speech engines (lazy exports to preserve edition isolation)."""

from __future__ import annotations

import importlib
from typing import Any

from a8vc.engine.base import VCOutputEvent, VoiceConversionEngine

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "CascadedVCEngine": ("a8vc.engine.cascaded", "CascadedVCEngine"),
    "RealtimeVCWorker": ("a8vc.engine.cascaded", "RealtimeVCWorker"),
    "CodecS2SEngine": ("a8vc.engine.codec_s2s", "CodecS2SEngine"),
    "RVCVCEngine": ("a8vc.engine.rvc", "RVCVCEngine"),
    "StreamingRVCWorker": ("a8vc.engine.rvc", "StreamingRVCWorker"),
    "LocalTTSOutputManager": ("a8vc.engine.tts_output", "LocalTTSOutputManager"),
}

__all__ = [
    "CascadedVCEngine",
    "CodecS2SEngine",
    "LocalTTSOutputManager",
    "RVCVCEngine",
    "RealtimeVCWorker",
    "StreamingRVCWorker",
    "VCOutputEvent",
    "VoiceConversionEngine",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_name, attr_name = _LAZY_MAP[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
