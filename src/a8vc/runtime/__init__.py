"""Inference runtime modules (lazy exports to preserve edition isolation)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_MAP: dict[str, tuple[str, str]] = {
    "Audio8OnnxRuntime": ("a8vc.runtime.audio8_onnx", "Audio8OnnxRuntime"),
    "StreamAudioChunk": ("a8vc.runtime.audio8_onnx", "StreamAudioChunk"),
    "SynthesisMetrics": ("a8vc.runtime.audio8_onnx", "SynthesisMetrics"),
    "SynthesizerBackend": ("a8vc.runtime.audio8_onnx", "SynthesizerBackend"),
    "RuntimeManifest": ("a8vc.runtime.manifest", "RuntimeManifest"),
    "load_runtime_manifest": ("a8vc.runtime.manifest", "load_runtime_manifest"),
    "PrefixStateCache": ("a8vc.runtime.prefix_cache", "PrefixStateCache"),
    "PrefixStateSnapshot": ("a8vc.runtime.prefix_cache", "PrefixStateSnapshot"),
    "PromptBuilder": ("a8vc.runtime.prompt", "PromptBuilder"),
    "clean_text": ("a8vc.runtime.prompt", "clean_text"),
    "ensure_speaker_tag": ("a8vc.runtime.prompt", "ensure_speaker_tag"),
    "create_onnx_session": ("a8vc.runtime.providers", "create_onnx_session"),
    "probe_provider_info": ("a8vc.runtime.providers", "probe_provider_info"),
    "resolve_providers": ("a8vc.runtime.providers", "resolve_providers"),
    "sample_codebook": ("a8vc.runtime.sampling", "sample_codebook"),
    "sample_semantic": ("a8vc.runtime.sampling", "sample_semantic"),
}

__all__ = sorted(_LAZY_MAP.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        mod_name, attr_name = _LAZY_MAP[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
