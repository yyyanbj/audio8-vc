"""Configuration schema and loader for Audio8-VC / Audio8-Speech / Audio8-RVC."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from a8vc.edition import EDITIONS, EditionId, EditionSpec, detect_active_edition, normalize_edition
from a8vc.paths import (
    get_data_dir,
    get_default_config_path,
    is_frozen,
    is_portable_mode,
    resolve_readonly_or_writable_path,
)


class AppMetaConfig(BaseModel):
    edition: EditionId = "full"


class PathsConfig(BaseModel):
    model_dir: Path = Path("models/audio8-tts-0.1b-onnx-int8")
    voices_dir: Path = Path("voices")
    asr_model_dir: Path = Path("models/asr")
    vad_model_path: Path = Path("models/vad/silero_vad.onnx")
    rvc_model_dir: Path = Path("models/rvc")
    rvc_voices_dir: Path = Path("voices/rvc")


class RuntimeConfig(BaseModel):
    provider: Literal["cpu", "cuda", "coreml", "dml", "auto"] = "cpu"
    threads: int = Field(default=0, ge=0)
    ar_threads: int = Field(default=0, ge=0)
    codec_threads: int = Field(default=0, ge=0)
    use_global_thread_pool: bool = True
    precision: str = "int8"
    codec_precision: str = "fp16"
    prefix_cache_size: int = Field(default=4, ge=0, le=32)
    slow_kv_max_seq_len: int = Field(default=512, ge=0, le=2048)
    first_chunk_frames: int = Field(default=2, ge=2, le=32)
    chunk_frames: int = Field(default=12, ge=2, le=64)
    stream_context_frames: int = Field(default=4, ge=4, le=256)
    stream_guard_frames: int = Field(default=0, ge=0, le=8)
    pipeline_decode: bool = True
    temperature: float = Field(default=0.7, gt=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=50, ge=1, le=4096)
    max_new_tokens: int = Field(default=512, ge=16, le=2048)


class AudioConfig(BaseModel):
    input_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    output_sample_rate: int = Field(default=44100, ge=16000, le=48000)
    input_block_ms: int = Field(default=16, ge=10, le=100)
    input_device: str | int = ""
    output_device: str | int = ""
    crossfade_ms: int = Field(default=6, ge=0, le=100)


class VADConfig(BaseModel):
    backend: Literal["auto", "energy", "silero"] = "auto"
    energy_threshold_db: float = -38.0
    speech_start_ms: int = Field(default=64, ge=32, le=1000)
    min_silence_ms: int = Field(default=192, ge=96, le=3000)
    pre_speech_ms: int = Field(default=128, ge=0, le=1000)
    min_segment_ms: int = Field(default=192, ge=64, le=2000)
    max_segment_ms: int = Field(default=2600, ge=1000, le=20000)


class ASRConfig(BaseModel):
    backend: Literal["sherpa", "mock"] = "sherpa"
    model_type: Literal["sense_voice", "paraformer", "zipformer"] = "sense_voice"
    language: str = "auto"
    num_threads: int = Field(default=2, ge=1, le=32)
    provider: str = "cpu"


class EngineConfig(BaseModel):
    mode: Literal["cascaded", "rvc", "codec_s2s"] = "cascaded"
    max_pending_segments: int = Field(default=1, ge=1, le=16)


class RVCConfig(BaseModel):
    f0_method: Literal["auto", "fcpe", "rmvpe", "dsp"] = "auto"
    precision: Literal["auto", "int8", "fp32"] = "auto"
    block_ms: int = Field(default=160, ge=40, le=500)
    extra_context_ms: int = Field(default=240, ge=80, le=1200)
    vocoder_context_ms: int = Field(default=80, ge=0, le=400)
    crossfade_ms: int = Field(default=30, ge=10, le=100)
    sola_search_ms: int = Field(default=10, ge=0, le=30)
    f0_up_key: float = Field(default=0.0, ge=-24.0, le=24.0)
    noise_gate_db: float = Field(default=-48.0, ge=-90.0, le=0.0)
    rms_mix_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    f0_min: float = Field(default=50.0, ge=20.0, le=200.0)
    f0_max: float = Field(default=1100.0, ge=300.0, le=2000.0)
    voice_cache_size: int = Field(default=3, ge=1, le=16)
    parallel_encoders: bool = True


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8025, ge=1, le=65535)
    default_voice: str = ""


class AppConfig(BaseModel):
    app: AppMetaConfig = Field(default_factory=AppMetaConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    rvc: RVCConfig = Field(default_factory=RVCConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    @property
    def edition_spec(self) -> EditionSpec:
        return EDITIONS[self.app.edition]


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _env_overrides() -> dict[str, Any]:
    """Read lightweight A8VC_* environment overrides."""
    overrides: dict[str, Any] = {}
    mapping = {
        "A8VC_EDITION": ("app", "edition"),
        "A8VC_MODEL_DIR": ("paths", "model_dir"),
        "A8VC_VOICES_DIR": ("paths", "voices_dir"),
        "A8VC_ASR_MODEL_DIR": ("paths", "asr_model_dir"),
        "A8VC_VAD_MODEL_PATH": ("paths", "vad_model_path"),
        "A8VC_RVC_MODEL_DIR": ("paths", "rvc_model_dir"),
        "A8VC_RVC_VOICES_DIR": ("paths", "rvc_voices_dir"),
        "A8VC_PROVIDER": ("runtime", "provider"),
        "A8VC_THREADS": ("runtime", "threads"),
        "A8VC_AR_THREADS": ("runtime", "ar_threads"),
        "A8VC_CODEC_THREADS": ("runtime", "codec_threads"),
        "A8VC_GLOBAL_THREAD_POOL": ("runtime", "use_global_thread_pool"),
        "A8VC_SLOW_KV_MAX_SEQ_LEN": ("runtime", "slow_kv_max_seq_len"),
        "A8VC_FIRST_CHUNK_FRAMES": ("runtime", "first_chunk_frames"),
        "A8VC_CHUNK_FRAMES": ("runtime", "chunk_frames"),
        "A8VC_STREAM_CONTEXT_FRAMES": ("runtime", "stream_context_frames"),
        "A8VC_STREAM_GUARD_FRAMES": ("runtime", "stream_guard_frames"),
        "A8VC_PIPELINE_DECODE": ("runtime", "pipeline_decode"),
        "A8VC_ASR_BACKEND": ("asr", "backend"),
        "A8VC_ENGINE_MODE": ("engine", "mode"),
        "A8VC_RVC_F0_METHOD": ("rvc", "f0_method"),
        "A8VC_RVC_PRECISION": ("rvc", "precision"),
        "A8VC_RVC_BLOCK_MS": ("rvc", "block_ms"),
        "A8VC_RVC_EXTRA_CONTEXT_MS": ("rvc", "extra_context_ms"),
        "A8VC_RVC_F0_UP_KEY": ("rvc", "f0_up_key"),
        "A8VC_RVC_NOISE_GATE_DB": ("rvc", "noise_gate_db"),
        "A8VC_HOST": ("server", "host"),
        "A8VC_PORT": ("server", "port"),
        "A8VC_DEFAULT_VOICE": ("server", "default_voice"),
    }
    for env_key, (section, field) in mapping.items():
        val = os.environ.get(env_key)
        if val is not None and val != "":
            if env_key == "A8VC_EDITION":
                val = normalize_edition(val)
            overrides.setdefault(section, {})[field] = val
    return overrides


def load_config(
    config_path: str | Path | None = None,
    *,
    desktop: bool = False,
    edition: str | None = None,
) -> AppConfig:
    """Load configuration from TOML file(s) and `A8VC_*` environment variables.

    When running as a frozen Windows app, in portable mode, with `A8VC_DATA_DIR`, or with
    `desktop=True`, user overrides are also loaded from `<data_dir>/config.toml` and relative
    paths under `[paths]` are resolved against the user data directory (with automatic
    fallback to bundled read-only models when present).
    """
    use_data_dir = bool(
        desktop
        or is_frozen()
        or is_portable_mode()
        or os.environ.get("A8VC_DATA_DIR", "").strip()
    )

    data: dict[str, Any] = {}
    base_candidates: list[Path] = []
    if config_path is not None:
        base_candidates.append(Path(config_path))
    else:
        default_cfg = get_default_config_path()
        if default_cfg is not None:
            base_candidates.append(default_cfg)
        local_cfg = Path("configs/local.toml")
        if local_cfg.is_file():
            base_candidates.append(local_cfg)

    for path in base_candidates:
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        with path.open("rb") as fh:
            parsed = tomllib.load(fh)
        data = _deep_merge(data, parsed)

    # Resolve edition before determining per-edition user data dir
    toml_edition = (data.get("app") or {}).get("edition") if isinstance(data.get("app"), dict) else None
    env_overrides = _env_overrides()
    env_edition = (env_overrides.get("app") or {}).get("edition")

    if edition is not None and edition.strip():
        resolved_edition = normalize_edition(edition)
    elif env_edition:
        resolved_edition = normalize_edition(str(env_edition))
    elif isinstance(toml_edition, str) and toml_edition.strip() and toml_edition.strip().lower() != "full":
        resolved_edition = normalize_edition(toml_edition)
    else:
        detected = detect_active_edition()
        if detected != "full":
            resolved_edition = detected
        elif isinstance(toml_edition, str) and toml_edition.strip():
            resolved_edition = normalize_edition(toml_edition)
        else:
            resolved_edition = "full"

    data_dir = get_data_dir(desktop=desktop, edition=resolved_edition)
    user_port_explicit = False
    if use_data_dir and config_path is None:
        user_cfg = data_dir / "config.toml"
        if user_cfg.is_file():
            with user_cfg.open("rb") as fh:
                parsed_user = tomllib.load(fh)
            if isinstance(parsed_user.get("server"), dict) and "port" in parsed_user["server"]:
                user_port_explicit = True
            data = _deep_merge(data, parsed_user)

    if config_path is not None and isinstance(data.get("server"), dict) and "port" in data["server"]:
        user_port_explicit = True
    if "port" in (env_overrides.get("server") or {}):
        user_port_explicit = True

    data = _deep_merge(data, env_overrides)
    data.setdefault("app", {})["edition"] = resolved_edition

    spec = EDITIONS[resolved_edition]
    cfg = AppConfig.model_validate(data)

    # Enforce edition engine mode and side-by-side default port when not overridden
    if resolved_edition == "rvc":
        cfg.engine.mode = "rvc"
        if not user_port_explicit and cfg.server.port == 8025:
            cfg.server.port = spec.default_port
    elif resolved_edition == "speech":
        if cfg.engine.mode == "rvc":
            cfg.engine.mode = "cascaded"

    if use_data_dir:
        cfg.paths.model_dir = resolve_readonly_or_writable_path(
            cfg.paths.model_dir, data_dir=data_dir, must_be_writable=False
        )
        cfg.paths.asr_model_dir = resolve_readonly_or_writable_path(
            cfg.paths.asr_model_dir, data_dir=data_dir, must_be_writable=False
        )
        cfg.paths.vad_model_path = resolve_readonly_or_writable_path(
            cfg.paths.vad_model_path, data_dir=data_dir, must_be_writable=False
        )
        cfg.paths.rvc_model_dir = resolve_readonly_or_writable_path(
            cfg.paths.rvc_model_dir, data_dir=data_dir, must_be_writable=False
        )
        cfg.paths.voices_dir = resolve_readonly_or_writable_path(
            cfg.paths.voices_dir, data_dir=data_dir, must_be_writable=True
        )
        cfg.paths.rvc_voices_dir = resolve_readonly_or_writable_path(
            cfg.paths.rvc_voices_dir, data_dir=data_dir, must_be_writable=True
        )

    return cfg
