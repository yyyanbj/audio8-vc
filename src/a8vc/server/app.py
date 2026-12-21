"""FastAPI HTTP + WebSocket streaming service for Audio8-Speech, Audio8-RVC, and Audio8-VC."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import subprocess
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from a8vc import __version__
from a8vc.audio.device import LocalAudioBridge, LocalAudioOutput, list_audio_devices
from a8vc.audio.io import encode_wav_bytes, float32_to_pcm16, load_audio_bytes, pcm16_to_float32
from a8vc.config import AppConfig
from a8vc.engine.base import VCOutputEvent, VoiceConversionEngine
from a8vc.engine.live_session import LocalLiveSessionManager
from a8vc.models_manager import HF_MIRROR_ENDPOINT, ModelDownloadManager
from a8vc.paths import (
    get_data_dir,
    get_icon_path,
    get_logs_dir,
    get_static_dir,
    is_frozen,
    is_portable_mode,
)
from a8vc.runtime.providers import probe_provider_info
from a8vc.sysinfo import get_process_rss_mb

logger = logging.getLogger("a8vc.server")


class TTSStreamRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    voice_id: str = Field(..., min_length=1, max_length=64)
    temperature: float | None = Field(default=None, gt=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=4096)
    max_new_tokens: int | None = Field(default=None, ge=16, le=2048)
    chunk_frames: int | None = Field(default=None, ge=2, le=64)
    first_chunk_frames: int | None = Field(default=None, ge=2, le=32)
    seed: int | None = None


class TTSSpeakRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)
    voice_id: str = Field(..., min_length=1, max_length=64)
    output_device: str | int | None = ""
    temperature: float | None = Field(default=None, gt=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=4096)
    max_new_tokens: int | None = Field(default=None, ge=16, le=2048)
    seed: int | None = None


class ActiveVoiceRequest(BaseModel):
    voice_id: str = Field(..., min_length=1, max_length=64)
    warm: bool = True


class LiveStartRequest(BaseModel):
    voice_id: str = Field(..., min_length=1, max_length=64)
    input_device: str | int | None = ""
    output_device: str | int | None = ""
    engine_mode: str | None = None
    f0_up_key: float | None = Field(default=None, ge=-24.0, le=24.0)
    block_ms: int | None = Field(default=None, ge=40, le=500)
    extra_context_ms: int | None = Field(default=None, ge=80, le=1200)
    crossfade_ms: int | None = Field(default=None, ge=10, le=100)
    noise_gate_db: float | None = Field(default=None, ge=-90.0, le=0.0)
    rms_mix_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    f0_method: str | None = None


class LiveRVCParamsRequest(BaseModel):
    f0_up_key: float | None = Field(default=None, ge=-24.0, le=24.0)
    block_ms: int | None = Field(default=None, ge=40, le=500)
    extra_context_ms: int | None = Field(default=None, ge=80, le=1200)
    vocoder_context_ms: int | None = Field(default=None, ge=0, le=400)
    crossfade_ms: int | None = Field(default=None, ge=10, le=100)
    sola_search_ms: int | None = Field(default=None, ge=0, le=30)
    noise_gate_db: float | None = Field(default=None, ge=-90.0, le=0.0)
    rms_mix_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    f0_method: str | None = None


class LiveSwitchVoiceRequest(BaseModel):
    voice_id: str = Field(..., min_length=1, max_length=64)


class ModelDownloadRequest(BaseModel):
    audio8_onnx: bool = True
    include_registration: bool = True
    asr_sensevoice: bool = True
    silero_vad: bool = True
    rvc_base: bool = False
    rvc_hq: bool = False
    use_mirror: bool = False
    hf_endpoint: str | None = None


class OpenDirRequest(BaseModel):
    target: str = Field(default="data", pattern="^(data|voices|rvc_voices|models|logs)$")


class InstallBuiltinsRequest(BaseModel):
    voice_ids: list[str] | None = None
    overwrite: bool = False


def _open_directory_in_os(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class ServerState:
    """Edition-aware shared state holding voice libraries, runtimes, model manager, and sessions."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        library: Any = None,
        rvc_library: Any = None,
        synthesizer: Any = None,
        rvc_runtime: Any = None,
        asr: Any = None,
        enroller: Any = None,
        desktop_mode: bool = False,
        bridge_factory: Callable[..., Any] = LocalAudioBridge,
        output_factory: Callable[..., Any] = LocalAudioOutput,
    ) -> None:
        self.cfg = cfg
        self.edition_spec = cfg.edition_spec
        self.desktop_mode = desktop_mode

        self.library: Any = None
        self.enroller: Any = None
        if self.edition_spec.enable_speech:
            if library is not None:
                self.library = library
            else:
                from a8vc.voices.catalog import ensure_builtins_seeded
                from a8vc.voices.store import VoiceLibrary

                self.library = VoiceLibrary(cfg.paths.voices_dir)
                ensure_builtins_seeded(self.library)
            if enroller is not None:
                self.enroller = enroller
            else:
                from a8vc.voices.enroll import VoiceEnroller

                self.enroller = VoiceEnroller(
                    cfg.paths.model_dir,
                    provider=cfg.runtime.provider,
                    threads=max(1, cfg.runtime.threads or 2),
                )

        self.rvc_library: Any = None
        if self.edition_spec.enable_rvc:
            if rvc_library is not None:
                self.rvc_library = rvc_library
            else:
                from a8vc.rvc.voices import RVCVoiceStore

                self.rvc_library = RVCVoiceStore(cfg.paths.rvc_voices_dir)

        self._synthesizer = synthesizer
        self._rvc_runtime = rvc_runtime
        self._asr = asr
        self.model_manager = ModelDownloadManager(cfg)
        self._active_voice_id: str | None = cfg.server.default_voice or None
        self._init_lock = threading.Lock()
        self.live_session = LocalLiveSessionManager(
            cfg,
            create_engine=lambda _vid, engine_mode=None: self.create_vc_engine(
                load_voice=False, engine_mode=engine_mode
            ),
            load_voice=self.load_voice_for_mode,
            on_voice_active=self._set_active_voice_internal,
            bridge_factory=bridge_factory,
        )

        self.tts_output: Any = None
        if self.edition_spec.enable_speech:
            from a8vc.engine.tts_output import LocalTTSOutputManager

            self.tts_output = LocalTTSOutputManager(
                cfg,
                get_synthesizer=self.get_synthesizer,
                load_voice=lambda vid: self.library.load(vid),
                live_session=self.live_session,
                output_factory=output_factory,
            )

    def _set_active_voice_internal(self, voice_id: str) -> None:
        self._active_voice_id = voice_id

    def resolve_engine_mode(self, engine_mode: str | None = None) -> str:
        """Resolve and validate engine mode against the active edition's capabilities."""
        raw = (engine_mode or "").strip().lower()
        if not raw:
            if not self.edition_spec.enable_speech and self.edition_spec.enable_rvc:
                return "rvc"
            if self.edition_spec.enable_speech and not self.edition_spec.enable_rvc:
                return "cascaded"
            raw = (self.cfg.engine.mode or self.edition_spec.default_engine_mode).strip().lower()

        if raw == "rvc" and not self.edition_spec.enable_rvc:
            raise ValueError(
                f"当前版本 ({self.edition_spec.app_name}) 为 AI 语音输出版，不包含实时 RVC 变声引擎；"
                "请使用 Audio8-RVC 实时语音变声版。"
            )
        if raw != "rvc" and not self.edition_spec.enable_speech:
            raise ValueError(
                f"当前版本 ({self.edition_spec.app_name}) 为实时语音变声版，不包含 Audio8 TTS/ASR 引擎；"
                "请使用 Audio8-Speech AI 语音版。"
            )
        return raw

    def load_voice_for_mode(self, voice_id: str, *, engine_mode: str | None = None) -> Any:
        mode = self.resolve_engine_mode(engine_mode)
        if mode == "rvc":
            if self.rvc_library is None:
                raise RuntimeError("RVC voice store is disabled in this edition.")
            return self.rvc_library.load(voice_id)
        if self.library is None:
            raise RuntimeError("Speech voice library is disabled in this edition.")
        return self.library.load(voice_id)

    def get_synthesizer(self) -> Any:
        if not self.edition_spec.enable_speech:
            raise RuntimeError("Audio8-TTS synthesizer is disabled in this edition.")
        if self._synthesizer is None:
            with self._init_lock:
                if self._synthesizer is None:
                    from a8vc.runtime.audio8_onnx import Audio8OnnxRuntime

                    self._synthesizer = Audio8OnnxRuntime(
                        self.cfg.paths.model_dir, self.cfg.runtime
                    )
        return self._synthesizer

    def get_rvc_runtime(self) -> Any:
        if not self.edition_spec.enable_rvc:
            raise RuntimeError("RVC runtime is disabled in this edition.")
        if self._rvc_runtime is None:
            with self._init_lock:
                if self._rvc_runtime is None:
                    from a8vc.rvc.runtime import RVCRuntime

                    self._rvc_runtime = RVCRuntime(
                        self.cfg.paths.rvc_model_dir,
                        self.cfg.rvc,
                        self.cfg.runtime,
                    )
        return self._rvc_runtime

    def get_asr(self) -> Any:
        if not self.edition_spec.enable_speech:
            raise RuntimeError("ASR backend is disabled in this edition.")
        if self._asr is None:
            with self._init_lock:
                if self._asr is None:
                    from a8vc.asr.sherpa import create_asr

                    self._asr = create_asr(self.cfg.asr, self.cfg.paths.asr_model_dir)
        return self._asr

    def create_vc_engine(
        self,
        voice_id: str | None = None,
        *,
        load_voice: bool = True,
        engine_mode: str | None = None,
    ) -> VoiceConversionEngine:
        mode = self.resolve_engine_mode(engine_mode)
        if mode == "rvc":
            from a8vc.engine.rvc import RVCVCEngine

            engine: VoiceConversionEngine = RVCVCEngine(
                runtime=self.get_rvc_runtime(),
                cfg=self.cfg.rvc,
            )
            if load_voice and self.rvc_library is not None:
                target_vid = voice_id or self._active_voice_id
                if target_vid and self.rvc_library.exists(target_vid):
                    pack = self.rvc_library.load(target_vid)
                    engine.set_voice(pack, warm=True)
            return engine

        from a8vc.audio.vad import SpeechSegmenter, create_vad
        from a8vc.engine.cascaded import CascadedVCEngine

        vad = create_vad(self.cfg.vad, self.cfg.paths.vad_model_path)
        segmenter = SpeechSegmenter(
            vad=vad,
            sample_rate=self.cfg.audio.input_sample_rate,
            speech_start_ms=self.cfg.vad.speech_start_ms,
            min_silence_ms=self.cfg.vad.min_silence_ms,
            pre_speech_ms=self.cfg.vad.pre_speech_ms,
            min_segment_ms=self.cfg.vad.min_segment_ms,
            max_segment_ms=self.cfg.vad.max_segment_ms,
        )
        engine = CascadedVCEngine(
            synthesizer=self.get_synthesizer(),
            asr=self.get_asr(),
            segmenter=segmenter,
            crossfade_ms=self.cfg.audio.crossfade_ms,
        )
        if load_voice and self.library is not None:
            target_vid = voice_id or self._active_voice_id
            if target_vid and self.library.exists(target_vid):
                pack = self.library.load(target_vid)
                engine.set_voice(pack, warm=True)
        return engine

    def close(self) -> None:
        """Stop active local audio sessions and release loaded runtimes."""
        if self.tts_output is not None:
            try:
                self.tts_output.stop()
            except Exception:
                pass
        try:
            self.live_session.stop()
        except Exception:
            pass
        if self._synthesizer is not None:
            try:
                self._synthesizer.close()
            except Exception:
                pass
            self._synthesizer = None
        if self._rvc_runtime is not None:
            try:
                self._rvc_runtime.close()
            except Exception:
                pass
            self._rvc_runtime = None
        if self._asr is not None:
            try:
                self._asr.close()
            except Exception:
                pass
            self._asr = None

    @property
    def active_voice_id(self) -> str | None:
        return self._active_voice_id

    @active_voice_id.setter
    def active_voice_id(self, value: str | None) -> None:
        self._active_voice_id = value


def create_app(
    cfg: AppConfig | None = None,
    *,
    state: ServerState | None = None,
    desktop_mode: bool = False,
) -> FastAPI:
    """Create the edition-scoped FastAPI application."""
    app_cfg = cfg or AppConfig()
    srv_state = state or ServerState(app_cfg, desktop_mode=desktop_mode)
    spec = srv_state.edition_spec

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            srv_state.close()

    app = FastAPI(
        title=spec.display_title,
        version=__version__,
        description=spec.subtitle,
        lifespan=_lifespan,
    )
    app.state.a8vc = srv_state

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"{type(exc).__name__}: {exc}",
                "error_type": type(exc).__name__,
            },
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        static_dir = get_static_dir()
        for fname in (spec.static_html, "index.html"):
            html_path = static_dir / fname
            if html_path.is_file():
                return HTMLResponse(html_path.read_text(encoding="utf-8"))
        return HTMLResponse(f"<h1>{spec.display_title}</h1><p>Visit <a href='/docs'>/docs</a>.</p>")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Any:
        icon = get_icon_path("ico", edition=spec.id)
        if icon is not None and icon.is_file():
            return FileResponse(str(icon), media_type="image/x-icon")
        raise HTTPException(status_code=404, detail="Icon not found")

    @app.get("/icon.svg", include_in_schema=False)
    async def icon_svg() -> Any:
        icon = get_icon_path("svg", edition=spec.id)
        if icon is not None and icon.is_file():
            return FileResponse(str(icon), media_type="image/svg+xml")
        raise HTTPException(status_code=404, detail="Icon not found")

    @app.get("/icon.png", include_in_schema=False)
    async def icon_png() -> Any:
        icon = get_icon_path("png", edition=spec.id)
        if icon is not None and icon.is_file():
            return FileResponse(str(icon), media_type="image/png")
        raise HTTPException(status_code=404, detail="Icon not found")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        synth_loaded = srv_state._synthesizer is not None
        asr_loaded = srv_state._asr is not None
        rvc_loaded = srv_state._rvc_runtime is not None
        models_snapshot = srv_state.model_manager.status()
        live_status = srv_state.live_session.status()
        active_provider = None
        if synth_loaded:
            active_provider = getattr(srv_state._synthesizer, "active_provider", None)
        elif rvc_loaded:
            active_provider = getattr(srv_state._rvc_runtime, "active_provider", None)
        provider_warning = (
            getattr(srv_state._synthesizer, "provider_warning", None)
            if synth_loaded
            else None
        )
        provider_note = (
            getattr(srv_state._synthesizer, "provider_note", None)
            if synth_loaded
            else None
        )
        session_providers = (
            getattr(srv_state._synthesizer, "session_providers", None)
            if synth_loaded
            else None
        )
        runtime_plan = (
            {
                "ar_threads": getattr(srv_state._synthesizer, "ar_threads", None),
                "fast_threads": getattr(srv_state._synthesizer, "fast_threads", None),
                "codec_threads": getattr(srv_state._synthesizer, "codec_threads", None),
                "pipeline_decode": srv_state.cfg.runtime.pipeline_decode,
                "first_chunk_frames": srv_state.cfg.runtime.first_chunk_frames,
                "chunk_frames": srv_state.cfg.runtime.chunk_frames,
                "stream_context_frames": srv_state.cfg.runtime.stream_context_frames,
                "iobinding_slow": getattr(srv_state._synthesizer, "_slow_iobs", None) is not None,
                "iobinding_fast": getattr(srv_state._synthesizer, "_fast_iob", None) is not None,
            }
            if synth_loaded
            else None
        )
        payload: dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "edition": spec.id,
            "app_name": spec.app_name,
            "display_title": spec.display_title,
            "capabilities": spec.capabilities,
            "engine_mode": srv_state.resolve_engine_mode(),
            "desktop_mode": srv_state.desktop_mode,
            "configured_provider": srv_state.cfg.runtime.provider,
            "active_provider": active_provider,
            "provider_warning": provider_warning,
            "provider_note": provider_note,
            "active_voice_id": srv_state.active_voice_id,
            "models": models_snapshot["models"],
            "live_running": live_status["running"],
            "rss_mb": get_process_rss_mb(),
        }
        if spec.enable_speech:
            payload.update(
                {
                    "synthesizer_loaded": synth_loaded,
                    "asr_loaded": asr_loaded,
                    "session_providers": session_providers,
                    "runtime_plan": runtime_plan,
                    "voice_count": len(srv_state.library.list_voices()) if srv_state.library else 0,
                    "registration": srv_state.enroller.status() if srv_state.enroller else None,
                    "prefix_cache": srv_state._synthesizer.cache_stats() if synth_loaded else None,
                    "tts_speaking": bool(
                        srv_state.tts_output.status()["speaking"]
                        if srv_state.tts_output is not None
                        else False
                    ),
                }
            )
        if spec.enable_rvc:
            payload.update(
                {
                    "rvc_voice_count": len(srv_state.rvc_library.list_voices())
                    if srv_state.rvc_library
                    else 0,
                    "rvc_loaded": rvc_loaded,
                    "rvc_config": srv_state.cfg.rvc.model_dump(mode="json"),
                }
            )
        return payload

    @app.get("/api/system/info")
    async def system_info() -> dict[str, Any]:
        data_dir = get_data_dir(desktop=srv_state.desktop_mode, edition=spec.id)
        provider_info = probe_provider_info(srv_state.cfg.runtime.provider)
        synth_loaded = srv_state._synthesizer is not None
        rvc_loaded = srv_state._rvc_runtime is not None
        active_provider = None
        if synth_loaded:
            active_provider = getattr(srv_state._synthesizer, "active_provider", None)
        elif rvc_loaded:
            active_provider = getattr(srv_state._rvc_runtime, "active_provider", None)
        return {
            "version": __version__,
            "edition": spec.id,
            "app_name": spec.app_name,
            "display_title": spec.display_title,
            "capabilities": spec.capabilities,
            "platform": sys.platform,
            "platform_release": platform.platform(),
            "is_frozen": is_frozen(),
            "is_portable": is_portable_mode(),
            "desktop_mode": srv_state.desktop_mode,
            "data_dir": str(data_dir),
            "voices_dir": str(srv_state.library.root)
            if srv_state.library is not None
            else str(srv_state.cfg.paths.voices_dir),
            "rvc_voices_dir": str(srv_state.rvc_library.root)
            if srv_state.rvc_library is not None
            else str(srv_state.cfg.paths.rvc_voices_dir),
            "model_dir": str(srv_state.cfg.paths.model_dir),
            "rvc_model_dir": str(srv_state.cfg.paths.rvc_model_dir),
            "asr_model_dir": str(srv_state.cfg.paths.asr_model_dir),
            "vad_model_path": str(srv_state.cfg.paths.vad_model_path),
            "logs_dir": str(get_logs_dir(desktop=srv_state.desktop_mode, edition=spec.id)),
            "provider": srv_state.cfg.runtime.provider,
            "asr_provider": srv_state.cfg.asr.provider if spec.enable_speech else None,
            "active_provider": active_provider,
            "provider_warning": (
                getattr(srv_state._synthesizer, "provider_warning", None)
                if synth_loaded
                else None
            ),
            **provider_info,
        }

    @app.post("/api/system/open-dir")
    async def open_dir(req: OpenDirRequest) -> dict[str, Any]:
        data_dir = get_data_dir(desktop=srv_state.desktop_mode, edition=spec.id)
        voices_default = (
            srv_state.rvc_library.root
            if (not spec.enable_speech and srv_state.rvc_library is not None)
            else (srv_state.library.root if srv_state.library is not None else Path(srv_state.cfg.paths.voices_dir))
        )
        models_default = (
            Path(srv_state.cfg.paths.rvc_model_dir)
            if not spec.enable_speech
            else Path(srv_state.cfg.paths.model_dir).parent
        )
        mapping = {
            "data": data_dir,
            "voices": voices_default,
            "rvc_voices": srv_state.rvc_library.root
            if srv_state.rvc_library is not None
            else Path(srv_state.cfg.paths.rvc_voices_dir),
            "models": models_default,
            "logs": get_logs_dir(desktop=srv_state.desktop_mode, edition=spec.id),
        }
        target_path = mapping[req.target]
        try:
            await asyncio.to_thread(_open_directory_in_os, target_path)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to open directory: {exc}") from exc
        return {"status": "opened", "path": str(target_path)}

    @app.get("/api/models/status")
    async def models_status() -> dict[str, Any]:
        return srv_state.model_manager.status()

    @app.post("/api/models/download")
    async def models_download(req: ModelDownloadRequest) -> dict[str, Any]:
        endpoint = req.hf_endpoint
        if req.use_mirror and not endpoint:
            endpoint = HF_MIRROR_ENDPOINT
        try:
            return srv_state.model_manager.start_download(
                audio8_onnx=req.audio8_onnx if spec.enable_speech else False,
                include_registration=req.include_registration if spec.enable_speech else False,
                asr_sensevoice=req.asr_sensevoice if spec.enable_speech else False,
                silero_vad=req.silero_vad if spec.enable_speech else False,
                rvc_base=(req.rvc_base or (not spec.enable_speech and not req.rvc_hq))
                if spec.enable_rvc
                else False,
                rvc_hq=req.rvc_hq if spec.enable_rvc else False,
                hf_endpoint=endpoint,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/devices")
    async def get_devices() -> dict[str, Any]:
        try:
            devices = await asyncio.to_thread(list_audio_devices)
            inputs = [d for d in devices if d["max_input_channels"] > 0]
            outputs = [d for d in devices if d["max_output_channels"] > 0]
            return {
                "available": True,
                "devices": devices,
                "inputs": inputs,
                "outputs": outputs,
                "virtual_outputs": [d for d in outputs if d.get("is_virtual_cable")],
            }
        except Exception as exc:
            return {
                "available": False,
                "error": str(exc),
                "devices": [],
                "inputs": [],
                "outputs": [],
                "virtual_outputs": [],
            }

    @app.get("/api/live/status")
    async def live_status() -> dict[str, Any]:
        return srv_state.live_session.status()

    @app.post("/api/live/start")
    async def live_start(req: LiveStartRequest) -> dict[str, Any]:
        try:
            mode = srv_state.resolve_engine_mode(req.engine_mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if mode == "rvc":
            if srv_state.rvc_library is None or not srv_state.rvc_library.exists(req.voice_id):
                raise HTTPException(
                    status_code=404,
                    detail=f"RVC 音色 {req.voice_id!r} 不存在，请先导入 .onnx 音色模型。",
                )
        elif srv_state.library is None or not srv_state.library.exists(req.voice_id):
            raise HTTPException(
                status_code=404,
                detail=f"音色 {req.voice_id!r} 不存在，请先选择或安装音色。",
            )
        rvc_params = (
            {
                "f0_up_key": req.f0_up_key,
                "block_ms": req.block_ms,
                "extra_context_ms": req.extra_context_ms,
                "crossfade_ms": req.crossfade_ms,
                "noise_gate_db": req.noise_gate_db,
                "rms_mix_rate": req.rms_mix_rate,
                "f0_method": req.f0_method,
            }
            if mode == "rvc"
            else None
        )
        try:
            return await asyncio.to_thread(
                srv_state.live_session.start,
                voice_id=req.voice_id,
                input_device=req.input_device,
                output_device=req.output_device,
                engine_mode=mode,
                rvc_params=rvc_params,
            )
        except FileNotFoundError as exc:
            logger.warning("live_start missing required file: %s", exc)
            raise HTTPException(
                status_code=503,
                detail=f"所需模型文件缺失，请先点击「一键下载所需模型」: {exc}",
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("live_start failed for voice_id=%r", req.voice_id)
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/live/stop")
    async def live_stop() -> dict[str, Any]:
        return await asyncio.to_thread(srv_state.live_session.stop)

    @app.post("/api/live/voice")
    async def live_switch_voice(req: LiveSwitchVoiceRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(srv_state.live_session.switch_voice, req.voice_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("live_switch_voice failed for voice_id=%r", req.voice_id)
            raise HTTPException(
                status_code=500, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.post("/api/live/flush")
    async def live_flush() -> dict[str, Any]:
        flushed = srv_state.live_session.flush()
        return {"flushed": flushed}

    # ------------------------------------------------------------------
    # RVC Edition & Full Edition Endpoints
    # ------------------------------------------------------------------
    if spec.enable_rvc:

        @app.post("/api/live/rvc-params")
        async def live_update_rvc_params(req: LiveRVCParamsRequest) -> dict[str, Any]:
            try:
                return await asyncio.to_thread(
                    srv_state.live_session.update_rvc_params,
                    **req.model_dump(exclude_none=True),
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        @app.get("/api/rvc/voices")
        async def list_rvc_voices() -> dict[str, Any]:
            return {
                "voices": srv_state.rvc_library.list_voices(),
                "rvc_voices_dir": str(srv_state.rvc_library.root),
            }

        @app.post("/api/rvc/voices/import")
        async def import_rvc_voice(
            file: Annotated[UploadFile, File(...)],
            voice_id: Annotated[str, Form()] = "",
            name: Annotated[str, Form()] = "",
            description: Annotated[str, Form()] = "",
            sample_rate: Annotated[int, Form()] = 0,
            default_f0_up_key: Annotated[float, Form()] = 0.0,
            overwrite: Annotated[bool, Form()] = False,
        ) -> dict[str, Any]:
            raw = await file.read()
            try:
                pack = await asyncio.to_thread(
                    srv_state.rvc_library.import_onnx_bytes,
                    raw,
                    filename=file.filename or "voice.onnx",
                    voice_id=voice_id.strip() or None,
                    name=name.strip() or None,
                    description=description,
                    sample_rate=sample_rate if sample_rate > 0 else None,
                    default_f0_up_key=default_f0_up_key,
                    overwrite=overwrite,
                )
            except FileExistsError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("import_rvc_voice failed for filename=%r", file.filename)
                raise HTTPException(
                    status_code=400, detail=f"无效的 RVC ONNX 模型: {exc}"
                ) from exc
            return {
                "status": "imported",
                "voice": pack.metadata.model_dump(mode="json"),
            }

        @app.delete("/api/rvc/voices/{voice_id}")
        async def delete_rvc_voice(voice_id: str) -> JSONResponse:
            try:
                deleted = srv_state.rvc_library.delete(voice_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not deleted:
                raise HTTPException(status_code=404, detail=f"RVC voice {voice_id!r} not found")
            return JSONResponse({"status": "deleted", "voice_id": voice_id})

        @app.post("/api/rvc/convert")
        async def rvc_convert_offline(
            audio: Annotated[UploadFile, File(...)],
            voice_id: Annotated[str, Form(...)],
            f0_up_key: Annotated[float, Form()] = 0.0,
            rms_mix_rate: Annotated[float, Form()] = 0.25,
            f0_method: Annotated[str, Form()] = "",
        ) -> Response:
            try:
                pack = srv_state.rvc_library.load(voice_id)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            raw = await audio.read()
            try:
                wav_in, sr_in = await asyncio.to_thread(
                    load_audio_bytes, raw, audio.filename or "input.wav"
                )
                rt = await asyncio.to_thread(srv_state.get_rvc_runtime)
                if f0_method.strip():
                    await asyncio.to_thread(rt.set_f0_method, f0_method.strip())
                res = await asyncio.to_thread(
                    rt.convert_audio_offline,
                    wav_in,
                    sr_in,
                    pack,
                    f0_up_key=float(np.clip(f0_up_key, -24.0, 24.0)),
                    rms_mix_rate=float(np.clip(rms_mix_rate, 0.0, 1.0)),
                )
                wav_bytes = await asyncio.to_thread(encode_wav_bytes, res.audio, res.sample_rate)
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"RVC 基础模型尚未下载，请先点击「一键下载 RVC 基础模型」: {exc}",
                ) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("rvc_convert_offline failed for voice_id=%r", voice_id)
                raise HTTPException(
                    status_code=500, detail=f"{type(exc).__name__}: {exc}"
                ) from exc

            headers = {
                "Content-Disposition": f'attachment; filename="{pack.voice_id}_rvc.wav"',
                "X-Sample-Rate": str(res.sample_rate),
                "X-Voice-Id": pack.voice_id,
                "X-ContentVec-Ms": str(res.contentvec_ms),
                "X-F0-Ms": str(res.f0_ms),
                "X-Generator-Ms": str(res.generator_ms),
                "X-Total-Ms": str(res.total_ms),
            }
            return Response(content=wav_bytes, media_type="audio/wav", headers=headers)

    # ------------------------------------------------------------------
    # Speech (AI Voice: TTS + ASR->TTS) Edition & Full Edition Endpoints
    # ------------------------------------------------------------------
    if spec.enable_speech:
        from a8vc.voices.catalog import install_builtin_voices, list_builtin_voices

        @app.get("/api/voices")
        async def list_voices() -> dict[str, Any]:
            return {
                "active_voice_id": srv_state.active_voice_id,
                "voices": srv_state.library.list_voices(),
            }

        @app.get("/api/voices/builtins")
        async def list_builtin_voice_catalog() -> dict[str, Any]:
            installed_ids = {
                v["voice_id"]
                for v in srv_state.library.list_voices()
                if "error" not in v
            }
            return {
                "builtins": list_builtin_voices(installed_ids=installed_ids),
            }

        @app.post("/api/voices/builtins/install")
        async def install_builtins(req: InstallBuiltinsRequest) -> dict[str, Any]:
            try:
                res = await asyncio.to_thread(
                    install_builtin_voices,
                    srv_state.library,
                    voice_ids=req.voice_ids,
                    overwrite=req.overwrite,
                )
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            installed_ids = {
                v["voice_id"]
                for v in srv_state.library.list_voices()
                if "error" not in v
            }
            return {
                **res,
                "builtins": list_builtin_voices(installed_ids=installed_ids),
                "voices": srv_state.library.list_voices(),
            }

        @app.get("/api/voices/{voice_id}")
        async def get_voice(voice_id: str) -> dict[str, Any]:
            try:
                pack = srv_state.library.load(voice_id)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            data = pack.manifest.model_dump(mode="json")
            data["size_bytes"] = pack.path.stat().st_size if pack.path and pack.path.is_file() else 0
            return data

        @app.get("/api/voices/{voice_id}/download")
        async def download_voice(voice_id: str) -> FileResponse:
            try:
                path = srv_state.library.path_for(voice_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not path.is_file():
                raise HTTPException(status_code=404, detail=f"Voice {voice_id!r} not found")
            return FileResponse(
                path=str(path),
                media_type="application/octet-stream",
                filename=path.name,
            )

        @app.post("/api/voices/active")
        async def set_active_voice(req: ActiveVoiceRequest) -> dict[str, Any]:
            try:
                pack = srv_state.library.load(req.voice_id)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            warm_ms = 0.0
            if req.warm:
                try:
                    synth = srv_state.get_synthesizer()
                    warm_ms = await asyncio.to_thread(synth.warm_voice, pack)
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except Exception as exc:
                    logger.exception("set_active_voice warm failed for voice_id=%r", req.voice_id)
                    raise HTTPException(
                        status_code=500, detail=f"{type(exc).__name__}: {exc}"
                    ) from exc

            srv_state.active_voice_id = pack.voice_id
            return {
                "active_voice_id": pack.voice_id,
                "warm_ms": round(warm_ms, 2),
            }

        @app.post("/api/voices/import")
        async def import_voice_pack(
            file: Annotated[UploadFile, File(...)],
            overwrite: Annotated[bool, Form()] = False,
        ) -> dict[str, Any]:
            raw = await file.read()
            try:
                pack = srv_state.library.import_bytes(raw, overwrite=overwrite)
            except FileExistsError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return {
                "status": "imported",
                "voice": pack.manifest.model_dump(mode="json"),
            }

        @app.post("/api/voices/enroll")
        async def enroll_voice(
            audio: Annotated[UploadFile, File(...)],
            voice_id: Annotated[str, Form(...)],
            reference_text: Annotated[str, Form()] = "",
            name: Annotated[str, Form()] = "",
            description: Annotated[str, Form()] = "",
            language: Annotated[str, Form()] = "zh",
            tags: Annotated[str, Form()] = "",
            overwrite: Annotated[bool, Form()] = False,
        ) -> dict[str, Any]:
            raw = await audio.read()
            tag_list = [t.strip() for t in tags.split(",") if t.strip()]
            asr = None
            if not reference_text.strip():
                try:
                    asr = srv_state.get_asr()
                except Exception as exc:
                    raise HTTPException(
                        status_code=400,
                        detail=f"reference_text omitted and ASR auto-transcription unavailable: {exc}",
                    ) from exc

            try:
                pack = await asyncio.to_thread(
                    srv_state.enroller.enroll_bytes,
                    raw,
                    filename=audio.filename or "reference.wav",
                    voice_id=voice_id,
                    reference_text=reference_text or None,
                    asr=asr,
                    name=name or None,
                    description=description,
                    language=language,
                    tags=tag_list,
                )
                srv_state.library.save(pack, overwrite=overwrite)
            except FileExistsError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("enroll_voice failed for voice_id=%r", voice_id)
                raise HTTPException(
                    status_code=500, detail=f"{type(exc).__name__}: {exc}"
                ) from exc

            return {
                "status": "enrolled",
                "voice": pack.manifest.model_dump(mode="json"),
            }

        @app.delete("/api/voices/{voice_id}")
        async def delete_voice(voice_id: str) -> JSONResponse:
            try:
                deleted = srv_state.library.delete(voice_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not deleted:
                raise HTTPException(status_code=404, detail=f"Voice {voice_id!r} not found")
            if srv_state.active_voice_id == voice_id:
                srv_state.active_voice_id = None
            return JSONResponse({"status": "deleted", "voice_id": voice_id})

        @app.post("/api/tts/stream")
        async def tts_stream(req: TTSStreamRequest) -> StreamingResponse:
            try:
                pack = srv_state.library.load(req.voice_id)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            try:
                synth = await asyncio.to_thread(srv_state.get_synthesizer)
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Audio8 推理模型尚未下载，请先点击「一键下载所需模型」: {exc}",
                ) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("tts_stream synthesizer init failed")
                raise HTTPException(
                    status_code=500, detail=f"{type(exc).__name__}: {exc}"
                ) from exc

            cancel = threading.Event()
            stream_kwargs: dict[str, Any] = {
                "cancel_event": cancel,
                "temperature": req.temperature,
                "top_p": req.top_p,
                "top_k": req.top_k,
                "max_new_tokens": req.max_new_tokens,
                "chunk_frames": req.chunk_frames,
                "seed": req.seed,
            }
            if req.first_chunk_frames is not None:
                stream_kwargs["first_chunk_frames"] = req.first_chunk_frames
            stream_iter = synth.stream_audio(req.text, pack, **stream_kwargs)

            def _close_stream() -> None:
                cancel.set()
                close_fn = getattr(stream_iter, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        logger.debug("tts_stream iterator close raised", exc_info=True)

            # Prime the first chunk before committing HTTP 200 headers so prefill/runtime errors
            # return structured JSON errors instead of mid-stream Internal Server Error resets.
            def _next_pcm() -> bytes | None:
                for chunk in stream_iter:
                    if chunk.audio.size > 0:
                        return float32_to_pcm16(chunk.audio)
                return None

            try:
                first_pcm = await asyncio.to_thread(_next_pcm)
            except ValueError as exc:
                await asyncio.to_thread(_close_stream)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                await asyncio.to_thread(_close_stream)
                logger.exception("tts_stream synthesis failed for voice_id=%r", req.voice_id)
                raise HTTPException(
                    status_code=500, detail=f"{type(exc).__name__}: {exc}"
                ) from exc

            def _generate() -> Any:
                try:
                    if first_pcm:
                        yield first_pcm
                    for chunk in stream_iter:
                        if chunk.audio.size > 0:
                            yield float32_to_pcm16(chunk.audio)
                except Exception:
                    logger.exception("tts_stream mid-stream error for voice_id=%r", req.voice_id)
                finally:
                    _close_stream()

            headers = {
                "X-Sample-Rate": str(synth.sample_rate),
                "X-Channels": "1",
                "X-Sample-Format": "pcm_s16le",
                "X-Voice-Id": pack.voice_id,
            }
            return StreamingResponse(_generate(), media_type="audio/pcm", headers=headers)

        @app.post("/api/tts/wav")
        async def tts_wav(req: TTSStreamRequest) -> Response:
            try:
                pack = srv_state.library.load(req.voice_id)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            try:
                synth = await asyncio.to_thread(srv_state.get_synthesizer)
            except FileNotFoundError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=f"Audio8 推理模型尚未下载，请先点击「一键下载所需模型」: {exc}",
                ) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("tts_wav synthesizer init failed")
                raise HTTPException(
                    status_code=500, detail=f"{type(exc).__name__}: {exc}"
                ) from exc

            def _synthesize_wav() -> tuple[bytes, int, float, float]:
                t0 = time.perf_counter()
                parts: list[np.ndarray] = []
                ttfa_ms = 0.0
                stream_kwargs: dict[str, Any] = {
                    "temperature": req.temperature,
                    "top_p": req.top_p,
                    "top_k": req.top_k,
                    "max_new_tokens": req.max_new_tokens,
                    "chunk_frames": req.chunk_frames,
                    "seed": req.seed,
                }
                if req.first_chunk_frames is not None:
                    stream_kwargs["first_chunk_frames"] = req.first_chunk_frames
                stream_iter = synth.stream_audio(req.text, pack, **stream_kwargs)
                try:
                    for chunk in stream_iter:
                        if ttfa_ms == 0.0:
                            ttfa_ms = float(chunk.ttfa_ms)
                        if chunk.audio.size > 0:
                            parts.append(chunk.audio)
                finally:
                    close_fn = getattr(stream_iter, "close", None)
                    if callable(close_fn):
                        close_fn()
                merged = (
                    np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
                )
                wav_data = encode_wav_bytes(merged, synth.sample_rate)
                total_ms = (time.perf_counter() - t0) * 1000.0
                return wav_data, int(synth.sample_rate), round(ttfa_ms, 2), round(total_ms, 2)

            try:
                wav_bytes, sr, ttfa_ms, total_ms = await asyncio.to_thread(_synthesize_wav)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("tts_wav synthesis failed for voice_id=%r", req.voice_id)
                raise HTTPException(
                    status_code=500, detail=f"{type(exc).__name__}: {exc}"
                ) from exc

            headers = {
                "Content-Disposition": f'attachment; filename="{pack.voice_id}_tts.wav"',
                "X-Sample-Rate": str(sr),
                "X-Voice-Id": pack.voice_id,
                "X-TTFA-Ms": str(ttfa_ms),
                "X-Total-Ms": str(total_ms),
            }
            return Response(content=wav_bytes, media_type="audio/wav", headers=headers)

        @app.post("/api/tts/speak")
        async def tts_speak_local(req: TTSSpeakRequest) -> dict[str, Any]:
            try:
                return await asyncio.to_thread(
                    srv_state.tts_output.speak,
                    text=req.text,
                    voice_id=req.voice_id,
                    output_device=req.output_device,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    top_k=req.top_k,
                    max_new_tokens=req.max_new_tokens,
                    seed=req.seed,
                )
            except FileNotFoundError as exc:
                detail = str(exc)
                status = 404 if not srv_state.library.exists(req.voice_id) else 503
                raise HTTPException(status_code=status, detail=detail) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                logger.exception("tts_speak_local failed for voice_id=%r", req.voice_id)
                raise HTTPException(
                    status_code=500, detail=f"{type(exc).__name__}: {exc}"
                ) from exc

        @app.post("/api/tts/speak/stop")
        async def tts_speak_stop() -> dict[str, Any]:
            return await asyncio.to_thread(srv_state.tts_output.stop)

        @app.get("/api/tts/speak/status")
        async def tts_speak_status() -> dict[str, Any]:
            return srv_state.tts_output.status()

    @app.websocket("/ws/vc")
    async def ws_voice_changer(websocket: WebSocket) -> None:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        out_queue: asyncio.Queue[bytes | dict[str, Any] | None] = asyncio.Queue()

        def _enqueue(item: bytes | dict[str, Any]) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(out_queue.put_nowait, item)

        explicit_mode = (websocket.query_params.get("mode") or "").strip().lower()
        try:
            if explicit_mode:
                engine = await asyncio.to_thread(
                    srv_state.create_vc_engine, engine_mode=explicit_mode
                )
            else:
                engine = await asyncio.to_thread(srv_state.create_vc_engine)
        except Exception as exc:
            logger.exception("WebSocket /ws/vc engine initialization failed")
            try:
                await websocket.send_json(
                    {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                )
                await websocket.close(code=1011)
            except Exception:
                pass
            return

        input_sr = srv_state.cfg.audio.input_sample_rate

        def _on_event(event: VCOutputEvent) -> None:
            if event.transcript:
                _enqueue(
                    {
                        "type": "transcript",
                        "text": event.transcript,
                        "voice_id": event.voice_id,
                        "asr_ms": event.asr_ms,
                    }
                )
            if event.audio.size > 0:
                _enqueue(float32_to_pcm16(event.audio))
            if event.is_final:
                _enqueue(
                    {
                        "type": "metrics",
                        "mode": engine.mode,
                        "voice_id": event.voice_id,
                        "asr_ms": event.asr_ms,
                        "prefill_ms": event.prefill_ms,
                        "ttfa_ms": event.ttfa_ms,
                        "cache_hit": event.cache_hit,
                        "dropped_segments": worker.dropped_segments,
                    }
                )

        def _on_error(exc: Exception) -> None:
            _enqueue({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

        worker: Any
        if engine.mode == "rvc":
            from a8vc.engine.rvc import StreamingRVCWorker

            worker = StreamingRVCWorker(
                engine,  # type: ignore[arg-type]
                _on_event,
                on_error=_on_error,
            )
        else:
            from a8vc.engine.cascaded import RealtimeVCWorker

            worker = RealtimeVCWorker(
                engine,  # type: ignore[arg-type]
                _on_event,
                max_pending_segments=srv_state.cfg.engine.max_pending_segments,
                on_error=_on_error,
            )
        worker.start()

        async def _sender() -> None:
            while True:
                item = await out_queue.get()
                if item is None:
                    break
                try:
                    if isinstance(item, bytes):
                        await websocket.send_bytes(item)
                    else:
                        await websocket.send_json(item)
                except Exception:
                    break

        sender_task = asyncio.create_task(_sender())
        try:
            await websocket.send_json(
                {
                    "type": "ready",
                    "mode": engine.mode,
                    "edition": spec.id,
                    "input_sample_rate": input_sr,
                    "output_sample_rate": engine.output_sample_rate,
                    "voice_id": engine.active_voice.voice_id if engine.active_voice else None,
                }
            )
            while True:
                message = await websocket.receive()
                msg_type = message.get("type")
                if msg_type == "websocket.disconnect":
                    break
                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    if engine.active_voice is None:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "message": "No voice selected. Send {'type':'set_voice','voice_id':...} first.",
                            }
                        )
                        continue
                    try:
                        audio_f32 = pcm16_to_float32(raw_bytes)
                        worker.submit_audio(audio_f32, input_sr)
                    except Exception as exc:
                        logger.exception("WebSocket /ws/vc audio submission failed")
                        await websocket.send_json(
                            {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                        )
                    continue

                raw_text = message.get("text")
                if raw_text is None:
                    continue
                try:
                    cmd = json.loads(raw_text)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "message": "Invalid JSON command"})
                    continue

                action = cmd.get("type")
                if action in {"config", "set_voice"}:
                    if "input_sample_rate" in cmd:
                        try:
                            input_sr = max(8000, min(192000, int(cmd["input_sample_rate"])))
                        except (TypeError, ValueError):
                            await websocket.send_json(
                                {"type": "error", "message": "Invalid input_sample_rate"}
                            )
                            continue
                    if engine.mode == "rvc" and hasattr(engine, "update_params"):
                        rvc_keys = (
                            "f0_up_key",
                            "block_ms",
                            "extra_context_ms",
                            "vocoder_context_ms",
                            "crossfade_ms",
                            "sola_search_ms",
                            "noise_gate_db",
                            "rms_mix_rate",
                            "f0_method",
                        )
                        rvc_updates = {k: cmd[k] for k in rvc_keys if k in cmd and cmd[k] is not None}
                        if rvc_updates:
                            try:
                                await asyncio.to_thread(engine.update_params, **rvc_updates)
                            except Exception as exc:
                                await websocket.send_json(
                                    {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                                )
                                continue
                    vid = cmd.get("voice_id")
                    if vid:
                        try:
                            pack = srv_state.load_voice_for_mode(str(vid), engine_mode=engine.mode)
                            engine.cancel()
                            warm_ms = await asyncio.to_thread(engine.set_voice, pack, warm=True)
                            srv_state.active_voice_id = pack.voice_id
                            await websocket.send_json(
                                {
                                    "type": "voice_changed",
                                    "mode": engine.mode,
                                    "voice_id": pack.voice_id,
                                    "output_sample_rate": engine.output_sample_rate,
                                    "warm_ms": round(warm_ms, 2),
                                }
                            )
                        except Exception as exc:
                            logger.exception("WebSocket /ws/vc set_voice failed for %r", vid)
                            await websocket.send_json(
                                {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                            )
                elif action == "rvc_params":
                    if engine.mode != "rvc" or not hasattr(engine, "update_params"):
                        await websocket.send_json(
                            {"type": "error", "message": "rvc_params is only supported in RVC mode"}
                        )
                        continue
                    try:
                        rvc_keys = (
                            "f0_up_key",
                            "block_ms",
                            "extra_context_ms",
                            "vocoder_context_ms",
                            "crossfade_ms",
                            "sola_search_ms",
                            "noise_gate_db",
                            "rms_mix_rate",
                            "f0_method",
                        )
                        updates = {k: cmd[k] for k in rvc_keys if k in cmd and cmd[k] is not None}
                        updated = await asyncio.to_thread(engine.update_params, **updates)
                        await websocket.send_json({"type": "rvc_params_updated", "params": updated})
                    except Exception as exc:
                        await websocket.send_json(
                            {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                        )
                elif action == "flush":
                    try:
                        worker.flush()
                    except Exception as exc:
                        logger.exception("WebSocket /ws/vc flush failed")
                        await websocket.send_json(
                            {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                        )
                elif action == "cancel":
                    engine.cancel()
                    engine.reset()
                    await websocket.send_json({"type": "cancelled"})
                elif action == "ping":
                    await websocket.send_json({"type": "pong", "stats": engine.stats()})
        except WebSocketDisconnect:
            pass
        except Exception:
            logger.exception("WebSocket /ws/vc unexpected error")
        finally:
            worker.stop()
            await out_queue.put(None)
            await sender_task

    return app
