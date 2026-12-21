"""Controller for local audio-device real-time voice conversion (mic -> speaker / virtual cable)."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from a8vc.audio.device import LocalAudioBridge
from a8vc.config import AppConfig
from a8vc.engine.base import VCOutputEvent, VoiceConversionEngine


def _normalize_device_id(value: str | int | None) -> str | int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    cleaned = value.strip()
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return cleaned


class LocalLiveSessionManager:
    """Manages an active local-device real-time VC session for desktop and API control."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        create_engine: Callable[..., VoiceConversionEngine],
        load_voice: Callable[..., Any],
        on_voice_active: Callable[[str], None] | None = None,
        bridge_factory: Callable[..., Any] = LocalAudioBridge,
    ) -> None:
        self._cfg = cfg
        self._create_engine = create_engine
        self._load_voice = load_voice
        self._on_voice_active = on_voice_active
        self._bridge_factory = bridge_factory

        self._lock = threading.RLock()
        self._running = False
        self._engine: VoiceConversionEngine | None = None
        self._worker: Any = None
        self._bridge: Any = None
        self._engine_mode: str = cfg.engine.mode

        self._voice_id: str | None = None
        self._input_device: str | int | None = None
        self._output_device: str | int | None = None
        self._started_at: float | None = None
        self._last_transcript: str = ""
        self._last_metrics: dict[str, Any] | None = None
        self._last_error: str = ""
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=25)

    def _call_load_voice(self, voice_id: str, engine_mode: str) -> Any:
        try:
            return self._load_voice(voice_id, engine_mode=engine_mode)
        except TypeError:
            return self._load_voice(voice_id)

    def _call_create_engine(self, voice_id: str | None, engine_mode: str) -> VoiceConversionEngine:
        try:
            return self._create_engine(voice_id, engine_mode=engine_mode)
        except TypeError:
            return self._create_engine(voice_id)

    def _record_event(self, kind: str, payload: dict[str, Any]) -> None:
        entry = {"ts": round(time.time(), 3), "type": kind, **payload}
        with self._lock:
            self._recent_events.append(entry)

    def push_external_audio(
        self,
        audio: Any,
        *,
        source_sr: int,
        output_device: str | int | None = None,
    ) -> tuple[bool, int]:
        """Inject audio into the active bridge playback queue if running on the same output device.

        Returns `(accepted, active_output_sample_rate)`. Lets direct TTS share an open
        WASAPI/VB-Cable output device with an active ASR->TTS session without contention.
        """
        norm_dev = _normalize_device_id(output_device)
        with self._lock:
            if not self._running or self._bridge is None:
                return False, self._cfg.audio.output_sample_rate
            if norm_dev != self._output_device:
                return False, self._cfg.audio.output_sample_rate
            self._bridge.playback.push(audio, source_sr=source_sr)
            active_sr = int(
                getattr(
                    self._bridge,
                    "active_output_sample_rate",
                    self._cfg.audio.output_sample_rate,
                )
            )
            return True, active_sr

    def clear_playback(self) -> bool:
        """Clear queued playback audio on the active bridge (used when stopping TTS)."""
        with self._lock:
            if not self._running or self._bridge is None:
                return False
            self._bridge.playback.clear()
            return True

    def start(
        self,
        *,
        voice_id: str,
        input_device: str | int | None = None,
        output_device: str | int | None = None,
        engine_mode: str | None = None,
        rvc_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Start local microphone -> voice conversion -> speaker/virtual-cable playback."""
        in_dev = _normalize_device_id(input_device)
        out_dev = _normalize_device_id(output_device)
        mode = (engine_mode or self._cfg.engine.mode or "cascaded").strip().lower()
        pack = self._call_load_voice(voice_id, mode)

        with self._lock:
            if self._running:
                self._stop_locked()

            engine: VoiceConversionEngine | None = None
            worker: Any = None
            bridge: Any = None
            try:
                engine = self._call_create_engine(pack.voice_id, mode)
                is_rvc = engine.mode == "rvc"
                if is_rvc and rvc_params and hasattr(engine, "update_params"):
                    engine.update_params(**{k: v for k, v in rvc_params.items() if v is not None})
                warm_ms = engine.set_voice(pack, warm=True)

                def _on_event(event: VCOutputEvent) -> None:
                    with self._lock:
                        active_bridge = self._bridge
                    if event.transcript:
                        with self._lock:
                            self._last_transcript = event.transcript
                        self._record_event(
                            "transcript",
                            {
                                "text": event.transcript,
                                "voice_id": event.voice_id,
                                "asr_ms": event.asr_ms,
                            },
                        )
                    if event.audio.size > 0 and active_bridge is not None:
                        active_bridge.playback.push(event.audio, source_sr=event.sample_rate)
                    if event.is_final:
                        metrics = {
                            "mode": mode,
                            "voice_id": event.voice_id,
                            "asr_ms": event.asr_ms,
                            "prefill_ms": event.prefill_ms,
                            "ttfa_ms": event.ttfa_ms,
                            "cache_hit": event.cache_hit,
                            "dropped_segments": worker.dropped_segments if worker else 0,
                        }
                        with self._lock:
                            self._last_metrics = metrics
                        if mode != "rvc":
                            self._record_event("metrics", metrics)

                def _on_error(exc: Exception) -> None:
                    msg = f"{type(exc).__name__}: {exc}"
                    with self._lock:
                        self._last_error = msg
                    self._record_event("error", {"message": msg})

                if is_rvc:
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
                        max_pending_segments=self._cfg.engine.max_pending_segments,
                        on_error=_on_error,
                    )
                bridge = self._bridge_factory(
                    on_input_chunk=worker.submit_audio,
                    input_sample_rate=self._cfg.audio.input_sample_rate,
                    output_sample_rate=engine.output_sample_rate
                    if is_rvc
                    else self._cfg.audio.output_sample_rate,
                    input_block_ms=self._cfg.audio.input_block_ms,
                    input_device=in_dev,
                    output_device=out_dev,
                )
                self._bridge = bridge
                worker.start()
                bridge.start()

                self._engine = engine
                self._worker = worker
                self._engine_mode = engine.mode
                self._running = True
                self._voice_id = pack.voice_id
                self._input_device = in_dev
                self._output_device = out_dev
                self._started_at = time.time()
                self._last_error = ""
                self._record_event(
                    "started",
                    {
                        "mode": engine.mode,
                        "voice_id": pack.voice_id,
                        "warm_ms": round(warm_ms, 2),
                        "input_sr": getattr(
                            bridge, "active_input_sample_rate", self._cfg.audio.input_sample_rate
                        ),
                        "output_sr": getattr(
                            bridge, "active_output_sample_rate", engine.output_sample_rate
                        ),
                    },
                )
                if self._on_voice_active is not None:
                    self._on_voice_active(pack.voice_id)
                return self.status()
            except Exception as exc:
                self._last_error = str(exc)
                if bridge is not None:
                    try:
                        bridge.stop()
                    except Exception:
                        pass
                if worker is not None:
                    try:
                        worker.stop()
                    except Exception:
                        pass
                self._bridge = None
                self._worker = None
                self._engine = None
                self._running = False
                raise

    def switch_voice(self, voice_id: str) -> dict[str, Any]:
        """Hot-switch target voice while keeping local audio devices running."""
        with self._lock:
            if not self._running or self._engine is None:
                raise RuntimeError("Local live voice conversion is not running.")
            mode = self._engine.mode
        pack = self._call_load_voice(voice_id, mode)
        with self._lock:
            if not self._running or self._engine is None:
                raise RuntimeError("Local live voice conversion is not running.")
            self._engine.cancel()
            if self._bridge is not None:
                self._bridge.playback.clear()
            warm_ms = self._engine.set_voice(pack, warm=True)
            self._voice_id = pack.voice_id
            self._record_event(
                "voice_changed",
                {"mode": self._engine.mode, "voice_id": pack.voice_id, "warm_ms": round(warm_ms, 2)},
            )
            if self._on_voice_active is not None:
                self._on_voice_active(pack.voice_id)
            return {
                "mode": self._engine.mode,
                "voice_id": pack.voice_id,
                "warm_ms": round(warm_ms, 2),
                "running": True,
            }

    def update_rvc_params(self, **params: Any) -> dict[str, Any]:
        """Hot-update pitch shift, block size, or noise gate on an active RVC live session."""
        with self._lock:
            if not self._running or self._engine is None or self._engine.mode != "rvc":
                raise RuntimeError("No active RVC live session is running.")
            updated = self._engine.update_params(  # type: ignore[attr-defined]
                **{k: v for k, v in params.items() if v is not None}
            )
            self._record_event("rvc_params", updated)
            return updated

    def flush(self) -> bool:
        """Force-flush the current buffered speech segment immediately."""
        with self._lock:
            if not self._running or self._worker is None:
                return False
            self._worker.flush()
            return True

    def _stop_locked(self) -> None:
        bridge = self._bridge
        worker = self._worker
        engine = self._engine
        self._bridge = None
        self._worker = None
        self._engine = None
        self._running = False
        self._started_at = None

        if engine is not None:
            try:
                engine.cancel()
            except Exception:
                pass
        if bridge is not None:
            try:
                bridge.stop()
            except Exception:
                pass
        if worker is not None:
            try:
                worker.stop()
            except Exception:
                pass
        self._record_event("stopped", {})

    def stop(self) -> dict[str, Any]:
        """Stop active local device voice conversion and release audio streams."""
        with self._lock:
            if self._running:
                self._stop_locked()
            return self.status()

    def status(self) -> dict[str, Any]:
        """Return current session state, device rates, and recent metrics."""
        with self._lock:
            buffered_ms = 0.0
            active_in_sr = self._cfg.audio.input_sample_rate
            active_out_sr = self._cfg.audio.output_sample_rate
            if self._bridge is not None:
                buffered_ms = round(float(self._bridge.playback.buffered_ms), 1)
                active_in_sr = int(
                    getattr(self._bridge, "active_input_sample_rate", active_in_sr)
                )
                active_out_sr = int(
                    getattr(self._bridge, "active_output_sample_rate", active_out_sr)
                )
            return {
                "running": self._running,
                "engine_mode": self._engine.mode if self._engine is not None else self._engine_mode,
                "voice_id": self._voice_id,
                "input_device": self._input_device,
                "output_device": self._output_device,
                "active_input_sample_rate": active_in_sr,
                "active_output_sample_rate": active_out_sr,
                "buffered_ms": buffered_ms,
                "uptime_sec": round(time.time() - self._started_at, 1)
                if self._running and self._started_at
                else 0.0,
                "last_transcript": self._last_transcript,
                "last_metrics": self._last_metrics,
                "rvc_stats": self._engine.stats()
                if (self._engine is not None and self._engine.mode == "rvc")
                else None,
                "last_error": self._last_error,
                "events": list(self._recent_events)[-10:],
            }
