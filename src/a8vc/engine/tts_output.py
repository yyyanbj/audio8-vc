"""Direct TTS streaming output to local soundcard or virtual microphone (VB-Cable)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

from a8vc.audio.device import LocalAudioOutput
from a8vc.config import AppConfig
from a8vc.engine.live_session import LocalLiveSessionManager, _normalize_device_id

logger = logging.getLogger("a8vc.engine.tts_output")


class LocalTTSOutputManager:
    """Streams Audio8-TTS output directly to a local speaker or virtual cable device.

    When an ASR->TTS `LocalLiveSessionManager` is already active on the same output device,
    synthesized TTS chunks are pushed straight into its open playback queue so users can
    speak AND send typed TTS phrases through the same virtual microphone without device conflicts.
    Otherwise, opens a dedicated output-only `LocalAudioOutput` stream and closes it cleanly
    once playback finishes or is cancelled.
    """

    def __init__(
        self,
        cfg: AppConfig,
        *,
        get_synthesizer: Callable[[], Any],
        load_voice: Callable[[str], Any],
        live_session: LocalLiveSessionManager | None = None,
        output_factory: Callable[..., Any] = LocalAudioOutput,
    ) -> None:
        self._cfg = cfg
        self._get_synthesizer = get_synthesizer
        self._load_voice = load_voice
        self._live_session = live_session
        self._output_factory = output_factory

        self._lock = threading.RLock()
        self._speaking = False
        self._voice_id: str | None = None
        self._text: str = ""
        self._output_device: str | int | None = None
        self._active_output_sr: int = cfg.audio.output_sample_rate
        self._using_live_bridge: bool = False
        self._last_ttfa_ms: float = 0.0
        self._last_prefill_ms: float = 0.0
        self._last_cache_hit: bool = False
        self._last_error: str = ""
        self._started_at: float | None = None

        self._cancel_event: threading.Event | None = None
        self._output: Any = None
        self._thread: threading.Thread | None = None
        self._job_seq: int = 0

    def speak(
        self,
        *,
        text: str,
        voice_id: str,
        output_device: str | int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        max_new_tokens: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Validate voice/synthesizer and begin streaming TTS to `output_device`."""
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("TTS text must not be empty.")
        pack = self._load_voice(voice_id)
        synth = self._get_synthesizer()
        out_dev = _normalize_device_id(output_device)

        # Cancel any prior utterance before starting the new one
        self.stop()

        cancel_event = threading.Event()
        with self._lock:
            self._job_seq += 1
            job_id = self._job_seq
            self._speaking = True
            self._voice_id = pack.voice_id
            self._text = cleaned
            self._output_device = out_dev
            self._active_output_sr = getattr(synth, "sample_rate", self._cfg.audio.output_sample_rate)
            self._using_live_bridge = False
            self._last_error = ""
            self._started_at = time.time()
            self._cancel_event = cancel_event

        # Decide whether we can share the live ASR->TTS output stream or open an output-only stream
        live_can_share = False
        if self._live_session is not None:
            live_st = self._live_session.status()
            if live_st.get("running") and live_st.get("output_device") == out_dev:
                live_can_share = True

        local_out: Any = None
        if not live_can_share:
            local_out = self._output_factory(
                output_sample_rate=getattr(synth, "sample_rate", self._cfg.audio.output_sample_rate),
                output_device=out_dev,
            )
            try:
                local_out.start()
            except Exception as exc:
                with self._lock:
                    if self._job_seq == job_id:
                        self._speaking = False
                        self._last_error = str(exc)
                        self._cancel_event = None
                raise
            with self._lock:
                self._output = local_out
                self._active_output_sr = int(
                    getattr(local_out, "active_output_sample_rate", self._active_output_sr)
                )
        else:
            with self._lock:
                self._using_live_bridge = True

        def _worker() -> None:
            stream_iter: Any = None
            active_out = local_out
            try:
                stream_kwargs: dict[str, Any] = {
                    "cancel_event": cancel_event,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "max_new_tokens": max_new_tokens,
                    "seed": seed,
                }
                stream_iter = synth.stream_audio(cleaned, pack, **stream_kwargs)
                first_chunk_recorded = False
                for chunk in stream_iter:
                    if cancel_event.is_set():
                        break
                    if not first_chunk_recorded:
                        first_chunk_recorded = True
                        with self._lock:
                            self._last_ttfa_ms = round(float(chunk.ttfa_ms), 2)
                            self._last_prefill_ms = round(float(chunk.prefill_ms), 2)
                            self._last_cache_hit = bool(chunk.cache_hit)
                    if chunk.audio.size == 0:
                        continue
                    if active_out is not None:
                        active_out.playback.push(chunk.audio, source_sr=chunk.sample_rate)
                    elif self._live_session is not None:
                        accepted, active_sr = self._live_session.push_external_audio(
                            chunk.audio,
                            source_sr=chunk.sample_rate,
                            output_device=out_dev,
                        )
                        if accepted:
                            with self._lock:
                                self._active_output_sr = active_sr
                        else:
                            # Live session stopped mid-utterance; fall back to opening active_out
                            fallback_out = self._output_factory(
                                output_sample_rate=chunk.sample_rate,
                                output_device=out_dev,
                            )
                            fallback_out.start()
                            fallback_out.playback.push(
                                chunk.audio, source_sr=chunk.sample_rate
                            )
                            with self._lock:
                                self._output = fallback_out
                                self._using_live_bridge = False
                                self._active_output_sr = int(
                                    getattr(
                                        fallback_out,
                                        "active_output_sample_rate",
                                        chunk.sample_rate,
                                    )
                                )
                            active_out = fallback_out

                # Wait for real sounddevice playback callback to drain before closing stream
                if active_out is not None and getattr(active_out, "_out_stream", None) is not None:
                    drain_deadline = time.monotonic() + 30.0
                    while (
                        not cancel_event.is_set()
                        and active_out.playback.buffered_ms > 5.0
                        and time.monotonic() < drain_deadline
                    ):
                        time.sleep(0.025)
                    if not cancel_event.is_set():
                        time.sleep(0.04)
            except Exception as exc:
                logger.exception("LocalTTSOutputManager synthesis/playback failed")
                with self._lock:
                    if self._job_seq == job_id:
                        self._last_error = f"{type(exc).__name__}: {exc}"
            finally:
                if stream_iter is not None:
                    close_fn = getattr(stream_iter, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                if active_out is not None:
                    try:
                        active_out.stop()
                    except Exception:
                        pass
                with self._lock:
                    if self._job_seq == job_id:
                        self._speaking = False
                        self._output = None
                        self._cancel_event = None
                        self._using_live_bridge = False

        thread = threading.Thread(target=_worker, name="a8vc-tts-output", daemon=True)
        with self._lock:
            self._thread = thread
        thread.start()
        return self.status()

    def stop(self) -> dict[str, Any]:
        """Immediately cancel any ongoing TTS synthesis and silence playback."""
        with self._lock:
            ev = self._cancel_event
            out = self._output
            thread = self._thread
            using_live = self._using_live_bridge
            self._speaking = False
            self._cancel_event = None
            self._output = None
            self._using_live_bridge = False

        if ev is not None:
            ev.set()
        if out is not None:
            try:
                out.stop()
            except Exception:
                pass
        if using_live and self._live_session is not None:
            self._live_session.clear_playback()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            buffered_ms = 0.0
            if self._output is not None:
                buffered_ms = round(float(self._output.playback.buffered_ms), 1)
            return {
                "speaking": self._speaking,
                "voice_id": self._voice_id,
                "text": self._text,
                "output_device": self._output_device,
                "active_output_sample_rate": self._active_output_sr,
                "using_live_bridge": self._using_live_bridge,
                "buffered_ms": buffered_ms,
                "ttfa_ms": self._last_ttfa_ms,
                "prefill_ms": self._last_prefill_ms,
                "cache_hit": self._last_cache_hit,
                "last_error": self._last_error,
            }
