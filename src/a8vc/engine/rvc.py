"""Ultra-low-latency streaming RVC v2 ONNX Voice Conversion Engine & real-time worker.

Eliminates VAD sentence waiting, ASR transcription, and autoregressive token generation:
every `block_ms` (e.g. 80–200 ms) of microphone audio is converted in a single non-autoregressive
forward pass (`ContentVec-768 + FCPE/RMVPE + RVC v2 NetG`) and phase-aligned with SOLA.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from a8vc.audio.io import ensure_mono_float32, resample_audio
from a8vc.config import RVCConfig
from a8vc.engine.base import VCOutputEvent, VoiceConversionEngine
from a8vc.rvc.dsp import SOLAStitcher, compute_rms_db
from a8vc.rvc.runtime import RVCRuntime
from a8vc.rvc.voices import RVCVoicePack

logger = logging.getLogger("a8vc.engine.rvc")

_RVC_INPUT_SR = 16000


class RVCVCEngine(VoiceConversionEngine):
    """Streaming frame-level RVC v2 ONNX voice conversion engine with SOLA overlap-add."""

    def __init__(
        self,
        *,
        runtime: RVCRuntime,
        cfg: RVCConfig | None = None,
    ) -> None:
        self._runtime = runtime
        self._cfg = (cfg or RVCConfig()).model_copy(deep=True)
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()

        self._voice: RVCVoicePack | None = None
        self._output_sr: int = 40000
        self._sola = SOLAStitcher(
            sample_rate=self._output_sr,
            crossfade_ms=self._cfg.crossfade_ms,
            search_ms=self._cfg.sola_search_ms,
        )

        # 16 kHz sliding input context buffer + pending new samples
        self._context_buf = np.zeros(self._context_samples, dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

        # Telemetry
        self._blocks_processed = 0
        self._blocks_gated = 0
        self._last_compute_ms = 0.0
        self._last_cv_ms = 0.0
        self._last_f0_ms = 0.0
        self._last_gen_ms = 0.0
        self._last_algo_latency_ms = float(self._cfg.block_ms)
        self._last_total_latency_ms = float(self._cfg.block_ms)
        self._last_rms_db = -100.0

    @property
    def _block_samples(self) -> int:
        # Quantize to 10 ms (160 samples @ 16 kHz) to stay exact on 100 fps frame boundaries
        frames = max(4, int(round(self._cfg.block_ms / 10.0)))
        return frames * 160

    @property
    def _extra_samples(self) -> int:
        frames = max(8, int(round(self._cfg.extra_context_ms / 10.0)))
        return frames * 160

    @property
    def _sola_pad_frames(self) -> int:
        # Frames needed beyond `block_frames` for SOLA fade + search margin
        return max(2, int(np.ceil((self._cfg.crossfade_ms + self._cfg.sola_search_ms) / 10.0)) + 1)

    @property
    def _context_samples(self) -> int:
        return self._extra_samples + self._block_samples + self._sola_pad_frames * 160

    @property
    def mode(self) -> str:
        return "rvc"

    @property
    def output_sample_rate(self) -> int:
        with self._lock:
            return self._output_sr

    @property
    def active_voice(self) -> Any:
        with self._lock:
            return self._voice

    def set_voice(self, voice: Any, *, warm: bool = True) -> float:
        if not isinstance(voice, RVCVoicePack):
            raise TypeError(
                f"RVCVCEngine requires an RVCVoicePack (.onnx), got {type(voice).__name__}"
            )
        warm_ms = 0.0
        if warm:
            warm_ms = self._runtime.warm_voice(voice)
        gen = self._runtime.get_generator(voice)
        with self._lock:
            self._voice = voice
            if gen.sample_rate != self._output_sr:
                self._output_sr = gen.sample_rate
                self._sola = SOLAStitcher(
                    sample_rate=self._output_sr,
                    crossfade_ms=self._cfg.crossfade_ms,
                    search_ms=self._cfg.sola_search_ms,
                )
            else:
                self._sola.reset()
        return warm_ms

    def update_params(
        self,
        *,
        f0_up_key: float | None = None,
        block_ms: int | None = None,
        extra_context_ms: int | None = None,
        vocoder_context_ms: int | None = None,
        crossfade_ms: int | None = None,
        sola_search_ms: int | None = None,
        noise_gate_db: float | None = None,
        rms_mix_rate: float | None = None,
        f0_method: str | None = None,
    ) -> dict[str, Any]:
        """Hot-update live RVC conversion parameters without stopping the audio stream."""
        with self._lock:
            rebuild_sola = False
            resize_ctx = False
            if f0_up_key is not None:
                self._cfg.f0_up_key = float(np.clip(f0_up_key, -24.0, 24.0))
            if block_ms is not None:
                new_b = int(np.clip(block_ms, 40, 500))
                if new_b != self._cfg.block_ms:
                    self._cfg.block_ms = new_b
                    resize_ctx = True
            if extra_context_ms is not None:
                new_e = int(np.clip(extra_context_ms, 80, 1200))
                if new_e != self._cfg.extra_context_ms:
                    self._cfg.extra_context_ms = new_e
                    resize_ctx = True
            if vocoder_context_ms is not None:
                self._cfg.vocoder_context_ms = int(np.clip(vocoder_context_ms, 0, 400))
            if crossfade_ms is not None:
                new_cf = int(np.clip(crossfade_ms, 10, 100))
                if new_cf != self._cfg.crossfade_ms:
                    self._cfg.crossfade_ms = new_cf
                    rebuild_sola = True
                    resize_ctx = True
            if sola_search_ms is not None:
                new_ss = int(np.clip(sola_search_ms, 0, 30))
                if new_ss != self._cfg.sola_search_ms:
                    self._cfg.sola_search_ms = new_ss
                    rebuild_sola = True
                    resize_ctx = True
            if noise_gate_db is not None:
                self._cfg.noise_gate_db = float(np.clip(noise_gate_db, -90.0, 0.0))
            if rms_mix_rate is not None:
                self._cfg.rms_mix_rate = float(np.clip(rms_mix_rate, 0.0, 1.0))

            if rebuild_sola:
                self._sola = SOLAStitcher(
                    sample_rate=self._output_sr,
                    crossfade_ms=self._cfg.crossfade_ms,
                    search_ms=self._cfg.sola_search_ms,
                )
            if resize_ctx:
                target_len = self._context_samples
                if self._context_buf.size > target_len:
                    self._context_buf = self._context_buf[-target_len:].copy()
                elif self._context_buf.size < target_len:
                    pad = target_len - self._context_buf.size
                    self._context_buf = np.concatenate(
                        (np.zeros(pad, dtype=np.float32), self._context_buf)
                    )

        if f0_method is not None and f0_method.strip():
            resolved = self._runtime.set_f0_method(f0_method)
            with self._lock:
                self._cfg.f0_method = f0_method.strip().lower()  # type: ignore[assignment]
            logger.info("RVC F0 estimator switched to %s", resolved)

        return self.current_params()

    def current_params(self) -> dict[str, Any]:
        with self._lock:
            return {
                "f0_up_key": self._cfg.f0_up_key,
                "block_ms": self._cfg.block_ms,
                "extra_context_ms": self._cfg.extra_context_ms,
                "vocoder_context_ms": self._cfg.vocoder_context_ms,
                "crossfade_ms": self._cfg.crossfade_ms,
                "sola_search_ms": self._cfg.sola_search_ms,
                "noise_gate_db": self._cfg.noise_gate_db,
                "rms_mix_rate": self._cfg.rms_mix_rate,
                "f0_method": self._runtime.f0_method,
            }

    def cancel(self) -> None:
        self._cancel_event.set()

    def reset(self) -> None:
        self._cancel_event.clear()
        with self._lock:
            self._context_buf.fill(0.0)
            self._pending = np.zeros(0, dtype=np.float32)
            self._sola.reset()

    def close(self) -> None:
        self.cancel()
        self.reset()

    def _process_one_block(self, block_16k: np.ndarray) -> VCOutputEvent | None:
        with self._lock:
            voice = self._voice
            if voice is None:
                raise RuntimeError("No active RVC voice selected. Call `set_voice(voice_pack)` first.")
            cfg = self._cfg.model_copy(deep=False)
            out_sr = self._output_sr
            block_n = block_16k.size
            # Slide 16 kHz context ring buffer forward by `block_n`
            if block_n >= self._context_buf.size:
                self._context_buf = block_16k[-self._context_buf.size :].copy()
            else:
                self._context_buf = np.concatenate((self._context_buf[block_n:], block_16k))
            window_16k = self._context_buf.copy()

        if self._cancel_event.is_set():
            return None

        block_frames = max(1, block_n // 160)
        out_block_samples = int(round((block_n / float(_RVC_INPUT_SR)) * out_sr))
        rms_db = compute_rms_db(block_16k)
        self._last_rms_db = rms_db
        self._blocks_processed += 1

        # Noise gate: emit clean SOLA-faded silence and skip neural forward pass
        if rms_db < cfg.noise_gate_db:
            self._blocks_gated += 1
            with self._lock:
                sil = self._sola.stitch_silence(out_block_samples)
            self._last_compute_ms = 0.0
            self._last_algo_latency_ms = float(cfg.block_ms)
            self._last_total_latency_ms = float(cfg.block_ms)
            return VCOutputEvent(
                audio=sil,
                sample_rate=out_sr,
                voice_id=voice.voice_id,
                transcript=None,
                asr_ms=0.0,
                prefill_ms=0.0,
                ttfa_ms=round(float(cfg.block_ms), 2),
                cache_hit=True,
                is_final=True,
            )

        keep_tail_frames = block_frames + self._sola_pad_frames
        vocoder_ctx_frames = max(0, int(round(cfg.vocoder_context_ms / 10.0)))

        res = self._runtime.convert_window(
            window_16k,
            voice,
            f0_up_key=cfg.f0_up_key,
            keep_tail_frames=keep_tail_frames,
            vocoder_context_frames=vocoder_ctx_frames,
            rms_mix_rate=cfg.rms_mix_rate,
            f0_min=cfg.f0_min,
            f0_max=cfg.f0_max,
        )
        if self._cancel_event.is_set():
            return None

        with self._lock:
            stitched = self._sola.stitch(res.audio, out_block_samples)

        algo_ms = float(cfg.block_ms) + float(cfg.crossfade_ms) * 0.5
        total_est_ms = algo_ms + res.total_ms
        self._last_compute_ms = res.total_ms
        self._last_cv_ms = res.contentvec_ms
        self._last_f0_ms = res.f0_ms
        self._last_gen_ms = res.generator_ms
        self._last_algo_latency_ms = algo_ms
        self._last_total_latency_ms = total_est_ms

        return VCOutputEvent(
            audio=stitched,
            sample_rate=res.sample_rate,
            voice_id=voice.voice_id,
            transcript=None,
            asr_ms=0.0,
            prefill_ms=round(res.total_ms, 2),
            ttfa_ms=round(total_est_ms, 2),
            cache_hit=True,
            is_final=True,
        )

    def process_audio(self, audio: np.ndarray, sample_rate: int) -> Iterator[VCOutputEvent]:
        mono = ensure_mono_float32(audio)
        if mono.size == 0:
            return
        self._cancel_event.clear()
        if sample_rate != _RVC_INPUT_SR:
            mono = resample_audio(mono, sample_rate, _RVC_INPUT_SR)

        with self._lock:
            if self._pending.size > 0:
                buf = np.concatenate((self._pending, mono))
            else:
                buf = mono
            block_n = self._block_samples
            blocks: list[np.ndarray] = []
            offset = 0
            while buf.size - offset >= block_n:
                blocks.append(buf[offset : offset + block_n])
                offset += block_n
            self._pending = buf[offset:].copy() if offset < buf.size else np.zeros(0, dtype=np.float32)

        for blk in blocks:
            ev = self._process_one_block(blk)
            if ev is not None:
                yield ev

    def flush(self) -> Iterator[VCOutputEvent]:
        with self._lock:
            rem = self._pending
            self._pending = np.zeros(0, dtype=np.float32)
            block_n = self._block_samples
        if rem.size == 0:
            return
        padded = np.pad(rem, (0, max(0, block_n - rem.size)), mode="constant")
        ev = self._process_one_block(padded[:block_n])
        if ev is not None:
            # Trim padded silence from flushed tail
            keep_out = int(round((rem.size / float(_RVC_INPUT_SR)) * ev.sample_rate))
            ev.audio = ev.audio[: max(1, keep_out)]
            yield ev

    def stats(self) -> dict[str, Any]:
        with self._lock:
            voice = self._voice
            return {
                "mode": self.mode,
                "active_voice_id": voice.voice_id if voice else None,
                "output_sample_rate": self._output_sr,
                "blocks_processed": self._blocks_processed,
                "blocks_gated": self._blocks_gated,
                "last_compute_ms": round(self._last_compute_ms, 2),
                "last_contentvec_ms": round(self._last_cv_ms, 2),
                "last_f0_ms": round(self._last_f0_ms, 2),
                "last_generator_ms": round(self._last_gen_ms, 2),
                "last_total_latency_ms": round(self._last_total_latency_ms, 2),
                "last_rms_db": round(self._last_rms_db, 1),
                "sola_offset_samples": self._sola.last_offset,
                "params": self.current_params(),
                "runtime": self._runtime.info(),
            }


class StreamingRVCWorker:
    """Non-blocking background worker for continuous frame-level `RVCVCEngine` streaming.

    Provides the exact same `.start()`, `.submit_audio()`, `.flush()`, `.stop()`, and
    `.dropped_segments` interface as `RealtimeVCWorker` so `LocalLiveSessionManager`,
    `/ws/vc`, and `a8vc live` work identically across both engines.
    """

    def __init__(
        self,
        engine: RVCVCEngine,
        on_event: Callable[[VCOutputEvent], None],
        *,
        max_pending_chunks: int = 16,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self._engine = engine
        self._on_event = on_event
        self._on_error = on_error
        self._max_pending = max(4, int(max_pending_chunks))
        self._queue: queue.Queue[tuple[np.ndarray, int] | str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._dropped_chunks = 0

    @property
    def dropped_segments(self) -> int:
        return self._dropped_chunks

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run, name="a8vc-rvc-worker", daemon=True
        )
        self._thread.start()

    def submit_audio(self, audio: np.ndarray, sample_rate: int) -> None:
        mono = ensure_mono_float32(audio)
        if mono.size == 0:
            return
        # Drop oldest stale frames if inference falls behind real-time so latency never grows
        while self._queue.qsize() >= self._max_pending:
            try:
                self._queue.get_nowait()
                self._dropped_chunks += 1
            except queue.Empty:
                break
        self._queue.put((mono, int(sample_rate)))

    def flush(self) -> None:
        self._queue.put("FLUSH")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                if item == "FLUSH":
                    for ev in self._engine.flush():
                        if self._stop_event.is_set():
                            break
                        self._on_event(ev)
                else:
                    # Coalesce any already-queued chunks with matching sample rate for minimal overhead
                    chunk, sr = item  # type: ignore[misc]
                    parts = [chunk]
                    while True:
                        try:
                            nxt = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            self._queue.put(None)
                            break
                        if nxt == "FLUSH":
                            self._queue.put("FLUSH")
                            break
                        nxt_audio, nxt_sr = nxt  # type: ignore[misc]
                        if nxt_sr == sr:
                            parts.append(nxt_audio)
                        else:
                            self._queue.put(nxt)
                            break
                    merged = np.concatenate(parts) if len(parts) > 1 else parts[0]
                    for ev in self._engine.process_audio(merged, sr):
                        if self._stop_event.is_set():
                            break
                        self._on_event(ev)
            except Exception as exc:
                logger.exception("StreamingRVCWorker processing error")
                if self._on_error is not None:
                    try:
                        self._on_error(exc)
                    except Exception:
                        logger.debug("StreamingRVCWorker on_error callback raised", exc_info=True)

    def stop(self) -> None:
        self._stop_event.set()
        self._engine.cancel()
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
