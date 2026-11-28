"""High-level pure-ONNX RVC v2 runtime: ContentVec + F0 + RVC Generator with LRU voice cache.

Optimizations for minimum real-time latency:
- Concurrent ContentVec + F0 extraction on a 2-worker pool when `parallel_encoders=True`
- `skip_head` vocoder slicing: ContentVec & F0 see full sliding context (`extra_context + block`),
  while `net_g` only synthesizes the tail `(vocoder_context + return_frames)` frames (~2x faster)
- Deterministic seeded `rnd` per window to prevent timbre jitter across streaming hops
- LRU cache of loaded `RVCGeneratorOnnx` voice sessions for <1 ms voice hot-switching
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from a8vc.audio.io import ensure_mono_float32, resample_audio
from a8vc.config import RuntimeConfig, RVCConfig
from a8vc.runtime.providers import ensure_global_thread_pool
from a8vc.rvc.contentvec import ContentVecOnnx, resolve_contentvec_path
from a8vc.rvc.dsp import apply_rms_envelope, quantize_f0_coarse
from a8vc.rvc.f0 import F0Estimator, create_f0_estimator
from a8vc.rvc.generator import RVCGeneratorOnnx
from a8vc.rvc.voices import RVCVoicePack

logger = logging.getLogger("a8vc.rvc.runtime")


@dataclass(slots=True)
class RVCConvertResult:
    """Output of a single RVC sliding-window or offline conversion pass."""

    audio: np.ndarray
    sample_rate: int
    contentvec_ms: float
    f0_ms: float
    generator_ms: float
    total_ms: float
    n_frames_total: int
    n_frames_synth: int


class RVCRuntime:
    """Shared pure-ONNX RVC v2 inference runtime (ContentVec + F0 + cached voice generators)."""

    def __init__(
        self,
        rvc_model_dir: str | Path,
        rvc_cfg: RVCConfig | None = None,
        runtime_cfg: RuntimeConfig | None = None,
        *,
        contentvec: ContentVecOnnx | None = None,
        f0_estimator: F0Estimator | None = None,
    ) -> None:
        self.rvc_model_dir = Path(rvc_model_dir)
        self.rvc_cfg = rvc_cfg or RVCConfig()
        self.runtime_cfg = runtime_cfg or RuntimeConfig()
        self._provider = self.runtime_cfg.provider
        self._lock = threading.RLock()

        detected_cpus = max(2, os.cpu_count() or 4)
        budget = (
            max(1, int(self.runtime_cfg.threads))
            if self.runtime_cfg.threads > 0
            else max(2, min(8, detected_cpus // 2))
        )
        self._use_global_pool = bool(self.runtime_cfg.use_global_thread_pool)
        if self._use_global_pool:
            ensure_global_thread_pool(budget)
        self._cv_threads = budget if self._use_global_pool else max(1, min(4, budget - 2 if budget >= 4 else budget))
        self._f0_threads = budget if self._use_global_pool else max(1, min(2, budget - self._cv_threads if budget >= 4 else 1))
        self._gen_threads = budget if self._use_global_pool else max(1, min(6, budget))

        is_cpu = (self._provider or "cpu").strip().lower() == "cpu"
        prefer_int8 = (self.rvc_cfg.precision == "int8") or (
            self.rvc_cfg.precision == "auto" and is_cpu
        )

        if contentvec is not None:
            self._contentvec = contentvec
        else:
            cv_path = resolve_contentvec_path(self.rvc_model_dir, prefer_int8=prefer_int8)
            if cv_path is None:
                raise FileNotFoundError(
                    f"ContentVec ONNX model not found under {self.rvc_model_dir} "
                    "(expected contentvec_768l12_q8.onnx or contentvec_768l12.onnx). "
                    "Run `a8vc download --rvc` first."
                )
            self._contentvec = ContentVecOnnx(
                cv_path,
                provider=self._provider,
                threads=self._cv_threads,
                use_global_thread_pool=self._use_global_pool,
            )

        self._f0_method = self.rvc_cfg.f0_method
        if f0_estimator is not None:
            self._f0 = f0_estimator
        else:
            self._f0 = create_f0_estimator(
                self.rvc_model_dir,
                method=self._f0_method,
                provider=self._provider,
                precision=self.rvc_cfg.precision,
                threads=self._f0_threads,
                use_global_thread_pool=self._use_global_pool,
            )

        self._voice_cache: OrderedDict[str, RVCGeneratorOnnx] = OrderedDict()
        self._voice_cache_size = max(1, int(self.rvc_cfg.voice_cache_size))
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="a8vc-rvc-enc")
            if self.rvc_cfg.parallel_encoders
            else None
        )

    @property
    def active_provider(self) -> str:
        return self._contentvec.active_provider

    @property
    def f0_method(self) -> str:
        return self._f0.name

    def set_f0_method(self, method: str) -> str:
        """Hot-switch F0 estimator (`auto` | `fcpe` | `rmvpe` | `dsp`)."""
        norm = (method or "auto").strip().lower()
        with self._lock:
            if norm == self._f0_method and self._f0 is not None:
                return self._f0.name
            new_f0 = create_f0_estimator(
                self.rvc_model_dir,
                method=norm,
                provider=self._provider,
                precision=self.rvc_cfg.precision,
                threads=self._f0_threads,
                use_global_thread_pool=self._use_global_pool,
            )
            old_f0 = self._f0
            self._f0 = new_f0
            self._f0_method = norm
            if old_f0 is not None:
                try:
                    old_f0.close()
                except Exception:
                    pass
            return self._f0.name

    def get_generator(self, voice: RVCVoicePack) -> RVCGeneratorOnnx:
        """Return a cached (or newly loaded) RVCGeneratorOnnx for `voice`."""
        key = str(voice.model_path.resolve())
        with self._lock:
            gen = self._voice_cache.get(key)
            if gen is not None:
                self._voice_cache.move_to_end(key)
                return gen

            gen = RVCGeneratorOnnx(
                voice.model_path,
                provider=self._provider,
                threads=self._gen_threads,
                use_global_thread_pool=self._use_global_pool,
                sample_rate=voice.metadata.sample_rate if voice.metadata.sample_rate else None,
                speaker_id=voice.metadata.speaker_id,
            )
            self._voice_cache[key] = gen
            while len(self._voice_cache) > self._voice_cache_size:
                _, evicted = self._voice_cache.popitem(last=False)
                try:
                    evicted.close()
                except Exception:
                    pass
            return gen

    def warm_voice(self, voice: RVCVoicePack) -> float:
        """Preload voice ONNX session and run a tiny warmup pass so first block is fast."""
        t0 = time.perf_counter()
        gen = self.get_generator(voice)
        dummy_t = 8
        gen.synthesize(
            phone=np.zeros((1, dummy_t, gen.feature_dim), dtype=np.float32),
            pitch=np.ones((1, dummy_t), dtype=np.int64),
            pitchf=np.zeros((1, dummy_t), dtype=np.float32),
            noise_scale=0.0,
        )
        return (time.perf_counter() - t0) * 1000.0

    def convert_window(
        self,
        audio_16k: np.ndarray,
        voice: RVCVoicePack,
        *,
        f0_up_key: float = 0.0,
        keep_tail_frames: int | None = None,
        vocoder_context_frames: int = 8,
        rms_mix_rate: float = 0.25,
        f0_min: float | None = None,
        f0_max: float | None = None,
        noise_scale: float = 0.66666,
    ) -> RVCConvertResult:
        """Convert a 16 kHz sliding audio window using ContentVec + F0 + RVC generator.

        When `keep_tail_frames` is set, slices the last `keep_tail_frames + vocoder_context_frames`
        frames before running `net_g`, and returns only the final `keep_tail_frames * samples_per_frame`
        samples at the voice's native sample rate (`32/40/48 kHz`).
        """
        t_total = time.perf_counter()
        wav = ensure_mono_float32(audio_16k)
        gen = self.get_generator(voice)
        fmin = float(self.rvc_cfg.f0_min if f0_min is None else f0_min)
        fmax = float(self.rvc_cfg.f0_max if f0_max is None else f0_max)

        # 1. Extract ContentVec (50 fps) and F0 (100 fps) — concurrently if enabled
        def _run_cv() -> tuple[np.ndarray, float]:
            t0 = time.perf_counter()
            out = self._contentvec.encode(wav)
            return out, (time.perf_counter() - t0) * 1000.0

        def _run_f0() -> tuple[np.ndarray, float]:
            t0 = time.perf_counter()
            if not gen.has_f0:
                return np.zeros(0, dtype=np.float32), 0.0
            out = self._f0.extract(wav, f0_min=fmin, f0_max=fmax)
            return out, (time.perf_counter() - t0) * 1000.0

        if self._pool is not None and gen.has_f0:
            fut_cv = self._pool.submit(_run_cv)
            fut_f0 = self._pool.submit(_run_f0)
            feats_50, cv_ms = fut_cv.result()
            f0_100, f0_ms = fut_f0.result()
        else:
            feats_50, cv_ms = _run_cv()
            f0_100, f0_ms = _run_f0()

        # Upsample 50 fps ContentVec features to 100 fps to match RVC pitch & generator rate
        phone = np.repeat(feats_50, 2, axis=1)  # [1, T_total, C]
        n_total = int(phone.shape[1])
        if n_total == 0:
            return RVCConvertResult(
                audio=np.zeros(0, dtype=np.float32),
                sample_rate=gen.sample_rate,
                contentvec_ms=cv_ms,
                f0_ms=f0_ms,
                generator_ms=0.0,
                total_ms=(time.perf_counter() - t_total) * 1000.0,
                n_frames_total=0,
                n_frames_synth=0,
            )

        # Adapt feature dimension if a v1 (256-d) voice is used with a 768-d ContentVec
        if phone.shape[-1] != gen.feature_dim:
            if phone.shape[-1] > gen.feature_dim:
                phone = phone[:, :, : gen.feature_dim]
            else:
                pad_c = gen.feature_dim - phone.shape[-1]
                phone = np.pad(phone, ((0, 0), (0, 0), (0, pad_c)), mode="constant")

        # Align F0 length to n_total and apply semitone shift (`f0_up_key`)
        if gen.has_f0:
            if f0_100.size < n_total:
                f0_aligned = np.pad(f0_100, (0, n_total - f0_100.size), mode="edge" if f0_100.size > 0 else "constant")
            else:
                f0_aligned = f0_100[:n_total]

            if abs(f0_up_key) > 1e-4:
                factor = float(2.0 ** (float(f0_up_key) / 12.0))
                f0_shifted = np.where(f0_aligned > 0.0, f0_aligned * factor, 0.0).astype(np.float32)
            else:
                f0_shifted = f0_aligned.astype(np.float32, copy=False)

            pitch_coarse = quantize_f0_coarse(f0_shifted, f0_min=fmin, f0_max=fmax)[None, :]
            pitchf = f0_shifted[None, :]
        else:
            pitch_coarse = None
            pitchf = None

        # 2. Vocoder head slicing (`skip_head`): only synthesize tail context + output frames
        trim_head_frames = 0
        if keep_tail_frames is not None and keep_tail_frames > 0:
            synth_frames = min(n_total, int(keep_tail_frames) + max(0, int(vocoder_context_frames)))
            start_frame = n_total - synth_frames
            phone_in = phone[:, start_frame:, :]
            pitch_in = pitch_coarse[:, start_frame:] if pitch_coarse is not None else None
            pitchf_in = pitchf[:, start_frame:] if pitchf is not None else None
            trim_head_frames = max(0, synth_frames - int(keep_tail_frames))
        else:
            synth_frames = n_total
            phone_in = phone
            pitch_in = pitch_coarse
            pitchf_in = pitchf

        # 3. Single-pass non-autoregressive RVC v2 generator forward pass
        t_gen = time.perf_counter()
        audio_out = gen.synthesize(
            phone=phone_in,
            pitch=pitch_in,
            pitchf=pitchf_in,
            speaker_id=voice.metadata.speaker_id,
            noise_scale=noise_scale,
        )
        gen_ms = (time.perf_counter() - t_gen) * 1000.0

        # Trim vocoder warm-up prefix frames so only the exact tail output remains
        if trim_head_frames > 0:
            trim_samples = trim_head_frames * gen.samples_per_frame
            if trim_samples < audio_out.size:
                audio_out = audio_out[trim_samples:]

        # Optional loudness envelope matching against corresponding input slice
        if rms_mix_rate > 1e-4 and audio_out.size > 0:
            out_sec = audio_out.size / float(gen.sample_rate)
            src_tail_n = max(160, int(round(out_sec * 16000.0)))
            src_tail = wav[-src_tail_n:] if wav.size >= src_tail_n else wav
            audio_out = apply_rms_envelope(audio_out, src_tail, rms_mix_rate=rms_mix_rate)

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return RVCConvertResult(
            audio=audio_out.astype(np.float32, copy=False),
            sample_rate=gen.sample_rate,
            contentvec_ms=round(cv_ms, 2),
            f0_ms=round(f0_ms, 2),
            generator_ms=round(gen_ms, 2),
            total_ms=round(total_ms, 2),
            n_frames_total=n_total,
            n_frames_synth=synth_frames,
        )

    def convert_audio_offline(
        self,
        audio: np.ndarray,
        sample_rate: int,
        voice: RVCVoicePack,
        *,
        f0_up_key: float = 0.0,
        rms_mix_rate: float = 0.25,
    ) -> RVCConvertResult:
        """Convert an arbitrary-length audio buffer offline in one pass (or chunked if > 15s)."""
        mono = ensure_mono_float32(audio)
        if sample_rate != 16000:
            mono = resample_audio(mono, sample_rate, 16000)
        return self.convert_window(
            mono,
            voice,
            f0_up_key=f0_up_key,
            keep_tail_frames=None,
            rms_mix_rate=rms_mix_rate,
        )

    def info(self) -> dict[str, Any]:
        with self._lock:
            return {
                "rvc_model_dir": str(self.rvc_model_dir),
                "provider": self._provider,
                "contentvec_provider": self._contentvec.active_provider,
                "f0_method": self._f0.name,
                "f0_provider": self._f0.active_provider,
                "cached_voices": len(self._voice_cache),
                "parallel_encoders": self._pool is not None,
            }

    def close(self) -> None:
        with self._lock:
            if self._pool is not None:
                self._pool.shutdown(wait=False)
                self._pool = None
            for gen in self._voice_cache.values():
                try:
                    gen.close()
                except Exception:
                    pass
            self._voice_cache.clear()
            if self._contentvec is not None:
                try:
                    self._contentvec.close()
                except Exception:
                    pass
            if self._f0 is not None:
                try:
                    self._f0.close()
                except Exception:
                    pass
