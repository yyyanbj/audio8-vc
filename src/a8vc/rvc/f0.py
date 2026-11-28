"""Pure-ONNX and DSP pitch (F0) estimators for RVC v2 real-time voice conversion.

Supports:
- `FCPEOnnxF0`: Fast Context-based Pitch Estimation (~19-27 ms CPU, MIT, recommended for CPU)
- `RMVPEOnnxF0`: Robust Model for Vocal Pitch Estimation (FP32 / INT8 q8, recommended for GPU)
- `AutocorrF0`: Zero-dependency parabolic autocorrelation fallback (< 1 ms CPU, offline/tests)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from a8vc.runtime.providers import (
    create_onnx_session,
    select_model_provider,
)
from a8vc.rvc.dsp import MelExtractor

logger = logging.getLogger("a8vc.rvc.f0")

_RMVPE_CENTS_MAPPING = (
    20.0 * np.arange(360, dtype=np.float32) + 1997.3794084376191
)


class F0Estimator(ABC):
    """Abstract pitch (F0) estimator producing 100 fps Hz contour from 16 kHz mono audio."""

    name: str = "base"
    active_provider: str = "CPUExecutionProvider"

    @abstractmethod
    def extract(
        self,
        audio_16k: np.ndarray,
        *,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        threshold: float = 0.03,
    ) -> np.ndarray:
        """Return 1D float32 array of F0 in Hz at 100 fps (`hop=160` @ 16 kHz, `0.0` = unvoiced)."""

    def close(self) -> None:  # noqa: B027
        """Release underlying resources if any."""


class AutocorrF0(F0Estimator):
    """Fast zero-dependency Boersma-normalized autocorrelation F0 tracker (< 1 ms CPU)."""

    name = "dsp"
    active_provider = "CPUExecutionProvider"

    def __init__(self, *, sample_rate: int = 16000, hop_length: int = 160, win_length: int = 800) -> None:
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        n = np.arange(self.win_length, dtype=np.float32)
        self._window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / max(1, self.win_length - 1))).astype(
            np.float32
        )
        fft_size = 1 << (2 * self.win_length - 1).bit_length()
        w_spec = np.fft.rfft(self._window, n=fft_size)
        w_ac = np.fft.irfft(w_spec * np.conj(w_spec), n=fft_size)[: self.win_length].astype(np.float32)
        self._win_ac_norm = np.maximum(w_ac / max(float(w_ac[0]), 1e-8), 0.25)

    def extract(
        self,
        audio_16k: np.ndarray,
        *,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        threshold: float = 0.03,
    ) -> np.ndarray:
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return np.zeros(0, dtype=np.float32)

        pad = self.win_length // 2
        padded = np.pad(wav, (pad, pad), mode="reflect" if wav.size > pad else "constant")
        n_frames = 1 + (padded.size - self.win_length) // self.hop_length
        min_lag = max(2, int(self.sample_rate / max(f0_max, 80.0)))
        max_lag = min(self.win_length // 2 - 1, int(self.sample_rate / max(f0_min, 30.0)))
        if max_lag <= min_lag:
            return np.zeros(n_frames, dtype=np.float32)

        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, self.win_length),
            strides=(stride * self.hop_length, stride),
        )
        # Remove DC and compute FFT-based autocorrelation for all frames in one vectorized pass
        centered = (frames - np.mean(frames, axis=-1, keepdims=True)) * self._window
        energy = np.sum(centered * centered, axis=-1)
        fft_size = 1 << (2 * self.win_length - 1).bit_length()
        spec = np.fft.rfft(centered, n=fft_size, axis=-1)
        ac = np.fft.irfft(spec * np.conj(spec), n=fft_size, axis=-1)[:, : max_lag + 2]

        f0 = np.zeros(n_frames, dtype=np.float32)
        rms_thresh = max(1e-5, float(threshold) * 0.2)
        for i in range(n_frames):
            e0 = float(ac[i, 0])
            if e0 <= 1e-8 or np.sqrt(energy[i] / self.win_length) < rms_thresh:
                continue
            seg = (ac[i, min_lag : max_lag + 1] / e0) / self._win_ac_norm[min_lag : max_lag + 1]
            global_peak = float(np.max(seg))
            if global_peak < 0.35:
                continue
            # Pick the FIRST local maximum reaching >= 85% of global_peak to avoid sub-harmonic octave errors
            peak_thresh = max(0.35, 0.85 * global_peak)
            best_rel = int(np.argmax(seg))
            for k in range(1, seg.size - 1):
                if seg[k] >= peak_thresh and seg[k] >= seg[k - 1] and seg[k] >= seg[k + 1]:
                    best_rel = k
                    break
            peak = float(seg[best_rel])
            lag = min_lag + best_rel
            # Parabolic peak refinement
            if 0 < best_rel < seg.size - 1:
                y0, y1, y2 = float(seg[best_rel - 1]), peak, float(seg[best_rel + 1])
                denom = 2.0 * (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-9:
                    lag = lag + (y0 - y2) / denom
            hz = self.sample_rate / max(float(lag), 1e-6)
            if f0_min <= hz <= f0_max:
                f0[i] = hz
        return f0


class FCPEOnnxF0(F0Estimator):
    """Pure-ONNX FCPE (Fast Context-based Pitch Estimation) F0 tracker.

    Expects `fcpe.onnx` taking `mel: [1, T, 128]` (Slaney mel, fmin=0, fmax=8000, hop=160)
    and outputting `f0: [1, T, 1]` directly in Hz.
    """

    name = "fcpe"

    def __init__(
        self,
        model_path: str | Path,
        *,
        provider: str = "cpu",
        threads: int = 2,
        use_global_thread_pool: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"FCPE ONNX model not found: {self.model_path}")
        self._mel = MelExtractor(
            sample_rate=16000,
            n_fft=1024,
            hop_length=160,
            win_length=1024,
            n_mels=128,
            fmin=0.0,
            fmax=8000.0,
            htk=False,
            norm_slaney=True,
            clamp=1e-5,
            center=True,
        )
        self._threads = max(1, int(threads))
        self._use_global_pool = bool(use_global_thread_pool)
        self._session, self.active_provider, self.provider_warning = create_onnx_session(
            self.model_path,
            provider=provider,
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def _fallback_to_cpu(self, exc: Exception) -> None:
        logger.warning("FCPE GPU inference failed (%s); falling back to CPU.", exc)
        self._session, self.active_provider, _ = create_onnx_session(
            self.model_path,
            provider="cpu",
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )

    def extract(
        self,
        audio_16k: np.ndarray,
        *,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        threshold: float = 0.03,
    ) -> np.ndarray:
        mel = self._mel(audio_16k)
        if mel.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        mel_in = mel[None, :, :]  # [1, T, 128]
        try:
            raw = self._session.run([self._output_name], {self._input_name: mel_in})[0]
        except Exception as exc:
            if self.active_provider != "CPUExecutionProvider":
                self._fallback_to_cpu(exc)
                raw = self._session.run([self._output_name], {self._input_name: mel_in})[0]
            else:
                raise
        f0 = np.asarray(raw, dtype=np.float32).reshape(-1)
        # Silence / sub-threshold gating
        f0 = np.where((f0 >= f0_min) & (f0 <= f0_max), f0, 0.0).astype(np.float32)
        return f0

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]


class RMVPEOnnxF0(F0Estimator):
    """Pure-ONNX RMVPE (FP32 or INT8 q8) pitch tracker.

    Expects `rmvpe.onnx` / `rmvpe_q8.onnx` taking `input: [1, 128, T_pad]` (HTK mel,
    fmin=30, fmax=8000, hop=160, T padded to multiple of 32) and outputting `[1, T_pad, 360]`.
    """

    name = "rmvpe"

    def __init__(
        self,
        model_path: str | Path,
        *,
        provider: str = "cpu",
        threads: int = 4,
        use_global_thread_pool: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"RMVPE ONNX model not found: {self.model_path}")
        self._mel = MelExtractor(
            sample_rate=16000,
            n_fft=1024,
            hop_length=160,
            win_length=1024,
            n_mels=128,
            fmin=30.0,
            fmax=8000.0,
            htk=True,
            norm_slaney=True,
            clamp=1e-5,
            center=True,
        )
        self._threads = max(1, int(threads))
        self._use_global_pool = bool(use_global_thread_pool)
        is_q8 = "q8" in self.model_path.stem.lower() or "int8" in self.model_path.stem.lower()
        eff_provider, _ = select_model_provider(
            provider,
            model_role="rvc_rmvpe_q8" if is_q8 else "rvc_rmvpe",
            precision="int8" if is_q8 else "fp32",
        )
        # Dynamic-INT8 RMVPE uses CPU kernels faster/safer than GPU subgraph splits
        if is_q8 and eff_provider != "cpu":
            eff_provider = "cpu"
        self._session, self.active_provider, self.provider_warning = create_onnx_session(
            self.model_path,
            provider=eff_provider,
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def _fallback_to_cpu(self, exc: Exception) -> None:
        logger.warning("RMVPE GPU inference failed (%s); falling back to CPU.", exc)
        self._session, self.active_provider, _ = create_onnx_session(
            self.model_path,
            provider="cpu",
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )

    @staticmethod
    def decode_salience(
        salience: np.ndarray,
        *,
        threshold: float = 0.03,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
    ) -> np.ndarray:
        """Vectorized local-average decoding from `[T, 360]` RMVPE probabilities to Hz."""
        hidden = np.asarray(salience, dtype=np.float32)
        if hidden.ndim == 3:
            hidden = hidden[0]
        T, bins = hidden.shape
        if T == 0:
            return np.zeros(0, dtype=np.float32)

        center = np.argmax(hidden, axis=-1)  # [T]
        max_prob = hidden[np.arange(T), center]
        # Gather 9-bin neighborhood [center - 4 .. center + 4] with edge padding
        offsets = np.arange(-4, 5, dtype=np.int64)[None, :]  # [1, 9]
        idx = center[:, None] + offsets
        valid = (idx >= 0) & (idx < bins)
        clipped = np.clip(idx, 0, bins - 1)
        weights = np.where(valid, hidden[np.arange(T)[:, None], clipped], 0.0)
        cents_local = _RMVPE_CENTS_MAPPING[clipped]
        weight_sum = np.sum(weights, axis=-1)
        cents = np.sum(weights * cents_local, axis=-1) / np.maximum(weight_sum, 1e-9)
        hz = 10.0 * np.power(2.0, cents / 1200.0)
        voiced = (max_prob > threshold) & (hz >= f0_min) & (hz <= f0_max)
        return np.where(voiced, hz, 0.0).astype(np.float32)

    def extract(
        self,
        audio_16k: np.ndarray,
        *,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        threshold: float = 0.03,
    ) -> np.ndarray:
        mel = self._mel(audio_16k)
        n_frames = mel.shape[0]
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)
        n_pad = ((n_frames + 31) // 32) * 32
        pad_len = n_pad - n_frames
        if pad_len > 0:
            mode = "reflect" if n_frames > pad_len else "edge"
            mel_padded = np.pad(mel, ((0, pad_len), (0, 0)), mode=mode)
        else:
            mel_padded = mel
        mel_in = mel_padded.T[None, :, :].astype(np.float32)  # [1, 128, n_pad]
        try:
            raw = self._session.run([self._output_name], {self._input_name: mel_in})[0]
        except Exception as exc:
            if self.active_provider != "CPUExecutionProvider":
                self._fallback_to_cpu(exc)
                raw = self._session.run([self._output_name], {self._input_name: mel_in})[0]
            else:
                raise
        return self.decode_salience(
            raw[0, :n_frames, :], threshold=threshold, f0_min=f0_min, f0_max=f0_max
        )

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]


def resolve_f0_model_path(
    rvc_model_dir: Path,
    method: str,
    *,
    prefer_int8: bool = True,
) -> tuple[str, Path | None]:
    """Resolve the best available F0 backend `(resolved_method, model_path)`."""
    norm = (method or "auto").strip().lower()
    fcpe_path = rvc_model_dir / "fcpe.onnx"
    rmvpe_q8 = rvc_model_dir / "rmvpe_q8.onnx"
    rmvpe_fp32 = rvc_model_dir / "rmvpe.onnx"

    def _best_rmvpe() -> Path | None:
        order = (rmvpe_q8, rmvpe_fp32) if prefer_int8 else (rmvpe_fp32, rmvpe_q8)
        for p in order:
            if p.is_file():
                return p
        return None

    if norm == "dsp":
        return "dsp", None
    if norm == "fcpe":
        return ("fcpe", fcpe_path) if fcpe_path.is_file() else ("fcpe", None)
    if norm == "rmvpe":
        return "rmvpe", _best_rmvpe()

    # auto: prefer FCPE on CPU (3x faster), RMVPE FP32 on GPU (highest pitch fidelity)
    if prefer_int8:
        if fcpe_path.is_file():
            return "fcpe", fcpe_path
        rm = _best_rmvpe()
        if rm is not None:
            return "rmvpe", rm
    else:
        rm = _best_rmvpe()
        if rm is not None:
            return "rmvpe", rm
        if fcpe_path.is_file():
            return "fcpe", fcpe_path
    return "dsp", None


def create_f0_estimator(
    rvc_model_dir: str | Path,
    *,
    method: str = "auto",
    provider: str = "cpu",
    precision: str = "auto",
    threads: int = 2,
    use_global_thread_pool: bool = False,
) -> F0Estimator:
    """Instantiate an F0 estimator according to method, provider, and available weights."""
    model_dir = Path(rvc_model_dir)
    is_cpu = (provider or "cpu").strip().lower() == "cpu"
    prefer_int8 = (precision == "int8") or (precision == "auto" and is_cpu)

    resolved, path = resolve_f0_model_path(model_dir, method, prefer_int8=prefer_int8)
    if resolved == "fcpe":
        if path is None:
            raise FileNotFoundError(
                f"FCPE model not found at {model_dir / 'fcpe.onnx'}. "
                "Run `a8vc download --rvc` or choose f0_method='dsp'."
            )
        return FCPEOnnxF0(
            path,
            provider=provider,
            threads=threads,
            use_global_thread_pool=use_global_thread_pool,
        )
    if resolved == "rmvpe":
        if path is None:
            raise FileNotFoundError(
                f"RMVPE model not found under {model_dir} (expected rmvpe_q8.onnx or rmvpe.onnx). "
                "Run `a8vc download --rvc` or choose f0_method='fcpe'/'dsp'."
            )
        return RMVPEOnnxF0(
            path,
            provider=provider,
            threads=threads,
            use_global_thread_pool=use_global_thread_pool,
        )
    return AutocorrF0()
