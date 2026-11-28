"""Low-latency DSP primitives for pure-ONNX RVC v2 real-time voice conversion.

Includes:
- Exact HTK (RMVPE) and Slaney (FCPE) 128-bin log-mel spectrogram extractors
- RVC v2 mel-scale coarse F0 quantization (`1..255`, `0` unvoiced)
- FFT-accelerated Synchronized Overlap-Add (SOLA) phase-coherent chunk stitcher
- RMS loudness meter, noise gate, and source-to-target volume envelope matching
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import fftconvolve


def _hz_to_mel_htk(hz: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(hz, dtype=np.float64)
    return 2595.0 * np.log10(1.0 + arr / 700.0)


def _mel_to_hz_htk(mels: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(mels, dtype=np.float64)
    return 700.0 * (np.power(10.0, arr / 2595.0) - 1.0)


def _hz_to_mel_slaney(hz: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(hz, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (arr - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        arr >= min_log_hz,
        min_log_mel + np.log(np.maximum(arr, 1e-10) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz_slaney(mels: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(mels, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    freqs = f_min + f_sp * arr
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        arr >= min_log_mel,
        min_log_hz * np.exp(logstep * (arr - min_log_mel)),
        freqs,
    )


def build_mel_filterbank(
    *,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    n_mels: int = 128,
    fmin: float = 30.0,
    fmax: float = 8000.0,
    htk: bool = True,
    norm_slaney: bool = True,
) -> np.ndarray:
    """Build a `[n_mels, n_fft // 2 + 1]` float32 mel filterbank matrix.

    - RMVPE expects `htk=True, norm_slaney=True, fmin=30.0, fmax=8000.0`.
    - FCPE expects `htk=False, norm_slaney=True, fmin=0.0, fmax=8000.0`.
    """
    all_freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, dtype=np.float64)
    if htk:
        m_min = float(_hz_to_mel_htk(fmin))
        m_max = float(_hz_to_mel_htk(fmax))
        m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
        f_pts = _mel_to_hz_htk(m_pts)
    else:
        m_min = float(_hz_to_mel_slaney(fmin))
        m_max = float(_hz_to_mel_slaney(fmax))
        m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
        f_pts = _mel_to_hz_slaney(m_pts)

    f_diff = np.diff(f_pts)
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up))
    if norm_slaney:
        enorm = 2.0 / np.maximum(f_pts[2 : n_mels + 2] - f_pts[:n_mels], 1e-12)
        fb *= enorm[None, :]
    return fb.T.astype(np.float32)


class MelExtractor:
    """Fast cached NumPy log-mel spectrogram extractor for RMVPE and FCPE."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 160,
        win_length: int = 1024,
        n_mels: int = 128,
        fmin: float = 30.0,
        fmax: float = 8000.0,
        htk: bool = True,
        norm_slaney: bool = True,
        clamp: float = 1e-5,
        center: bool = True,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.win_length = int(win_length)
        self.n_mels = int(n_mels)
        self.clamp = float(clamp)
        self.center = bool(center)
        self.filterbank = build_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            fmin=fmin,
            fmax=fmax,
            htk=htk,
            norm_slaney=norm_slaney,
        )
        # Periodic Hann window matching torch.hann_window(win_length, periodic=True)
        n = np.arange(self.win_length, dtype=np.float32)
        self.window = np.sin(np.pi * n / float(self.win_length)) ** 2

    def __call__(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute log-mel spectrogram of shape `[frames, n_mels]` (float32)."""
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return np.zeros((0, self.n_mels), dtype=np.float32)

        pad = self.n_fft // 2 if self.center else (self.n_fft - self.hop_length) // 2
        if wav.size <= pad:
            padded = np.pad(wav, (pad, pad), mode="edge")
        else:
            padded = np.pad(wav, (pad, pad), mode="reflect")

        if padded.size < self.win_length:
            padded = np.pad(padded, (0, self.win_length - padded.size), mode="constant")

        n_frames = 1 + (padded.size - self.win_length) // self.hop_length
        stride = padded.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            padded,
            shape=(n_frames, self.win_length),
            strides=(stride * self.hop_length, stride),
        )
        windowed = frames * self.window
        mag = np.abs(np.fft.rfft(windowed, n=self.n_fft, axis=-1)).astype(np.float32)
        mel = mag @ self.filterbank.T
        return np.log(np.maximum(mel, self.clamp)).astype(np.float32)


def quantize_f0_coarse(
    f0_hz: np.ndarray,
    *,
    f0_min: float = 50.0,
    f0_max: float = 1100.0,
) -> np.ndarray:
    """Quantize continuous F0 (Hz) into RVC v2 integer coarse pitch bins `[1..255]` (`0` = unvoiced)."""
    f0 = np.asarray(f0_hz, dtype=np.float32).reshape(-1)
    f0_mel_min = 1127.0 * math.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + f0_max / 700.0)

    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    voiced = f0_mel > 0.0
    out = np.ones_like(f0_mel, dtype=np.int64)
    if np.any(voiced):
        scaled = (f0_mel[voiced] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        out[voiced] = np.rint(np.clip(scaled, 1.0, 255.0)).astype(np.int64)
    return out


def compute_rms_db(audio: np.ndarray, *, floor_db: float = -100.0) -> float:
    """Compute RMS level of a 1D float audio signal in dBFS."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return floor_db
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 1e-10:
        return floor_db
    return max(floor_db, 20.0 * math.log10(rms))


def apply_rms_envelope(
    converted: np.ndarray,
    source: np.ndarray,
    *,
    rms_mix_rate: float = 0.25,
    frame_samples: int = 256,
) -> np.ndarray:
    """Blend source speech loudness envelope into converted audio (`0.0` = pure target, `1.0` = source)."""
    rate = float(np.clip(rms_mix_rate, 0.0, 1.0))
    out = np.asarray(converted, dtype=np.float32).reshape(-1)
    src = np.asarray(source, dtype=np.float32).reshape(-1)
    if rate <= 1e-4 or out.size == 0 or src.size == 0:
        return out

    n_bins = max(1, out.size // max(64, int(frame_samples)))

    def _envelope(sig: np.ndarray, bins: int) -> np.ndarray:
        if sig.size < bins:
            return np.full(bins, float(np.sqrt(np.mean(sig * sig) + 1e-8)), dtype=np.float32)
        edges = np.linspace(0, sig.size, bins + 1, dtype=np.int64)
        vals = np.empty(bins, dtype=np.float32)
        for i in range(bins):
            seg = sig[edges[i] : edges[i + 1]]
            vals[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-8) if seg.size > 0 else 1e-4
        return vals

    src_env = _envelope(src, n_bins)
    out_env = _envelope(out, n_bins)
    gain_bins = np.power(np.maximum(src_env, 1e-4) / np.maximum(out_env, 1e-4), rate)
    gain_bins = np.clip(gain_bins, 0.1, 4.0)
    x_old = np.linspace(0.0, 1.0, n_bins, dtype=np.float32)
    x_new = np.linspace(0.0, 1.0, out.size, dtype=np.float32)
    gain = np.interp(x_new, x_old, gain_bins).astype(np.float32)
    return np.clip(out * gain, -1.0, 1.0).astype(np.float32)


class SOLAStitcher:
    """Synchronized Overlap-Add (SOLA) phase-coherent waveform stitcher.

    Aligns each newly generated audio block against the saved tail of the previous block
    via FFT-accelerated normalized cross-correlation over `search_samples`, then crossfades
    over `fade_samples` with a raised-cosine (sine-squared) energy-preserving window.
    """

    def __init__(
        self,
        *,
        sample_rate: int,
        crossfade_ms: float = 30.0,
        search_ms: float = 10.0,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.fade_samples = max(16, int(round(self.sample_rate * crossfade_ms / 1000.0)))
        self.search_samples = max(0, int(round(self.sample_rate * search_ms / 1000.0)))
        t = np.linspace(0.0, math.pi * 0.5, self.fade_samples, dtype=np.float32)
        self._fade_in = np.sin(t) ** 2
        self._fade_out = np.cos(t) ** 2
        self._buffer = np.zeros(self.fade_samples, dtype=np.float32)
        self._has_prev = False
        self.last_offset = 0

    @property
    def required_extra_samples(self) -> int:
        """Extra samples beyond `block_samples` needed at the end of each synthesized block."""
        return self.fade_samples + self.search_samples

    def reset(self) -> None:
        self._buffer.fill(0.0)
        self._has_prev = False
        self.last_offset = 0

    def stitch(self, block_with_tail: np.ndarray, block_samples: int) -> np.ndarray:
        """Align and crossfade `block_with_tail` and return exactly `block_samples` samples.

        `block_with_tail` should have length `>= block_samples + fade_samples + search_samples`.
        """
        wav = np.asarray(block_with_tail, dtype=np.float32).reshape(-1)
        need = block_samples + self.fade_samples + self.search_samples
        if wav.size < need:
            wav = np.pad(wav, (0, need - wav.size), mode="constant")

        if not self._has_prev:
            self.last_offset = 0
            out = wav[:block_samples].copy()
            self._buffer[:] = wav[block_samples : block_samples + self.fade_samples]
            self._has_prev = True
            return out

        offset = 0
        if self.search_samples > 0:
            prev = self._buffer
            prev_energy = float(np.dot(prev, prev))
            if prev_energy > 1e-8:
                search_region = wav[: self.fade_samples + self.search_samples]
                # Normalized cross-correlation via FFT (O(N log N), ~0.1 ms)
                corr = fftconvolve(search_region, prev[::-1], mode="valid")
                # Running window energy of search_region over length fade_samples
                sq = search_region.astype(np.float64) ** 2
                csum = np.concatenate(([0.0], np.cumsum(sq)))
                win_energy = csum[self.fade_samples :] - csum[: -self.fade_samples]
                denom = np.sqrt(np.maximum(win_energy, 1e-10) * prev_energy)
                ncc = corr[: self.search_samples + 1] / denom[: self.search_samples + 1]
                offset = int(np.argmax(ncc))

        self.last_offset = offset
        aligned = wav[offset : offset + block_samples + self.fade_samples]
        out = aligned[:block_samples].copy()
        overlap = min(self.fade_samples, block_samples)
        out[:overlap] = (
            out[:overlap] * self._fade_in[:overlap]
            + self._buffer[:overlap] * self._fade_out[:overlap]
        )
        self._buffer[:] = aligned[block_samples : block_samples + self.fade_samples]
        return out

    def stitch_silence(self, block_samples: int) -> np.ndarray:
        """Smoothly fade out the previous SOLA tail into silence when noise-gated."""
        out = np.zeros(block_samples, dtype=np.float32)
        if self._has_prev:
            overlap = min(self.fade_samples, block_samples)
            out[:overlap] = self._buffer[:overlap] * self._fade_out[:overlap]
            self._buffer.fill(0.0)
            self._has_prev = False
        self.last_offset = 0
        return out
