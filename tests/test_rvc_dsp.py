"""Unit tests for pure-ONNX RVC v2 DSP, Mel, F0 quantization, and SOLA stitcher."""

from __future__ import annotations

import numpy as np
import pytest

from a8vc.rvc.dsp import (
    MelExtractor,
    SOLAStitcher,
    apply_rms_envelope,
    build_mel_filterbank,
    compute_rms_db,
    quantize_f0_coarse,
)
from a8vc.rvc.f0 import AutocorrF0


def test_mel_filterbank_htk_and_slaney_differ_and_are_valid() -> None:
    fb_slaney = build_mel_filterbank(sample_rate=16000, n_fft=1024, n_mels=128, fmin=0.0, fmax=8000.0, htk=False)
    fb_htk = build_mel_filterbank(sample_rate=16000, n_fft=1024, n_mels=128, fmin=30.0, fmax=8000.0, htk=True)
    assert fb_slaney.shape == (128, 513)
    assert fb_htk.shape == (128, 513)
    assert np.all(fb_slaney >= 0.0)
    assert np.all(fb_htk >= 0.0)
    assert np.all(fb_slaney.sum(axis=1) > 0.0)
    assert np.all(fb_htk.sum(axis=1) > 0.0)
    # HTK and Slaney curves must NOT be identical (regression guard for RMVPE pitch bug)
    assert float(np.max(np.abs(fb_slaney - fb_htk))) > 1e-3


def test_mel_extractor_output_shape_and_finite() -> None:
    sr = 16000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    wav = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    mel = MelExtractor(sample_rate=sr, n_fft=1024, hop_length=160, n_mels=128, fmin=0.0, htk=False)(wav)
    assert mel.dtype == np.float32
    assert mel.shape[1] == 128
    assert mel.shape[0] >= 48
    assert np.all(np.isfinite(mel))


def test_quantize_f0_coarse_bounds_and_unvoiced() -> None:
    f0 = np.array([0.0, 50.0, 220.0, 440.0, 1100.0, 2500.0], dtype=np.float32)
    coarse = quantize_f0_coarse(f0)
    assert coarse.dtype == np.int64
    assert coarse[0] == 1  # unvoiced maps to 1 in RVC
    assert 1 <= int(coarse[1]) < int(coarse[2]) < int(coarse[3]) < int(coarse[4]) <= 255
    assert int(coarse[5]) == 255


def test_rms_db_and_envelope_mix() -> None:
    silence = np.zeros(1600, dtype=np.float32)
    assert compute_rms_db(silence) <= -100.0

    t = np.arange(1600, dtype=np.float32) / 16000.0
    loud = (0.5 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    quiet = (0.05 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    assert compute_rms_db(loud) > compute_rms_db(quiet) + 15.0

    # rms_mix_rate=0.0 preserves converted audio; 1.0 pulls converted toward source loudness
    unchanged = apply_rms_envelope(loud, quiet, rms_mix_rate=0.0)
    np.testing.assert_allclose(unchanged, loud, atol=1e-6)
    matched = apply_rms_envelope(loud, quiet, rms_mix_rate=1.0)
    assert float(np.sqrt(np.mean(matched**2))) < float(np.sqrt(np.mean(loud**2))) * 0.35


@pytest.mark.parametrize("freq_hz", [110.0, 220.0, 330.0])
def test_autocorr_f0_tracks_harmonic_signal(freq_hz: float) -> None:
    sr = 16000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    wav = (
        0.5 * np.sin(2.0 * np.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * np.pi * 2.0 * freq_hz * t)
    ).astype(np.float32)
    f0 = AutocorrF0().extract(wav)
    voiced = f0[f0 > 0]
    assert voiced.size > 20
    assert abs(float(np.median(voiced)) - freq_hz) < 12.0


def test_sola_stitcher_phase_continuity_and_silence_fade() -> None:
    sr = 40000
    block = 4000
    stitcher = SOLAStitcher(sample_rate=sr, crossfade_ms=10.0, search_ms=10.0)
    need = block + stitcher.required_extra_samples

    t_all = np.arange(block * 5, dtype=np.float32) / sr
    sine = (0.4 * np.sin(2.0 * np.pi * 220.0 * t_all)).astype(np.float32)

    out_chunks = []
    # Introduce deliberate phase jitter across blocks simulating neural synthesis jitter
    offsets = [0, 37, -29]
    for idx, jitter in enumerate(offsets):
        start = max(0, idx * block + jitter)
        chunk_in = sine[start : start + need]
        out_chunks.append(stitcher.stitch(chunk_in, block))

    stitched = np.concatenate(out_chunks)
    assert stitched.shape == (block * 3,)
    max_step = float(np.max(np.abs(np.diff(stitched))))
    natural_step = float(0.4 * 2.0 * np.pi * 220.0 / sr)
    assert max_step < natural_step * 3.5

    # Silence transition fades smoothly without a hard click
    sil1 = stitcher.stitch_silence(block)
    assert sil1.shape == (block,)
    assert float(np.max(np.abs(sil1[: stitcher.fade_samples]))) > 0.0
    assert float(np.max(np.abs(sil1[stitcher.fade_samples :]))) == 0.0

    # Second silence block is pure zeros
    sil2 = stitcher.stitch_silence(block)
    assert float(np.max(np.abs(sil2))) == 0.0

    stitcher.reset()
    assert float(np.max(np.abs(stitcher._buffer))) == 0.0
