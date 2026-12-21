#!/usr/bin/env python3
"""Comprehensive Dual-Edition Benchmark Suite for Audio8-Speech and Audio8-RVC.

Runs real-model benchmarks across BOTH editions using the Doubao Vivi 2.0 voice:
  - Part A: Audio8-Speech (`doubao_vivi.a8voice`)
      * Cold vs Prefix-Cached TTS latency (Prefill, TTFA, Total, RTF, Stalls, RSS)
      * Quality audit (SenseVoice ASR round-trip accuracy, FCPE F0 vs reference, RMS/peak)
      * Speak-to-AI-Speech (VAD + SenseVoice ASR -> Audio8 TTS) E2E latency breakdown
      * HTTP API streaming (/api/tts/stream) & WAV export (/api/tts/wav) benchmarks
  - Part B: Audio8-RVC (`doubao_vivi.onnx`)
      * Streaming block-size (80/120/160/200 ms) x F0-backend (fcpe/rmvpe/dsp) sweep
      * Noise-gate silence-skip efficiency
      * Real-speech conversion audit (male->Vivi +12st, female->Vivi 0st, high-female->Vivi -3st,
        en-male->Vivi +12st): offline & streaming RTF, F0 targeting, ASR intelligibility retention,
        log-mel spectral timbre shift toward genuine ByteDance Vivi 2.0 reference, and SOLA seam continuity
      * HTTP API offline convert (/api/rvc/convert) benchmark
  - Part C: Side-by-side Audio8-Speech vs Audio8-RVC comparison summary.

Usage:
    uv run python scripts/benchmark_suite.py \
        --audio8-dir /tmp/a8vc_build_cache/audio8 \
        --asr-dir /tmp/a8vc_build_cache/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09 \
        --vad-path /tmp/a8vc_build_cache/silero_vad.onnx \
        --rvc-model-dir models/rvc_dev \
        --rvc-voice voices/rvc/doubao_vivi.onnx \
        --output-json /tmp/a8vc_vivi_work/benchmark_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def _norm_text(s: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", s).lower()


def _lcs_accuracy(ref: str, hyp: str) -> float:
    a, b = _norm_text(ref), _norm_text(hyp)
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return round(dp[n] / max(1, m), 4)


def _cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def _log_mel_timbre_vector(audio_16k: np.ndarray) -> np.ndarray:
    """Compute voiced-frame mean+std log-mel spectral envelope (timbre proxy, 256-dim)."""
    from a8vc.rvc.dsp import MelExtractor

    mel = MelExtractor(
        sample_rate=16000,
        n_fft=1024,
        hop_length=160,
        win_length=1024,
        n_mels=128,
        fmin=50.0,
        fmax=7600.0,
        htk=False,
        norm_slaney=True,
    )(audio_16k)  # [T, 128]
    # Keep active speech frames (top 70% by energy) to avoid silence bias
    frame_energy = np.mean(mel, axis=1)
    thresh = np.percentile(frame_energy, 30)
    active = mel[frame_energy >= thresh]
    if active.shape[0] < 3:
        active = mel
    # Cepstral-like DCT of log-mel (first 24 MFCCs excluding C0 loudness) captures vocal tract timbre
    n_mel = active.shape[1]
    k = np.arange(1, 25, dtype=np.float32)[:, None]
    n = np.arange(n_mel, dtype=np.float32)[None, :]
    dct = np.cos(np.pi / n_mel * (n + 0.5) * k)  # [24, 128]
    mfcc = active @ dct.T  # [T, 24]
    vec = np.concatenate([np.mean(mfcc, axis=0), np.std(mfcc, axis=0)])
    norm = float(np.linalg.norm(vec)) + 1e-8
    return (vec / norm).astype(np.float32)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-8) * (np.linalg.norm(b) + 1e-8))), 4)


def _audio_stats(wav: np.ndarray, sr: int) -> dict[str, Any]:
    if wav.size == 0:
        return {"duration_sec": 0.0, "rms_dbfs": -100.0, "peak_dbfs": -100.0, "clipped_samples": 0}
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    peak = float(np.max(np.abs(wav)))
    clipped = int(np.sum(np.abs(wav) >= 0.999))
    return {
        "duration_sec": round(wav.size / float(sr), 3),
        "rms_dbfs": round(20.0 * np.log10(max(rms, 1e-7)), 2),
        "peak_dbfs": round(20.0 * np.log10(max(peak, 1e-7)), 2),
        "clipped_samples": clipped,
    }


def _f0_summary(wav_16k: np.ndarray, f0_est: Any) -> dict[str, Any]:
    f0 = f0_est.extract(wav_16k)
    voiced = f0[f0 > 0]
    if voiced.size == 0:
        return {"voiced_ratio": 0.0, "median_hz": 0.0, "p10_hz": 0.0, "p90_hz": 0.0}
    return {
        "voiced_ratio": round(float(voiced.size / max(1, f0.size)), 3),
        "median_hz": round(float(np.median(voiced)), 1),
        "p10_hz": round(float(np.percentile(voiced, 10)), 1),
        "p90_hz": round(float(np.percentile(voiced, 90)), 1),
    }


def run_speech_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    """Run Part A (Audio8-Speech) in an isolated process so RSS & ORT pool stay exact."""
    from fastapi.testclient import TestClient

    from a8vc.asr.sherpa import create_asr
    from a8vc.audio.io import load_audio, resample_audio
    from a8vc.audio.vad import SpeechSegmenter, create_vad
    from a8vc.config import AppConfig, ASRConfig, RuntimeConfig, VADConfig
    from a8vc.engine.cascaded import CascadedVCEngine
    from a8vc.runtime.audio8_onnx import Audio8OnnxRuntime
    from a8vc.rvc.f0 import create_f0_estimator
    from a8vc.server.app import ServerState, create_app
    from a8vc.sysinfo import get_process_rss_mb
    from a8vc.voices.catalog import get_builtin_voice_path
    from a8vc.voices.format import load_voice_pack

    t_init0 = time.perf_counter()
    rt_cfg = RuntimeConfig(provider=args.provider, threads=args.threads)
    synth = Audio8OnnxRuntime(args.audio8_dir, cfg=rt_cfg)
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    rss_after_load = get_process_rss_mb()

    asr = create_asr(ASRConfig(backend="sherpa", language="auto", num_threads=args.threads), args.asr_dir)
    f0_est = create_f0_estimator(
        args.rvc_model_dir,
        method="fcpe",
        provider="cpu",
        threads=args.threads,
        use_global_thread_pool=True,
    )

    vivi_pack = load_voice_pack(get_builtin_voice_path(args.speech_voice), verify_checksum=True)
    baseline_pack = load_voice_pack(get_builtin_voice_path("edge0_default"), verify_checksum=True)

    # Reference Vivi 2.0 acoustic profile
    ref_profile: dict[str, Any] = {"f0_median_hz": 244.7}
    ref_vec: np.ndarray | None = None
    if args.vivi_ref_wav and Path(args.vivi_ref_wav).is_file():
        ref_w, ref_sr = load_audio(args.vivi_ref_wav)
        ref_16k = resample_audio(ref_w, ref_sr, 16000)
        ref_profile = _f0_summary(ref_16k, f0_est)
        ref_vec = _log_mel_timbre_vector(ref_16k)

    # A1 + A2: Cold vs Warm Prefix-Cached TTS Matrix on doubao_vivi
    prompts = [
        ("zh_short", "zh", "你好呀，我是豆包语音助手！"),
        ("zh_medium", "zh", "今天的阳光真好啊，下午要不要一起去公园散散步、喝杯咖啡呢？"),
        (
            "zh_long",
            "zh",
            "欢迎使用本地语音助手，无需云端接口即可实现超低延迟流式语音输出，并支持实时切换豆包音色。",
        ),
        ("en_bilingual", "en", "Hello everyone, welcome to Audio8 Speech with the Doubao Vivi voice!"),
    ]

    tts_runs: list[dict[str, Any]] = []
    # First run is cold (prefix cache miss); repeat zh_short + all prompts warm
    run_plan = [("cold_zh_short", prompts[0][1], prompts[0][2], 101)] + [
        (f"warm_{pid}", lang, txt, 200 + i) for i, (pid, lang, txt) in enumerate(prompts)
    ]

    out_wav_dir = Path(args.save_audio_dir) if args.save_audio_dir else None
    if out_wav_dir is not None:
        out_wav_dir.mkdir(parents=True, exist_ok=True)

    for run_label, lang, text, seed in run_plan:
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        ttfa_ms = 0.0
        prefill_ms = 0.0
        cache_hit = False
        frames = 0
        chunk_times: list[float] = []
        chunk_durs: list[float] = []
        for ch in synth.stream_audio(text, vivi_pack, temperature=0.65, seed=seed):
            now = time.perf_counter()
            if not chunks:
                ttfa_ms = ch.ttfa_ms
                prefill_ms = ch.prefill_ms
                cache_hit = ch.cache_hit
            chunks.append(ch.audio)
            frames = ch.frames_generated
            chunk_times.append(now)
            chunk_durs.append(ch.audio.size / float(ch.sample_rate))
        total_ms = (time.perf_counter() - t0) * 1000.0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        dur = audio.size / float(synth.sample_rate)
        rtf = (total_ms / 1000.0) / max(dur, 1e-6)

        # Compute stream stalls relative to real-time playback clock anchored at first chunk arrival
        total_stall_ms = 0.0
        max_stall_ms = 0.0
        if len(chunk_times) > 1:
            play_cursor = chunk_times[0] + chunk_durs[0]
            for arrival, cdur in zip(chunk_times[1:], chunk_durs[1:], strict=True):
                if arrival > play_cursor:
                    stall = (arrival - play_cursor) * 1000.0
                    total_stall_ms += stall
                    max_stall_ms = max(max_stall_ms, stall)
                    play_cursor = arrival + cdur
                else:
                    play_cursor += cdur

        w16 = resample_audio(audio, synth.sample_rate, 16000)
        hyp = asr.transcribe(w16, 16000)
        acc = _lcs_accuracy(text, hyp)
        f0_info = _f0_summary(w16, f0_est)
        astats = _audio_stats(audio, synth.sample_rate)
        timbre_sim = _cosine_sim(_log_mel_timbre_vector(w16), ref_vec) if ref_vec is not None else None

        if out_wav_dir is not None and run_label.startswith("warm_"):
            from a8vc.audio.io import save_wav

            save_wav(out_wav_dir / f"speech_{args.speech_voice}_{run_label}.wav", audio, synth.sample_rate)

        tts_runs.append(
            {
                "label": run_label,
                "lang": lang,
                "chars": len(text),
                "cache_hit": cache_hit,
                "prefill_ms": round(prefill_ms, 1),
                "ttfa_ms": round(ttfa_ms, 1),
                "total_ms": round(total_ms, 1),
                "audio_sec": round(dur, 3),
                "rtf": round(rtf, 3),
                "frames": frames,
                "num_chunks": len(chunks),
                "total_stall_ms": round(total_stall_ms, 1),
                "max_stall_ms": round(max_stall_ms, 1),
                "asr_accuracy": acc,
                "asr_transcript": hyp,
                "f0": f0_info,
                "timbre_sim_to_vivi_ref": timbre_sim,
                "audio": astats,
            }
        )

    # Compare baseline voice (edge0_default) warm latency on zh_medium
    synth.warm_voice(baseline_pack)
    t0 = time.perf_counter()
    b_chunks = []
    b_prefill = b_ttfa = 0.0
    for ch in synth.stream_audio(prompts[1][2], baseline_pack, temperature=0.65, seed=201):
        if not b_chunks:
            b_prefill, b_ttfa = ch.prefill_ms, ch.ttfa_ms
        b_chunks.append(ch.audio)
    b_tot = (time.perf_counter() - t0) * 1000.0
    b_audio = np.concatenate(b_chunks)
    b_dur = b_audio.size / float(synth.sample_rate)
    b_16k = resample_audio(b_audio, synth.sample_rate, 16000)
    baseline_cmp = {
        "voice_id": baseline_pack.voice_id,
        "ref_frames": baseline_pack.manifest.num_frames,
        "prefill_ms": round(b_prefill, 1),
        "ttfa_ms": round(b_ttfa, 1),
        "total_ms": round(b_tot, 1),
        "audio_sec": round(b_dur, 3),
        "rtf": round((b_tot / 1000.0) / max(b_dur, 1e-6), 3),
        "f0": _f0_summary(b_16k, f0_est),
        "timbre_sim_to_vivi_ref": _cosine_sim(_log_mel_timbre_vector(b_16k), ref_vec) if ref_vec is not None else None,
    }

    # A3: Speak-to-AI-Speech (VAD + SenseVoice ASR -> Audio8 TTS) E2E latency
    vad_backend = "silero" if (args.vad_path and Path(args.vad_path).is_file()) else "energy"
    vad_cfg = VADConfig(backend=vad_backend, min_silence_ms=240, max_segment_ms=8000)
    vad = create_vad(vad_cfg, args.vad_path if vad_backend == "silero" else None)
    segmenter = SpeechSegmenter(
        vad,
        min_silence_ms=vad_cfg.min_silence_ms,
        max_segment_ms=vad_cfg.max_segment_ms,
    )
    cascaded = CascadedVCEngine(synthesizer=synth, asr=asr, segmenter=segmenter)
    cascaded.set_voice(vivi_pack, warm=True)

    asr_tts_results: list[dict[str, Any]] = []
    source_clips = [
        ("zh_male_input", Path("/tmp/a8vc_build_cache/raw_voices/edge0_zh_02.mp3")),
        ("zh_female_input", Path("/tmp/a8vc_build_cache/raw_voices/edge0_zh_06.mp3")),
    ]
    for clip_id, clip_path in source_clips:
        if not clip_path.is_file():
            continue
        src_w, src_sr = load_audio(clip_path)
        src_16k = resample_audio(src_w, src_sr, 16000)
        # Feed speech + 450ms trailing silence so VAD emits end-of-speech naturally
        padded_16k = np.concatenate([src_16k, np.zeros(int(0.45 * 16000), dtype=np.float32)])
        cascaded.reset()
        t_start = time.perf_counter()
        events = []
        step = 1600  # 100ms chunks
        first_ev_wall_ms = 0.0
        for pos in range(0, padded_16k.size, step):
            for ev in cascaded.process_audio(padded_16k[pos : pos + step], 16000):
                if not events:
                    first_ev_wall_ms = (time.perf_counter() - t_start) * 1000.0
                events.append(ev)
        for ev in cascaded.flush():
            if not events:
                first_ev_wall_ms = (time.perf_counter() - t_start) * 1000.0
            events.append(ev)
        total_wall_ms = (time.perf_counter() - t_start) * 1000.0
        out_audio = np.concatenate([e.audio for e in events]) if events else np.zeros(0, dtype=np.float32)
        first = events[0] if events else None
        asr_tts_results.append(
            {
                "input_clip": clip_id,
                "input_dur_sec": round(src_16k.size / 16000.0, 2),
                "vad_backend": vad_backend,
                "asr_ms": round(first.asr_ms, 1) if first else 0.0,
                "tts_prefill_ms": round(first.prefill_ms, 1) if first else 0.0,
                "e2e_ttfa_after_eos_ms": round(first.ttfa_ms, 1) if first else 0.0,
                "total_process_ms": round(total_wall_ms, 1),
                "first_chunk_wall_ms": round(first_ev_wall_ms, 1),
                "output_dur_sec": round(out_audio.size / float(synth.sample_rate), 2),
                "transcript": first.transcript if first else "",
                "cache_hit": bool(first.cache_hit) if first else False,
            }
        )

    cache_stats = synth.cache_stats()

    # A4: HTTP API streaming & WAV export benchmarks in Speech edition
    with tempfile.TemporaryDirectory(prefix="a8speech_bench_") as tmpdir:
        cfg = AppConfig()
        cfg.app.edition = "speech"
        cfg.paths.voices_dir = Path(tmpdir) / "voices"
        state = ServerState(cfg, synthesizer=synth, asr=asr)
        app = create_app(cfg, state=state)
        client = TestClient(app)

        t_s0 = time.perf_counter()
        resp_stream = client.post(
            "/api/tts/stream",
            json={"voice_id": args.speech_voice, "text": prompts[0][2], "temperature": 0.65},
        )
        stream_total_ms = (time.perf_counter() - t_s0) * 1000.0
        assert resp_stream.status_code == 200, resp_stream.text

        t_w0 = time.perf_counter()
        resp_wav = client.post(
            "/api/tts/wav",
            json={"voice_id": args.speech_voice, "text": prompts[0][2], "temperature": 0.65},
        )
        wav_total_ms = (time.perf_counter() - t_w0) * 1000.0
        assert resp_wav.status_code == 200, resp_wav.text
        http_api = {
            "tts_stream_status": resp_stream.status_code,
            "tts_stream_bytes": len(resp_stream.content),
            "tts_stream_total_ms": round(stream_total_ms, 1),
            "tts_wav_status": resp_wav.status_code,
            "tts_wav_bytes": len(resp_wav.content),
            "tts_wav_valid_riff": resp_wav.content[:4] == b"RIFF",
            "tts_wav_total_ms": round(wav_total_ms, 1),
        }
        cache_stats = synth.cache_stats()
        state.close()

    rss_peak = get_process_rss_mb()
    voice_size_bytes = get_builtin_voice_path(args.speech_voice).stat().st_size
    synth.close()

    cold_run = tts_runs[0]
    warm_runs = tts_runs[1:]
    prefill_speedup = (
        round((1.0 - (warm_runs[0]["prefill_ms"] / max(cold_run["prefill_ms"], 1e-6))) * 100.0, 1)
        if warm_runs
        else 0.0
    )

    return {
        "edition": "speech",
        "voice_id": args.speech_voice,
        "voice_name": vivi_pack.manifest.name,
        "voice_pack_bytes": voice_size_bytes,
        "voice_ref_duration_sec": vivi_pack.manifest.duration_sec,
        "voice_ref_frames": vivi_pack.manifest.num_frames,
        "sample_rate": 44100,
        "provider": synth.active_provider,
        "model_load_ms": round(init_ms, 1),
        "rss_after_load_mb": round(rss_after_load, 1),
        "rss_peak_mb": round(rss_peak, 1),
        "prefix_cache": cache_stats,
        "prefill_cache_reduction_pct": prefill_speedup,
        "vivi_reference_f0": ref_profile,
        "tts_runs": tts_runs,
        "baseline_voice_comparison": baseline_cmp,
        "asr_to_tts_e2e": asr_tts_results,
        "http_api": http_api,
    }


def run_rvc_benchmarks(args: argparse.Namespace) -> dict[str, Any]:
    """Run Part B (Audio8-RVC) in an isolated process so RSS & ORT pool stay exact."""
    from fastapi.testclient import TestClient

    from a8vc.asr.sherpa import create_asr
    from a8vc.audio.io import load_audio, resample_audio, save_wav
    from a8vc.config import AppConfig, ASRConfig, RuntimeConfig, RVCConfig
    from a8vc.engine.rvc import RVCVCEngine
    from a8vc.rvc.f0 import create_f0_estimator
    from a8vc.rvc.runtime import RVCRuntime
    from a8vc.rvc.voices import RVCVoiceStore
    from a8vc.server.app import ServerState, create_app
    from a8vc.sysinfo import get_process_rss_mb

    rvc_voice_path = Path(args.rvc_voice)
    if not rvc_voice_path.is_file():
        raise FileNotFoundError(f"RVC voice ONNX not found: {rvc_voice_path}")

    store = RVCVoiceStore(rvc_voice_path.parent)
    pack = store.load(rvc_voice_path)

    t_init0 = time.perf_counter()
    rt_cfg = RuntimeConfig(provider=args.provider, threads=args.threads)
    rvc_cfg = RVCConfig(
        f0_method="fcpe",
        block_ms=160,
        extra_context_ms=240,
        vocoder_context_ms=80,
        crossfade_ms=30,
        sola_search_ms=10,
        noise_gate_db=-48.0,
        rms_mix_rate=0.25,
    )
    rt = RVCRuntime(args.rvc_model_dir, rvc_cfg, rt_cfg)
    warm_ms = rt.warm_voice(pack)
    init_ms = (time.perf_counter() - t_init0) * 1000.0
    rss_after_load = get_process_rss_mb()

    # B1: Streaming latency sweep across block_ms x f0_method
    sweep_results: list[dict[str, Any]] = []
    sr_in = 16000
    f0_methods = ["fcpe", "rmvpe", "dsp"]
    block_sizes = [80, 120, 160, 200]

    for f0_method in f0_methods:
        rt.set_f0_method(f0_method)
        for blk_ms in block_sizes:
            cfg_b = rvc_cfg.model_copy(deep=True)
            cfg_b.f0_method = f0_method  # type: ignore[assignment]
            cfg_b.block_ms = blk_ms
            engine = RVCVCEngine(runtime=rt, cfg=cfg_b)
            engine.set_voice(pack, warm=False)

            n_blocks = 12
            blk_n = int(round(blk_ms * sr_in / 1000.0))
            t = np.arange(blk_n * n_blocks, dtype=np.float32) / sr_in
            sig = (
                0.24 * np.sin(2.0 * np.pi * 195.0 * t)
                + 0.12 * np.sin(2.0 * np.pi * 390.0 * t)
                + 0.06 * np.sin(2.0 * np.pi * 585.0 * t)
            ).astype(np.float32)

            comp_list: list[float] = []
            cv_list: list[float] = []
            f0_list: list[float] = []
            gen_list: list[float] = []
            lat_list: list[float] = []
            for idx in range(n_blocks):
                blk = sig[idx * blk_n : (idx + 1) * blk_n]
                for ev in engine.process_audio(blk, sr_in):
                    if idx >= 2:  # skip 2 warmup blocks
                        st = engine.stats()
                        comp_list.append(ev.prefill_ms)
                        cv_list.append(st["last_contentvec_ms"])
                        f0_list.append(st["last_f0_ms"])
                        gen_list.append(st["last_generator_ms"])
                        lat_list.append(ev.ttfa_ms)

            avg_comp = float(np.mean(comp_list))
            p95_comp = float(np.percentile(comp_list, 95))
            rtf = avg_comp / float(blk_ms)
            sweep_results.append(
                {
                    "f0_method": rt.f0_method,
                    "block_ms": blk_ms,
                    "extra_context_ms": cfg_b.extra_context_ms,
                    "vocoder_context_ms": cfg_b.vocoder_context_ms,
                    "avg_compute_ms": round(avg_comp, 2),
                    "p95_compute_ms": round(p95_comp, 2),
                    "avg_contentvec_ms": round(float(np.mean(cv_list)), 2),
                    "avg_f0_ms": round(float(np.mean(f0_list)), 2),
                    "avg_netg_ms": round(float(np.mean(gen_list)), 2),
                    "rtf": round(rtf, 3),
                    "realtime_capable": rtf < 1.0,
                    "est_e2e_latency_ms": round(float(np.mean(lat_list)), 1),
                }
            )

    # B2: Noise-gate silence-skip benchmark
    rt.set_f0_method("fcpe")
    ng_engine = RVCVCEngine(runtime=rt, cfg=rvc_cfg)
    ng_engine.set_voice(pack, warm=False)
    sil_blk = np.zeros(int(0.16 * sr_in), dtype=np.float32)
    t_ng0 = time.perf_counter()
    gated_out = []
    for _ in range(10):
        for ev in ng_engine.process_audio(sil_blk, sr_in):
            gated_out.append(ev.audio)
    ng_avg_ms = ((time.perf_counter() - t_ng0) * 1000.0) / 10.0
    ng_stats = ng_engine.stats()
    noise_gate_bench = {
        "blocks_tested": 10,
        "blocks_gated": ng_stats["blocks_gated"],
        "avg_gated_block_ms": round(ng_avg_ms, 3),
        "output_rms_dbfs": _audio_stats(np.concatenate(gated_out), ng_engine.output_sample_rate)["rms_dbfs"],
    }

    # B3: Real-speech conversion quality, timbre similarity & SOLA continuity audit
    asr = create_asr(ASRConfig(backend="sherpa", language="auto", num_threads=args.threads), args.asr_dir)
    f0_eval = create_f0_estimator(
        args.rvc_model_dir,
        method="fcpe",
        provider="cpu",
        threads=args.threads,
        use_global_thread_pool=True,
    )

    ref_vec: np.ndarray | None = None
    ref_f0_med = 244.7
    if args.vivi_ref_wav and Path(args.vivi_ref_wav).is_file():
        rw, rsr = load_audio(args.vivi_ref_wav)
        r16 = resample_audio(rw, rsr, 16000)
        ref_vec = _log_mel_timbre_vector(r16)
        ref_f0_med = _f0_summary(r16, f0_eval)["median_hz"]

    test_cases = [
        ("zh_male_to_vivi", Path("/tmp/a8vc_build_cache/raw_voices/edge0_zh_02.mp3"), +12.0),
        ("zh_female_to_vivi", Path("/tmp/a8vc_build_cache/raw_voices/edge0_zh_06.mp3"), 0.0),
        ("zh_high_female_to_vivi", Path("/tmp/a8vc_build_cache/raw_voices/edge0_zh_04.mp3"), -3.0),
        ("en_male_to_vivi", Path("/tmp/a8vc_build_cache/raw_voices/vz_peter_yearsley.wav"), +12.0),
    ]

    out_wav_dir = Path(args.save_audio_dir) if args.save_audio_dir else None
    if out_wav_dir is not None:
        out_wav_dir.mkdir(parents=True, exist_ok=True)

    conversion_audits: list[dict[str, Any]] = []
    for case_id, wav_path, pitch in test_cases:
        if not wav_path.is_file():
            continue
        src_wav, src_sr = load_audio(wav_path)
        src_16k = resample_audio(src_wav, src_sr, 16000)
        src_dur = src_16k.size / 16000.0
        src_f0 = _f0_summary(src_16k, f0_eval)
        src_asr = asr.transcribe(src_16k, 16000)
        src_sim = _cosine_sim(_log_mel_timbre_vector(src_16k), ref_vec) if ref_vec is not None else None

        # Offline conversion
        off_res = rt.convert_audio_offline(src_wav, src_sr, pack, f0_up_key=pitch, rms_mix_rate=0.25)
        off_16k = resample_audio(off_res.audio, off_res.sample_rate, 16000)
        off_f0 = _f0_summary(off_16k, f0_eval)
        off_asr = asr.transcribe(off_16k, 16000)
        off_sim = _cosine_sim(_log_mel_timbre_vector(off_16k), ref_vec) if ref_vec is not None else None

        # Streaming SOLA conversion (block=160ms, fcpe)
        stream_cfg = rvc_cfg.model_copy(deep=True)
        stream_cfg.f0_up_key = pitch
        s_eng = RVCVCEngine(runtime=rt, cfg=stream_cfg)
        s_eng.set_voice(pack, warm=False)
        blk_n = int(0.16 * 16000)
        t_st0 = time.perf_counter()
        s_blocks: list[np.ndarray] = []
        for pos in range(0, src_16k.size, blk_n):
            for ev in s_eng.process_audio(src_16k[pos : pos + blk_n], 16000):
                s_blocks.append(ev.audio)
        for ev in s_eng.flush():
            s_blocks.append(ev.audio)
        stream_tot_ms = (time.perf_counter() - t_st0) * 1000.0
        s_audio = np.concatenate(s_blocks) if s_blocks else np.zeros(0, dtype=np.float32)
        s_16k = resample_audio(s_audio, s_eng.output_sample_rate, 16000)
        s_asr = asr.transcribe(s_16k, 16000)
        s_f0 = _f0_summary(s_16k, f0_eval)
        s_sim = _cosine_sim(_log_mel_timbre_vector(s_16k), ref_vec) if ref_vec is not None else None

        # Measure SOLA seam smoothness (boundary |delta| vs median intra-block |delta|)
        seam_jumps: list[float] = []
        for a, b in zip(s_blocks[:-1], s_blocks[1:], strict=True):
            if a.size > 0 and b.size > 0:
                seam_jumps.append(float(abs(b[0] - a[-1])))
        intra_diffs = np.abs(np.diff(s_audio)) if s_audio.size > 2 else np.zeros(1)
        p95_intra = float(np.percentile(intra_diffs, 95)) + 1e-6
        mean_seam = float(np.mean(seam_jumps)) if seam_jumps else 0.0
        max_seam = float(np.max(seam_jumps)) if seam_jumps else 0.0

        if out_wav_dir is not None:
            save_wav(out_wav_dir / f"rvc_{pack.voice_id}_{case_id}_offline.wav", off_res.audio, off_res.sample_rate)
            save_wav(out_wav_dir / f"rvc_{pack.voice_id}_{case_id}_stream.wav", s_audio, s_eng.output_sample_rate)

        conversion_audits.append(
            {
                "case_id": case_id,
                "pitch_shift_st": pitch,
                "source_dur_sec": round(src_dur, 2),
                "source_f0_hz": src_f0["median_hz"],
                "offline_f0_hz": off_f0["median_hz"],
                "streaming_f0_hz": s_f0["median_hz"],
                "vivi_ref_f0_hz": ref_f0_med,
                "offline_total_ms": round(off_res.total_ms, 1),
                "offline_rtf": round((off_res.total_ms / 1000.0) / max(src_dur, 1e-6), 3),
                "offline_breakdown_ms": {
                    "contentvec": round(off_res.contentvec_ms, 1),
                    "f0": round(off_res.f0_ms, 1),
                    "netg": round(off_res.generator_ms, 1),
                },
                "streaming_total_ms": round(stream_tot_ms, 1),
                "streaming_rtf": round((stream_tot_ms / 1000.0) / max(src_dur, 1e-6), 3),
                "asr_retention_offline": _lcs_accuracy(src_asr, off_asr),
                "asr_retention_streaming": _lcs_accuracy(src_asr, s_asr),
                "source_asr": src_asr,
                "offline_asr": off_asr,
                "streaming_asr": s_asr,
                "timbre_sim_before": src_sim,
                "timbre_sim_after_offline": off_sim,
                "timbre_sim_after_streaming": s_sim,
                "timbre_sim_delta_offline": round(off_sim - src_sim, 4) if (off_sim is not None and src_sim is not None) else None,
                "sola_mean_seam_jump": round(mean_seam, 5),
                "sola_max_seam_jump": round(max_seam, 5),
                "sola_seam_to_p95_intra_ratio": round(mean_seam / p95_intra, 3),
                "offline_audio": _audio_stats(off_res.audio, off_res.sample_rate),
                "streaming_audio": _audio_stats(s_audio, s_eng.output_sample_rate),
            }
        )

    # B4: HTTP API /api/rvc/convert benchmark in RVC edition
    http_api: dict[str, Any] = {}
    sample_clip = Path("/tmp/a8vc_build_cache/raw_voices/edge0_zh_06.mp3")
    if sample_clip.is_file():
        cfg = AppConfig()
        cfg.app.edition = "rvc"
        cfg.engine.mode = "rvc"
        cfg.paths.rvc_voices_dir = rvc_voice_path.parent
        cfg.paths.rvc_model_dir = Path(args.rvc_model_dir)
        state = ServerState(cfg, rvc_library=store, rvc_runtime=rt)
        app = create_app(cfg, state=state)
        client = TestClient(app)

        t_h0 = time.perf_counter()
        resp = client.post(
            "/api/rvc/convert",
            files={"audio": (sample_clip.name, sample_clip.read_bytes(), "audio/mpeg")},
            data={"voice_id": pack.voice_id, "f0_up_key": "0", "rms_mix_rate": "0.25", "f0_method": "fcpe"},
        )
        http_ms = (time.perf_counter() - t_h0) * 1000.0
        assert resp.status_code == 200, resp.text
        http_api = {
            "rvc_convert_status": resp.status_code,
            "rvc_convert_bytes": len(resp.content),
            "rvc_convert_valid_riff": resp.content[:4] == b"RIFF",
            "rvc_convert_total_ms": round(http_ms, 1),
            "header_total_ms": resp.headers.get("X-Total-Ms"),
            "header_cv_ms": resp.headers.get("X-ContentVec-Ms"),
            "header_f0_ms": resp.headers.get("X-F0-Ms"),
            "header_netg_ms": resp.headers.get("X-Generator-Ms"),
        }
        state.close()

    rss_peak = get_process_rss_mb()
    rt.close()

    return {
        "edition": "rvc",
        "voice_id": pack.voice_id,
        "voice_name": pack.metadata.name,
        "voice_onnx_mb": round(rvc_voice_path.stat().st_size / (1024 * 1024), 2),
        "sample_rate": pack.metadata.sample_rate,
        "provider": rt.info()["contentvec_provider"],
        "model_load_and_warm_ms": round(init_ms, 1),
        "voice_warm_ms": round(warm_ms, 1),
        "rss_after_load_mb": round(rss_after_load, 1),
        "rss_peak_mb": round(rss_peak, 1),
        "streaming_sweep": sweep_results,
        "noise_gate": noise_gate_bench,
        "conversion_audits": conversion_audits,
        "http_api": http_api,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Audio8-Speech + Audio8-RVC Doubao Vivi benchmark suite.")
    parser.add_argument("--part", choices=["all", "speech", "rvc"], default="all")
    parser.add_argument("--audio8-dir", type=Path, default=Path("/tmp/a8vc_build_cache/audio8"))
    parser.add_argument(
        "--asr-dir",
        type=Path,
        default=Path("/tmp/a8vc_build_cache/asr/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"),
    )
    parser.add_argument("--vad-path", type=Path, default=Path("/tmp/a8vc_build_cache/silero_vad.onnx"))
    parser.add_argument("--rvc-model-dir", type=Path, default=REPO_ROOT / "models" / "rvc_dev")
    parser.add_argument("--speech-voice", default="doubao_vivi")
    parser.add_argument("--rvc-voice", type=Path, default=REPO_ROOT / "voices" / "rvc" / "doubao_vivi.onnx")
    parser.add_argument("--vivi-ref-wav", type=Path, default=Path("/tmp/a8vc_vivi_work/raw/vivi_uranus_official.wav"))
    parser.add_argument("--provider", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save-audio-dir", default="")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.part == "speech":
        print(json.dumps(run_speech_benchmarks(args), ensure_ascii=False))
        return 0
    if args.part == "rvc":
        print(json.dumps(run_rvc_benchmarks(args), ensure_ascii=False))
        return 0

    # Run Part A and Part B in clean separate subprocesses for exact per-edition RSS & ORT pool isolation
    import onnxruntime as ort

    common = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--audio8-dir",
        str(args.audio8_dir),
        "--asr-dir",
        str(args.asr_dir),
        "--vad-path",
        str(args.vad_path),
        "--rvc-model-dir",
        str(args.rvc_model_dir),
        "--speech-voice",
        args.speech_voice,
        "--rvc-voice",
        str(args.rvc_voice),
        "--vivi-ref-wav",
        str(args.vivi_ref_wav),
        "--provider",
        args.provider,
        "--threads",
        str(args.threads),
    ]
    if args.save_audio_dir:
        common += ["--save-audio-dir", args.save_audio_dir]

    print("[bench] Running Part A: Audio8-Speech (doubao_vivi.a8voice)...", flush=True)
    p_speech = subprocess.run(common + ["--part", "speech"], capture_output=True, text=True, check=False)
    if p_speech.returncode != 0:
        print(p_speech.stderr, file=sys.stderr)
        raise SystemExit(f"Speech benchmark failed (rc={p_speech.returncode})")
    speech_data = json.loads(p_speech.stdout.strip().splitlines()[-1])
    print("[bench] Part A complete.", flush=True)

    print("[bench] Running Part B: Audio8-RVC (doubao_vivi.onnx)...", flush=True)
    p_rvc = subprocess.run(common + ["--part", "rvc"], capture_output=True, text=True, check=False)
    if p_rvc.returncode != 0:
        print(p_rvc.stderr, file=sys.stderr)
        raise SystemExit(f"RVC benchmark failed (rc={p_rvc.returncode})")
    rvc_data = json.loads(p_rvc.stdout.strip().splitlines()[-1])
    print("[bench] Part B complete.", flush=True)

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "environment": {
            "os": f"{platform.system()} {platform.release()}",
            "cpu": _cpu_model_name(),
            "cpu_cores": os.cpu_count(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "ort_providers": list(ort.get_available_providers()),
            "benchmark_provider": args.provider,
            "benchmark_threads": args.threads,
        },
        "speech": speech_data,
        "rvc": rvc_data,
    }

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[bench] Saved JSON report -> {args.output_json}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
