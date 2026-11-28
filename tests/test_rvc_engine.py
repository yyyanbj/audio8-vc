"""Unit tests for pure-ONNX RVC v2 voice store, runtime, streaming engine, and worker."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from a8vc.config import RuntimeConfig, RVCConfig
from a8vc.engine.base import VCOutputEvent
from a8vc.engine.rvc import RVCVCEngine, StreamingRVCWorker
from a8vc.rvc.runtime import RVCRuntime
from a8vc.rvc.voices import RVCVoiceMetadata, RVCVoicePack, RVCVoiceStore, sanitize_rvc_voice_id


class _MockContentVec:
    active_provider = "CPUExecutionProvider"

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, audio_16k: np.ndarray) -> np.ndarray:
        self.calls += 1
        n_frames = max(1, int(audio_16k.size // 320))
        return np.ones((1, n_frames, 768), dtype=np.float32) * 0.1

    def close(self) -> None:
        pass


class _MockF0:
    name = "mock"
    active_provider = "CPUExecutionProvider"

    def __init__(self, f0_hz: float = 200.0) -> None:
        self.f0_hz = f0_hz
        self.calls = 0

    def extract(
        self,
        audio_16k: np.ndarray,
        *,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        threshold: float = 0.03,
    ) -> np.ndarray:
        self.calls += 1
        n_frames = max(1, int(audio_16k.size // 160))
        return np.full(n_frames, self.f0_hz, dtype=np.float32)

    def close(self) -> None:
        pass


class _MockGenerator:
    active_provider = "CPUExecutionProvider"
    version = "v2"
    feature_dim = 768
    has_f0 = True

    def __init__(self, sample_rate: int = 40000) -> None:
        self.sample_rate = sample_rate
        self.samples_per_frame = sample_rate // 100
        self.last_frames = 0
        self.last_pitchf_mean = 0.0
        self.calls = 0

    def synthesize(
        self,
        phone: np.ndarray,
        pitch: np.ndarray | None = None,
        pitchf: np.ndarray | None = None,
        *,
        speaker_id: int | None = None,
        noise_scale: float = 0.66666,
        seed: int | None = None,
    ) -> np.ndarray:
        self.calls += 1
        t = int(phone.shape[1])
        self.last_frames = t
        freq = 220.0
        if pitchf is not None and pitchf.size > 0:
            self.last_pitchf_mean = float(np.mean(pitchf))
            if self.last_pitchf_mean > 0:
                freq = self.last_pitchf_mean
        n_samples = t * self.samples_per_frame
        idx = np.arange(n_samples, dtype=np.float32) / float(self.sample_rate)
        return (0.25 * np.sin(2.0 * np.pi * freq * idx)).astype(np.float32)

    def close(self) -> None:
        pass


def _make_mock_runtime(
    tmp_path: Path, sample_rate: int = 40000
) -> tuple[RVCRuntime, _MockGenerator, RVCVoicePack]:
    voice_path = tmp_path / "demo_voice.onnx"
    voice_path.write_bytes(b"fake-onnx-" * 16)
    voice_pack = RVCVoicePack(
        voice_id="demo_voice",
        model_path=voice_path,
        metadata=RVCVoiceMetadata(
            voice_id="demo_voice",
            name="Demo Voice",
            sample_rate=sample_rate,
        ),
    )
    rt = RVCRuntime(
        rvc_model_dir=tmp_path,
        rvc_cfg=RVCConfig(f0_method="dsp", parallel_encoders=True),
        runtime_cfg=RuntimeConfig(provider="cpu"),
        contentvec=_MockContentVec(),  # type: ignore[arg-type]
        f0_estimator=_MockF0(200.0),  # type: ignore[arg-type]
    )
    gen = _MockGenerator(sample_rate=sample_rate)
    rt._voice_cache[str(voice_path.resolve())] = gen  # type: ignore[assignment]
    return rt, gen, voice_pack


def test_rvc_voice_store_sanitize_and_crud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert sanitize_rvc_voice_id("My Voice (v2)!") == "My_Voice_v2"
    assert sanitize_rvc_voice_id("   ") == "rvc_voice"

    store = RVCVoiceStore(tmp_path / "rvc_voices")
    assert store.list_voices() == []

    # Monkeypatch RVCGeneratorOnnx so import validation works offline without a 100 MB .onnx
    import a8vc.rvc.generator as gen_mod

    class _ProbeGen:
        sample_rate = 40000
        version = "v2"
        has_f0 = True

        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(gen_mod, "RVCGeneratorOnnx", _ProbeGen)

    src_onnx = tmp_path / "src_model.onnx"
    src_onnx.write_bytes(b"mock-onnx-payload-" * 16)

    pack = store.import_onnx_file(
        src_onnx,
        voice_id="test_anime",
        name="Anime Girl",
        default_f0_up_key=6.0,
        description="Unit test voice",
    )
    assert pack.voice_id == "test_anime"
    assert pack.metadata.sample_rate == 40000
    assert pack.metadata.default_f0_up_key == 6.0
    assert (store.root / "test_anime.onnx").is_file()
    assert (store.root / "test_anime.json").is_file()

    listed = store.list_voices()
    assert len(listed) == 1
    assert listed[0]["voice_id"] == "test_anime"
    assert listed[0]["name"] == "Anime Girl"

    loaded = store.load("test_anime")
    assert loaded.model_path.name == "test_anime.onnx"

    assert store.delete("test_anime") is True
    assert store.list_voices() == []
    assert store.delete("test_anime") is False


def test_rvc_runtime_skip_head_and_pitch_shift(tmp_path: Path) -> None:
    rt, gen, voice_pack = _make_mock_runtime(tmp_path, sample_rate=40000)
    try:
        # 500 ms input at 16 kHz = 8000 samples (50 frames at 100 fps)
        wav = (
            0.3 * np.sin(2.0 * np.pi * 200.0 * np.arange(8000, dtype=np.float32) / 16000.0)
        ).astype(np.float32)
        res = rt.convert_window(
            wav,
            voice_pack,
            f0_up_key=12.0,  # +1 octave -> 400 Hz
            keep_tail_frames=16,
            vocoder_context_frames=10,
        )
        assert res.sample_rate == 40000
        # Generator should ONLY have decoded 10 + 16 = 26 frames (not all 50!)
        assert gen.last_frames == 26
        assert res.n_frames_synth == 26
        assert res.n_frames_total == 50
        assert abs(gen.last_pitchf_mean - 400.0) < 1.0
        # Returned audio is trimmed to the requested 16 tail frames * 400 samples/frame = 6400 samples
        assert res.audio.shape == (16 * 400,)
        assert res.total_ms >= 0.0
    finally:
        rt.close()


def test_rvc_vc_engine_streaming_noise_gate_and_hot_params(tmp_path: Path) -> None:
    rt, gen, voice_pack = _make_mock_runtime(tmp_path, sample_rate=40000)
    cfg = RVCConfig(
        block_ms=100,
        extra_context_ms=200,
        crossfade_ms=20,
        sola_search_ms=10,
        noise_gate_db=-40.0,
        f0_up_key=0.0,
    )
    engine = RVCVCEngine(runtime=rt, cfg=cfg)
    engine.set_voice(voice_pack, warm=False)
    try:
        # 1. Feed pure silence (200 ms @ 16 kHz) -> noise gate skips neural generator!
        silence = np.zeros(3200, dtype=np.float32)
        sil_events = list(engine.process_audio(silence, sample_rate=16000))
        assert len(sil_events) == 2
        assert gen.calls == 0
        for ev in sil_events:
            assert ev.audio.shape == (4000,)
            assert float(np.max(np.abs(ev.audio))) == 0.0

        # 2. Hot-update pitch to +12 semitones and feed loud tone (200 ms @ 16 kHz)
        engine.update_params(f0_up_key=12.0, noise_gate_db=-55.0)
        t = np.arange(3200, dtype=np.float32) / 16000.0
        tone = (0.4 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
        voice_events = list(engine.process_audio(tone, sample_rate=16000))
        assert len(voice_events) == 2
        assert gen.calls == 2
        assert abs(gen.last_pitchf_mean - 400.0) < 1.0
        for ev in voice_events:
            assert ev.sample_rate == 40000
            assert ev.audio.shape == (4000,)
            assert float(np.max(np.abs(ev.audio))) > 0.05

        stats = engine.stats()
        assert stats["blocks_processed"] == 4
        assert stats["blocks_gated"] == 2
        assert stats["params"]["f0_up_key"] == 12.0
    finally:
        rt.close()


def test_streaming_rvc_worker_nonblocking(tmp_path: Path) -> None:
    rt, _, voice_pack = _make_mock_runtime(tmp_path, sample_rate=40000)
    cfg = RVCConfig(block_ms=100, extra_context_ms=160, noise_gate_db=-60.0)
    engine = RVCVCEngine(runtime=rt, cfg=cfg)
    engine.set_voice(voice_pack, warm=False)

    received: list[VCOutputEvent] = []
    errors: list[Exception] = []
    done = threading.Event()

    def _on_event(ev: VCOutputEvent) -> None:
        received.append(ev)
        if len(received) >= 2:
            done.set()

    worker = StreamingRVCWorker(engine, _on_event, on_error=errors.append)
    worker.start()
    try:
        t = np.arange(3200, dtype=np.float32) / 16000.0
        tone = (0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
        worker.submit_audio(tone, sample_rate=16000)
        assert done.wait(timeout=3.0)
        assert len(received) >= 2
        assert errors == []
    finally:
        worker.stop()
        rt.close()
