"""Comprehensive tests for dual editions: Audio8-Speech (TTS + ASR->TTS) and Audio8-RVC (real-time VC)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from a8vc import paths
from a8vc.asr.sherpa import MockASR
from a8vc.audio.device import AudioPlaybackQueue
from a8vc.audio.io import encode_wav_bytes, float32_to_pcm16
from a8vc.cli import main_rvc, main_speech
from a8vc.config import AppConfig, RuntimeConfig, RVCConfig, load_config
from a8vc.edition import EDITIONS, normalize_edition
from a8vc.runtime.audio8_onnx import StreamAudioChunk
from a8vc.rvc.runtime import RVCRuntime
from a8vc.rvc.voices import RVCVoiceMetadata, RVCVoiceStore
from a8vc.selfcheck import run_self_check
from a8vc.server.app import ServerState, create_app
from a8vc.voices.format import VoicePack, build_voice_pack
from a8vc.voices.store import VoiceLibrary


class _StubSpeechSynth:
    def __init__(self, sample_rate: int = 44100) -> None:
        self._sr = sample_rate
        self.active_provider = "CPUExecutionProvider"
        self.provider_warning = None
        self.provider_note = None
        self.session_providers = {"slow_ar": "CPUExecutionProvider"}

    @property
    def sample_rate(self) -> int:
        return self._sr

    def warm_voice(self, voice: VoicePack) -> float:
        return 1.0

    def stream_audio(
        self,
        text: str,
        voice: VoicePack,
        *,
        cancel_event: threading.Event | None = None,
        **_kwargs: Any,
    ) -> Iterator[StreamAudioChunk]:
        t = np.linspace(0.0, 0.1, int(self._sr * 0.1), endpoint=False, dtype=np.float32)
        wave = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        if cancel_event is not None and cancel_event.is_set():
            return
        yield StreamAudioChunk(
            audio=wave,
            sample_rate=self._sr,
            frames_generated=4,
            ttfa_ms=15.0,
            prefill_ms=3.0,
            cache_hit=True,
            is_final=True,
        )

    def cache_stats(self) -> dict[str, Any]:
        return {"entries": 1, "max_entries": 4, "hits": 2, "misses": 1, "memory_mb": 10.5}

    def close(self) -> None:
        return None


class _FakeLocalOutput:
    """In-memory replacement for `LocalAudioOutput`."""

    instances: list[_FakeLocalOutput] = []

    def __init__(
        self,
        output_sample_rate: int = 44100,
        output_device: str | int | None = None,
        max_seconds: float = 30.0,
    ) -> None:
        self.output_sample_rate = output_sample_rate
        self.output_device = output_device
        self.active_output_sample_rate = output_sample_rate
        self.playback = AudioPlaybackQueue(max_seconds=max_seconds, sample_rate=output_sample_rate)
        self.pushed_samples = 0
        orig_push = self.playback.push

        def _counting_push(audio: np.ndarray, source_sr: int | None = None) -> None:
            self.pushed_samples += int(np.asarray(audio).size)
            orig_push(audio, source_sr=source_sr)

        self.playback.push = _counting_push  # type: ignore[method-assign]
        self.started = False
        self.stopped = False
        self._out_stream = None
        _FakeLocalOutput.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True
        self.playback.clear()


class _FakeLocalBridge:
    """In-memory replacement for `LocalAudioBridge` to test shared output with TTS."""

    instances: list[_FakeLocalBridge] = []

    def __init__(
        self,
        on_input_chunk: Any,
        input_sample_rate: int = 16000,
        output_sample_rate: int = 44100,
        input_block_ms: int = 16,
        input_device: str | int | None = None,
        output_device: str | int | None = None,
    ) -> None:
        self.on_input_chunk = on_input_chunk
        self.active_input_sample_rate = input_sample_rate
        self.active_output_sample_rate = output_sample_rate
        self.input_device = input_device
        self.output_device = output_device
        self.playback = AudioPlaybackQueue(sample_rate=output_sample_rate)
        self.started = False
        self.stopped = False
        _FakeLocalBridge.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True
        self.playback.clear()


class _FakeContentVec:
    active_provider = "CPUExecutionProvider"

    def encode(self, audio_16k: np.ndarray) -> np.ndarray:
        return np.zeros((1, max(1, audio_16k.size // 320), 768), dtype=np.float32)

    def close(self) -> None:
        pass


class _FakeF0:
    name = "dsp"
    active_provider = "CPUExecutionProvider"

    def extract(self, audio_16k: np.ndarray, **_kw: Any) -> np.ndarray:
        return np.full(max(1, audio_16k.size // 160), 220.0, dtype=np.float32)

    def close(self) -> None:
        pass


class _FakeGen:
    active_provider = "CPUExecutionProvider"
    version = "v2"
    feature_dim = 768
    has_f0 = True
    sample_rate = 40000
    samples_per_frame = 400

    def synthesize(self, phone: np.ndarray, *_args: Any, **_kw: Any) -> np.ndarray:
        n = int(phone.shape[1]) * self.samples_per_frame
        t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
        return (0.2 * np.sin(2.0 * np.pi * 240.0 * t)).astype(np.float32)

    def close(self) -> None:
        pass


def test_edition_specs_and_side_by_side_config_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert normalize_edition("speech") == "speech"
    assert normalize_edition("tts") == "speech"
    assert normalize_edition("ai-voice") == "speech"
    assert normalize_edition("rvc") == "rvc"
    assert normalize_edition("realtime-vc") == "rvc"
    assert normalize_edition("full") == "full"
    with pytest.raises(ValueError, match="Unsupported edition"):
        normalize_edition("unknown_edition")

    # Side-by-side uniqueness
    speech = EDITIONS["speech"]
    rvc = EDITIONS["rvc"]
    assert speech.app_name != rvc.app_name
    assert speech.exe_name != rvc.exe_name
    assert speech.cli_name != rvc.cli_name
    assert speech.inno_app_id != rvc.inno_app_id
    assert speech.app_user_model_id != rvc.app_user_model_id
    assert speech.default_port != rvc.default_port
    assert speech.enable_speech and not speech.enable_rvc
    assert rvc.enable_rvc and not rvc.enable_speech

    # Distinct Windows user data dirs for side-by-side desktop installation
    local_app = tmp_path / "LocalAppData"
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(local_app))
    monkeypatch.delenv("A8VC_DATA_DIR", raising=False)
    monkeypatch.delenv("A8VC_PORTABLE", raising=False)
    assert paths.get_user_data_dir(edition="speech") == local_app / "Audio8-Speech"
    assert paths.get_user_data_dir(edition="rvc") == local_app / "Audio8-RVC"

    # Config defaults adjust automatically per edition
    monkeypatch.setenv("A8VC_DATA_DIR", str(tmp_path / "data_speech"))
    cfg_speech = load_config(edition="speech")
    assert cfg_speech.app.edition == "speech"
    assert cfg_speech.engine.mode == "cascaded"
    assert cfg_speech.server.port == 8025

    monkeypatch.setenv("A8VC_DATA_DIR", str(tmp_path / "data_rvc"))
    cfg_rvc = load_config(edition="rvc")
    assert cfg_rvc.app.edition == "rvc"
    assert cfg_rvc.engine.mode == "rvc"
    assert cfg_rvc.server.port == 8026


def test_speech_edition_tts_wav_local_output_and_rvc_isolation(tmp_path: Path) -> None:
    _FakeLocalOutput.instances.clear()
    _FakeLocalBridge.instances.clear()

    lib = VoiceLibrary(tmp_path / "voices")
    pack = build_voice_pack(
        voice_id="narrator",
        codes=np.zeros((10, 12), dtype=np.int64),
        reference_text="Hello world.",
        name="Narrator",
        language="en",
    )
    lib.save(pack)

    cfg = AppConfig()
    cfg.app.edition = "speech"
    cfg.engine.mode = "cascaded"
    cfg.paths.voices_dir = lib.root
    cfg.vad.backend = "energy"

    state = ServerState(
        cfg,
        library=lib,
        synthesizer=_StubSpeechSynth(),
        asr=MockASR("语音识别结果"),
        desktop_mode=True,
        bridge_factory=_FakeLocalBridge,
        output_factory=_FakeLocalOutput,
    )
    app = create_app(cfg, state=state, desktop_mode=True)

    with TestClient(app) as client:
        # 1. Dedicated Speech UI & health capabilities
        html = client.get("/")
        assert html.status_code == 200
        assert "Audio8-Speech" in html.text
        assert "btn-tts-speak" in html.text
        assert "btn-tts-wav" in html.text
        assert "vc-rvc-voice" not in html.text

        health = client.get("/api/health").json()
        assert health["edition"] == "speech"
        assert health["capabilities"] == {"tts": True, "asr_tts": True, "rvc": False}
        assert "rvc_config" not in health

        # 2. RVC endpoints are completely disabled in Speech edition
        assert client.get("/api/rvc/voices").status_code == 404
        assert client.post("/api/live/rvc-params", json={"f0_up_key": 2}).status_code == 404
        bad_live = client.post(
            "/api/live/start",
            json={"voice_id": "narrator", "engine_mode": "rvc"},
        )
        assert bad_live.status_code == 400
        with client.websocket_connect("/ws/vc?mode=rvc") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"

        # 3. Direct WAV export endpoint (/api/tts/wav)
        r_wav = client.post("/api/tts/wav", json={"voice_id": "narrator", "text": "Hello WAV"})
        assert r_wav.status_code == 200
        assert r_wav.headers["content-type"].startswith("audio/wav")
        assert r_wav.headers["X-Sample-Rate"] == "44100"
        audio_arr, sr = sf.read(io.BytesIO(r_wav.content), dtype="float32")
        assert sr == 44100
        assert audio_arr.size == 4410

        # 4. Direct TTS -> standalone local soundcard / VB-Cable output (/api/tts/speak)
        r_spk = client.post(
            "/api/tts/speak",
            json={"voice_id": "narrator", "text": "Speak to virtual mic", "output_device": "5"},
        )
        assert r_spk.status_code == 200
        for _ in range(40):
            st = client.get("/api/tts/speak/status").json()
            if not st["speaking"]:
                break
            time.sleep(0.02)
        assert len(_FakeLocalOutput.instances) == 1
        assert _FakeLocalOutput.instances[0].output_device == 5
        assert _FakeLocalOutput.instances[0].pushed_samples == 4410
        assert _FakeLocalOutput.instances[0].stopped is True

        # 5. TTS shares active ASR->TTS local output bridge when targeting the SAME output device
        r_live = client.post(
            "/api/live/start",
            json={"voice_id": "narrator", "input_device": "1", "output_device": "5"},
        )
        assert r_live.status_code == 200
        bridge = _FakeLocalBridge.instances[0]
        r_spk2 = client.post(
            "/api/tts/speak",
            json={"voice_id": "narrator", "text": "Shared virtual mic", "output_device": "5"},
        )
        assert r_spk2.status_code == 200
        for _ in range(40):
            if bridge.playback.buffered_ms > 0:
                break
            time.sleep(0.02)
        assert bridge.playback.buffered_ms > 0
        # Did NOT open a second conflicting LocalAudioOutput stream
        assert len(_FakeLocalOutput.instances) == 1

        # 6. Stop TTS & stop live session
        assert client.post("/api/tts/speak/stop").status_code == 200
        assert client.post("/api/live/stop").status_code == 200


def test_rvc_edition_convert_ws_and_speech_isolation(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.app.edition = "rvc"
    cfg.engine.mode = "rvc"
    cfg.paths.voices_dir = tmp_path / "should_not_seed_a8voice"
    cfg.paths.rvc_voices_dir = tmp_path / "rvc_voices"
    cfg.paths.rvc_model_dir = tmp_path / "rvc_models"
    cfg.rvc.block_ms = 100
    cfg.rvc.extra_context_ms = 160
    cfg.rvc.noise_gate_db = -60.0

    store = RVCVoiceStore(cfg.paths.rvc_voices_dir)
    dummy_onnx = store.model_path_for("anime_rvc")
    dummy_onnx.write_bytes(b"fake-rvc-onnx-" * 8)
    store._write_metadata(RVCVoiceMetadata(voice_id="anime_rvc", name="Anime RVC"))

    mock_rt = RVCRuntime(
        rvc_model_dir=cfg.paths.rvc_model_dir,
        rvc_cfg=RVCConfig(f0_method="dsp"),
        runtime_cfg=RuntimeConfig(provider="cpu"),
        contentvec=_FakeContentVec(),  # type: ignore[arg-type]
        f0_estimator=_FakeF0(),  # type: ignore[arg-type]
    )
    mock_rt._voice_cache[str(dummy_onnx.resolve())] = _FakeGen()  # type: ignore[assignment]

    state = ServerState(cfg, rvc_library=store, rvc_runtime=mock_rt, desktop_mode=True)
    # RVC edition must NEVER seed .a8voice builtins
    assert state.library is None
    assert not (tmp_path / "should_not_seed_a8voice").exists()

    app = create_app(cfg, state=state, desktop_mode=True)
    with TestClient(app) as client:
        # 1. Dedicated RVC UI & capabilities
        html = client.get("/")
        assert html.status_code == 200
        assert "Audio8-RVC" in html.text
        assert "rvc-convert-form" in html.text
        assert "enroll-form" not in html.text

        health = client.get("/api/health").json()
        assert health["edition"] == "rvc"
        assert health["engine_mode"] == "rvc"
        assert health["capabilities"] == {"tts": False, "asr_tts": False, "rvc": True}
        assert "voice_count" not in health

        # 2. Speech endpoints are completely absent (404)
        assert client.get("/api/voices").status_code == 404
        assert client.get("/api/voices/builtins").status_code == 404
        assert client.post("/api/tts/stream", json={"voice_id": "x", "text": "hi"}).status_code == 404
        assert client.post("/api/tts/wav", json={"voice_id": "x", "text": "hi"}).status_code == 404
        assert client.post("/api/tts/speak", json={"voice_id": "x", "text": "hi"}).status_code == 404

        bad_live = client.post(
            "/api/live/start",
            json={"voice_id": "anime_rvc", "engine_mode": "cascaded"},
        )
        assert bad_live.status_code == 400
        with client.websocket_connect("/ws/vc?mode=cascaded") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"

        # 3. Offline file conversion endpoint (/api/rvc/convert) returns valid 40kHz WAV
        t = np.arange(8000, dtype=np.float32) / 16000.0
        src_wav = encode_wav_bytes((0.3 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32), 16000)
        r_conv = client.post(
            "/api/rvc/convert",
            files={"audio": ("input.wav", src_wav, "audio/wav")},
            data={"voice_id": "anime_rvc", "f0_up_key": "12", "rms_mix_rate": "0.25"},
        )
        assert r_conv.status_code == 200, r_conv.text
        assert r_conv.headers["X-Sample-Rate"] == "40000"
        conv_audio, conv_sr = sf.read(io.BytesIO(r_conv.content), dtype="float32")
        assert conv_sr == 40000
        assert conv_audio.size > 8000

        # 4. WebSocket /ws/vc defaults to RVC mode without needing ?mode=rvc
        with client.websocket_connect("/ws/vc") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["mode"] == "rvc"
            assert ready["edition"] == "rvc"

            ws.send_json({"type": "config", "voice_id": "anime_rvc", "input_sample_rate": 16000})
            changed = ws.receive_json()
            assert changed["type"] == "voice_changed"
            ws.send_bytes(float32_to_pcm16((0.3 * np.sin(2.0 * np.pi * 220.0 * t[:4000])).astype(np.float32)))
            ws.send_json({"type": "flush"})

            pcm_bytes = 0
            for _ in range(10):
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"]:
                    pcm_bytes += len(msg["bytes"])
                elif "text" in msg and msg["text"]:
                    ev = json.loads(msg["text"])
                    if ev.get("type") == "metrics":
                        break
            assert pcm_bytes > 0


def test_self_check_and_cli_entry_points_per_edition(capsys: pytest.CaptureFixture[str]) -> None:
    cfg_speech = AppConfig()
    cfg_speech.app.edition = "speech"
    rep_speech = run_self_check(cfg_speech)
    assert rep_speech["ok"] is True, rep_speech
    assert rep_speech["edition"] == "speech"

    cfg_rvc = AppConfig()
    cfg_rvc.app.edition = "rvc"
    cfg_rvc.engine.mode = "rvc"
    rep_rvc = run_self_check(cfg_rvc)
    assert rep_rvc["ok"] is True, rep_rvc
    assert rep_rvc["edition"] == "rvc"

    # CLI entry points
    assert main_speech(["info", "--json"]) == 0
    s_info = json.loads(capsys.readouterr().out)
    assert s_info["edition"] == "speech"
    assert s_info["app_name"] == "Audio8-Speech"

    assert main_rvc(["info", "--json"]) == 0
    r_info = json.loads(capsys.readouterr().out)
    assert r_info["edition"] == "rvc"
    assert r_info["app_name"] == "Audio8-RVC"

    # Cross-edition commands are cleanly rejected
    with pytest.raises(SystemExit):
        main_rvc(["voice", "list"])
    with pytest.raises(SystemExit):
        main_speech(["rvc", "list"])


def test_speech_edition_strict_python_import_isolation(tmp_path: Path) -> None:
    """Booting Audio8-Speech CLI/Desktop/Server/Self-Check must work with all RVC modules blocked."""
    code = f"""
import sys

FORBIDDEN = ("a8vc.rvc", "a8vc.engine.rvc")

class _BlockRVCFinder:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == p or fullname.startswith(p + ".") for p in FORBIDDEN):
            raise ModuleNotFoundError(f"Blocked RVC-only module in Speech test: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockRVCFinder())

from a8vc.cli import main_speech
from a8vc.config import AppConfig
from a8vc.desktop import _build_parser as _desk_parser
from a8vc.selfcheck import run_self_check
from a8vc.server.app import create_app

cfg = AppConfig()
cfg.app.edition = "speech"
cfg.engine.mode = "cascaded"
cfg.paths.voices_dir = {str(tmp_path / "voices")!r}
app = create_app(cfg)
_desk_parser(default_edition="speech")
rep = run_self_check(cfg)
assert rep["ok"] is True, rep
assert main_speech(["info", "--json"]) == 0

leaked = [m for m in FORBIDDEN if any(k == m or k.startswith(m + ".") for k in sys.modules)]
assert not leaked, f"Leaked RVC modules into Speech process: {{leaked}}"
print("SPEECH_IMPORT_ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "SPEECH_IMPORT_ISOLATION_OK" in proc.stdout


def test_rvc_edition_strict_python_import_isolation(tmp_path: Path) -> None:
    """Booting Audio8-RVC CLI/Desktop/Server/Self-Check must work with all speech modules blocked."""
    code = f"""
import sys

FORBIDDEN = (
    "sherpa_onnx",
    "sherpa_onnx_core",
    "tokenizers",
    "a8vc.asr",
    "a8vc.voices",
    "a8vc.audio.vad",
    "a8vc.runtime.audio8_onnx",
    "a8vc.engine.cascaded",
    "a8vc.engine.tts_output",
)

class _BlockSpeechFinder:
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == p or fullname.startswith(p + ".") for p in FORBIDDEN):
            raise ModuleNotFoundError(f"Blocked speech-only module in RVC test: {{fullname}}")
        return None

sys.meta_path.insert(0, _BlockSpeechFinder())

from a8vc.cli import main_rvc
from a8vc.config import AppConfig
from a8vc.desktop import _build_parser as _desk_parser
from a8vc.selfcheck import run_self_check
from a8vc.server.app import create_app

cfg = AppConfig()
cfg.app.edition = "rvc"
cfg.engine.mode = "rvc"
cfg.paths.rvc_voices_dir = {str(tmp_path / "rvc_voices")!r}
cfg.paths.rvc_model_dir = {str(tmp_path / "rvc_models")!r}
app = create_app(cfg)
_desk_parser(default_edition="rvc")
rep = run_self_check(cfg)
assert rep["ok"] is True, rep
assert main_rvc(["info", "--json"]) == 0

leaked = [m for m in FORBIDDEN if any(k == m or k.startswith(m + ".") for k in sys.modules)]
assert not leaked, f"Leaked speech modules into RVC process: {{leaked}}"
print("RVC_IMPORT_ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "RVC_IMPORT_ISOLATION_OK" in proc.stdout
