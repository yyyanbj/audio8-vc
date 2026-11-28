"""Integration tests for RVC v2 REST API, WebSocket /ws/vc?mode=rvc, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from a8vc.audio.io import float32_to_pcm16
from a8vc.cli import main as cli_main
from a8vc.config import AppConfig, RuntimeConfig, RVCConfig
from a8vc.rvc.runtime import RVCRuntime
from a8vc.rvc.voices import RVCVoiceStore
from a8vc.server.app import create_app


class _FakeContentVec:
    active_provider = "CPUExecutionProvider"

    def encode(self, audio_16k: np.ndarray) -> np.ndarray:
        return np.zeros((1, max(1, audio_16k.size // 320), 768), dtype=np.float32)

    def close(self) -> None:
        pass


class _FakeF0:
    name = "dsp"
    active_provider = "CPUExecutionProvider"

    def extract(
        self,
        audio_16k: np.ndarray,
        *,
        f0_min: float = 50.0,
        f0_max: float = 1100.0,
        threshold: float = 0.03,
    ) -> np.ndarray:
        return np.full(max(1, audio_16k.size // 160), 220.0, dtype=np.float32)

    def close(self) -> None:
        pass


class _FakeGen:
    active_provider = "CPUExecutionProvider"
    version = "v2"
    feature_dim = 768
    has_f0 = True

    def __init__(self, sr: int = 40000) -> None:
        self.sample_rate = sr
        self.samples_per_frame = sr // 100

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
        n = int(phone.shape[1]) * self.samples_per_frame
        idx = np.arange(n, dtype=np.float32) / float(self.sample_rate)
        return (0.2 * np.sin(2.0 * np.pi * 240.0 * idx)).astype(np.float32)

    def close(self) -> None:
        pass


def test_rvc_rest_endpoints_and_ws_streaming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    cfg = AppConfig()
    cfg.paths.voices_dir = str(tmp_path / "voices")
    cfg.paths.rvc_voices_dir = str(tmp_path / "voices" / "rvc")
    cfg.paths.rvc_model_dir = str(tmp_path / "models" / "rvc")
    cfg.rvc.block_ms = 100
    cfg.rvc.extra_context_ms = 160
    cfg.rvc.noise_gate_db = -60.0

    app = create_app(cfg)
    srv_state = app.state.a8vc

    mock_rt = RVCRuntime(
        rvc_model_dir=tmp_path / "models" / "rvc",
        rvc_cfg=RVCConfig(f0_method="dsp"),
        runtime_cfg=RuntimeConfig(provider="cpu"),
        contentvec=_FakeContentVec(),  # type: ignore[arg-type]
        f0_estimator=_FakeF0(),  # type: ignore[arg-type]
    )
    srv_state._rvc_runtime = mock_rt

    with TestClient(app) as client:
        # 1. Health exposes RVC fields
        st = client.get("/api/health").json()
        assert "rvc_config" in st
        assert st["rvc_voice_count"] == 0

        # 2. Import an RVC .onnx voice via REST
        imp = client.post(
            "/api/rvc/voices/import",
            data={"voice_id": "heroine", "name": "Heroine", "default_f0_up_key": "4"},
            files={"file": ("heroine.onnx", b"fake-onnx-bytes-" * 16, "application/octet-stream")},
        )
        assert imp.status_code == 200, imp.text
        imp_data = imp.json()
        assert imp_data["status"] == "imported"
        assert imp_data["voice"]["voice_id"] == "heroine"
        assert imp_data["voice"]["default_f0_up_key"] == 4.0

        # Attach fake generator session for the imported .onnx path
        imported_onnx = (Path(cfg.paths.rvc_voices_dir) / "heroine.onnx").resolve()
        mock_rt._voice_cache[str(imported_onnx)] = _FakeGen(40000)  # type: ignore[assignment]

        # 3. List RVC voices
        listed = client.get("/api/rvc/voices").json()
        assert len(listed["voices"]) == 1
        assert listed["voices"][0]["voice_id"] == "heroine"

        # 4. /api/live/rvc-params returns 409 when no live RVC session is running
        upd_no_live = client.post(
            "/api/live/rvc-params",
            json={"f0_up_key": 6.0, "block_ms": 120},
        )
        assert upd_no_live.status_code == 409

        # 5. WebSocket /ws/vc?mode=rvc end-to-end streaming + hot rvc_params update
        with client.websocket_connect("/ws/vc?mode=rvc") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["mode"] == "rvc"

            ws.send_json({"type": "config", "voice_id": "heroine", "input_sample_rate": 16000})
            changed = ws.receive_json()
            assert changed["type"] == "voice_changed"
            assert changed["voice_id"] == "heroine"
            assert changed["output_sample_rate"] == 40000

            ws.send_json({"type": "rvc_params", "f0_up_key": -3.0, "noise_gate_db": -65.0})
            updated = ws.receive_json()
            assert updated["type"] == "rvc_params_updated"
            assert updated["params"]["f0_up_key"] == -3.0

            # Stream 250 ms tone at 16 kHz and expect PCM16 + metrics back
            t = np.arange(4000, dtype=np.float32) / 16000.0
            tone = (0.35 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            ws.send_bytes(float32_to_pcm16(tone))
            ws.send_json({"type": "flush"})

            pcm_bytes = 0
            got_metrics = False
            for _ in range(12):
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"]:
                    pcm_bytes += len(msg["bytes"])
                elif "text" in msg and msg["text"]:
                    ev = json.loads(msg["text"])
                    if ev.get("type") == "metrics":
                        got_metrics = True
                        break
            assert pcm_bytes > 0
            assert got_metrics

        # 6. Delete RVC voice
        dl = client.delete("/api/rvc/voices/heroine")
        assert dl.status_code == 200
        assert client.get("/api/rvc/voices").json()["voices"] == []


def test_cli_rvc_list_and_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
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

    cfg_path = tmp_path / "test.toml"
    voices_dir = (tmp_path / "rvc_voices").as_posix()
    cfg_path.write_text(f'[paths]\nrvc_voices_dir = "{voices_dir}"\n', encoding="utf-8")

    src_onnx = tmp_path / "sample.onnx"
    src_onnx.write_bytes(b"mock-onnx-" * 16)

    rc_imp = cli_main(
        [
            "--config",
            str(cfg_path),
            "rvc",
            "import",
            str(src_onnx),
            "--id",
            "cli_voice",
            "--default-pitch",
            "2",
        ]
    )
    assert rc_imp == 0
    _ = capsys.readouterr()

    rc_list = cli_main(["--config", str(cfg_path), "rvc", "list"])
    assert rc_list == 0
    out_text = capsys.readouterr().out
    assert "cli_voice" in out_text

    store = RVCVoiceStore(tmp_path / "rvc_voices")
    assert len(store.list_voices()) == 1
