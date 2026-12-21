"""Application edition registry for dual-product builds (`speech` vs `rvc` vs `full`).

- `speech` (`Audio8-Speech`): AI Speech Output edition supporting direct Text-to-Speech (TTS)
  and Speak-to-AI-Speech (ASR -> TTS) with `.a8voice` cloning, local soundcard/VB-Cable output,
  and WAV export. Zero RVC dependencies or UI clutter.
- `rvc` (`Audio8-RVC`): Ultra-low-latency (100~300 ms) real-time voice changer powered by
  pure-ONNX RVC v2 + SOLA. Zero `sherpa-onnx`, `tokenizers`, Audio8-TTS, or `.a8voice` coupling.
- `full` (`Audio8-VC`): Unified developer/all-in-one edition enabling both pipelines.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

EditionId = Literal["speech", "rvc", "full"]


@dataclass(frozen=True, slots=True)
class EditionSpec:
    """Static identity, capability flags, and packaging metadata for an edition."""

    id: EditionId
    app_name: str
    display_title: str
    subtitle: str
    exe_name: str
    cli_name: str
    app_user_model_id: str
    inno_app_id: str
    icon_basename: str
    static_html: str
    default_engine_mode: Literal["cascaded", "rvc"]
    default_port: int
    enable_speech: bool
    enable_rvc: bool
    file_assoc_ext: str | None

    @property
    def capabilities(self) -> dict[str, bool]:
        return {
            "tts": self.enable_speech,
            "asr_tts": self.enable_speech,
            "rvc": self.enable_rvc,
        }


EDITIONS: dict[EditionId, EditionSpec] = {
    "speech": EditionSpec(
        id="speech",
        app_name="Audio8-Speech",
        display_title="Audio8-Speech AI 语音输出",
        subtitle="支持文字直出 AI 语音 (TTS) 与说话转 AI 语音 (先 ASR 后 TTS) · 基于 Edge0 Audio8-0.1B",
        exe_name="Audio8-Speech",
        cli_name="a8speech",
        app_user_model_id="Edge0.Audio8Speech.Desktop",
        inno_app_id="{9F1B8C42-6D13-4E29-A8C1-3B51E2D70A11}",
        icon_basename="audio8_speech",
        static_html="speech.html",
        default_engine_mode="cascaded",
        default_port=8025,
        enable_speech=True,
        enable_rvc=False,
        file_assoc_ext=".a8voice",
    ),
    "rvc": EditionSpec(
        id="rvc",
        app_name="Audio8-RVC",
        display_title="Audio8-RVC 实时语音变声器",
        subtitle="纯 ONNX RVC v2 超低延迟 (100~300ms) 流式实时变声 · SOLA 相位拼接 · 零 PyTorch",
        exe_name="Audio8-RVC",
        cli_name="a8rvc",
        app_user_model_id="Edge0.Audio8RVC.Desktop",
        inno_app_id="{4C7D2E91-8A54-4B1F-9E62-7D30C4F81B22}",
        icon_basename="audio8_rvc",
        static_html="rvc.html",
        default_engine_mode="rvc",
        default_port=8026,
        enable_speech=False,
        enable_rvc=True,
        file_assoc_ext=None,
    ),
    "full": EditionSpec(
        id="full",
        app_name="Audio8-VC",
        display_title="Audio8-VC 实时变声器",
        subtitle="双引擎：纯 ONNX RVC v2 超低延迟 (100~300ms) + Edge0 Audio8-0.1B 零样本克隆",
        exe_name="Audio8-VC",
        cli_name="a8vc",
        app_user_model_id="Edge0.Audio8VC.Desktop",
        inno_app_id="{8E9A7B35-4E81-4B66-9A2E-6F20B8A0810B}",
        icon_basename="audio8_vc",
        static_html="index.html",
        default_engine_mode="cascaded",
        default_port=8025,
        enable_speech=True,
        enable_rvc=True,
        file_assoc_ext=".a8voice",
    ),
}

_EDITION_ALIASES: dict[str, EditionId] = {
    "speech": "speech",
    "tts": "speech",
    "ai-voice": "speech",
    "ai_voice": "speech",
    "aivoice": "speech",
    "cascaded": "speech",
    "rvc": "rvc",
    "vc": "rvc",
    "realtime": "rvc",
    "realtime-vc": "rvc",
    "realtime_vc": "rvc",
    "full": "full",
    "all": "full",
}


def normalize_edition(value: str | None, *, default: EditionId = "full") -> EditionId:
    """Normalize an edition name/alias into a canonical `EditionId`."""
    if value is None:
        return default
    key = value.strip().lower()
    if not key:
        return default
    if key in _EDITION_ALIASES:
        return _EDITION_ALIASES[key]
    raise ValueError(
        f"Unsupported edition {value!r}; expected one of: 'speech', 'rvc', 'full'"
    )


def get_edition_spec(edition: str | EditionSpec | None = None) -> EditionSpec:
    """Return the `EditionSpec` for `edition`, falling back to detected active edition."""
    if isinstance(edition, EditionSpec):
        return edition
    resolved = detect_active_edition(explicit=edition)
    return EDITIONS[resolved]


def _read_bundled_edition_marker() -> EditionId | None:
    """Read optional `edition.json` bundled inside frozen builds."""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        candidates.append(mp / "edition.json")
        candidates.append(mp / "configs" / "edition.json")
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "edition.json")
        candidates.append(exe_dir / "_internal" / "edition.json")
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                raw = data.get("edition") if isinstance(data, dict) else None
                if isinstance(raw, str) and raw.strip():
                    return normalize_edition(raw)
            except Exception:
                continue
    return None


def _infer_edition_from_executable() -> EditionId | None:
    """Infer edition from frozen executable stem (`Audio8-Speech.exe` / `a8speech.exe` / `Audio8-RVC.exe` / `a8rvc.exe`)."""
    if not getattr(sys, "frozen", False):
        return None
    stem = Path(sys.executable).stem.lower()
    if "speech" in stem:
        return "speech"
    if "rvc" in stem:
        return "rvc"
    return None


def detect_active_edition(*, explicit: str | None = None) -> EditionId:
    """Resolve active edition with priority: explicit > env > bundled marker > exe name > full."""
    if explicit is not None and explicit.strip():
        return normalize_edition(explicit)
    env_val = os.environ.get("A8VC_EDITION", "").strip()
    if env_val:
        return normalize_edition(env_val)
    marker = _read_bundled_edition_marker()
    if marker is not None:
        return marker
    inferred = _infer_edition_from_executable()
    if inferred is not None:
        return inferred
    return "full"
