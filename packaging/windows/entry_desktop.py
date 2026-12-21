"""PyInstaller windowed entry point for `Audio8-Speech.exe`, `Audio8-RVC.exe`, and `Audio8-VC.exe`."""

from __future__ import annotations

import ctypes
import json
import multiprocessing
import os
import sys
import tempfile
import traceback
from pathlib import Path


def _detect_app_name() -> str:
    edition = os.environ.get("A8VC_EDITION", "").strip().lower()
    if not edition:
        meipass = getattr(sys, "_MEIPASS", None)
        candidates = []
        if meipass:
            candidates.append(Path(meipass) / "edition.json")
        if getattr(sys, "frozen", False):
            exe_dir = Path(sys.executable).resolve().parent
            candidates.append(exe_dir / "edition.json")
            candidates.append(exe_dir / "_internal" / "edition.json")
        for cand in candidates:
            if cand.is_file():
                try:
                    edition = str(json.loads(cand.read_text(encoding="utf-8")).get("edition", "")).strip().lower()
                    if edition:
                        break
                except Exception:
                    pass
    if not edition and getattr(sys, "frozen", False):
        stem = Path(sys.executable).stem.lower()
        if "speech" in stem:
            edition = "speech"
        elif "rvc" in stem:
            edition = "rvc"
    return {
        "speech": "Audio8-Speech",
        "rvc": "Audio8-RVC",
    }.get(edition, "Audio8-VC")


def _report_fatal_startup_error(exc: BaseException) -> None:
    app_name = _detect_app_name()
    tb = traceback.format_exc()
    log_path = Path(tempfile.gettempdir()) / "a8vc-desktop-crash.log"
    try:
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            log_path = Path(local_app_data) / app_name / "logs" / "a8vc-desktop.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"\n[FATAL] {app_name}.exe early startup failure:\n{tb}\n")
    except Exception:
        pass

    no_dialog = (
        "--smoke-test" in sys.argv
        or os.environ.get("A8VC_NO_DIALOG", "").strip().lower() in {"1", "true", "yes"}
    )
    if sys.platform == "win32" and not no_dialog:
        try:
            ctypes.windll.user32.MessageBoxW(
                0,
                f"{app_name} 启动失败：{type(exc).__name__}: {exc}\n\n日志：{log_path}",
                f"{app_name} 启动失败",
                0x00010010,
            )
        except Exception:
            pass


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        from a8vc.desktop import main

        raise SystemExit(main(sys.argv[1:]))
    except SystemExit:
        raise
    except BaseException as exc:
        _report_fatal_startup_error(exc)
        raise SystemExit(1) from exc
