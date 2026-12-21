# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 6.x Windows build spec for Audio8-Speech, Audio8-RVC, and Audio8-VC.

Select edition via `A8VC_EDITION` environment variable:
- `speech` -> `dist/Audio8-Speech/` (`Audio8-Speech.exe` + `a8speech.exe`, excludes RVC)
- `rvc`    -> `dist/Audio8-RVC/`    (`Audio8-RVC.exe` + `a8rvc.exe`, excludes sherpa_onnx/tokenizers/Audio8/.a8voice)
- `full`   -> `dist/Audio8-VC/`     (`Audio8-VC.exe` + `a8vc.exe`, unified dev build)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules

SPEC_DIR = Path(SPECPATH).resolve()  # noqa: F821 (provided by PyInstaller)
REPO_ROOT = SPEC_DIR.parent.parent
SRC_DIR = REPO_ROOT / "src"
VERSION_FILE = SPEC_DIR / "version_info.txt"

EDITION = os.environ.get("A8VC_EDITION", "full").strip().lower() or "full"
if EDITION not in {"speech", "rvc", "full"}:
    raise SystemExit(f"Unsupported A8VC_EDITION={EDITION!r}; expected 'speech', 'rvc', or 'full'.")

_EDITION_META = {
    "speech": {
        "app_name": "Audio8-Speech",
        "cli_name": "a8speech",
        "icon_base": "audio8_speech",
        "static_suffix": "_speech",
        "html_files": ("speech.html",),
        "description": "Audio8-Speech AI Voice Output (TTS + ASR->TTS)",
    },
    "rvc": {
        "app_name": "Audio8-RVC",
        "cli_name": "a8rvc",
        "icon_base": "audio8_rvc",
        "static_suffix": "_rvc",
        "html_files": ("rvc.html",),
        "description": "Audio8-RVC Real-Time Voice Changer (Pure-ONNX RVC v2)",
    },
    "full": {
        "app_name": "Audio8-VC",
        "cli_name": "a8vc",
        "icon_base": "audio8_vc",
        "static_suffix": "",
        "html_files": ("index.html", "speech.html", "rvc.html"),
        "description": "Audio8-VC Real-Time Voice Changer (RVC v2 + Edge0-AI 0.1B)",
    },
}
META = _EDITION_META[EDITION]
APP_NAME = str(META["app_name"])
CLI_NAME = str(META["cli_name"])
ICON_BASE = str(META["icon_base"])
ICON_PATH = SPEC_DIR / "assets" / f"{ICON_BASE}.ico"

# Generate edition marker & edition-branded PE version info inside build/
BUILD_META_DIR = REPO_ROOT / "build" / f"meta_{EDITION}"
BUILD_META_DIR.mkdir(parents=True, exist_ok=True)
EDITION_MARKER = BUILD_META_DIR / "edition.json"
EDITION_MARKER.write_text(
    json.dumps({"edition": EDITION, "app_name": APP_NAME, "cli_name": CLI_NAME}, indent=2) + "\n",
    encoding="utf-8",
)

VERSION_ARG: str | None = None
if VERSION_FILE.is_file() and os.name == "nt":
    ver_src = VERSION_FILE.read_text(encoding="utf-8")
    if EDITION != "full":
        ver_src = (
            ver_src.replace(
                "Audio8-VC Real-Time Voice Changer (RVC v2 + Edge0-AI 0.1B)",
                str(META["description"]),
            )
            .replace("Audio8-VC.exe", f"{APP_NAME}.exe")
            .replace("'InternalName', 'Audio8-VC'", f"'InternalName', '{APP_NAME}'")
            .replace("'ProductName', 'Audio8-VC'", f"'ProductName', '{APP_NAME}'")
        )
    edition_ver_file = BUILD_META_DIR / "version_info.txt"
    edition_ver_file.write_text(ver_src, encoding="utf-8")
    VERSION_ARG = str(edition_ver_file)

datas: list[tuple[str, str]] = [
    (str(REPO_ROOT / "configs" / "default.toml"), "configs"),
    (str(EDITION_MARKER), "."),
    (str(SPEC_DIR / "assets" / f"{ICON_BASE}.ico"), "assets"),
    (str(SPEC_DIR / "assets" / f"{ICON_BASE}.png"), "assets"),
    (str(SPEC_DIR / "assets" / f"{ICON_BASE}.svg"), "assets"),
    (str(REPO_ROOT / "README.md"), "."),
]

STATIC_SRC = SRC_DIR / "a8vc" / "server" / "static"
for html_name in META["html_files"]:
    html_file = STATIC_SRC / str(html_name)
    if html_file.is_file():
        datas.append((str(html_file), "a8vc/server/static"))

suffix = str(META["static_suffix"])
for static_icon in (
    f"favicon{suffix}.ico",
    f"icon{suffix}.png",
    f"icon{suffix}.svg",
):
    icon_file = STATIC_SRC / static_icon
    if icon_file.is_file():
        datas.append((str(icon_file), "a8vc/server/static"))

if EDITION in {"speech", "full"}:
    datas.append((str(SRC_DIR / "a8vc" / "voices" / "builtins"), "a8vc/voices/builtins"))

binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = [
    # pywebview Windows EdgeChromium (WebView2) + pythonnet/.NET interop
    "webview",
    "webview.platforms.winforms",
    "webview.platforms.edgechromium",
    "webview.platforms.win32",
    "clr",
    "clr_loader",
    "pythonnet",
    # uvicorn / FastAPI / WebSocket dynamic modules
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.protocols.websockets.websockets_sansio_impl",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "multipart",
    "python_multipart",
    # Windows multiprocessing & audio resampling
    "multiprocessing.popen_spawn_win32",
    "scipy.signal",
]

# Collect native DLLs, data files, and submodules for required runtime packages
_REQUIRED_COLLECT_ALL = (
    "onnxruntime",
    "sherpa_onnx",
    "soundfile",
    "tokenizers",
)
_RVC_REQUIRED_COLLECT_ALL = (
    "onnxruntime",
    "soundfile",
)
_OPTIONAL_COLLECT_ALL = (
    "sounddevice",
    "_sounddevice_data",
    "_soundfile_data",
    "webview",
    "clr_loader",
    "pythonnet",
)

active_collect_all = _RVC_REQUIRED_COLLECT_ALL if EDITION == "rvc" else _REQUIRED_COLLECT_ALL
for pkg in active_collect_all:
    pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_bins
    hiddenimports += pkg_hidden

for pkg in _OPTIONAL_COLLECT_ALL:
    try:
        pkg_datas, pkg_bins, pkg_hidden = collect_all(pkg)
        datas += pkg_datas
        binaries += pkg_bins
        hiddenimports += pkg_hidden
    except Exception as exc:
        print(f"[audio8_vc.spec] Note: skipped optional collect_all({pkg!r}): {exc}")

_EDITION_EXCLUDES: dict[str, list[str]] = {
    "speech": [
        "a8vc.rvc",
        "a8vc.engine.rvc",
    ],
    "rvc": [
        "sherpa_onnx",
        "sherpa_onnx_core",
        "tokenizers",
        "a8vc.asr",
        "a8vc.audio.vad",
        "a8vc.voices",
        "a8vc.engine.cascaded",
        "a8vc.engine.codec_s2s",
        "a8vc.engine.tts_output",
        "a8vc.runtime.audio8_onnx",
        "a8vc.runtime.manifest",
        "a8vc.runtime.prefix_cache",
        "a8vc.runtime.prompt",
        "a8vc.runtime.sampling",
        "a8vc.runtime.slow_ar_kv",
    ],
    "full": [],
}

_edition_excl_prefixes = tuple(_EDITION_EXCLUDES[EDITION])


def _is_excluded_submodule(mod: str) -> bool:
    return any(mod == pref or mod.startswith(f"{pref}.") for pref in _edition_excl_prefixes)


_REQUIRED_COLLECT_SUBMODULES = (
    "a8vc",
    "uvicorn",
    "fastapi",
    "starlette",
    "websockets",
    "anyio",
)
for pkg in _REQUIRED_COLLECT_SUBMODULES:
    subs = collect_submodules(pkg)
    if pkg == "a8vc" and _edition_excl_prefixes:
        subs = [m for m in subs if not _is_excluded_submodule(m)]
    hiddenimports += subs

for pkg in ("huggingface_hub",):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception as exc:
        print(f"[audio8_vc.spec] Note: skipped optional collect_submodules({pkg!r}): {exc}")

# Optional: bundle NVIDIA CUDA 12 / cuDNN 9 DLLs from `nvidia-*-cu12` wheels when requested
if os.environ.get("A8VC_BUNDLE_CUDA_RUNTIME", "").strip().lower() in {"1", "true", "yes"}:
    import importlib.util

    nvidia_spec = importlib.util.find_spec("nvidia")
    if nvidia_spec is not None and nvidia_spec.submodule_search_locations:
        for loc in nvidia_spec.submodule_search_locations:
            nvidia_root = Path(loc)
            for dll_path in sorted(nvidia_root.glob("*/bin/*.dll")):
                rel_dir = dll_path.parent.relative_to(nvidia_root)
                binaries.append((str(dll_path), str(Path("nvidia") / rel_dir)))
        print(f"[audio8_vc.spec] Collected optional NVIDIA CUDA runtime DLLs (total binaries={len(binaries)})")

# Trim unrelated heavy packages, non-Windows GUI toolkits, and opposite-edition modules
excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "datasets",
    "accelerate",
    "deepspeed",
    "matplotlib",
    "tkinter",
    "pytest",
    "IPython",
    "jupyter",
    "webview.platforms.cocoa",
    "webview.platforms.gtk",
    "webview.platforms.qt",
    "webview.platforms.cef",
    "webview.platforms.android",
    *_EDITION_EXCLUDES[EDITION],
]

# On Windows, unify every bundled copy of `onnxruntime.dll` to the active `onnxruntime` package
# (CPU / DirectML / CUDA) so sherpa-onnx's CPU-only DLL can never shadow GPU flavors.
_CANONICAL_ORT_DLL: str | None = None
if os.name == "nt":
    try:
        import onnxruntime as _ort_pkg

        _ort_candidate = Path(_ort_pkg.__file__).resolve().parent / "capi" / "onnxruntime.dll"
        if _ort_candidate.is_file():
            _CANONICAL_ORT_DLL = str(_ort_candidate)
            binaries = [
                (_CANONICAL_ORT_DLL if Path(src).name.lower() == "onnxruntime.dll" else src, dst)
                for src, dst in binaries
            ]
    except Exception as exc:
        print(f"[audio8_vc.spec] Note: could not locate canonical onnxruntime.dll: {exc}")

a_gui = Analysis(  # noqa: F821
    [str(SPEC_DIR / "entry_desktop.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

a_cli = Analysis(  # noqa: F821
    [str(SPEC_DIR / "entry_cli.py")],
    pathex=[str(SRC_DIR)],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

if _CANONICAL_ORT_DLL is not None:
    for _analysis in (a_gui, a_cli):
        _analysis.binaries = [
            (
                dest,
                _CANONICAL_ORT_DLL if Path(src).name.lower() == "onnxruntime.dll" else src,
                kind,
            )
            for dest, src, kind in _analysis.binaries
        ]

pyz_gui = PYZ(a_gui.pure)  # noqa: F821
pyz_cli = PYZ(a_cli.pure)  # noqa: F821

icon_arg = str(ICON_PATH) if ICON_PATH.is_file() else None

exe_gui = EXE(  # noqa: F821
    pyz_gui,
    a_gui.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=icon_arg,
    version=VERSION_ARG,
)

exe_cli = EXE(  # noqa: F821
    pyz_cli,
    a_cli.scripts,
    [],
    exclude_binaries=True,
    name=CLI_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=icon_arg,
    version=VERSION_ARG,
)

coll = COLLECT(  # noqa: F821
    exe_gui,
    a_gui.binaries,
    a_gui.datas,
    exe_cli,
    a_cli.binaries,
    a_cli.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
