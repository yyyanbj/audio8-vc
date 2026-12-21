"""Command-line interface for Audio8-VC, Audio8-Speech (`a8speech`), and Audio8-RVC (`a8rvc`)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from a8vc import __version__
from a8vc.audio.device import LocalAudioBridge, list_audio_devices
from a8vc.audio.io import save_wav
from a8vc.config import AppConfig, load_config
from a8vc.edition import detect_active_edition, get_edition_spec
from a8vc.engine.base import VCOutputEvent
from a8vc.sysinfo import get_process_rss_mb


def _is_utf8_stream(stream: Any) -> bool:
    enc = getattr(stream, "encoding", None) or ""
    return enc.lower().replace("_", "-") in {"utf-8", "utf8"}


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on legacy Windows console/pipe codepages (e.g. cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        if not _is_utf8_stream(stream):
            try:
                stream.reconfigure(errors="replace")
            except Exception:
                pass


def _print_json(payload: Any) -> None:
    """Emit valid JSON without UnicodeEncodeError or codepage mojibake on Windows pipes."""
    print(json.dumps(payload, ensure_ascii=not _is_utf8_stream(sys.stdout), indent=2))


def _build_parser(
    *,
    prog_edition: str | None = None,
    default_edition: str | None = None,
) -> argparse.ArgumentParser:
    spec = get_edition_spec(prog_edition or default_edition)
    parser = argparse.ArgumentParser(
        prog=spec.cli_name,
        description=f"{spec.display_title}: {spec.subtitle}",
    )
    parser.add_argument("--version", action="version", version=f"{spec.cli_name} {__version__}")
    parser.add_argument("--config", type=str, default=None, help="Path to TOML config file")
    parser.add_argument(
        "--edition",
        choices=["full", "speech", "rvc"],
        default=default_edition,
        help="Application edition: speech (AI TTS + ASR->TTS), rvc (real-time VC), or full",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # --- voice subcommands (speech / full) ---
    voice_p = sub.add_parser("voice", help="Manage portable .a8voice voice packs (Speech edition)")
    voice_sub = voice_p.add_subparsers(dest="voice_cmd", required=True)

    voice_sub.add_parser("list", help="List installed .a8voice voice packs")

    inspect_p = voice_sub.add_parser("inspect", help="Inspect a voice pack's metadata")
    inspect_p.add_argument("target", help="voice_id in library or path to .a8voice file")

    verify_p = voice_sub.add_parser("verify", help="Verify .a8voice integrity & SHA-256")
    verify_p.add_argument("path", help="Path to .a8voice file")

    pack_p = voice_sub.add_parser("pack", help="Encode reference audio into a .a8voice file")
    pack_p.add_argument("--audio", required=True, help="Path to 0.5-30s clean speech audio")
    pack_p.add_argument("--id", required=True, dest="voice_id", help="Voice identifier (e.g. aria)")
    pack_p.add_argument("--text", default="", help="Exact transcript of the reference audio")
    pack_p.add_argument(
        "--auto-asr",
        action="store_true",
        help="Automatically transcribe reference audio using configured ASR if --text is omitted",
    )
    pack_p.add_argument("--name", default="", help="Display name")
    pack_p.add_argument("--description", default="", help="Optional voice description")
    pack_p.add_argument("--lang", default="zh", help="Language code (e.g. zh, en)")
    pack_p.add_argument("--tags", default="", help="Comma-separated tags")
    pack_p.add_argument("--out", default="", help="Optional output .a8voice path (default: voices_dir)")
    pack_p.add_argument("--overwrite", action="store_true", help="Overwrite existing voice pack")

    imp_p = voice_sub.add_parser(
        "import-official", help="Convert official Audio8 ONNX voice folder into .a8voice"
    )
    imp_p.add_argument("official_dir", help="Directory containing meta.json and codes.npy")
    imp_p.add_argument("--id", default="", dest="voice_id", help="Target voice_id")
    imp_p.add_argument("--name", default="", help="Display name")
    imp_p.add_argument("--lang", default="zh", help="Language code")
    imp_p.add_argument("--overwrite", action="store_true", help="Overwrite if voice exists")

    exp_p = voice_sub.add_parser(
        "export-official", help="Export a .a8voice pack back to official Audio8 ONNX folder format"
    )
    exp_p.add_argument("voice_id", help="Voice ID to export")
    exp_p.add_argument("output_dir", help="Parent directory for official voice folder")

    builtins_p = voice_sub.add_parser(
        "builtins", help="List curated built-in open-source .a8voice presets"
    )
    builtins_p.add_argument("--json", action="store_true", dest="as_json", help="Output JSON")

    inst_b_p = voice_sub.add_parser(
        "install-builtins", help="Install bundled open-source built-in .a8voice presets into voices_dir"
    )
    inst_b_p.add_argument(
        "--id",
        action="append",
        dest="voice_ids",
        default=[],
        help="Specific built-in voice_id to install (repeatable; omit to install all)",
    )
    inst_b_p.add_argument("--overwrite", action="store_true", help="Overwrite existing installed voices")

    # --- devices ---
    sub.add_parser("devices", help="List available local audio input/output devices")

    # --- info ---
    info_p = sub.add_parser(
        "info", help="Show edition, runtime configuration, GPU/ONNX providers, paths, and model status"
    )
    info_p.add_argument("--json", action="store_true", dest="as_json", help="Output machine-readable JSON")

    # --- synth ---
    synth_p = sub.add_parser("synth", help="Synthesize a test WAV using a .a8voice pack (Speech edition)")
    synth_p.add_argument("--voice", required=True, help="Voice ID or path to .a8voice")
    synth_p.add_argument("--text", required=True, help="Target text to synthesize")
    synth_p.add_argument("--out", required=True, help="Output WAV path")
    synth_p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")

    # --- speak ---
    speak_p = sub.add_parser(
        "speak", help="Stream TTS directly to a local speaker or VB-Cable virtual microphone (Speech edition)"
    )
    speak_p.add_argument("--voice", required=True, help="Voice ID or path to .a8voice")
    speak_p.add_argument("--text", required=True, help="Target text to speak")
    speak_p.add_argument("--output-device", default="", help="Output device index or name (e.g. VB-Cable)")
    speak_p.add_argument("--seed", type=int, default=None, help="Optional RNG seed")

    # --- benchmark ---
    bench_p = sub.add_parser("benchmark", help="Benchmark cold vs prefix-cached TTFA, RTF, stalls & RAM")
    bench_p.add_argument("--voice", required=True, help="Voice ID or path to .a8voice")
    bench_p.add_argument(
        "--text",
        default="你好，这是一个高效率低占用的实时变声性能基准测试。",
        help="Test utterance text",
    )
    bench_p.add_argument("--runs", type=int, default=3, help="Number of runs (run 1 is cold)")
    bench_p.add_argument("--provider", default=None, help="Override ONNX provider (cpu/cuda/dml/coreml/auto)")
    bench_p.add_argument("--threads", type=int, default=None, help="Override total CPU thread budget")
    bench_p.add_argument("--ar-threads", type=int, default=None, help="Override Slow/Fast AR thread count")
    bench_p.add_argument("--codec-threads", type=int, default=None, help="Override Codec decoder thread count")
    bench_p.add_argument("--first-chunk-frames", type=int, default=None, help="Override first chunk frames")
    bench_p.add_argument("--chunk-frames", type=int, default=None, help="Override steady-state chunk frames")
    bench_p.add_argument("--context-frames", type=int, default=None, help="Override stream context frames")
    bench_p.add_argument("--guard-frames", type=int, default=None, help="Override stream guard frames")
    bench_p.add_argument(
        "--kv-max-seq-len",
        type=int,
        default=None,
        help="Override compacted Slow-AR KV-cache length (e.g. 512, or 0 for full 2048)",
    )
    bench_p.add_argument(
        "--no-global-pool",
        action="store_true",
        help="Disable process-global ORT thread pool (use per-session partitioned pools)",
    )
    bench_p.add_argument(
        "--no-pipeline",
        action="store_true",
        help="Disable concurrent AR+Codec pipelining (for serial A/B comparison)",
    )
    bench_p.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")

    # --- live ---
    live_p = sub.add_parser("live", help="Run local real-time microphone -> target voice passthrough")
    live_p.add_argument("--voice", required=True, help="Initial target voice ID (.a8voice or RVC .onnx)")
    live_p.add_argument(
        "--mode",
        choices=["cascaded", "rvc"],
        default=None,
        help="Engine mode (default from edition/config: 'cascaded' for Speech, 'rvc' for RVC)",
    )
    live_p.add_argument("--pitch", type=float, default=None, help="RVC pitch shift in semitones (e.g. +12)")
    live_p.add_argument("--block-ms", type=int, default=None, help="RVC streaming block duration (ms)")
    live_p.add_argument("--extra-ms", type=int, default=None, help="RVC history context duration (ms)")
    live_p.add_argument("--f0", default=None, help="RVC F0 method (auto/fcpe/rmvpe/dsp)")
    live_p.add_argument("--noise-gate", type=float, default=None, help="RVC noise gate threshold (dBFS)")
    live_p.add_argument("--input-device", default="", help="Input device index or name")
    live_p.add_argument("--output-device", default="", help="Output device index or name")

    # --- rvc ---
    rvc_p = sub.add_parser("rvc", help="Manage and run ultra-low-latency RVC v2 ONNX voice conversion")
    rvc_sub = rvc_p.add_subparsers(dest="rvc_cmd", required=True)

    rvc_sub.add_parser("list", help="List installed RVC .onnx voice models")

    rvc_imp = rvc_sub.add_parser("import", help="Import an RVC v2 .onnx voice model into voices/rvc")
    rvc_imp.add_argument("onnx_path", help="Path to RVC .onnx voice model")
    rvc_imp.add_argument("--id", default="", dest="voice_id", help="Target voice_id")
    rvc_imp.add_argument("--name", default="", help="Display name")
    rvc_imp.add_argument("--description", default="", help="Optional description")
    rvc_imp.add_argument("--sample-rate", type=int, default=0, help="Override sample rate (auto-detected if 0)")
    rvc_imp.add_argument("--default-pitch", type=float, default=0.0, help="Default semitone shift")
    rvc_imp.add_argument("--overwrite", action="store_true", help="Overwrite if voice_id exists")

    rvc_conv = rvc_sub.add_parser("convert", help="Convert an audio file offline using RVC ONNX")
    rvc_conv.add_argument("--in", required=True, dest="in_path", help="Input audio file (.wav/.flac/.ogg)")
    rvc_conv.add_argument("--out", required=True, dest="out_path", help="Output .wav file")
    rvc_conv.add_argument("--voice", required=True, help="RVC voice_id or path to .onnx")
    rvc_conv.add_argument("--pitch", type=float, default=0.0, help="Pitch shift in semitones")
    rvc_conv.add_argument("--f0", default=None, help="F0 method override (auto/fcpe/rmvpe/dsp)")
    rvc_conv.add_argument("--rms-mix", type=float, default=0.25, help="Source volume envelope blend (0..1)")

    rvc_bench = rvc_sub.add_parser("benchmark", help="Benchmark streaming RVC v2 ONNX block latency & SOLA continuity")
    rvc_bench.add_argument("--voice", required=True, help="RVC voice_id or path to .onnx")
    rvc_bench.add_argument("--block-ms", type=int, default=None, help="Streaming block size (ms)")
    rvc_bench.add_argument("--extra-ms", type=int, default=None, help="Extra sliding context (ms)")
    rvc_bench.add_argument("--vocoder-ctx-ms", type=int, default=None, help="Vocoder tail context (ms)")
    rvc_bench.add_argument("--f0", default=None, help="F0 method (auto/fcpe/rmvpe/dsp)")
    rvc_bench.add_argument("--provider", default=None, help="Override ONNX provider")
    rvc_bench.add_argument("--blocks", type=int, default=10, help="Number of streaming blocks to measure")
    rvc_bench.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")

    # --- serve ---
    serve_p = sub.add_parser("serve", help="Start HTTP + WebSocket streaming server and Web UI")
    serve_p.add_argument("--host", default=None, help="Bind host (default from config)")
    serve_p.add_argument("--port", type=int, default=None, help="Bind port (default from edition/config)")
    serve_p.add_argument("--voice", default=None, help="Default active voice ID")
    serve_p.add_argument(
        "--edition",
        choices=["full", "speech", "rvc"],
        default=None,
        dest="serve_edition",
        help="Override edition for this server instance",
    )

    # --- desktop ---
    desk_p = sub.add_parser(
        "desktop", help="Launch the Windows/Cross-Platform Desktop GUI application"
    )
    desk_p.add_argument("--host", default="127.0.0.1", help="Local bind host")
    desk_p.add_argument("--port", type=int, default=None, help="Preferred local port")
    desk_p.add_argument("--voice", default=None, help="Default active voice ID")
    desk_p.add_argument(
        "--edition",
        choices=["full", "speech", "rvc"],
        default=None,
        dest="desktop_edition",
        help="Override edition for desktop window (speech | rvc | full)",
    )
    desk_p.add_argument(
        "--portable",
        action="store_true",
        help="Store models, voices, and logs inside ./data next to the executable",
    )
    desk_p.add_argument(
        "--browser",
        action="store_true",
        help="Open in default browser instead of native WebView window",
    )
    desk_p.add_argument(
        "voice_file",
        nargs="?",
        default=None,
        help="Optional .a8voice (Speech) or .onnx (RVC) file to auto-import on launch",
    )

    # --- download ---
    dl_p = sub.add_parser("download", help="Download runtime models for the active edition")
    dl_p.add_argument("--audio8-onnx", action="store_true", help="Download Audio8-0.1B ONNX INT8")
    dl_p.add_argument(
        "--no-registration",
        action="store_true",
        help="Skip optional registration/codec_encoder_fp16.onnx",
    )
    dl_p.add_argument("--asr-sensevoice", action="store_true", help="Download SenseVoice INT8 ASR")
    dl_p.add_argument("--silero-vad", action="store_true", help="Download Silero VAD ONNX (~2 MB)")
    dl_p.add_argument(
        "--rvc",
        action="store_true",
        help="Download pure-ONNX RVC v2 base models (ContentVec-768 q8 + FCPE, ~157 MB)",
    )
    dl_p.add_argument(
        "--rvc-hq",
        action="store_true",
        help="Download FP32 ContentVec-768 + RMVPE + FCPE for GPU RVC inference",
    )
    dl_p.add_argument(
        "--all",
        action="store_true",
        dest="download_all",
        help="Download full recommended stack for the active edition",
    )
    dl_p.add_argument(
        "--mirror",
        action="store_true",
        help="Use Hugging Face mirror (https://hf-mirror.com) for faster downloads in China",
    )
    dl_p.add_argument("--hf-endpoint", default="", help="Custom Hugging Face endpoint URL")

    # --- self-check ---
    sc_p = sub.add_parser(
        "self-check",
        help="Run offline runtime & packaging verification for the active edition",
    )
    sc_p.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")

    # --- lint ---
    lint_p = sub.add_parser(
        "lint",
        help="Run extensible repository lint suite (CI, packaging, ABI, runtime, API, WebUI, editions)",
    )
    lint_p.add_argument("--root", type=str, default=None, help="Repository root directory")
    lint_p.add_argument("--select", type=str, default="", help="Comma-separated rule IDs/prefixes")
    lint_p.add_argument("--ignore", type=str, default="", help="Comma-separated rule IDs/prefixes")
    lint_p.add_argument("--category", type=str, default="", help="Comma-separated categories")
    lint_p.add_argument("--list-rules", action="store_true", help="List all lint rules and exit")
    lint_p.add_argument("--strict", action="store_true", help="Treat warnings as errors")
    lint_p.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")

    return parser


def _parse_device_arg(value: str) -> str | int:
    if not value:
        return ""
    try:
        return int(value)
    except ValueError:
        return value


def _require_speech_edition(cfg: AppConfig, command_label: str) -> None:
    if not cfg.edition_spec.enable_speech:
        raise SystemExit(
            f"Error: `{command_label}` is part of Audio8-Speech (AI voice edition) and is not "
            f"included in {cfg.edition_spec.app_name}. Use `a8speech` or `--edition speech`."
        )


def _require_rvc_edition(cfg: AppConfig, command_label: str) -> None:
    if not cfg.edition_spec.enable_rvc:
        raise SystemExit(
            f"Error: `{command_label}` is part of Audio8-RVC (real-time VC edition) and is not "
            f"included in {cfg.edition_spec.app_name}. Use `a8rvc` or `--edition rvc`."
        )


def _cmd_voice(args: argparse.Namespace, cfg: AppConfig) -> int:
    _require_speech_edition(cfg, f"voice {args.voice_cmd}")
    from a8vc.asr.sherpa import create_asr
    from a8vc.voices.catalog import install_builtin_voices, list_builtin_voices
    from a8vc.voices.enroll import VoiceEnroller
    from a8vc.voices.format import save_voice_pack, verify_voice_pack
    from a8vc.voices.store import VoiceLibrary

    lib = VoiceLibrary(cfg.paths.voices_dir)

    if args.voice_cmd == "list":
        voices = lib.list_voices()
        if not voices:
            print(f"No .a8voice packs found in {lib.root}")
            print("Tip: run `a8speech voice install-builtins` to install bundled open-source preset voices.")
            return 0
        for item in voices:
            if "error" in item:
                print(f"- {item['voice_id']} [INVALID: {item['error']}]")
            else:
                kb = item["size_bytes"] / 1024.0
                print(
                    f"- {item['voice_id']:<20} name={item['name']}  lang={item['language']}  "
                    f"dur={item['duration_sec']}s  frames={item['num_frames']}  size={kb:.1f}KB"
                )
        return 0

    if args.voice_cmd == "builtins":
        installed_ids = {v["voice_id"] for v in lib.list_voices() if "error" not in v}
        catalog = list_builtin_voices(installed_ids=installed_ids)
        if args.as_json:
            _print_json(catalog)
            return 0
        if not catalog:
            print("No bundled built-in voices found.")
            return 0
        for item in catalog:
            mark = "installed" if item["installed"] else "available"
            kb = item["size_bytes"] / 1024.0
            print(
                f"- {item['voice_id']:<22} [{item['category_label']}] {item['name']}  "
                f"lang={item['language']}  dur={item['duration_sec']}s  size={kb:.1f}KB  "
                f"({item['license']}, {mark}) - {item['source_project']}"
            )
        return 0

    if args.voice_cmd == "install-builtins":
        res = install_builtin_voices(
            lib,
            voice_ids=args.voice_ids or None,
            overwrite=args.overwrite,
        )
        print(
            f"Installed {len(res['installed'])} built-in voice(s) into {lib.root} "
            f"(skipped {len(res['skipped'])} already present)."
        )
        for vid in res["installed"]:
            print(f"  + {vid}")
        return 0

    if args.voice_cmd == "inspect":
        pack = lib.load(args.target, verify_checksum=True)
        _print_json(pack.manifest.model_dump(mode="json"))
        return 0

    if args.voice_cmd == "verify":
        report = verify_voice_pack(args.path)
        _print_json(report)
        return 0

    if args.voice_cmd == "pack":
        asr = None
        if not args.text.strip():
            if not args.auto_asr:
                raise SystemExit("Error: pass --text <transcript> or --auto-asr for auto-transcription.")
            asr = create_asr(cfg.asr, cfg.paths.asr_model_dir)
        enroller = VoiceEnroller(
            cfg.paths.model_dir,
            provider=cfg.runtime.provider,
            threads=max(1, cfg.runtime.threads or 2),
        )
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        pack = enroller.enroll_file(
            args.audio,
            voice_id=args.voice_id,
            reference_text=args.text or None,
            asr=asr,
            name=args.name or None,
            description=args.description,
            language=args.lang,
            tags=tags,
        )
        if args.out:
            out_path = save_voice_pack(pack, args.out)
        else:
            out_path = lib.save(pack, overwrite=args.overwrite)
        print(
            f"Saved .a8voice pack: {out_path} "
            f"({pack.manifest.num_frames} frames, {pack.manifest.duration_sec}s, "
            f"{out_path.stat().st_size / 1024.0:.1f} KB)"
        )
        return 0

    if args.voice_cmd == "import-official":
        pack = lib.import_official(
            args.official_dir,
            voice_id=args.voice_id or None,
            name=args.name or None,
            language=args.lang,
            overwrite=args.overwrite,
        )
        print(f"Imported official voice into {pack.path}")
        return 0

    if args.voice_cmd == "export-official":
        dest = lib.export_official(args.voice_id, args.output_dir)
        print(f"Exported official voice directory to {dest}")
        return 0

    return 1


def _cmd_devices() -> int:
    for dev in list_audio_devices():
        flags: list[str] = []
        if dev["is_default_input"]:
            flags.append("DEFAULT_IN")
        if dev["is_default_output"]:
            flags.append("DEFAULT_OUT")
        if dev.get("is_virtual_cable"):
            flags.append("VIRTUAL")
        tag = f" [{' '.join(flags)}]" if flags else ""
        hostapi = f" [{dev['hostapi']}]" if dev.get("hostapi") else ""
        print(
            f"[{dev['index']:>2}] {dev['name']}{hostapi} "
            f"(in={dev['max_input_channels']}, out={dev['max_output_channels']}, "
            f"sr={int(dev['default_samplerate'])}){tag}"
        )
    return 0


def _cmd_synth(args: argparse.Namespace, cfg: AppConfig) -> int:
    _require_speech_edition(cfg, "synth")
    from a8vc.runtime.audio8_onnx import Audio8OnnxRuntime
    from a8vc.voices.store import VoiceLibrary

    lib = VoiceLibrary(cfg.paths.voices_dir)
    pack = lib.load(args.voice)
    rt = Audio8OnnxRuntime(cfg.paths.model_dir, cfg.runtime)
    audio, metrics = rt.synthesize(args.text, pack, seed=args.seed)
    out = save_wav(args.out, audio, rt.sample_rate)
    print(f"Wrote {out} ({metrics.audio_seconds}s @ {rt.sample_rate} Hz)")
    print(
        f"Metrics: prefill={metrics.prefill_ms}ms  ttfa={metrics.ttfa_ms}ms  "
        f"total={metrics.total_ms}ms  RTF={metrics.rtf}  cache_hit={metrics.cache_hit}  "
        f"RSS={get_process_rss_mb()}MB"
    )
    rt.close()
    return 0


def _cmd_speak(args: argparse.Namespace, cfg: AppConfig) -> int:
    _require_speech_edition(cfg, "speak")
    import time

    from a8vc.engine.tts_output import LocalTTSOutputManager
    from a8vc.runtime.audio8_onnx import Audio8OnnxRuntime
    from a8vc.voices.store import VoiceLibrary

    lib = VoiceLibrary(cfg.paths.voices_dir)
    rt = Audio8OnnxRuntime(cfg.paths.model_dir, cfg.runtime)
    out_dev = _parse_device_arg(args.output_device) or cfg.audio.output_device
    mgr = LocalTTSOutputManager(
        cfg,
        get_synthesizer=lambda: rt,
        load_voice=lib.load,
    )
    try:
        mgr.speak(
            text=args.text,
            voice_id=args.voice,
            output_device=out_dev,
            seed=args.seed,
        )
        while mgr.status()["speaking"]:
            time.sleep(0.05)
        st = mgr.status()
        if st["last_error"]:
            print(f"TTS speak error: {st['last_error']}", file=sys.stderr)
            return 1
        print(
            f"Spoke via local output ({st['active_output_sample_rate']}Hz): "
            f"ttfa={st['ttfa_ms']}ms prefill={st['prefill_ms']}ms cache_hit={st['cache_hit']}"
        )
        return 0
    finally:
        mgr.stop()
        rt.close()


def _cmd_benchmark(args: argparse.Namespace, cfg: AppConfig) -> int:
    _require_speech_edition(cfg, "benchmark")
    from a8vc.runtime.audio8_onnx import Audio8OnnxRuntime
    from a8vc.voices.store import VoiceLibrary

    rt_cfg = cfg.runtime.model_copy(deep=True)
    if args.provider is not None:
        rt_cfg.provider = args.provider
    if args.threads is not None:
        rt_cfg.threads = args.threads
    if args.ar_threads is not None:
        rt_cfg.ar_threads = args.ar_threads
    if args.codec_threads is not None:
        rt_cfg.codec_threads = args.codec_threads
    if args.first_chunk_frames is not None:
        rt_cfg.first_chunk_frames = args.first_chunk_frames
    if args.chunk_frames is not None:
        rt_cfg.chunk_frames = args.chunk_frames
    if args.context_frames is not None:
        rt_cfg.stream_context_frames = args.context_frames
    if args.guard_frames is not None:
        rt_cfg.stream_guard_frames = args.guard_frames
    if args.kv_max_seq_len is not None:
        rt_cfg.slow_kv_max_seq_len = args.kv_max_seq_len
    if args.no_global_pool:
        rt_cfg.use_global_thread_pool = False
    if args.no_pipeline:
        rt_cfg.pipeline_decode = False

    lib = VoiceLibrary(cfg.paths.voices_dir)
    pack = lib.load(args.voice)
    rt = Audio8OnnxRuntime(cfg.paths.model_dir, rt_cfg)

    runs_data: list[dict[str, Any]] = []
    if not args.as_json:
        print(
            f"Benchmarking voice={pack.voice_id} ({pack.manifest.num_frames} ref frames) "
            f"runs={args.runs} provider={rt.active_provider}"
        )
        print(
            f"  Plan: global_pool={rt.global_pool_threads if rt.use_global_thread_pool else False} "
            f"ar_threads={rt.ar_threads} codec_threads={rt.codec_threads} "
            f"kv_seq={rt.active_max_seq_len} pipeline={rt.cfg.pipeline_decode} "
            f"first_chunk={rt.cfg.first_chunk_frames} chunk={rt.cfg.chunk_frames} "
            f"ctx={rt.cfg.stream_context_frames} guard={rt.cfg.stream_guard_frames} "
            f"iob=({rt._slow_iobs is not None}/{rt._fast_iob is not None})"
        )
    for i in range(1, max(1, args.runs) + 1):
        _, m = rt.synthesize(args.text, pack, seed=42 + i)
        rss = get_process_rss_mb()
        label = "cold" if not m.cache_hit else "cached"
        runs_data.append(
            {
                "run": i,
                "mode": label,
                "cache_hit": m.cache_hit,
                "num_frames": m.num_frames,
                "num_chunks": m.num_chunks,
                "audio_seconds": m.audio_seconds,
                "prefill_ms": m.prefill_ms,
                "ttfa_ms": m.ttfa_ms,
                "total_ms": m.total_ms,
                "rtf": m.rtf,
                "total_stall_ms": m.total_stall_ms,
                "max_stall_ms": m.max_stall_ms,
                "rss_mb": rss,
            }
        )
        if not args.as_json:
            print(
                f"  Run {i} [{label:<6}]: prefill={m.prefill_ms:>7.1f}ms  ttfa={m.ttfa_ms:>7.1f}ms  "
                f"total={m.total_ms:>7.1f}ms  audio={m.audio_seconds:>5.2f}s  RTF={m.rtf:.3f}  "
                f"chunks={m.num_chunks:<2}  stall={m.total_stall_ms:>6.1f}ms (max {m.max_stall_ms:.1f})  "
                f"RSS={rss:.1f}MB"
            )

    warm_runs = [r for r in runs_data if r["cache_hit"]]
    summary: dict[str, Any] = {}
    if warm_runs:
        summary = {
            "warm_runs": len(warm_runs),
            "avg_prefill_ms": round(sum(r["prefill_ms"] for r in warm_runs) / len(warm_runs), 2),
            "avg_ttfa_ms": round(sum(r["ttfa_ms"] for r in warm_runs) / len(warm_runs), 2),
            "avg_total_ms": round(sum(r["total_ms"] for r in warm_runs) / len(warm_runs), 2),
            "avg_rtf": round(sum(r["rtf"] for r in warm_runs) / len(warm_runs), 3),
            "avg_total_stall_ms": round(
                sum(r["total_stall_ms"] for r in warm_runs) / len(warm_runs), 2
            ),
        }

    report = {
        "voice_id": pack.voice_id,
        "ref_frames": pack.manifest.num_frames,
        "text": args.text,
        "active_provider": rt.active_provider,
        "session_providers": rt.session_providers,
        "plan": {
            "use_global_thread_pool": rt.use_global_thread_pool,
            "global_pool_threads": rt.global_pool_threads,
            "ar_threads": rt.ar_threads,
            "codec_threads": rt.codec_threads,
            "active_max_seq_len": rt.active_max_seq_len,
            "pipeline_decode": rt.cfg.pipeline_decode,
            "first_chunk_frames": rt.cfg.first_chunk_frames,
            "chunk_frames": rt.cfg.chunk_frames,
            "stream_context_frames": rt.cfg.stream_context_frames,
            "stream_guard_frames": rt.cfg.stream_guard_frames,
            "iobinding_slow": rt._slow_iobs is not None,
            "iobinding_fast": rt._fast_iob is not None,
        },
        "runs": runs_data,
        "warm_summary": summary,
        "prefix_cache": rt.cache_stats(),
    }
    if args.as_json:
        _print_json(report)
    else:
        if summary:
            print(
                f"  Warm avg ({summary['warm_runs']} runs): "
                f"prefill={summary['avg_prefill_ms']:.1f}ms  ttfa={summary['avg_ttfa_ms']:.1f}ms  "
                f"RTF={summary['avg_rtf']:.3f}  stall={summary['avg_total_stall_ms']:.1f}ms"
            )
        print(f"Prefix cache: {report['prefix_cache']}")
    rt.close()
    return 0


def _cmd_rvc(args: argparse.Namespace, cfg: AppConfig) -> int:
    _require_rvc_edition(cfg, f"rvc {args.rvc_cmd}")

    import numpy as np

    from a8vc.audio.io import load_audio
    from a8vc.engine.rvc import RVCVCEngine
    from a8vc.rvc.runtime import RVCRuntime
    from a8vc.rvc.voices import RVCVoiceStore

    store = RVCVoiceStore(cfg.paths.rvc_voices_dir)

    if args.rvc_cmd == "list":
        voices = store.list_voices()
        if not voices:
            print(f"No RVC .onnx voice models found in {store.root}")
            print("Tip: run `a8rvc rvc import <model.onnx>` or train one with `training/rvc/train_rvc.py`.")
            return 0
        for v in voices:
            mb = v["size_bytes"] / (1024 * 1024)
            print(
                f"- {v['voice_id']:<20} name={v['name']}  ver={v['version']}  "
                f"sr={v['sample_rate']}Hz  f0={v['f0']}  pitch={v['default_f0_up_key']:+.1f}  size={mb:.1f}MB"
            )
        return 0

    if args.rvc_cmd == "import":
        pack = store.import_onnx_file(
            args.onnx_path,
            voice_id=args.voice_id or None,
            name=args.name or None,
            description=args.description,
            sample_rate=args.sample_rate if args.sample_rate > 0 else None,
            default_f0_up_key=args.default_pitch,
            overwrite=args.overwrite,
        )
        print(
            f"Imported RVC voice '{pack.voice_id}' -> {pack.model_path} "
            f"({pack.metadata.version}, {pack.metadata.sample_rate}Hz, f0={pack.metadata.f0})"
        )
        return 0

    if args.rvc_cmd == "convert":
        if args.f0:
            cfg.rvc.f0_method = args.f0
        pack = store.load(args.voice)
        rt = RVCRuntime(cfg.paths.rvc_model_dir, cfg.rvc, cfg.runtime)
        try:
            audio, sr = load_audio(args.in_path)
            res = rt.convert_audio_offline(
                audio,
                sr,
                pack,
                f0_up_key=args.pitch,
                rms_mix_rate=args.rms_mix,
            )
            save_wav(args.out_path, res.audio, res.sample_rate)
            dur = res.audio.size / max(1, res.sample_rate)
            print(
                f"Converted {args.in_path} -> {args.out_path} ({dur:.2f}s @ {res.sample_rate}Hz) | "
                f"CV={res.contentvec_ms:.1f}ms F0={res.f0_ms:.1f}ms NetG={res.generator_ms:.1f}ms "
                f"total={res.total_ms:.1f}ms"
            )
        finally:
            rt.close()
        return 0

    if args.rvc_cmd == "benchmark":
        if args.provider:
            cfg.runtime.provider = args.provider
        if args.f0:
            cfg.rvc.f0_method = args.f0
        if args.block_ms is not None:
            cfg.rvc.block_ms = args.block_ms
        if args.extra_ms is not None:
            cfg.rvc.extra_context_ms = args.extra_ms
        if args.vocoder_ctx_ms is not None:
            cfg.rvc.vocoder_context_ms = args.vocoder_ctx_ms

        pack = store.load(args.voice)
        rt = RVCRuntime(cfg.paths.rvc_model_dir, cfg.rvc, cfg.runtime)
        engine = RVCVCEngine(runtime=rt, cfg=cfg.rvc)
        try:
            warm_ms = engine.set_voice(pack, warm=True)
            sr = 16000
            block_n = int(round(cfg.rvc.block_ms * sr / 1000.0))
            n_blocks = max(3, int(args.blocks))
            total_n = block_n * n_blocks
            t = np.arange(total_n, dtype=np.float32) / sr
            sig = (
                0.25 * np.sin(2.0 * np.pi * 220.0 * t)
                + 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
                + 0.06 * np.sin(2.0 * np.pi * 660.0 * t)
            ).astype(np.float32)

            compute_ms_list: list[float] = []
            total_lat_list: list[float] = []
            for idx in range(n_blocks):
                blk = sig[idx * block_n : (idx + 1) * block_n]
                for ev in engine.process_audio(blk, sr):
                    if idx >= 1:
                        compute_ms_list.append(ev.prefill_ms)
                        total_lat_list.append(ev.ttfa_ms)

            avg_compute = float(np.mean(compute_ms_list)) if compute_ms_list else 0.0
            p95_compute = float(np.percentile(compute_ms_list, 95)) if compute_ms_list else 0.0
            avg_lat = float(np.mean(total_lat_list)) if total_lat_list else 0.0
            rtf = avg_compute / max(1.0, float(cfg.rvc.block_ms))
            report = {
                "voice_id": pack.voice_id,
                "output_sample_rate": engine.output_sample_rate,
                "warm_ms": round(warm_ms, 2),
                "block_ms": cfg.rvc.block_ms,
                "extra_context_ms": cfg.rvc.extra_context_ms,
                "vocoder_context_ms": cfg.rvc.vocoder_context_ms,
                "f0_method": rt.f0_method,
                "avg_compute_ms": round(avg_compute, 2),
                "p95_compute_ms": round(p95_compute, 2),
                "avg_est_e2e_latency_ms": round(avg_lat, 2),
                "rtf": round(rtf, 3),
                "realtime_capable": rtf < 1.0,
                "rss_mb": get_process_rss_mb(),
                "stats": engine.stats(),
            }
            if args.as_json:
                _print_json(report)
            else:
                print(
                    f"RVC Streaming Benchmark [{pack.voice_id}] "
                    f"(f0={rt.f0_method}, block={cfg.rvc.block_ms}ms, extra={cfg.rvc.extra_context_ms}ms, "
                    f"voc_ctx={cfg.rvc.vocoder_context_ms}ms):"
                )
                print(
                    f"  Compute avg={avg_compute:.1f}ms  p95={p95_compute:.1f}ms  "
                    f"RTF={rtf:.3f}x  Est E2E Latency={avg_lat:.1f}ms  RSS={report['rss_mb']:.1f}MB"
                )
        finally:
            rt.close()
        return 0

    return 1


def _cmd_live(args: argparse.Namespace, cfg: AppConfig) -> int:
    spec = cfg.edition_spec
    mode = (args.mode or cfg.engine.mode or spec.default_engine_mode).strip().lower()
    if mode == "rvc":
        _require_rvc_edition(cfg, "live --mode rvc")
    else:
        _require_speech_edition(cfg, "live --mode cascaded")

    in_dev = _parse_device_arg(args.input_device) or cfg.audio.input_device
    out_dev = _parse_device_arg(args.output_device) or cfg.audio.output_device

    if mode == "rvc":
        from a8vc.engine.rvc import RVCVCEngine, StreamingRVCWorker
        from a8vc.rvc.runtime import RVCRuntime
        from a8vc.rvc.voices import RVCVoiceStore

        if args.pitch is not None:
            cfg.rvc.f0_up_key = args.pitch
        if args.block_ms is not None:
            cfg.rvc.block_ms = args.block_ms
        if args.extra_ms is not None:
            cfg.rvc.extra_context_ms = args.extra_ms
        if args.f0 is not None:
            cfg.rvc.f0_method = args.f0
        if args.noise_gate is not None:
            cfg.rvc.noise_gate_db = args.noise_gate

        rvc_store = RVCVoiceStore(cfg.paths.rvc_voices_dir)
        initial_rvc = rvc_store.load(args.voice)
        rvc_rt = RVCRuntime(cfg.paths.rvc_model_dir, cfg.rvc, cfg.runtime)
        rvc_engine = RVCVCEngine(runtime=rvc_rt, cfg=cfg.rvc)
        warm_ms = rvc_engine.set_voice(initial_rvc, warm=True)
        print(
            f"[RVC] Active voice: {initial_rvc.voice_id} ({rvc_engine.output_sample_rate}Hz, "
            f"f0={rvc_rt.f0_method}, block={cfg.rvc.block_ms}ms, pitch={cfg.rvc.f0_up_key:+.1f}, "
            f"warm={warm_ms:.1f}ms, RSS={get_process_rss_mb():.1f}MB)"
        )
        bridge: LocalAudioBridge | None = None

        def _on_rvc_event(event: VCOutputEvent) -> None:
            if event.audio.size > 0 and bridge is not None:
                bridge.playback.push(event.audio, source_sr=event.sample_rate)

        rvc_worker = StreamingRVCWorker(rvc_engine, _on_rvc_event)
        bridge = LocalAudioBridge(
            on_input_chunk=rvc_worker.submit_audio,
            input_sample_rate=cfg.audio.input_sample_rate,
            output_sample_rate=rvc_engine.output_sample_rate,
            input_block_ms=cfg.audio.input_block_ms,
            input_device=in_dev,
            output_device=out_dev,
        )
        rvc_worker.start()
        bridge.start()
        print("RVC live voice changer started! Commands: '<voice_id>', 'pitch <semitones>', 'list', 'stats', 'q'.")
        try:
            while True:
                cmd = input(f"{spec.cli_name}[rvc]> ").strip()
                if cmd in {"q", "quit", "exit"}:
                    break
                if cmd == "list":
                    for item in rvc_store.list_voices():
                        print(f"  - {item['voice_id']} ({item.get('name', '')}, {item['sample_rate']}Hz)")
                    continue
                if cmd == "stats":
                    _print_json(rvc_engine.stats())
                    continue
                if cmd.startswith("pitch "):
                    try:
                        val = float(cmd.split(None, 1)[1])
                        updated = rvc_engine.update_params(f0_up_key=val)
                        print(f"Updated pitch -> {updated['f0_up_key']:+.1f} semitones")
                    except Exception as exc:
                        print(f"Invalid pitch: {exc}")
                    continue
                if cmd:
                    try:
                        nxt = rvc_store.load(cmd)
                        rvc_engine.cancel()
                        bridge.playback.clear()
                        ms = rvc_engine.set_voice(nxt, warm=True)
                        print(f"Switched RVC voice -> {nxt.voice_id} (warm={ms:.1f}ms)")
                    except Exception as exc:
                        print(f"Failed to switch RVC voice: {exc}")
        except (KeyboardInterrupt, EOFError):
            pass
        finally:
            bridge.stop()
            rvc_worker.stop()
            rvc_rt.close()
        return 0

    from a8vc.asr.sherpa import create_asr
    from a8vc.audio.vad import SpeechSegmenter, create_vad
    from a8vc.engine.cascaded import CascadedVCEngine, RealtimeVCWorker
    from a8vc.runtime.audio8_onnx import Audio8OnnxRuntime
    from a8vc.voices.store import VoiceLibrary

    lib = VoiceLibrary(cfg.paths.voices_dir)
    initial_pack = lib.load(args.voice)
    rt = Audio8OnnxRuntime(cfg.paths.model_dir, cfg.runtime)
    asr = create_asr(cfg.asr, cfg.paths.asr_model_dir)
    vad = create_vad(cfg.vad, cfg.paths.vad_model_path)
    segmenter = SpeechSegmenter(
        vad=vad,
        sample_rate=cfg.audio.input_sample_rate,
        speech_start_ms=cfg.vad.speech_start_ms,
        min_silence_ms=cfg.vad.min_silence_ms,
        pre_speech_ms=cfg.vad.pre_speech_ms,
        min_segment_ms=cfg.vad.min_segment_ms,
        max_segment_ms=cfg.vad.max_segment_ms,
    )
    engine = CascadedVCEngine(
        synthesizer=rt,
        asr=asr,
        segmenter=segmenter,
        crossfade_ms=cfg.audio.crossfade_ms,
    )

    warm_ms = engine.set_voice(initial_pack, warm=True)
    print(
        f"Active voice: {initial_pack.voice_id} (warmed prefix cache in {warm_ms:.1f} ms, "
        f"RSS={get_process_rss_mb():.1f} MB)"
    )

    bridge = None

    def _on_vc_event(event: VCOutputEvent) -> None:
        if event.transcript:
            print(f"[ASR {event.asr_ms:.0f}ms] {event.transcript}", flush=True)
        if event.audio.size > 0 and bridge is not None:
            bridge.playback.push(event.audio, source_sr=event.sample_rate)
        if event.is_final:
            print(
                f"[Speech {event.voice_id}] prefill={event.prefill_ms:.0f}ms "
                f"({'cached' if event.cache_hit else 'cold'}) ttfa={event.ttfa_ms:.0f}ms",
                flush=True,
            )

    worker = RealtimeVCWorker(
        engine,
        _on_vc_event,
        max_pending_segments=cfg.engine.max_pending_segments,
    )
    bridge = LocalAudioBridge(
        on_input_chunk=worker.submit_audio,
        input_sample_rate=cfg.audio.input_sample_rate,
        output_sample_rate=cfg.audio.output_sample_rate,
        input_block_ms=cfg.audio.input_block_ms,
        input_device=in_dev,
        output_device=out_dev,
    )

    worker.start()
    bridge.start()
    print("Live ASR->TTS started! Type a voice_id to hot-switch, 'list' to view voices, or 'q' to quit.")
    try:
        while True:
            cmd = input(f"{spec.cli_name}> ").strip()
            if cmd in {"q", "quit", "exit"}:
                break
            if cmd == "list":
                for item in lib.list_voices():
                    print(f"  - {item['voice_id']} ({item.get('name', '')})")
                continue
            if cmd == "stats":
                _print_json(engine.stats())
                continue
            if cmd:
                try:
                    new_pack = lib.load(cmd)
                    engine.cancel()
                    bridge.playback.clear()
                    ms = engine.set_voice(new_pack, warm=True)
                    print(f"Switched voice -> {new_pack.voice_id} (warm={ms:.1f}ms)")
                except Exception as exc:
                    print(f"Failed to switch voice: {exc}")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        bridge.stop()
        worker.stop()
        engine.close()
    return 0


def _cmd_serve(args: argparse.Namespace, cfg: AppConfig) -> int:
    import uvicorn

    from a8vc.server.app import create_app

    if args.host is not None:
        cfg.server.host = args.host
    if args.port is not None:
        cfg.server.port = args.port
    if args.voice is not None:
        cfg.server.default_voice = args.voice

    app = create_app(cfg)
    spec = cfg.edition_spec
    print(f"Starting {spec.display_title} [{spec.id}] at http://{cfg.server.host}:{cfg.server.port}")
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="info")
    return 0


def _cmd_desktop(args: argparse.Namespace, *, edition: str | None = None) -> int:
    import os

    from a8vc.desktop import launch_desktop

    if args.portable:
        os.environ["A8VC_PORTABLE"] = "1"
    resolved_ed = getattr(args, "desktop_edition", None) or edition
    cfg = load_config(args.config, desktop=True, edition=resolved_ed)
    if args.voice:
        cfg.server.default_voice = args.voice
    return launch_desktop(
        cfg,
        host=args.host,
        port=args.port,
        use_browser=args.browser,
        import_voice_file=args.voice_file,
    )


def _cmd_download(args: argparse.Namespace, cfg: AppConfig) -> int:
    from pathlib import Path

    from a8vc.models_manager import (
        AUDIO8_ONNX_REPO,
        HF_MIRROR_ENDPOINT,
        download_hf_snapshot,
        download_rvc_base_models,
        download_sensevoice_asr,
        download_silero_vad,
        inspect_models,
    )

    spec = cfg.edition_spec
    want_audio8 = bool(spec.enable_speech and (args.audio8_onnx or args.download_all))
    want_asr = bool(spec.enable_speech and (args.asr_sensevoice or args.download_all))
    want_vad = bool(spec.enable_speech and (args.silero_vad or args.download_all))
    want_rvc = bool(
        spec.enable_rvc
        and (args.rvc or args.rvc_hq or (args.download_all and not spec.enable_speech))
    )
    if not any([want_audio8, want_asr, want_vad, want_rvc]):
        _print_json(inspect_models(cfg))
        if spec.id == "rvc":
            print("\nTip: run `a8rvc download --rvc` (or `--rvc-hq` for GPU FP32).")
        elif spec.id == "speech":
            print("\nTip: run `a8speech download --all` (Audio8-0.1B + SenseVoice ASR + Silero VAD).")
        else:
            print("\nTip: run `a8vc download --rvc` (real-time RVC) or `a8vc download --all` (Audio8-TTS).")
        return 0

    endpoint = args.hf_endpoint.strip() or (HF_MIRROR_ENDPOINT if args.mirror else None)
    if want_audio8:
        print(f"Downloading {AUDIO8_ONNX_REPO} -> {cfg.paths.model_dir} ...")
        ignore = ["registration/*"] if args.no_registration else None
        download_hf_snapshot(
            AUDIO8_ONNX_REPO,
            Path(cfg.paths.model_dir),
            ignore_patterns=ignore,
            hf_endpoint=endpoint,
        )
    if want_asr:
        print(f"Downloading SenseVoice INT8 ASR -> {cfg.paths.asr_model_dir} ...")
        download_sensevoice_asr(Path(cfg.paths.asr_model_dir))
    if want_vad:
        print(f"Downloading Silero VAD -> {cfg.paths.vad_model_path} ...")
        download_silero_vad(Path(cfg.paths.vad_model_path))
    if want_rvc:
        print(f"Downloading RVC v2 pure-ONNX base models -> {cfg.paths.rvc_model_dir} ...")
        download_rvc_base_models(
            Path(cfg.paths.rvc_model_dir),
            hq_fp32=bool(args.rvc_hq),
            include_rmvpe=bool(args.rvc_hq),
            hf_endpoint=endpoint,
        )

    print("Download complete! Model status:")
    _print_json(inspect_models(cfg))
    return 0


def _cmd_info(args: argparse.Namespace, cfg: AppConfig) -> int:
    import platform

    from a8vc.models_manager import inspect_models
    from a8vc.paths import get_data_dir, is_frozen, is_portable_mode
    from a8vc.runtime.providers import probe_provider_info

    spec = cfg.edition_spec
    provider_info = probe_provider_info(cfg.runtime.provider)
    models = inspect_models(cfg)
    payload = {
        "version": __version__,
        "edition": spec.id,
        "app_name": spec.app_name,
        "capabilities": spec.capabilities,
        "platform": sys.platform,
        "platform_release": platform.platform(),
        "is_frozen": is_frozen(),
        "is_portable": is_portable_mode(),
        "data_dir": str(get_data_dir(edition=spec.id)),
        "configured_provider": cfg.runtime.provider,
        "asr_provider": cfg.asr.provider if spec.enable_speech else None,
        **provider_info,
        "models_ready_for_vc": models["ready_for_vc"],
        "models_ready_for_rvc": models["ready_for_rvc"],
        "models_ready_for_rvc_base": models["ready_for_rvc_base"],
        "models": models,
    }
    if args.as_json:
        _print_json(payload)
        return 0

    print(f"{spec.app_name} [{spec.id}] v{payload['version']} ({payload['platform_release']})")
    print(f"  Frozen / Portable   : frozen={payload['is_frozen']} portable={payload['is_portable']}")
    print(f"  Data dir            : {payload['data_dir']}")
    print(f"  Configured provider : runtime={payload['configured_provider']} asr={payload['asr_provider']}")
    print(f"  ORT version / flavor: {payload['ort_version']} ({payload['ort_flavor']})")
    print(f"  Available providers : {', '.join(payload['available_providers']) or '(none)'}")
    print(f"  Resolved providers  : {', '.join(payload['resolved_providers'])}")
    if payload["cuda_dll_dirs"]:
        print(f"  Detected CUDA dirs  : {', '.join(payload['cuda_dll_dirs'])}")
    if spec.enable_speech:
        print(f"  Models ready (Speech): tts={models['ready_for_tts']} asr_tts={models['ready_for_vc']}")
    if spec.enable_rvc:
        print(f"  Models ready (RVC)   : base={models['ready_for_rvc_base']} full={models['ready_for_rvc']}")
    return 0


def _cmd_self_check(args: argparse.Namespace, cfg: AppConfig) -> int:
    from a8vc.selfcheck import run_self_check

    report = run_self_check(cfg)
    if args.as_json:
        _print_json(report)
        return 0 if report["ok"] else 1

    spec = cfg.edition_spec
    print(
        f"{spec.app_name} [{spec.id}] self-check: {report['passed']}/{report['total']} passed "
        f"({'OK' if report['ok'] else 'FAILED'})"
    )
    for item in report["checks"]:
        mark = "PASS" if item["ok"] else "FAIL"
        print(f"  [{mark}] {item['name']} ({item['elapsed_ms']:.1f}ms): {item['detail']}")
    return 0 if report["ok"] else 1


def _cmd_lint(args: argparse.Namespace) -> int:
    from a8vc.lint.runner import run_lint_cli

    return run_lint_cli(args)


def main(argv: list[str] | None = None, *, default_edition: str | None = None) -> int:
    _configure_stdio()
    prog_edition = default_edition or detect_active_edition()
    parser = _build_parser(prog_edition=prog_edition, default_edition=default_edition)
    args = parser.parse_args(argv)
    resolved_edition = args.edition or default_edition

    if args.command == "desktop":
        return _cmd_desktop(args, edition=resolved_edition)
    if args.command == "lint":
        return _cmd_lint(args)

    serve_ed = getattr(args, "serve_edition", None)
    cfg = load_config(args.config, edition=serve_ed or resolved_edition)

    if args.command == "voice":
        return _cmd_voice(args, cfg)
    if args.command == "devices":
        return _cmd_devices()
    if args.command == "info":
        return _cmd_info(args, cfg)
    if args.command == "self-check":
        return _cmd_self_check(args, cfg)
    if args.command == "synth":
        return _cmd_synth(args, cfg)
    if args.command == "speak":
        return _cmd_speak(args, cfg)
    if args.command == "benchmark":
        return _cmd_benchmark(args, cfg)
    if args.command == "live":
        return _cmd_live(args, cfg)
    if args.command == "rvc":
        return _cmd_rvc(args, cfg)
    if args.command == "serve":
        return _cmd_serve(args, cfg)
    if args.command == "download":
        return _cmd_download(args, cfg)
    return 1


def main_speech(argv: list[str] | None = None) -> int:
    """Entry point for `a8speech` (Audio8-Speech AI Voice Output edition)."""
    return main(argv, default_edition="speech")


def main_rvc(argv: list[str] | None = None) -> int:
    """Entry point for `a8rvc` (Audio8-RVC Real-Time Voice Changer edition)."""
    return main(argv, default_edition="rvc")


if __name__ == "__main__":
    sys.exit(main())
