"""ONNX Runtime, Silero VAD, ASR, and GPU provider safety lint rules (RTxxx)."""

from __future__ import annotations

import ast
import re
import tomllib

from a8vc.lint.core import LintContext, LintFinding, register_rule


@register_rule(
    "RT001",
    title="SileroVADOnnx must support sherpa ('x','h','c'), v5 ('input','state'), and v4 ('input','sr','h','c') exports",
    category="runtime",
    description=(
        "Different Silero VAD ONNX exports expose different input/output tensor names. "
        "`SileroVADOnnx` must inspect model inputs dynamically and `create_vad` must accept `str | Path` "
        "and safely fall back to EnergyVAD in `auto` mode."
    ),
    history=(
        "v0.2.0 hardcoded 'input'/'sr' inputs and crashed with `Missing required input 'x'` on the "
        "first frame of downloaded silero_vad.onnx; create_vad also crashed when passed a str path."
    ),
)
def check_vad_multi_signature(ctx: LintContext) -> list[LintFinding]:
    rel = "src/a8vc/audio/vad.py"
    text = ctx.read_text(rel)
    tree = ctx.parse_python(rel)
    if text is None or tree is None:
        return [LintFinding(rule_id="RT001", path=rel, message="Missing src/a8vc/audio/vad.py.")]

    findings: list[LintFinding] = []
    silero_cls: ast.ClassDef | None = None
    create_vad_fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SileroVADOnnx":
            silero_cls = node
        elif isinstance(node, ast.FunctionDef) and node.name == "create_vad":
            create_vad_fn = node

    if silero_cls is None:
        return [
            LintFinding(
                rule_id="RT001",
                path=rel,
                message="SileroVADOnnx class not found in src/a8vc/audio/vad.py.",
            )
        ]

    # Gather all string literals inside SileroVADOnnx
    literals = {
        n.value
        for n in ast.walk(silero_cls)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    for required_tensor in ("x", "input", "state", "h", "c"):
        if required_tensor not in literals:
            findings.append(
                LintFinding(
                    rule_id="RT001",
                    path=rel,
                    line=silero_cls.lineno,
                    message=f"SileroVADOnnx does not handle tensor name `{required_tensor}`.",
                    hint="Support sherpa ('x','h','c'), v5 ('input','state'), and v4 ('input','sr','h','c').",
                )
            )

    if create_vad_fn is not None:
        has_path_coerce = any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "Path"
            for n in ast.walk(create_vad_fn)
        )
        has_fallback_try = any(isinstance(n, ast.Try) for n in ast.walk(create_vad_fn))
        if not has_path_coerce:
            findings.append(
                LintFinding(
                    rule_id="RT001",
                    path=rel,
                    line=create_vad_fn.lineno,
                    message="create_vad should coerce `vad_model_path` with `Path(...)` to accept both str and Path.",
                    hint="Convert `vad_model_path` via `Path(vad_model_path)` before calling `.is_file()`.",
                )
            )
        if not has_fallback_try:
            findings.append(
                LintFinding(
                    rule_id="RT001",
                    path=rel,
                    line=create_vad_fn.lineno,
                    message="create_vad(backend='auto') must wrap SileroVADOnnx init in try/except with EnergyVAD fallback.",
                    hint="Catch initialization exceptions in auto mode and fall back to EnergyVAD with a warning.",
                )
            )

    return findings


@register_rule(
    "RT002",
    title="DirectML INT8 AR models must route to CPU and runtime sessions must support CPU fallback",
    category="runtime",
    description=(
        "Audio8 `slow_ar_int8.onnx` and `fast_ar_int8.onnx` contain DynamicQuantizeLinear / MatMulInteger / "
        "ScatterND ops that fail with 80070057 on DirectML GPU. `select_model_provider` must keep INT8 AR "
        "models on CPU while accelerating FP16 codec models on DirectML, and runtime inference must fall back "
        "to CPU on GPU execution errors."
    ),
    history="DirectML builds crashed during AR synthesis on Windows GPUs before per-role provider selection and CPU fallback.",
)
def check_dml_int8_safety(ctx: LintContext) -> list[LintFinding]:
    findings: list[LintFinding] = []

    prov_rel = "src/a8vc/runtime/providers.py"
    prov_tree = ctx.parse_python(prov_rel)
    prov_text = ctx.read_text(prov_rel) or ""
    if prov_tree is None:
        findings.append(LintFinding(rule_id="RT002", path=prov_rel, message="Missing providers.py."))
    else:
        fn_names = {n.name for n in prov_tree.body if isinstance(n, ast.FunctionDef)}
        if "select_model_provider" not in fn_names:
            findings.append(
                LintFinding(
                    rule_id="RT002",
                    path=prov_rel,
                    message="Missing `select_model_provider` guard in providers.py.",
                    hint="Route DirectML INT8 `slow_ar`/`fast_ar` sessions to CPU while keeping FP16 codec on DML.",
                )
            )
        elif "DmlExecutionProvider" not in prov_text or "slow_ar" not in prov_text:
            findings.append(
                LintFinding(
                    rule_id="RT002",
                    path=prov_rel,
                    message="providers.py `select_model_provider` must guard `DmlExecutionProvider` for `slow_ar`/`fast_ar`.",
                )
            )

    rt_rel = "src/a8vc/runtime/audio8_onnx.py"
    rt_text = ctx.read_text(rt_rel) or ""
    if "select_model_provider" not in rt_text:
        findings.append(
            LintFinding(
                rule_id="RT002",
                path=rt_rel,
                message="Audio8OnnxRuntime must call `select_model_provider` when creating ONNX sessions.",
                hint="Use `select_model_provider(provider, model_role=..., precision=...)` for slow_ar/fast_ar/codec_decoder.",
            )
        )
    if "_fallback_session_to_cpu" not in rt_text:
        findings.append(
            LintFinding(
                rule_id="RT002",
                path=rt_rel,
                message="Audio8OnnxRuntime must implement `_fallback_session_to_cpu` for GPU runtime errors.",
                hint="Catch non-CPU session.run() errors and transparently recreate the session on CPUExecutionProvider.",
            )
        )

    return findings


@register_rule(
    "RT003",
    title="onnxruntime must be imported before sherpa_onnx to prevent Windows DLL shadowing",
    category="runtime",
    description=(
        "On Windows, DLLs are cached process-wide by basename (`onnxruntime.dll`). "
        "Importing `onnxruntime` before `sherpa_onnx` guarantees the flavor-matched ORT DLL "
        "(CPU/DirectML/CUDA) is loaded first."
    ),
    history="Importing sherpa_onnx first on Windows risked loading sherpa_onnx's CPU-only onnxruntime.dll before GPU ORT.",
)
def check_ort_imported_before_sherpa(ctx: LintContext) -> list[LintFinding]:
    rel = "src/a8vc/asr/sherpa.py"
    tree = ctx.parse_python(rel)
    if tree is None:
        return [LintFinding(rule_id="RT003", path=rel, message="Missing src/a8vc/asr/sherpa.py.")]

    findings: list[LintFinding] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        ort_line: int | None = None
        sherpa_line: int | None = None
        for sub in ast.walk(node):
            if isinstance(sub, ast.Import):
                for alias in sub.names:
                    if alias.name == "onnxruntime" and ort_line is None:
                        ort_line = sub.lineno
                    if alias.name == "sherpa_onnx" and sherpa_line is None:
                        sherpa_line = sub.lineno
            elif isinstance(sub, ast.ImportFrom):
                if sub.module == "onnxruntime" and ort_line is None:
                    ort_line = sub.lineno
                if sub.module == "sherpa_onnx" and sherpa_line is None:
                    sherpa_line = sub.lineno
        if sherpa_line is not None and (ort_line is None or ort_line > sherpa_line):
            findings.append(
                LintFinding(
                    rule_id="RT003",
                    path=rel,
                    line=sherpa_line,
                    message=(
                        f"`{node.name}` imports `sherpa_onnx` without importing `onnxruntime` first."
                    ),
                    hint="Import `onnxruntime` inside a try/except block before `import sherpa_onnx`.",
                )
            )
    return findings


@register_rule(
    "RT004",
    title="Low-latency ONNX tuning, hybrid INT8 AR routing, IOBinding, and streaming defaults must be preserved",
    category="runtime",
    description=(
        "Audio8-0.1B streaming latency depends on partitioned AR/Codec CPU thread pools "
        "(`compute_thread_plan`), `inter_op_num_threads=1` with active intra-op spinning, "
        "routing dynamic-INT8 Slow/Fast AR to CPU on CUDA/DirectML/CoreML while accelerating "
        "FP16 Codec on GPU, CPU IOBinding, concurrent AR+Codec pipelining, and small "
        "`first_chunk_frames`/`stream_context_frames` defaults."
    ),
    history=(
        "v0.2.2 used serial AR+Codec with stream_context_frames=96, chunk_frames=12, shared "
        "oversubscribed threads, and GPU-routed INT8 AR on CUDA, causing multi-second TTFA and RTF > 4x."
    ),
)
def check_low_latency_runtime_invariants(ctx: LintContext) -> list[LintFinding]:
    findings: list[LintFinding] = []

    prov_rel = "src/a8vc/runtime/providers.py"
    prov_text = ctx.read_text(prov_rel)
    if prov_text is not None:
        for token, msg in (
            ("def compute_thread_plan", "providers.py is missing `compute_thread_plan` AR/Codec thread partitioning."),
            ("def ensure_global_thread_pool", "providers.py is missing `ensure_global_thread_pool` shared ORT thread pool setup."),
            ("use_per_session_threads", "providers.py must set `use_per_session_threads = False` when global thread pool is active."),
            ("inter_op_num_threads", "providers.py must explicitly configure `inter_op_num_threads`."),
            ("session.intra_op.allow_spinning", "providers.py must enable `session.intra_op.allow_spinning` for low-latency steps."),
            ("CUDAExecutionProvider", "providers.py must route dynamic-INT8 AR to CPU when CUDAExecutionProvider is active."),
        ):
            if token not in prov_text:
                findings.append(LintFinding(rule_id="RT004", path=prov_rel, message=msg))

    rt_rel = "src/a8vc/runtime/audio8_onnx.py"
    rt_text = ctx.read_text(rt_rel)
    if rt_text is not None:
        for token, msg in (
            ("compute_thread_plan", "Audio8OnnxRuntime must partition AR/Codec threads via `compute_thread_plan`."),
            ("prepare_compact_slow_ar_model", "Audio8OnnxRuntime must compact Slow-AR KV-cache via `prepare_compact_slow_ar_model`."),
            ("run_with_iobinding", "Audio8OnnxRuntime must support zero-copy CPU `run_with_iobinding` for AR."),
            ("first_chunk_frames", "Audio8OnnxRuntime must support progressive `first_chunk_frames` for minimal TTFA."),
            ("pipeline_decode", "Audio8OnnxRuntime must support concurrent AR+Codec `pipeline_decode`."),
            ("holdback_samples", "Audio8OnnxRuntime must preserve 256-sample overlap crossfade holdback when stream_guard_frames=0."),
        ):
            if token not in rt_text:
                findings.append(LintFinding(rule_id="RT004", path=rt_rel, message=msg))

    toml_rel = "configs/default.toml"
    toml_text = ctx.read_text(toml_rel)
    if toml_text is not None:
        try:
            data = tomllib.loads(toml_text)
        except Exception as exc:
            findings.append(
                LintFinding(
                    rule_id="RT004",
                    path=toml_rel,
                    message=f"Failed to parse {toml_rel}: {exc}",
                )
            )
            return findings
        rt_sec = data.get("runtime", {})
        if not isinstance(rt_sec, dict):
            rt_sec = {}
        if int(rt_sec.get("first_chunk_frames", 99)) > 4:
            findings.append(
                LintFinding(
                    rule_id="RT004",
                    path=toml_rel,
                    message="default.toml `runtime.first_chunk_frames` exceeds 4 frames (regresses TTFA).",
                )
            )
        if int(rt_sec.get("chunk_frames", 99)) > 12:
            findings.append(
                LintFinding(
                    rule_id="RT004",
                    path=toml_rel,
                    message="default.toml `runtime.chunk_frames` exceeds 12 frames (regresses streaming latency).",
                )
            )
        if int(rt_sec.get("stream_context_frames", 999)) > 8:
            findings.append(
                LintFinding(
                    rule_id="RT004",
                    path=toml_rel,
                    message="default.toml `runtime.stream_context_frames` exceeds 8 frames (regresses CPU codec RTF).",
                )
            )
        if rt_sec.get("pipeline_decode") is not True:
            findings.append(
                LintFinding(
                    rule_id="RT004",
                    path=toml_rel,
                    message="default.toml must keep `runtime.pipeline_decode = true` by default.",
                )
            )
        if rt_sec.get("use_global_thread_pool") is not True:
            findings.append(
                LintFinding(
                    rule_id="RT004",
                    path=toml_rel,
                    message="default.toml must keep `runtime.use_global_thread_pool = true` by default.",
                )
            )
        kv_len = int(rt_sec.get("slow_kv_max_seq_len", 0))
        if kv_len <= 0 or kv_len > 1024:
            findings.append(
                LintFinding(
                    rule_id="RT004",
                    path=toml_rel,
                    message="default.toml must enable `runtime.slow_kv_max_seq_len` (e.g. 512) to avoid 2048-slot KV overhead.",
                )
            )

    return findings


@register_rule(
    rule_id="RT005",
    title="Pure-ONNX RVC v2 streaming runtime invariants",
    category="runtime",
    description=(
        "Ensures src/a8vc/rvc/ and src/a8vc/engine/rvc.py remain strictly PyTorch-free, "
        "preserve exact HTK (RMVPE) and Slaney (FCPE) mel filterbank contracts, keep "
        "SOLA overlap-add stitching + skip_head vocoder slicing, and route INT8/q8 RVC "
        "encoders to CPU on GPU providers to prevent DirectML/CUDA MatMulInteger stalls."
    ),
    history=(
        "Introduced with Route A dual-engine RVC v2 support: passing Slaney mel to RMVPE "
        "previously produced a 158.8 Hz pitch error on a 220 Hz tone, and shipping torch "
        "would bloat the Windows installer by >2 GB."
    ),
)
def check_rvc_pure_onnx_invariants(ctx: LintContext) -> list[LintFinding]:
    findings: list[LintFinding] = []

    # 1. Zero PyTorch imports anywhere under src/a8vc/rvc/ or src/a8vc/engine/rvc.py
    rvc_rels = list(ctx.glob("src/a8vc/rvc/*.py"))
    if ctx.exists("src/a8vc/engine/rvc.py"):
        rvc_rels.append("src/a8vc/engine/rvc.py")

    if not rvc_rels:
        findings.append(
            LintFinding(
                rule_id="RT005",
                path="src/a8vc/rvc",
                message="Pure-ONNX RVC runtime modules not found under src/a8vc/rvc/.",
            )
        )
        return findings

    torch_import_re = re.compile(r"^\s*(?:import|from)\s+torch\b", re.MULTILINE)
    for rel in rvc_rels:
        text = ctx.read_text(rel) or ""
        if torch_import_re.search(text):
            findings.append(
                LintFinding(
                    rule_id="RT005",
                    path=rel,
                    message="End-user RVC runtime must NOT import torch (keep pure ONNX Runtime).",
                    hint="Keep PyTorch code exclusively under training/rvc/.",
                )
            )

    # 2. Verify exact mel filterbank contracts for FCPE (Slaney) and RMVPE (HTK)
    f0_rel = "src/a8vc/rvc/f0.py"
    f0_text = ctx.read_text(f0_rel)
    if f0_text is not None:
        if "htk=False" not in f0_text:
            findings.append(
                LintFinding(
                    rule_id="RT005",
                    path=f0_rel,
                    message="FCPEOnnxF0 must use Slaney mel scale (`htk=False`) to preserve exact pitch tracking.",
                )
            )
        if "htk=True" not in f0_text:
            findings.append(
                LintFinding(
                    rule_id="RT005",
                    path=f0_rel,
                    message="RMVPEOnnxF0 must use HTK mel scale (`htk=True`, fmin=30.0) to avoid pitch distortion.",
                )
            )

    # 3. Verify SOLA stitcher + skip_head vocoder slicing + INT8 CPU routing
    rt_rel = "src/a8vc/rvc/runtime.py"
    rt_text = ctx.read_text(rt_rel)
    if rt_text is not None:
        if "skip_head" not in rt_text:
            findings.append(
                LintFinding(
                    rule_id="RT005",
                    path=rt_rel,
                    message="RVCRuntime must preserve `skip_head` vocoder tail slicing for low latency.",
                )
            )
        if "parallel_encoders" not in rt_text:
            findings.append(
                LintFinding(
                    rule_id="RT005",
                    path=rt_rel,
                    message="RVCRuntime must preserve concurrent `parallel_encoders` (ContentVec + F0).",
                )
            )

    cv_rel = "src/a8vc/rvc/contentvec.py"
    cv_text = ctx.read_text(cv_rel)
    if cv_text is not None and "_is_int8_model" not in cv_text:
        findings.append(
            LintFinding(
                rule_id="RT005",
                path=cv_rel,
                message="ContentVecOnnx must guard INT8/q8 models on GPU providers via `_is_int8_model` -> CPU.",
            )
        )

    eng_rel = "src/a8vc/engine/rvc.py"
    eng_text = ctx.read_text(eng_rel)
    if eng_text is not None and "SOLAStitcher" not in eng_text:
        findings.append(
            LintFinding(
                rule_id="RT005",
                path=eng_rel,
                message="RVCVCEngine must use `SOLAStitcher` for phase-coherent low-latency streaming.",
            )
        )

    return findings

