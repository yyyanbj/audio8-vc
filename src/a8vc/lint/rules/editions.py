"""Dual-edition isolation and packaging consistency lint rules (EDxxx)."""

from __future__ import annotations

import re

from a8vc.lint.core import LintContext, LintFinding, register_rule


@register_rule(
    "ED001",
    title="Dual editions (Audio8-Speech & Audio8-RVC) must have distinct UIs, icons, Inno GUIDs, and PyInstaller excludes",
    category="editions",
    description=(
        "Verifies `speech` (Audio8-Speech) and `rvc` (Audio8-RVC) maintain separate HTML UIs, "
        "synced icon sets, distinct Inno Setup AppId GUIDs for side-by-side Windows installation, "
        "and strict PyInstaller module exclusions."
    ),
    history="Added when splitting into Audio8-Speech (TTS + ASR->TTS) and Audio8-RVC (real-time VC).",
)
def check_dual_edition_assets_and_packaging(ctx: LintContext) -> list[LintFinding]:
    findings: list[LintFinding] = []

    # 1. Edition HTML files must exist
    for rel in (
        "src/a8vc/server/static/speech.html",
        "src/a8vc/server/static/rvc.html",
    ):
        if not ctx.exists(rel):
            findings.append(
                LintFinding(
                    rule_id="ED001",
                    path=rel,
                    message=f"Missing edition WebUI template `{rel}`.",
                )
            )

    # 2. Edition icons must exist and stay synced with server/static
    icon_pairs = [
        ("packaging/windows/assets/audio8_speech.ico", "src/a8vc/server/static/favicon_speech.ico"),
        ("packaging/windows/assets/audio8_speech.png", "src/a8vc/server/static/icon_speech.png"),
        ("packaging/windows/assets/audio8_speech.svg", "src/a8vc/server/static/icon_speech.svg"),
        ("packaging/windows/assets/audio8_rvc.ico", "src/a8vc/server/static/favicon_rvc.ico"),
        ("packaging/windows/assets/audio8_rvc.png", "src/a8vc/server/static/icon_rvc.png"),
        ("packaging/windows/assets/audio8_rvc.svg", "src/a8vc/server/static/icon_rvc.svg"),
    ]
    for pkg_rel, web_rel in icon_pairs:
        p1 = ctx.resolve(pkg_rel)
        p2 = ctx.resolve(web_rel)
        if not p1.is_file():
            findings.append(
                LintFinding(
                    rule_id="ED001",
                    path=pkg_rel,
                    message=f"Missing edition icon asset `{pkg_rel}`.",
                    hint="Run `uv run python packaging/windows/generate_icon.py`.",
                )
            )
            continue
        if not p2.is_file():
            findings.append(
                LintFinding(
                    rule_id="ED001",
                    path=web_rel,
                    message=f"Missing synced edition static icon `{web_rel}`.",
                    hint="Run `uv run python packaging/windows/generate_icon.py`.",
                )
            )
            continue
        if p1.read_bytes() != p2.read_bytes():
            findings.append(
                LintFinding(
                    rule_id="ED001",
                    path=web_rel,
                    message=f"Edition static icon `{web_rel}` is out of sync with `{pkg_rel}`.",
                    hint="Re-run `uv run python packaging/windows/generate_icon.py`.",
                )
            )

    # 3. Inno Setup must define distinct AppId GUIDs for speech, rvc, and full
    iss_rel = "packaging/windows/installer.iss"
    iss_text = ctx.read_text(iss_rel)
    if iss_text is not None:
        guids = set(re.findall(r"\{\{[0-9A-Fa-f-]{36}\}", iss_text))
        if len(guids) < 3:
            findings.append(
                LintFinding(
                    rule_id="ED001",
                    path=iss_rel,
                    message=(
                        f"installer.iss defines only {len(guids)} distinct AppId GUID(s); "
                        "need 3 distinct GUIDs (speech, rvc, full) so Audio8-Speech and Audio8-RVC "
                        "can be installed side-by-side."
                    ),
                )
            )

    # 4. PyInstaller spec must enforce opposite-edition excludes
    spec_rel = "packaging/windows/audio8_vc.spec"
    spec_text = ctx.read_text(spec_rel)
    if spec_text is not None:
        for token in ('"sherpa_onnx"', '"tokenizers"', '"a8vc.voices"', '"a8vc.rvc"'):
            if token not in spec_text:
                findings.append(
                    LintFinding(
                        rule_id="ED001",
                        path=spec_rel,
                        message=f"audio8_vc.spec is missing edition exclusion token {token}.",
                    )
                )

    return findings


@register_rule(
    "ED002",
    title="RVC runtime modules must never import speech-only modules (sherpa_onnx, tokenizers, a8vc.voices, a8vc.asr)",
    category="editions",
    description=(
        "Ensures Audio8-RVC builds can completely exclude `sherpa_onnx`, `tokenizers`, `a8vc.asr`, "
        "`a8vc.voices`, and `a8vc.runtime.audio8_onnx` without runtime ImportError."
    ),
    history="Prevents accidental coupling between Audio8-RVC and Audio8-Speech modules.",
)
def check_rvc_module_isolation(ctx: LintContext) -> list[LintFinding]:
    findings: list[LintFinding] = []
    rvc_files = list(ctx.glob("src/a8vc/rvc/*.py"))
    if ctx.exists("src/a8vc/engine/rvc.py"):
        rvc_files.append("src/a8vc/engine/rvc.py")

    forbidden = re.compile(
        r"^\s*(?:import|from)\s+(?:sherpa_onnx|tokenizers|a8vc\.voices|a8vc\.asr|a8vc\.runtime\.audio8_onnx|a8vc\.engine\.cascaded)\b",
        re.MULTILINE,
    )
    for rel in rvc_files:
        text = ctx.read_text(rel) or ""
        m = forbidden.search(text)
        if m:
            line = text.count("\n", 0, m.start()) + 1
            findings.append(
                LintFinding(
                    rule_id="ED002",
                    path=rel,
                    line=line,
                    message=f"RVC module imports speech-only dependency: `{m.group(0).strip()}`.",
                    hint="Use shared lightweight modules (`a8vc.ids`, `a8vc.sysinfo`, `a8vc.runtime.providers`).",
                )
            )
    return findings
