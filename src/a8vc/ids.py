"""Lightweight shared voice-ID validation and format constants.

Kept dependency-free so both `speech` (Audio8-Speech) and `rvc` (Audio8-RVC) editions can
validate identifiers without cross-importing each other's modules.
"""

from __future__ import annotations

import re

A8VOICE_EXT = ".a8voice"
A8VOICE_FORMAT = "a8voice"
A8VOICE_SCHEMA_VERSION = 1

_VOICE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")


def validate_voice_id(voice_id: str) -> str:
    """Validate that voice_id is a safe single-component identifier."""
    cleaned = voice_id.strip()
    if not cleaned or cleaned in {".", ".."} or not _VOICE_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid voice_id {voice_id!r}: must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,63}}$"
        )
    return cleaned
