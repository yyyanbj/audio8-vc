"""Voice store for RVC v2 ONNX voice models (`voices/rvc/*.onnx` + optional `.json` sidecar)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from a8vc.voices.format import validate_voice_id

_SAFE_STEM_RE = re.compile(r"[^a-zA-Z0-9_-]+")


class RVCVoiceMetadata(BaseModel):
    """Sidecar metadata for an RVC ONNX voice model."""

    voice_id: str
    name: str
    description: str = ""
    version: str = "v2"
    sample_rate: int = 40000
    f0: bool = True
    speaker_id: int = 0
    default_f0_up_key: float = 0.0
    tags: list[str] = Field(default_factory=list)


@dataclass(slots=True)
class RVCVoicePack:
    """Handle to an installed RVC ONNX voice model."""

    voice_id: str
    model_path: Path
    metadata: RVCVoiceMetadata

    @property
    def name(self) -> str:
        return self.metadata.name


def sanitize_rvc_voice_id(raw: str) -> str:
    """Normalize an arbitrary filename stem or user input into a valid voice_id."""
    cleaned = _SAFE_STEM_RE.sub("_", raw.strip()).strip("_")
    if not cleaned:
        cleaned = "rvc_voice"
    cleaned = cleaned[:64]
    return validate_voice_id(cleaned)


class RVCVoiceStore:
    """Manages local `.onnx` RVC voice models and optional `.json` sidecar metadata."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def model_path_for(self, voice_id: str) -> Path:
        vid = validate_voice_id(voice_id)
        return self.root / f"{vid}.onnx"

    def meta_path_for(self, voice_id: str) -> Path:
        vid = validate_voice_id(voice_id)
        return self.root / f"{vid}.json"

    def exists(self, voice_id: str) -> bool:
        try:
            return self.model_path_for(voice_id).is_file()
        except ValueError:
            return False

    def _read_metadata(self, voice_id: str, model_path: Path) -> RVCVoiceMetadata:
        meta_path = model_path.with_suffix(".json")
        if meta_path.is_file():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                data.setdefault("voice_id", voice_id)
                data.setdefault("name", voice_id)
                return RVCVoiceMetadata.model_validate(data)
            except Exception:
                pass
        return RVCVoiceMetadata(voice_id=voice_id, name=voice_id)

    def _write_metadata(self, meta: RVCVoiceMetadata) -> Path:
        meta_path = self.meta_path_for(meta.voice_id)
        meta_path.write_text(
            json.dumps(meta.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return meta_path

    def list_voices(self) -> list[dict[str, Any]]:
        """List all `.onnx` RVC voices in `self.root`."""
        items: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return items
        for onnx_path in sorted(self.root.glob("*.onnx")):
            if onnx_path.name.startswith("."):
                continue
            vid = onnx_path.stem
            meta = self._read_metadata(vid, onnx_path)
            entry = meta.model_dump(mode="json")
            entry["engine"] = "rvc"
            entry["path"] = str(onnx_path)
            entry["size_bytes"] = onnx_path.stat().st_size
            items.append(entry)
        return items

    def load(self, voice_id_or_path: str | Path) -> RVCVoicePack:
        """Load an RVC voice handle by voice_id or explicit `.onnx` path."""
        candidate = Path(voice_id_or_path)
        if candidate.is_file() and candidate.suffix.lower() == ".onnx":
            vid = sanitize_rvc_voice_id(candidate.stem)
            meta = self._read_metadata(vid, candidate)
            return RVCVoicePack(voice_id=vid, model_path=candidate, metadata=meta)

        vid = validate_voice_id(str(voice_id_or_path))
        model_path = self.model_path_for(vid)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"RVC voice {voice_id_or_path!r} not found in {self.root} (expected {model_path.name})"
            )
        meta = self._read_metadata(vid, model_path)
        return RVCVoicePack(voice_id=vid, model_path=model_path, metadata=meta)

    def import_onnx_bytes(
        self,
        raw_bytes: bytes,
        *,
        filename: str = "voice.onnx",
        voice_id: str | None = None,
        name: str | None = None,
        description: str = "",
        sample_rate: int | None = None,
        default_f0_up_key: float = 0.0,
        tags: list[str] | None = None,
        overwrite: bool = False,
        validate_model: bool = True,
    ) -> RVCVoicePack:
        """Validate and save an uploaded RVC `.onnx` voice model into the store."""
        if not raw_bytes or len(raw_bytes) < 64:
            raise ValueError("Uploaded ONNX file is empty or too small.")

        stem = Path(filename).stem
        vid = sanitize_rvc_voice_id(voice_id if voice_id else stem)
        target = self.model_path_for(vid)
        if target.exists() and not overwrite:
            raise FileExistsError(
                f"RVC voice {vid!r} already exists at {target}. Pass overwrite=True to replace."
            )

        tmp = target.with_suffix(".onnx.part")
        detected_sr = int(sample_rate) if sample_rate and sample_rate > 0 else 40000
        detected_version = "v2"
        detected_f0 = True
        try:
            tmp.write_bytes(raw_bytes)
            if validate_model:
                from a8vc.rvc.generator import RVCGeneratorOnnx

                probe = RVCGeneratorOnnx(tmp, provider="cpu", threads=2, sample_rate=sample_rate)
                try:
                    detected_sr = probe.sample_rate
                    detected_version = probe.version
                    detected_f0 = probe.has_f0
                finally:
                    probe.close()
            tmp.replace(target)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

        meta = RVCVoiceMetadata(
            voice_id=vid,
            name=(name or vid).strip() or vid,
            description=description.strip(),
            version=detected_version,
            sample_rate=detected_sr,
            f0=detected_f0,
            default_f0_up_key=float(default_f0_up_key),
            tags=list(tags or []),
        )
        self._write_metadata(meta)
        return RVCVoicePack(voice_id=vid, model_path=target, metadata=meta)

    def import_onnx_file(
        self,
        source_path: str | Path,
        *,
        voice_id: str | None = None,
        name: str | None = None,
        description: str = "",
        sample_rate: int | None = None,
        default_f0_up_key: float = 0.0,
        tags: list[str] | None = None,
        overwrite: bool = False,
        validate_model: bool = True,
    ) -> RVCVoicePack:
        """Import an RVC `.onnx` file from disk into the voice store."""
        src = Path(source_path)
        if not src.is_file():
            raise FileNotFoundError(f"RVC ONNX source file not found: {src}")
        return self.import_onnx_bytes(
            src.read_bytes(),
            filename=src.name,
            voice_id=voice_id,
            name=name,
            description=description,
            sample_rate=sample_rate,
            default_f0_up_key=default_f0_up_key,
            tags=tags,
            overwrite=overwrite,
            validate_model=validate_model,
        )

    def delete(self, voice_id: str) -> bool:
        vid = validate_voice_id(voice_id)
        model_path = self.model_path_for(vid)
        meta_path = self.meta_path_for(vid)
        if not model_path.is_file():
            return False
        model_path.unlink()
        meta_path.unlink(missing_ok=True)
        return True
