"""Pure-ONNX ContentVec-768 / HuBERT speech content encoder for RVC v2."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from a8vc.runtime.providers import create_onnx_session

logger = logging.getLogger("a8vc.rvc.contentvec")

# Candidate filenames in order of preference per precision mode
_CONTENTVEC_INT8_CANDIDATES = (
    "contentvec_768l12_q8.onnx",
    "contentvec_q8.onnx",
    "contentvec_768l12.onnx",
    "vec-768-layer-12.onnx",
    "hubert.onnx",
)
_CONTENTVEC_FP32_CANDIDATES = (
    "contentvec_768l12.onnx",
    "vec-768-layer-12.onnx",
    "hubert.onnx",
    "contentvec_768l12_q8.onnx",
    "contentvec_q8.onnx",
)


def resolve_contentvec_path(
    rvc_model_dir: str | Path,
    *,
    prefer_int8: bool = True,
) -> Path | None:
    """Find the best available ContentVec ONNX file in `rvc_model_dir`."""
    root = Path(rvc_model_dir)
    if root.is_file() and root.suffix.lower() == ".onnx":
        return root
    if not root.is_dir():
        return None
    candidates = _CONTENTVEC_INT8_CANDIDATES if prefer_int8 else _CONTENTVEC_FP32_CANDIDATES
    for name in candidates:
        p = root / name
        if p.is_file():
            return p
    return None


def _is_int8_model(model_path: Path) -> bool:
    stem = model_path.stem.lower()
    return "q8" in stem or "int8" in stem


class ContentVecOnnx:
    """ContentVec-768 (50 fps) ONNX encoder with dynamic input-schema detection.

    Supports:
    - HuggingFace/voiceclonnx export: `input_values [1, T]` + `attention_mask [1, T]` -> `hidden_states [1, frames, 768]`
    - Standard RVC/vec-768 export: `source [1, T]` or `[1, 1, T]` -> `embed [1, frames, 768]`
    - SunnyRVC `hubert.onnx` (multi-output v2 + v1): selects the 768-d hidden state output.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        provider: str = "cpu",
        threads: int = 4,
        use_global_thread_pool: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ContentVec ONNX model not found: {self.model_path}")

        self._threads = max(1, int(threads))
        self._use_global_pool = bool(use_global_thread_pool)
        # Keep dynamic-INT8 ContentVec on CPU to avoid DirectML/CUDA MatMulInteger fallback overhead
        eff_provider = "cpu" if _is_int8_model(self.model_path) else provider
        self._session, self.active_provider, self.provider_warning = create_onnx_session(
            self.model_path,
            provider=eff_provider,
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )

        inputs = self._session.get_inputs()
        self._input_names = [i.name for i in inputs]
        self._primary_input = inputs[0].name
        self._primary_rank = len(inputs[0].shape)
        self._mask_input = next(
            (i.name for i in inputs[1:] if "mask" in i.name.lower()),
            None,
        )

        # Pick the 768-dim output if multiple outputs exist (e.g. hubert.onnx emits 768 + 256)
        outputs = self._session.get_outputs()
        chosen_out = outputs[0]
        for out in outputs:
            if out.shape and out.shape[-1] == 768:
                chosen_out = out
                break
        self._output_name = chosen_out.name
        last_dim = chosen_out.shape[-1] if chosen_out.shape else 768
        self.feature_dim = int(last_dim) if isinstance(last_dim, int) else 768

    def _fallback_to_cpu(self, exc: Exception) -> None:
        logger.warning("ContentVec GPU inference failed (%s); falling back to CPU.", exc)
        self._session, self.active_provider, _ = create_onnx_session(
            self.model_path,
            provider="cpu",
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )

    def encode(self, audio_16k: np.ndarray) -> np.ndarray:
        """Encode 16 kHz mono float32 waveform into `[1, frames_50fps, C]` features."""
        wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        if wav.size < 400:
            wav = np.pad(wav, (0, 400 - wav.size), mode="constant")

        if self._primary_rank == 3:
            primary = wav[None, None, :]
        else:
            primary = wav[None, :]

        feeds: dict[str, np.ndarray] = {self._primary_input: primary}
        if self._mask_input is not None:
            feeds[self._mask_input] = np.ones((1, wav.size), dtype=np.int64)

        try:
            feats = self._session.run([self._output_name], feeds)[0]
        except Exception as exc:
            if self.active_provider != "CPUExecutionProvider":
                self._fallback_to_cpu(exc)
                feats = self._session.run([self._output_name], feeds)[0]
            else:
                raise
        return np.asarray(feats, dtype=np.float32)

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]
