"""Pure-ONNX RVC v2 / v1 voice generator (`net_g`) runner."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from a8vc.runtime.providers import create_onnx_session

logger = logging.getLogger("a8vc.rvc.generator")


class RVCGeneratorOnnx:
    """Runs any standard RVC v2 (or v1) `.onnx` synthesizer voice model.

    Automatically inspects:
    - `phone` feature dimensionality (`768` for RVC v2, `256` for RVC v1)
    - Whether the model uses F0 conditioning (`pitch` + `pitchf`) or is non-F0
    - Exact output sample rate (`32000` / `40000` / `48000` Hz) via metadata or a 4-frame probe
    - Float16 vs Float32 input precision
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        provider: str = "cpu",
        threads: int = 6,
        use_global_thread_pool: bool = False,
        sample_rate: int | None = None,
        speaker_id: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"RVC voice ONNX model not found: {self.model_path}")

        self._threads = max(1, int(threads))
        self._use_global_pool = bool(use_global_thread_pool)
        self.speaker_id = int(speaker_id)

        is_q8 = "q8" in self.model_path.stem.lower() or "int8" in self.model_path.stem.lower()
        eff_provider = "cpu" if is_q8 else provider
        self._session, self.active_provider, self.provider_warning = create_onnx_session(
            self.model_path,
            provider=eff_provider,
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )

        self._inputs = {inp.name: inp for inp in self._session.get_inputs()}
        self._output_name = self._session.get_outputs()[0].name

        if "phone" not in self._inputs:
            raise ValueError(
                f"ONNX model {self.model_path.name} is not a valid RVC generator "
                f"(missing 'phone' input; found {list(self._inputs)})"
            )

        phone_meta = self._inputs["phone"]
        self.feature_dim = (
            int(phone_meta.shape[-1])
            if phone_meta.shape and isinstance(phone_meta.shape[-1], int)
            else 768
        )
        self._float_dtype = (
            np.float16 if "float16" in (phone_meta.type or "").lower() else np.float32
        )
        self.has_f0 = ("pitch" in self._inputs) and ("pitchf" in self._inputs)
        self.has_ds = "ds" in self._inputs
        self.has_rnd = "rnd" in self._inputs
        self.rnd_channels = 192
        if self.has_rnd:
            rnd_shape = self._inputs["rnd"].shape
            if len(rnd_shape) >= 2 and isinstance(rnd_shape[1], int):
                self.rnd_channels = int(rnd_shape[1])

        self.version = "v2" if self.feature_dim == 768 else "v1"
        if sample_rate is not None and sample_rate > 0:
            self.sample_rate = int(sample_rate)
        else:
            self.sample_rate = self._detect_sample_rate()
        self.samples_per_frame = self.sample_rate // 100

    def _detect_sample_rate(self) -> int:
        """Probe exact output sample rate from ONNX metadata or a tiny 4-frame forward pass."""
        try:
            meta = self._session.get_modelmeta().custom_metadata_map or {}
            for key in ("sample_rate", "sr", "target_sample_rate"):
                if key in meta and str(meta[key]).isdigit():
                    sr = int(meta[key])
                    if sr in (16000, 24000, 32000, 40000, 44100, 48000):
                        return sr
        except Exception:
            pass

        probe_t = 4
        wav = self.synthesize(
            phone=np.zeros((1, probe_t, self.feature_dim), dtype=np.float32),
            pitch=np.ones((1, probe_t), dtype=np.int64),
            pitchf=np.zeros((1, probe_t), dtype=np.float32),
            speaker_id=self.speaker_id,
            noise_scale=0.0,
        )
        implied = int(round((wav.size / float(probe_t)) * 100.0))
        # Snap to standard RVC sample rates
        for std_sr in (32000, 40000, 48000, 44100, 24000):
            if abs(implied - std_sr) <= 200:
                return std_sr
        return implied if implied >= 16000 else 40000

    def _fallback_to_cpu(self, exc: Exception) -> None:
        logger.warning(
            "RVC generator %s GPU inference failed (%s); falling back to CPU.",
            self.model_path.name,
            exc,
        )
        self._session, self.active_provider, _ = create_onnx_session(
            self.model_path,
            provider="cpu",
            threads=self._threads,
            inter_op_threads=1,
            use_global_pool=self._use_global_pool,
        )

    def synthesize(
        self,
        *,
        phone: np.ndarray,
        pitch: np.ndarray | None = None,
        pitchf: np.ndarray | None = None,
        speaker_id: int | None = None,
        noise_scale: float = 0.66666,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Run a single non-autoregressive generator forward pass -> 1D float32 audio."""
        phone_arr = np.asarray(phone, dtype=self._float_dtype)
        if phone_arr.ndim == 2:
            phone_arr = phone_arr[None, :, :]
        n_frames = int(phone_arr.shape[1])
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)

        feeds: dict[str, np.ndarray] = {
            "phone": phone_arr,
        }
        if "phone_lengths" in self._inputs:
            feeds["phone_lengths"] = np.array([n_frames], dtype=np.int64)
        if self.has_f0:
            if pitch is None:
                p_arr = np.ones((1, n_frames), dtype=np.int64)
            else:
                p_arr = np.asarray(pitch, dtype=np.int64).reshape(1, -1)[:, :n_frames]
            if pitchf is None:
                pf_arr = np.zeros((1, n_frames), dtype=self._float_dtype)
            else:
                pf_arr = np.asarray(pitchf, dtype=self._float_dtype).reshape(1, -1)[:, :n_frames]
            feeds["pitch"] = p_arr
            feeds["pitchf"] = pf_arr
        if self.has_ds:
            sid = self.speaker_id if speaker_id is None else int(speaker_id)
            feeds["ds"] = np.array([sid], dtype=np.int64)
        if self.has_rnd:
            if noise_scale <= 0.0:
                rnd = np.zeros((1, self.rnd_channels, n_frames), dtype=self._float_dtype)
            else:
                gen = rng if rng is not None else np.random.default_rng(1234)
                rnd = (
                    gen.standard_normal((1, self.rnd_channels, n_frames)) * float(noise_scale)
                ).astype(self._float_dtype)
            feeds["rnd"] = rnd

        try:
            raw = self._session.run([self._output_name], feeds)[0]
        except Exception as exc:
            if self.active_provider != "CPUExecutionProvider":
                self._fallback_to_cpu(exc)
                raw = self._session.run([self._output_name], feeds)[0]
            else:
                raise
        return np.asarray(raw, dtype=np.float32).reshape(-1)

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]
