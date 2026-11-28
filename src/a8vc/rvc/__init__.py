"""Pure-ONNX RVC v2 real-time voice conversion runtime (zero PyTorch required).

Provides ContentVec-768 content encoding, FCPE / RMVPE / DSP pitch (F0) extraction,
RVC v2 ONNX generator inference, SOLA phase-coherent overlap-add stitching, and
portable `.onnx` voice store management.
"""

from a8vc.rvc.contentvec import ContentVecOnnx
from a8vc.rvc.dsp import (
    MelExtractor,
    SOLAStitcher,
    apply_rms_envelope,
    compute_rms_db,
    quantize_f0_coarse,
)
from a8vc.rvc.f0 import (
    AutocorrF0,
    F0Estimator,
    FCPEOnnxF0,
    RMVPEOnnxF0,
    create_f0_estimator,
)
from a8vc.rvc.generator import RVCGeneratorOnnx
from a8vc.rvc.runtime import RVCConvertResult, RVCRuntime
from a8vc.rvc.voices import RVCVoiceMetadata, RVCVoicePack, RVCVoiceStore

__all__ = [
    "AutocorrF0",
    "ContentVecOnnx",
    "F0Estimator",
    "FCPEOnnxF0",
    "MelExtractor",
    "RMVPEOnnxF0",
    "RVCConvertResult",
    "RVCGeneratorOnnx",
    "RVCRuntime",
    "RVCVoiceMetadata",
    "RVCVoicePack",
    "RVCVoiceStore",
    "SOLAStitcher",
    "apply_rms_envelope",
    "compute_rms_db",
    "create_f0_estimator",
    "quantize_f0_coarse",
]
