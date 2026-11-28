#!/usr/bin/env python3
"""Export an RVC v2 PyTorch checkpoint (.pth) to a pure-ONNX voice model (.onnx).

Supports:
- Official RVC v2 WebUI inference checkpoints (``{"weight": ..., "config": [...], "sr": "40k", "version": "v2", "f0": 1}``)
- Official ``pretrained_v2/f0G{32k,40k,48k}.pth`` training checkpoints (``{"model": ...}``)
- Checkpoints produced by ``training/rvc/train_rvc.py``

Usage:
    python3 training/rvc/export_onnx.py \
        --input checkpoints/my_voice.pth \
        --output voices/rvc/my_voice.onnx \
        --name "My Voice" \
        --verify
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from synthesizer_v2 import (  # noqa: E402
    RVC_V2_SAMPLE_RATE_CONFIGS,
    SynthesizerONNXWrapper,
    SynthesizerTrnMs768NSFsid,
)


def _infer_sample_rate_from_state_dict(sd: dict[str, torch.Tensor]) -> int:
    # Check upsample kernel/noise_conv sizes to auto-detect 32k / 40k / 48k
    nc0 = sd.get("dec.noise_convs.0.weight")
    if nc0 is not None:
        k0 = int(nc0.shape[-1])
        if k0 == 64:
            return 32000
        if k0 == 80:
            return 40000
    up0 = sd.get("dec.ups.0.weight_v")
    if up0 is None:
        up0 = sd.get("dec.ups.0.weight")
    if up0 is not None:
        k_up0 = int(up0.shape[-1])
        if k_up0 == 24:
            return 48000
    return 40000


def _parse_sr(raw_sr: Any, sd: dict[str, torch.Tensor]) -> int:
    if isinstance(raw_sr, int) and raw_sr in RVC_V2_SAMPLE_RATE_CONFIGS:
        return raw_sr
    if isinstance(raw_sr, str):
        low = raw_sr.strip().lower()
        if low in {"32k", "32000"}:
            return 32000
        if low in {"40k", "40000"}:
            return 40000
        if low in {"48k", "48000"}:
            return 48000
    return _infer_sample_rate_from_state_dict(sd)


def load_rvc_v2_checkpoint(
    pth_path: str | Path,
    *,
    sample_rate: int | None = None,
) -> tuple[SynthesizerTrnMs768NSFsid, dict[str, Any]]:
    """Load an RVC v2 generator checkpoint into :class:`SynthesizerTrnMs768NSFsid`."""
    ckpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")

    if "weight" in ckpt and isinstance(ckpt["weight"], dict):
        sd = ckpt["weight"]
        is_inference_ckpt = True
    elif "model" in ckpt and isinstance(ckpt["model"], dict):
        sd = ckpt["model"]
        is_inference_ckpt = False
    else:
        sd = ckpt
        is_inference_ckpt = not any(k.startswith("enc_q.") for k in sd)

    # Strip DDP 'module.' prefix if present
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

    emb_phone = sd.get("enc_p.emb_phone.weight")
    if emb_phone is not None and int(emb_phone.shape[1]) != 768:
        raise ValueError(
            f"Only RVC v2 (768-dim ContentVec) checkpoints are supported; got in_dim={int(emb_phone.shape[1])}"
        )

    sr = sample_rate or _parse_sr(ckpt.get("sr"), sd)
    spk_embed_dim = int(sd["emb_g.weight"].shape[0]) if "emb_g.weight" in sd else 109
    spec_channels = (
        int(sd["enc_q.pre.weight"].shape[1])
        if "enc_q.pre.weight" in sd
        else RVC_V2_SAMPLE_RATE_CONFIGS[sr]["spec_channels"]
    )

    model = SynthesizerTrnMs768NSFsid.from_sample_rate(
        sr,
        spk_embed_dim=spk_embed_dim,
        spec_channels=spec_channels,
    )

    # Convert fp16/bf16 weights to fp32 for clean export & CPU compatibility
    fp32_sd = {k: v.float() if torch.is_tensor(v) else v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(fp32_sd, strict=False)
    # In inference checkpoints, enc_q.* is intentionally stripped
    non_encq_missing = [k for k in missing if not k.startswith("enc_q.")]
    if non_encq_missing:
        raise RuntimeError(
            f"Checkpoint missing {len(non_encq_missing)} generator keys: {non_encq_missing[:10]}"
        )
    if unexpected:
        raise RuntimeError(
            f"Checkpoint had {len(unexpected)} unexpected keys: {unexpected[:10]}"
        )
    if not is_inference_ckpt and missing:
        raise RuntimeError(
            f"Full training checkpoint missing keys: {missing[:10]}"
        )

    model.eval()
    meta = {
        "sample_rate": sr,
        "spk_embed_dim": spk_embed_dim,
        "is_inference_ckpt": is_inference_ckpt,
        "version": ckpt.get("version", "v2"),
        "f0": bool(ckpt.get("f0", 1)),
    }
    return model, meta


def export_rvc_v2_to_onnx(
    pth_path: str | Path,
    onnx_output: str | Path,
    *,
    sample_rate: int | None = None,
    opset: int = 16,
    noise_scale: float = 0.66666,
    verify: bool = True,
    voice_name: str = "",
    pitch_shift: int = 0,
    description: str = "",
    write_sidecar: bool = True,
) -> dict[str, Any]:
    """Export an RVC v2 ``.pth`` checkpoint to ``.onnx`` and optionally verify parity."""
    model, meta = load_rvc_v2_checkpoint(pth_path, sample_rate=sample_rate)
    model.remove_weight_norm()
    wrapper = SynthesizerONNXWrapper(model, noise_scale=noise_scale).eval()

    out_path = Path(onnx_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Dummy inputs with realistic frame count (T=40 -> 0.4s at 100 fps)
    t_frames = 40
    phone = torch.randn(1, t_frames, 768, dtype=torch.float32)
    phone_lengths = torch.tensor([t_frames], dtype=torch.int64)
    pitch = torch.full((1, t_frames), 120, dtype=torch.int64)
    pitchf = torch.full((1, t_frames), 220.0, dtype=torch.float32)
    ds = torch.tensor([0], dtype=torch.int64)
    rnd = torch.randn(1, 192, t_frames, dtype=torch.float32)

    with torch.no_grad():
        pt_out = wrapper(phone, phone_lengths, pitch, pitchf, ds, rnd).cpu().numpy()

    export_kwargs: dict[str, Any] = {
        "input_names": ["phone", "phone_lengths", "pitch", "pitchf", "ds", "rnd"],
        "output_names": ["audio"],
        "dynamic_axes": {
            "phone": {1: "frames"},
            "pitch": {1: "frames"},
            "pitchf": {1: "frames"},
            "rnd": {2: "frames"},
            "audio": {2: "samples"},
        },
        "opset_version": int(opset),
        "do_constant_folding": True,
    }
    # PyTorch 2.9+ defaults to dynamo=True; use legacy TorchScript exporter for
    # clean single-file ONNX graphs with dynamic_axes compatibility.
    try:
        torch.onnx.export(
            wrapper,
            (phone, phone_lengths, pitch, pitchf, ds, rnd),
            str(out_path),
            dynamo=False,
            **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            wrapper,
            (phone, phone_lengths, pitch, pitchf, ds, rnd),
            str(out_path),
            **export_kwargs,
        )

    result: dict[str, Any] = {
        "input_pth": str(Path(pth_path).resolve()),
        "output_onnx": str(out_path.resolve()),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "sample_rate": meta["sample_rate"],
        "opset": int(opset),
    }

    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(
            None,
            {
                "phone": phone.numpy(),
                "phone_lengths": phone_lengths.numpy(),
                "pitch": pitch.numpy(),
                "pitchf": pitchf.numpy(),
                "ds": ds.numpy(),
                "rnd": rnd.numpy(),
            },
        )[0]
        max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
        mean_abs_diff = float(np.mean(np.abs(pt_out - ort_out)))
        # Also test a DIFFERENT frame count (T=24) to prove dynamic axes work
        t2 = 24
        ort_out2 = sess.run(
            None,
            {
                "phone": np.zeros((1, t2, 768), dtype=np.float32),
                "phone_lengths": np.array([t2], dtype=np.int64),
                "pitch": np.full((1, t2), 100, dtype=np.int64),
                "pitchf": np.full((1, t2), 200.0, dtype=np.float32),
                "ds": np.array([0], dtype=np.int64),
                "rnd": np.zeros((1, 192, t2), dtype=np.float32),
            },
        )[0]
        expected_samples = t2 * (meta["sample_rate"] // 100)
        if int(ort_out2.shape[-1]) != expected_samples:
            raise RuntimeError(
                f"Dynamic shape check failed: got {ort_out2.shape}, expected samples={expected_samples}"
            )
        result["verify"] = {
            "max_abs_diff": round(max_abs_diff, 6),
            "mean_abs_diff": round(mean_abs_diff, 6),
            "dynamic_shape_ok": True,
            "t24_samples": int(ort_out2.shape[-1]),
        }

    if write_sidecar:
        sidecar_path = out_path.with_suffix(".json")
        sidecar = {
            "voice_id": out_path.stem,
            "name": voice_name or out_path.stem,
            "version": "v2",
            "sample_rate": int(meta["sample_rate"]),
            "f0": True,
            "speaker_id": 0,
            "default_f0_up_key": float(pitch_shift),
            "description": description or f"Exported from {Path(pth_path).name}",
            "tags": ["rvc-v2", "custom"],
        }
        sidecar_path.write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        result["sidecar_json"] = str(sidecar_path.resolve())

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an RVC v2 .pth checkpoint to ONNX")
    parser.add_argument("--input", "-i", required=True, help="Path to RVC v2 .pth checkpoint")
    parser.add_argument("--output", "-o", required=True, help="Output .onnx file path")
    parser.add_argument("--sample-rate", type=int, default=None, choices=[32000, 40000, 48000])
    parser.add_argument("--opset", type=int, default=16, help="ONNX opset version (default: 16)")
    parser.add_argument("--noise-scale", type=float, default=0.66666)
    parser.add_argument("--name", default="", help="Display name written to .json sidecar")
    parser.add_argument("--pitch", type=int, default=0, help="Default semitone shift in sidecar")
    parser.add_argument("--description", default="", help="Voice description in sidecar")
    parser.add_argument("--no-sidecar", action="store_true", help="Do not write .json sidecar")
    parser.add_argument("--no-verify", action="store_true", help="Skip ONNX Runtime parity check")
    args = parser.parse_args()

    res = export_rvc_v2_to_onnx(
        args.input,
        args.output,
        sample_rate=args.sample_rate,
        opset=args.opset,
        noise_scale=args.noise_scale,
        verify=not args.no_verify,
        voice_name=args.name,
        pitch_shift=args.pitch,
        description=args.description,
        write_sidecar=not args.no_sidecar,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
