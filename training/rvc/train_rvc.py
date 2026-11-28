#!/usr/bin/env python3
"""End-to-end RVC v2 voice fine-tuning & ONNX export script for Audio8-VC.

Fine-tunes from official RVC v2 ``pretrained_v2/f0G{sr}.pth`` and ``f0D{sr}.pth``
on 3–15 minutes of clean target-speaker audio, then automatically exports a
ready-to-use pure-ONNX voice model (``.onnx`` + ``.json``) into ``voices/rvc/``.

Requirements (GPU training environment only — NOT needed by end-user runtime):
    pip install torch soundfile scipy numpy onnxruntime

Example:
    python3 training/rvc/train_rvc.py \
        --dataset-dir /path/to/my_voice_wavs \
        --voice-id my_custom_voice \
        --voice-name "我的音色" \
        --sample-rate 40000 \
        --epochs 120 \
        --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy import signal
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from export_onnx import export_rvc_v2_to_onnx  # noqa: E402
from synthesizer_v2 import (  # noqa: E402
    RVC_V2_SAMPLE_RATE_CONFIGS,
    MultiPeriodDiscriminatorV2,
    SynthesizerTrnMs768NSFsid,
    slice_segments,
)

from a8vc.rvc.contentvec import ContentVecOnnx, resolve_contentvec_path  # noqa: E402
from a8vc.rvc.dsp import build_mel_filterbank, quantize_f0_coarse  # noqa: E402
from a8vc.rvc.f0 import create_f0_estimator  # noqa: E402

PRETRAINED_V2_REPO = "lj1995/VoiceConversionWebUI"
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".mp3", ".m4a"}


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024 * 1024:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Audio8-VC-Trainer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    return dest


def ensure_pretrained_v2(
    pretrained_dir: Path,
    sample_rate: int,
    *,
    hf_endpoint: str = "https://huggingface.co",
) -> tuple[Path, Path]:
    sr_tag = {32000: "32k", 40000: "40k", 48000: "48k"}[sample_rate]
    base = hf_endpoint.rstrip("/")
    g_name = f"f0G{sr_tag}.pth"
    d_name = f"f0D{sr_tag}.pth"
    g_path = _download_file(
        f"{base}/{PRETRAINED_V2_REPO}/resolve/main/pretrained_v2/{g_name}",
        pretrained_dir / g_name,
    )
    d_path = _download_file(
        f"{base}/{PRETRAINED_V2_REPO}/resolve/main/pretrained_v2/{d_name}",
        pretrained_dir / d_name,
    )
    return g_path, d_path


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    return signal.resample_poly(audio.astype(np.float32), up, down).astype(np.float32)


def _highpass_and_normalize(audio: np.ndarray, sr: int) -> np.ndarray:
    b, a = signal.butter(5, 48.0 / (0.5 * sr), btype="highpass")
    y = signal.filtfilt(b, a, audio.astype(np.float64)).astype(np.float32)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-4:
        y = y * (0.95 / max(peak, 0.95))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


def slice_dataset(
    dataset_dir: Path,
    out_wavs_dir: Path,
    *,
    sample_rate: int,
    chunk_sec: float = 3.5,
    overlap_sec: float = 0.3,
    min_sec: float = 1.0,
    silence_db: float = -45.0,
) -> list[Path]:
    """Load, high-pass filter, normalize, and slice target speaker audio into fixed segments."""
    out_wavs_dir.mkdir(parents=True, exist_ok=True)
    audio_files = sorted(
        p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    )
    if not audio_files:
        raise FileNotFoundError(f"No audio files found under {dataset_dir}")

    chunk_samples = int(round(chunk_sec * sample_rate))
    hop_samples = max(1, int(round((chunk_sec - overlap_sec) * sample_rate)))
    min_samples = int(round(min_sec * sample_rate))
    min_rms = 10.0 ** (silence_db / 20.0)

    segments: list[Path] = []
    seg_idx = 0
    for src_path in audio_files:
        wav, sr = sf.read(str(src_path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = _resample(wav, sr, sample_rate)
        if wav.size < min_samples:
            continue
        wav = _highpass_and_normalize(wav, sample_rate)
        pos = 0
        while pos < wav.size:
            seg = wav[pos : pos + chunk_samples]
            if seg.size < min_samples:
                break
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            if rms >= min_rms:
                seg_path = out_wavs_dir / f"seg_{seg_idx:05d}.wav"
                sf.write(str(seg_path), seg, sample_rate, subtype="PCM_16")
                segments.append(seg_path)
                seg_idx += 1
            if pos + chunk_samples >= wav.size:
                break
            pos += hop_samples

    if not segments:
        raise RuntimeError(
            f"All audio segments under {dataset_dir} were shorter than {min_sec}s or below {silence_db} dB."
        )
    return segments


def preprocess_features(
    segment_paths: list[Path],
    cache_dir: Path,
    *,
    sample_rate: int,
    rvc_model_dir: Path,
    f0_method: str = "fcpe",
    provider: str = "cpu",
    num_threads: int = 4,
) -> list[Path]:
    """Extract and cache ContentVec-768, F0 (Hz + coarse), and linear spectrogram per segment."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cv_path = resolve_contentvec_path(rvc_model_dir)
    if cv_path is None:
        raise FileNotFoundError(
            f"ContentVec ONNX model not found in {rvc_model_dir}. "
            "Run `a8vc download --rvc` first."
        )
    contentvec = ContentVecOnnx(cv_path, provider=provider, threads=num_threads)
    f0_est = create_f0_estimator(
        rvc_model_dir,
        method=f0_method,
        provider=provider,
        threads=num_threads,
    )

    sr_cfg = RVC_V2_SAMPLE_RATE_CONFIGS[sample_rate]
    n_fft = int(sr_cfg["n_fft"])
    hop_length = int(sr_cfg["hop_length"])
    win_length = int(sr_cfg["win_length"])
    hann_window = torch.hann_window(win_length)

    cached: list[Path] = []
    for idx, wav_path in enumerate(segment_paths):
        out_pt = cache_dir / f"{wav_path.stem}.pt"
        if out_pt.is_file():
            cached.append(out_pt)
            continue

        wav_sr, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        if sr != sample_rate:
            wav_sr = _resample(wav_sr, sr, sample_rate)
        wav_16k = _resample(wav_sr, sample_rate, 16000)

        # ContentVec (50 fps -> upsample 2x to 100 fps to match RVC v2 frame rate)
        feats_50 = contentvec.encode(wav_16k)[0]  # [T_50, 768]
        phone_100 = np.repeat(feats_50, 2, axis=0).astype(np.float32)  # [T_100, 768]

        # F0 at 100 fps (160 samples @ 16 kHz)
        f0_hz = f0_est.extract(wav_16k).astype(np.float32)

        # Linear spectrogram at target sample rate (hop = sr / 100 -> 100 fps)
        wav_t = torch.from_numpy(wav_sr).unsqueeze(0)
        pad = int((n_fft - hop_length) // 2)
        wav_pad = F.pad(wav_t.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
        stft = torch.stft(
            wav_pad,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=hann_window,
            center=False,
            return_complex=True,
        )
        spec = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6).squeeze(0)  # [spec_ch, T]

        t_min = min(phone_100.shape[0], f0_hz.shape[0], int(spec.shape[1]), wav_sr.size // hop_length)
        if t_min < int(sr_cfg["segment_size"]) + 2:
            continue

        phone_t = torch.from_numpy(phone_100[:t_min].copy()).half()
        f0_slice = f0_hz[:t_min].copy()
        pitch_coarse = torch.from_numpy(quantize_f0_coarse(f0_slice))
        pitchf = torch.from_numpy(f0_slice)
        spec_t = spec[:, :t_min].contiguous().half()
        wave_t = torch.from_numpy(wav_sr[: t_min * hop_length].copy())

        torch.save(
            {
                "phone": phone_t,
                "pitch": pitch_coarse,
                "pitchf": pitchf,
                "spec": spec_t,
                "wave": wave_t,
            },
            str(out_pt),
        )
        cached.append(out_pt)
        if (idx + 1) % 25 == 0 or idx + 1 == len(segment_paths):
            print(f"[preprocess] {idx + 1}/{len(segment_paths)} segments cached")

    if not cached:
        raise RuntimeError("No valid training segments remained after feature extraction.")
    return cached


class RVCFeatureDataset(Dataset):
    def __init__(self, feature_files: list[Path], speaker_id: int = 0) -> None:
        self.files = feature_files
        self.speaker_id = int(speaker_id)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        item = torch.load(str(self.files[idx]), map_location="cpu", weights_only=True)
        return {
            "phone": item["phone"].float(),
            "pitch": item["pitch"].long(),
            "pitchf": item["pitchf"].float(),
            "spec": item["spec"].float(),
            "wave": item["wave"].float(),
            "sid": torch.tensor(self.speaker_id, dtype=torch.long),
        }


def _collate_rvc(batch: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    b = len(batch)
    max_t = max(int(x["phone"].shape[0]) for x in batch)
    spec_ch = int(batch[0]["spec"].shape[0])
    max_w = max(int(x["wave"].shape[0]) for x in batch)

    phone = torch.zeros(b, max_t, 768, dtype=torch.float32)
    pitch = torch.zeros(b, max_t, dtype=torch.long)
    pitchf = torch.zeros(b, max_t, dtype=torch.float32)
    spec = torch.zeros(b, spec_ch, max_t, dtype=torch.float32)
    wave = torch.zeros(b, 1, max_w, dtype=torch.float32)
    lengths = torch.zeros(b, dtype=torch.long)
    sids = torch.zeros(b, dtype=torch.long)

    for i, item in enumerate(batch):
        t = int(item["phone"].shape[0])
        w = int(item["wave"].shape[0])
        phone[i, :t] = item["phone"]
        pitch[i, :t] = item["pitch"]
        pitchf[i, :t] = item["pitchf"]
        spec[i, :, :t] = item["spec"]
        wave[i, 0, :w] = item["wave"]
        lengths[i] = t
        sids[i] = item["sid"]

    return {
        "phone": phone,
        "pitch": pitch,
        "pitchf": pitchf,
        "spec": spec,
        "wave": wave,
        "lengths": lengths,
        "sid": sids,
    }


def _mel_spectrogram_torch(
    y: Tensor,
    *,
    mel_basis: Tensor,
    hann_window: Tensor,
    n_fft: int,
    hop_length: int,
    win_length: int,
) -> Tensor:
    pad = int((n_fft - hop_length) // 2)
    y_pad = F.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
    stft = torch.stft(
        y_pad,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=hann_window,
        center=False,
        return_complex=True,
    )
    mag = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-6)
    mel = torch.matmul(mel_basis, mag)
    return torch.log(torch.clamp(mel, min=1e-5))


def _feature_loss(fmap_r: list[list[Tensor]], fmap_g: list[list[Tensor]]) -> Tensor:
    loss = torch.zeros((), device=fmap_r[0][0].device)
    for dr, dg in zip(fmap_r, fmap_g, strict=True):
        for rl, gl in zip(dr, dg, strict=True):
            loss = loss + torch.mean(torch.abs(rl.detach().float() - gl.float()))
    return loss * 2.0


def _discriminator_loss(
    disc_real_outputs: list[Tensor], disc_generated_outputs: list[Tensor]
) -> Tensor:
    loss = torch.zeros((), device=disc_real_outputs[0].device)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs, strict=True):
        r_loss = torch.mean((1.0 - dr.float()) ** 2)
        g_loss = torch.mean(dg.float() ** 2)
        loss = loss + r_loss + g_loss
    return loss


def _generator_loss(disc_outputs: list[Tensor]) -> Tensor:
    loss = torch.zeros((), device=disc_outputs[0].device)
    for dg in disc_outputs:
        loss = loss + torch.mean((1.0 - dg.float()) ** 2)
    return loss


def _kl_loss(
    z_p: Tensor, logs_q: Tensor, m_p: Tensor, logs_p: Tensor, z_mask: Tensor
) -> Tensor:
    z_p = z_p.float()
    logs_q = logs_q.float()
    m_p = m_p.float()
    logs_p = logs_p.float()
    z_mask = z_mask.float()
    kl = logs_p - logs_q - 0.5
    kl = kl + 0.5 * ((z_p - m_p) ** 2) * torch.exp(-2.0 * logs_p)
    return torch.sum(kl * z_mask) / torch.sum(z_mask).clamp_min(1.0)


def train_rvc_v2(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_amp = (device.type == "cuda") and (not args.no_amp)
    sr = int(args.sample_rate)
    sr_cfg = RVC_V2_SAMPLE_RATE_CONFIGS[sr]
    hop_length = int(sr_cfg["hop_length"])
    seg_frames = int(sr_cfg["segment_size"])

    work_dir = Path(args.work_dir) / args.voice_id
    wavs_dir = work_dir / "wavs"
    feat_dir = work_dir / "features"
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[rvc-train] voice_id={args.voice_id}, sr={sr}, device={device}, amp={use_amp}")

    # 1. Slice dataset & extract features
    segments = slice_dataset(
        Path(args.dataset_dir),
        wavs_dir,
        sample_rate=sr,
        chunk_sec=args.chunk_sec,
        overlap_sec=args.overlap_sec,
    )
    print(f"[rvc-train] Prepared {len(segments)} audio segments under {wavs_dir}")

    feat_files = preprocess_features(
        segments,
        feat_dir,
        sample_rate=sr,
        rvc_model_dir=Path(args.rvc_model_dir),
        f0_method=args.f0_method,
        provider="cpu",
        num_threads=args.preprocess_threads,
    )
    print(f"[rvc-train] Ready with {len(feat_files)} cached feature tensors")

    # 2. Load official pretrained_v2 weights
    pretrained_dir = Path(args.pretrained_dir)
    if args.pretrained_g and args.pretrained_d:
        g_pre = Path(args.pretrained_g)
        d_pre = Path(args.pretrained_d)
    else:
        g_pre, d_pre = ensure_pretrained_v2(pretrained_dir, sr, hf_endpoint=args.hf_endpoint)

    net_g = SynthesizerTrnMs768NSFsid.from_sample_rate(sr).to(device)
    net_d = MultiPeriodDiscriminatorV2().to(device)

    g_sd = torch.load(str(g_pre), map_location="cpu", weights_only=True)
    g_sd = g_sd["model"] if "model" in g_sd else g_sd
    net_g.load_state_dict({k: v.float() for k, v in g_sd.items()}, strict=True)

    d_sd = torch.load(str(d_pre), map_location="cpu", weights_only=True)
    d_sd = d_sd["model"] if "model" in d_sd else d_sd
    net_d.load_state_dict({k: v.float() for k, v in d_sd.items()}, strict=True)
    print(f"[rvc-train] Loaded pretrained_v2 checkpoints ({g_pre.name}, {d_pre.name})")

    optim_g = torch.optim.AdamW(net_g.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-9)
    optim_d = torch.optim.AdamW(net_d.parameters(), lr=args.lr, betas=(0.8, 0.99), eps=1e-9)
    sched_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=args.lr_decay)
    sched_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=args.lr_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mel_fb = build_mel_filterbank(
        sample_rate=sr,
        n_fft=int(sr_cfg["n_fft"]),
        n_mels=int(sr_cfg["n_mels"]),
        fmin=float(sr_cfg["fmin"]),
        fmax=float(sr // 2),
        htk=False,
        norm_slaney=True,
    )
    mel_basis = torch.from_numpy(mel_fb).to(device)
    hann_window = torch.hann_window(int(sr_cfg["win_length"]), device=device)

    dataset = RVCFeatureDataset(feat_files, speaker_id=0)
    loader = DataLoader(
        dataset,
        batch_size=min(args.batch_size, len(dataset)),
        shuffle=True,
        drop_last=len(dataset) >= args.batch_size,
        num_workers=args.num_workers,
        collate_fn=_collate_rvc,
        pin_memory=(device.type == "cuda"),
    )

    t_start = time.perf_counter()
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        net_g.train()
        net_d.train()
        ep_mel = 0.0
        ep_kl = 0.0
        ep_d = 0.0
        ep_g = 0.0
        n_batches = 0

        for batch in loader:
            phone = batch["phone"].to(device, non_blocking=True)
            pitch = batch["pitch"].to(device, non_blocking=True)
            pitchf = batch["pitchf"].to(device, non_blocking=True)
            spec = batch["spec"].to(device, non_blocking=True)
            wave = batch["wave"].to(device, non_blocking=True)
            lengths = batch["lengths"].to(device, non_blocking=True)
            sid = batch["sid"].to(device, non_blocking=True)

            # Generator forward
            with torch.amp.autocast("cuda", enabled=use_amp):
                y_hat, ids_slice, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = net_g(
                    phone, lengths, pitch, pitchf, spec, lengths, sid
                )
                y = slice_segments(wave, ids_slice * hop_length, seg_frames * hop_length)

                # Discriminator step
                y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
                loss_disc = _discriminator_loss(y_d_hat_r, y_d_hat_g)

            optim_d.zero_grad(set_to_none=True)
            scaler.scale(loss_disc).backward()
            scaler.unscale_(optim_d)
            torch.nn.utils.clip_grad_norm_(net_d.parameters(), max_norm=5.0)
            scaler.step(optim_d)

            # Generator step
            with torch.amp.autocast("cuda", enabled=use_amp):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
                y_mel = _mel_spectrogram_torch(
                    y.squeeze(1),
                    mel_basis=mel_basis,
                    hann_window=hann_window,
                    n_fft=int(sr_cfg["n_fft"]),
                    hop_length=hop_length,
                    win_length=int(sr_cfg["win_length"]),
                )
                y_hat_mel = _mel_spectrogram_torch(
                    y_hat.squeeze(1),
                    mel_basis=mel_basis,
                    hann_window=hann_window,
                    n_fft=int(sr_cfg["n_fft"]),
                    hop_length=hop_length,
                    win_length=int(sr_cfg["win_length"]),
                )
                loss_mel = F.l1_loss(y_mel, y_hat_mel) * 45.0
                loss_kl = _kl_loss(z_p, logs_q, m_p, logs_p, z_mask)
                loss_fm = _feature_loss(fmap_r, fmap_g)
                loss_gen = _generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl

            optim_g.zero_grad(set_to_none=True)
            scaler.scale(loss_gen_all).backward()
            scaler.unscale_(optim_g)
            torch.nn.utils.clip_grad_norm_(net_g.parameters(), max_norm=5.0)
            scaler.step(optim_g)
            scaler.update()

            ep_mel += float(loss_mel.item())
            ep_kl += float(loss_kl.item())
            ep_d += float(loss_disc.item())
            ep_g += float(loss_gen_all.item())
            n_batches += 1
            global_step += 1

        sched_g.step()
        sched_d.step()

        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            elapsed = time.perf_counter() - t_start
            denom = max(n_batches, 1)
            print(
                f"[epoch {epoch:04d}/{args.epochs}] step={global_step} "
                f"mel={ep_mel / denom:.3f} kl={ep_kl / denom:.3f} "
                f"d={ep_d / denom:.3f} g={ep_g / denom:.3f} "
                f"lr={sched_g.get_last_lr()[0]:.6f} ({elapsed:.1f}s)"
            )

        if args.save_every > 0 and epoch % args.save_every == 0 and epoch < args.epochs:
            snap_pth = ckpt_dir / f"{args.voice_id}_e{epoch:04d}.pth"
            torch.save(
                {
                    "weight": net_g.export_inference_state_dict(),
                    "sr": f"{sr // 1000}k",
                    "f0": 1,
                    "version": "v2",
                    "epoch": epoch,
                },
                str(snap_pth),
            )

    # 3. Save final inference .pth and export to pure ONNX
    final_pth = ckpt_dir / f"{args.voice_id}.pth"
    torch.save(
        {
            "weight": net_g.export_inference_state_dict(),
            "sr": f"{sr // 1000}k",
            "f0": 1,
            "version": "v2",
            "epoch": args.epochs,
        },
        str(final_pth),
    )
    print(f"[rvc-train] Saved final PyTorch voice checkpoint: {final_pth}")

    out_onnx = Path(args.output_onnx) if args.output_onnx else (Path(args.voices_dir) / f"{args.voice_id}.onnx")
    export_res = export_rvc_v2_to_onnx(
        final_pth,
        out_onnx,
        sample_rate=sr,
        verify=not args.no_verify,
        voice_name=args.voice_name or args.voice_id,
        pitch_shift=args.default_pitch,
        description=f"RVC v2 trained for {args.epochs} epochs ({sr} Hz)",
        write_sidecar=True,
    )
    print("[rvc-train] Exported ONNX voice pack:")
    print(json.dumps(export_res, ensure_ascii=False, indent=2))
    return out_onnx


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune an RVC v2 voice model and export ONNX")
    parser.add_argument("--dataset-dir", required=True, help="Directory of target speaker WAV/FLAC files")
    parser.add_argument("--voice-id", required=True, help="Output voice identifier (e.g. my_voice)")
    parser.add_argument("--voice-name", default="", help="Human-readable voice name")
    parser.add_argument("--sample-rate", type=int, default=40000, choices=[32000, 40000, 48000])
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs (100-200 recommended)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-decay", type=float, default=0.999875)
    parser.add_argument("--chunk-sec", type=float, default=3.5)
    parser.add_argument("--overlap-sec", type=float, default=0.3)
    parser.add_argument("--f0-method", choices=["fcpe", "rmvpe", "dsp"], default="fcpe")
    parser.add_argument("--rvc-model-dir", default="models/rvc", help="Directory containing ContentVec/FCPE ONNX")
    parser.add_argument("--pretrained-dir", default="models/rvc_pretrained", help="Cache for pretrained_v2 pth")
    parser.add_argument("--pretrained-g", default="", help="Override path to f0G*.pth")
    parser.add_argument("--pretrained-d", default="", help="Override path to f0D*.pth")
    parser.add_argument("--hf-endpoint", default="https://huggingface.co", help="HF endpoint (or https://hf-mirror.com)")
    parser.add_argument("--work-dir", default="training/runs/rvc", help="Working dir for slices/features/ckpts")
    parser.add_argument("--voices-dir", default="voices/rvc", help="Destination dir for exported .onnx voice")
    parser.add_argument("--output-onnx", default="", help="Explicit output .onnx path (overrides --voices-dir)")
    parser.add_argument("--default-pitch", type=int, default=0, help="Default semitone shift in sidecar")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA automatic mixed precision")
    parser.add_argument("--no-verify", action="store_true", help="Skip ONNX Runtime parity check after export")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--preprocess-threads", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    train_rvc_v2(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
