# Audio8-VC RVC v2 Voice Training & ONNX Export

Audio8-VC uses a **pure-ONNX RVC v2** runtime on Windows/Linux (zero PyTorch in the end-user app) to achieve **100–300 ms** real-time voice conversion latency.

This directory provides the **PyTorch GPU training & `.pth -> .onnx` export toolkit** so you can:
1. Export any existing RVC v2 `.pth` model (from Hugging Face, Weights.gg, or RVC WebUI) directly into `voices/rvc/<voice_id>.onnx`.
2. Fine-tune your own custom voice from **3–15 minutes** of clean target-speaker audio using official `pretrained_v2` weights (`f0G40k.pth` / `f0D40k.pth`), then auto-export `.onnx`.

---

## 1. Prerequisites (Training Machine Only)

```bash
pip install torch soundfile scipy numpy onnx onnxruntime
```

Make sure the pure-ONNX RVC base models (`contentvec_768l12_q8.onnx` and `fcpe.onnx`) are downloaded:

```bash
a8vc download --rvc
# China mirror:
a8vc download --rvc --mirror
```

---

## 2. Export an Existing RVC v2 `.pth` to `.onnx`

Works with official RVC v2 inference checkpoints (`{"weight": ...}`) and training checkpoints (`{"model": ...}`), at `32k`, `40k`, or `48k` sample rates:

```bash
python3 training/rvc/export_onnx.py \
  --input /path/to/my_voice.pth \
  --output voices/rvc/my_voice.onnx \
  --name "My Voice" \
  --pitch 0
```

This folds `weight_norm`, exports a dynamic-length ONNX graph (opset 16), verifies numerical parity against ONNX Runtime, and writes the `voices/rvc/my_voice.json` metadata sidecar automatically.

---

## 3. Fine-Tune a Custom RVC v2 Voice on GPU

Prepare 3–15 minutes of clean mono/stereo speech (WAV/FLAC, minimal background noise and reverb) in a folder such as `training/data/my_voice/`:

```bash
python3 training/rvc/train_rvc.py \
  --dataset-dir training/data/my_voice \
  --voice-id my_voice \
  --voice-name "我的专属音色" \
  --sample-rate 40000 \
  --epochs 120 \
  --batch-size 8 \
  --f0-method fcpe
```

> Tip: In mainland China, add `--hf-endpoint https://hf-mirror.com` to download `pretrained_v2/f0G40k.pth` and `f0D40k.pth` faster.

What happens automatically:
1. **Slice & normalize** audio into 3.5s overlapping segments (48 Hz high-pass filter + silence filtering).
2. **Extract features** using the exact same pure-ONNX `ContentVec-768` + `FCPE` (or `RMVPE`) used at live inference time — guaranteeing zero train/inference feature mismatch!
3. **Fine-tune** `SynthesizerTrnMs768NSFsid` + `MultiPeriodDiscriminatorV2` from official `pretrained_v2` weights with CUDA AMP (typically 10–25 minutes on an RTX 3060/4060/4090 for 120 epochs).
4. **Export** `voices/rvc/my_voice.onnx` + `voices/rvc/my_voice.json`, immediately selectable in the Audio8-VC WebUI and CLI:

```bash
a8vc live --mode rvc --voice my_voice --pitch 0 --block-ms 120
```

---

## 4. Recommended Hyperparameters

| Dataset Size | `--epochs` | `--batch-size` (8 GB VRAM) | `--batch-size` (16–24 GB VRAM) |
| --- | --- | --- | --- |
| 3–5 min | 80–120 | 4–6 | 8–12 |
| 5–15 min | 120–200 | 6–8 | 12–16 |
| 15–30 min | 150–250 | 8 | 16 |
