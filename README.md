<h1 align="center">Classifying Heads by Stability over Long Rollouts: Training-Free Sparse Attention for Autoregressive Video Diffusion</h1>

<p align="center">
  <strong>Yihan Guo<sup>*</sup> · Xin Liu<sup>*</sup> · Yanqing Zhu · Mu Xu</strong><br>
  Amap, Alibaba Group<br>
  <sup>*</sup>Equal contribution.
</p>

<video controls playsinline preload="metadata" width="100%" aria-label="LongLive Dense Attention (left) and RiffAttention (right) on four prompts">
  <source src="assets/longlive-dense-vs-riffattention.mp4" type="video/mp4">
  <img src="assets/longlive-dense-vs-riffattention.webp" alt="LongLive Dense Attention (left) and RiffAttention (right) on four prompts">
</video>

<p align="center"><em>30-second LongLive 1.3B generations with dense attention (left) and RiffAttention (right). In the paper’s H100 benchmark, RiffAttention speeds up diffusion by 1.74×.</em> <a href="assets/longlive-dense-vs-riffattention.mp4">View comparison (MP4)</a></p>

## Overview

This repository is the official implementation of **RiffAttention**, the sparse attention method introduced in *Classifying Heads by Stability over Long Rollouts: Training-Free Sparse Attention for Autoregressive Video Diffusion*.

- We introduce a training-free sparse attention strategy that accelerates long rollouts in autoregressive video models such as LongLive.
- It moves reusable tile selections offline and reserves online selection for heads whose attended regions change during a rollout.
- Compared with full attention on a single NVIDIA H100, our method achieves a **1.74× diffusion speedup** for 30-second LongLive videos (37.44 diffusion FPS, 20.10 end-to-end FPS) and **1.52×** for 5-second [Self Forcing](https://arxiv.org/abs/2506.08009) videos (35.82 diffusion FPS, 19.51 end-to-end FPS).

[![Offline calibration and online tile selection for template-guided and content-guided attention heads](assets/riffattention-overview-preview.png)](assets/riffattention-overview.svg)

<p align="center"><em>Template-guided heads reuse tile selections from calibration. Content-guided heads rank tiles online within their calibrated per-query budgets.</em></p>

## Set up the H100 environment

We recommend an NVIDIA H100 with Linux x86_64, Python 3.10, CUDA Toolkit 12.8, and the cu128 builds of PyTorch 2.8.0 and torchvision 0.23.0. The build uses `nvcc`, a C++ compiler, Git, and Python build tools. [Pinned dependencies](requirements.txt)

From the repository root, create one Conda environment for both inference and calibration. Install PyTorch before building FlashAttention.

```bash
conda create -n riffattention python=3.10 pip -y
conda activate riffattention

python -m pip install setuptools==75.8.0 wheel==0.45.1 ninja==1.11.1.3 packaging psutil
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
```

## Download the model weights

From the repository root, run both commands once to download the [model files](configs/model_files.json) for inference and calibration.

```bash
hf download Efficient-Large-Model/LongLive-1.3B \
  models/longlive_base.pt models/lora.pt \
  --revision cda9138d93872ef109d9a74c270184eb3a5acc6e \
  --local-dir ./models/Longlive-1.3B

hf download Wan-AI/Wan2.1-T2V-1.3B \
  config.json diffusion_pytorch_model.safetensors Wan2.1_VAE.pth models_t5_umt5-xxl-enc-bf16.pth \
  google/umt5-xxl/special_tokens_map.json google/umt5-xxl/spiece.model \
  google/umt5-xxl/tokenizer.json google/umt5-xxl/tokenizer_config.json \
  --revision 37ec512624d61f7aa208f7ea8140a131f93afc9a \
  --local-dir ./models/wan_models/Wan2.1-T2V-1.3B
```

## Run inference

From the repository root, run the paper's 20 timing prompts on LongLive with 120 latent frames, seed 0, and diffusion-loop timing.

```bash
python generate.py --config configs/longlive.yaml --prompt-limit 20
```

On first use, inference downloads Self-Forcing's expanded Movie Gen Video Bench list and verifies its SHA-256 checksum. Later runs reuse the local file at `prompts/MovieGenVideoBench_extended.txt`. [Prompt source and license](prompts/README.md)

Omit `--prompt-limit` to run all 1,003 prompts, or use `--prompt-limit 1` for a single video. Each run warms up twice on the first prompt, then writes one MP4 per prompt to `results/YYYYMMDD_HHMMSS/` and prints its timing. [Inference configuration](configs/longlive.yaml)

<a id="5-switch-calibration-presets-and-timing-modes"></a>

## Switch calibration presets and timing modes

Set `asset_preset` in `configs/longlive.yaml` to the name of one of the 18 preset directories. Each name records four thresholds and two offline prompt counts. The main experiment uses 10 prompts to build its lookup table and 100 separate prompts to classify heads and set their budgets. [All preset names](sparse_attn/data/presets.json) · [Parameter definitions](sparse_attn/data/README.md)

```yaml
asset_preset: tau_cal_0.90__tau_reuse_0.80__tau_dyn_0.90__tau_iou_0.70__lut_prompts_10__profiling_prompts_100
profile: diffusion
```

| `profile` | What the timer covers |
| --- | --- |
| `diffusion` (default) | The diffusion loop, including online tile selection and the final KV-cache update. |
| `e2e` | Model inference from text encoding through VAE decoding and output normalization. Model loading and MP4 encoding and writing fall outside the timed interval. |
| `detailed` | Per-stage, per-chunk, and per-component timings and call counts. Use this mode to locate bottlenecks. |

To measure end-to-end time on the same 20 inference prompts with the dynamic-head budget target lowered to 0.85, override both settings on the command line.

```bash
python generate.py --config configs/longlive.yaml --prompt-limit 20 \
  --asset-preset tau_cal_0.90__tau_reuse_0.80__tau_dyn_0.85__tau_iou_0.70__lut_prompts_10__profiling_prompts_100 \
  --profile e2e
```

## Run offline calibration

Run [calibration](calibration/README.md) on one GPU using the same environment and model weights as inference.

```bash
python calibration/calibrate.py --config calibration/configs/tile_aligned.yaml
```

For inference, pass the `bundle/` path printed by the calibration command to `--asset-dir`.

```bash
python generate.py --config configs/longlive.yaml \
  --asset-dir calibration/results/YYYYMMDD_HHMMSS/bundle --prompt-limit 1
```

## Acknowledgments

We thank the teams behind [LongLive](https://github.com/NVlabs/LongLive), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), and [Wan2.1](https://github.com/Wan-Video/Wan2.1) for sharing their video generation code.
We also thank [FlashAttention-2](https://github.com/Dao-AILab/flash-attention/tree/v2.7.4) for dense attention, [SLA](https://github.com/thu-ml/SLA#citation) ([paper](https://arxiv.org/abs/2509.24006)) for the online softmax in our sparse kernel, and [Forcing-KV](https://github.com/zju-jiyicheng/Forcing-KV) and [Dummy Forcing](https://github.com/csguoh/DummyForcing) for their work on [Triton 3D RoPE](THIRD_PARTY_NOTICES.md#triton-3d-rope).

## License

Copyright 2026 AMAP CV LAB.

[Apache-2.0](LICENSE) covers our original code, the [18 bundled calibration presets and their index](sparse_attn/data/README.md), and both [Triton RoPE implementations](THIRD_PARTY_NOTICES.md#triton-3d-rope).

The [causal models](THIRD_PARTY_NOTICES.md#causal-model) for inference and offline calibration retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). LongLive weights are for noncommercial use only. Model weights and prompts for both pipelines remain subject to their upstream terms.

[NOTICE](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
