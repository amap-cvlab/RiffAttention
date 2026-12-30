<h1 align="center">Classifying Heads by Stability over Long Rollouts: Training-Free Sparse Attention for Autoregressive Video Diffusion</h1>

<p align="center">
  <strong>Yihan Guo<sup>*</sup> · Xin Liu<sup>*</sup> · Yanqing Zhu · Mu Xu</strong><br>
  Amap, Alibaba Group<br>
  <sup>*</sup>Equal contribution.
</p>

<p align="center">
  <a name="paper" href="https://arxiv.org/abs/2612.46189"><img src="https://img.shields.io/static/v1?label=Paper&amp;message=arXiv&amp;color=5B6F9A&amp;logo=arxiv&amp;logoColor=white" alt="Paper on arXiv" title="arXiv:2612.46189"></a><br>
  <a href="#overview">Overview</a> · <a href="#set-up-the-h100-environment">Setup</a> · <a href="#run-inference">Inference</a> · <a href="#run-offline-calibration">Calibration</a>
</p>

https://github.com/user-attachments/assets/6fff8f10-3961-4504-a7d9-c4a86723243b

<p align="center"><em>LongLive 1.3B videos for four prompts. Each pair compares dense attention (left) with RiffAttention (right).</em> <a href="https://github.com/amap-cvlab/RiffAttention/raw/refs/heads/main/assets/longlive-dense-vs-riffattention.mp4">Download original MP4 (23.1 MB)</a></p>

## Overview

**RiffAttention** accelerates autoregressive video diffusion with training-free sparse attention. Offline calibration identifies heads with stable attention patterns across long rollouts. These heads reuse precomputed tile selections, while the remaining heads select tiles online.

For 30-second LongLive 1.3B videos on a single NVIDIA H100, RiffAttention achieves a **1.74× diffusion speedup** over dense attention (37.44 diffusion FPS, 20.10 end-to-end FPS).

[![Offline calibration and online tile selection for template-guided and content-guided attention heads](assets/riffattention-overview-preview.png)](assets/riffattention-overview.svg)

<p align="center"><em>For query tile q<sub>2</sub>, the template-guided head reuses two fixed tile positions. The content-guided head selects four tiles per chunk, and their positions can change.</em></p>

## Set up the H100 environment

We recommend a single NVIDIA H100 with Linux x86_64, Python 3.10, and CUDA Toolkit 12.8. Make sure `nvcc`, a C++ compiler, Git, and Conda are available.

Run all commands from the repository root. Inference and calibration share one environment. Install PyTorch before building FlashAttention from the [pinned dependencies](requirements.txt).

```bash
conda create -n riffattention python=3.10 pip -y
conda activate riffattention

python -m pip install setuptools==75.8.0 wheel==0.45.1 ninja==1.11.1.3 packaging psutil
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
```

## Download the model weights

Download both sets of [model files](configs/model_files.json) once for inference and calibration.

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

Generate one video with the [default LongLive configuration](configs/longlive.yaml). The bundled preset lets you skip offline calibration.

```bash
python generate.py --config configs/longlive.yaml --prompt-limit 1
```

To time the diffusion loop on the paper's 20 prompts, keep the default settings (120 latent frames, seed 0) and increase the prompt limit.

```bash
python generate.py --config configs/longlive.yaml --prompt-limit 20
```

The first benchmark run downloads the [expanded Movie Gen Video Bench prompts](prompts/README.md), verifies the SHA-256 checksum, and caches the file at `prompts/MovieGenVideoBench_extended.txt`. Omit `--prompt-limit` to run all 1,003 prompts, or pass `--prompt "Your prompt"` to use your own text.

Each run warms up twice on the first prompt, then saves one MP4 per prompt to `results/YYYYMMDD_HHMMSS/` and prints the timing in milliseconds.

<a id="5-switch-calibration-presets-and-timing-modes"></a>

## Switch calibration presets and timing modes

Choose one of [18 presets](sparse_attn/data/presets.json) with `--asset-preset` or set `asset_preset` in [the config](configs/longlive.yaml). The default preset uses 10 prompts to build the lookup table and 100 others to classify heads and set tile budgets. [Preset parameters](sparse_attn/data/README.md)

```yaml
asset_preset: tau_cal_0.90__tau_reuse_0.80__tau_dyn_0.90__tau_iou_0.70__lut_prompts_10__profiling_prompts_100
profile: diffusion
```

| `profile` | What the timer covers |
| --- | --- |
| `diffusion` (default) | The diffusion loop, including online tile selection and the final KV-cache update. |
| `e2e` | Text encoding through VAE decoding and output normalization. Excludes model loading and MP4 encoding and writing. |
| `detailed` | Timings and call counts by stage, chunk, layer, and component. |

To measure end-to-end inference on the same 20 prompts, change only the timing mode.

```bash
python generate.py --config configs/longlive.yaml --prompt-limit 20 --profile e2e
```

## Run offline calibration

To build a custom preset, run [offline calibration](calibration/README.md) on one GPU with the same environment and weights. The public configuration replaces six of the paper's ten lookup-table prompts, so the resulting preset may differ from the bundled one.

```bash
python calibration/calibrate.py --config calibration/configs/tile_aligned.yaml
```

Pass the printed `bundle/` path to `--asset-dir`, replacing the timestamp below.

```bash
python generate.py --config configs/longlive.yaml \
  --asset-dir calibration/results/YYYYMMDD_HHMMSS/bundle --prompt-limit 1
```

## Acknowledgments

We thank the teams behind [LongLive](https://github.com/NVlabs/LongLive), [Self-Forcing](https://github.com/guandeh17/Self-Forcing), and [Wan2.1](https://github.com/Wan-Video/Wan2.1) for sharing their code.

We use [FlashAttention-2](https://github.com/Dao-AILab/flash-attention/tree/v2.7.4) for dense attention and adapt the online softmax from [SLA](https://github.com/thu-ml/SLA#citation) ([paper](https://arxiv.org/abs/2509.24006)) for our sparse kernel. Our [Triton 3D RoPE](THIRD_PARTY_NOTICES.md#triton-3d-rope) builds on [Forcing-KV](https://github.com/zju-jiyicheng/Forcing-KV) and [Dummy Forcing](https://github.com/csguoh/DummyForcing).

## License

Copyright 2026 AMAP CV LAB.

[Apache-2.0](LICENSE) covers our original code, the [18 bundled calibration presets and their index](sparse_attn/data/README.md), and both [Triton RoPE implementations](THIRD_PARTY_NOTICES.md#triton-3d-rope).

The [causal models](THIRD_PARTY_NOTICES.md#causal-model) for inference and offline calibration retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). LongLive weights are for noncommercial use only. Model weights and prompts for both pipelines remain subject to their upstream terms.

[NOTICE](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
