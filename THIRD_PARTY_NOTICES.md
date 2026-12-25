# Third-party notices

See [NOTICE](NOTICE) for AMAP CV LAB's [Apache-2.0](LICENSE) grant and [preset coverage](sparse_attn/data/README.md).

## Third-party software

Separately installed packages, including PyTorch, torchvision, Triton, FlashAttention and PyAV, retain their own licenses.

### SLA

The [SLA kernel](https://github.com/thu-ml/SLA/blob/1b072180a7756a98eb658b631f51eed7529a5a85/sparse_linear_attention/kernel.py) uses [Apache-2.0](https://github.com/thu-ml/SLA/blob/1b072180a7756a98eb658b631f51eed7529a5a85/LICENSE.txt).

- [`sparse_attn/attention.py`](sparse_attn/attention.py) adapts SLA's online softmax for per-query tile selection and padded KV blocks. [`sparse_attn/_stages.py`](sparse_attn/_stages.py) retains launch tuning from our causal adaptation.
- [`sparse_attn/selector.py`](sparse_attn/selector.py) follows SLA's [pooling and block-selection method](https://github.com/thu-ml/SLA/blob/1b072180a7756a98eb658b631f51eed7529a5a85/sparse_linear_attention/utils.py).

Copyright (c) 2025 by SLA team.<br>
Copyright 2025 Jintao Zhang, Haoxu Wang, Jianfei Chen

### LongLive and Self-Forcing

We adapted [LongLive 1.0](https://github.com/NVlabs/LongLive/tree/7c662b8ff6ba22976fedd1205fd541e87ae1f247/LongLive1.0) and Self-Forcing for single-GPU inference. The files below use Apache-2.0. [LongLive license](https://github.com/NVlabs/LongLive/blob/7c662b8ff6ba22976fedd1205fd541e87ae1f247/LongLive1.0/LICENSE) · [Self-Forcing license](https://github.com/guandeh17/Self-Forcing/blob/33593df3e81fa3ec10239271dd2c100facac6de1/LICENSE)

- [`pipeline/causal_inference.py`](pipeline/causal_inference.py) and [`utils/wan_wrapper.py`](utils/wan_wrapper.py) handle generation and KV caching.
- [`utils/scheduler.py`](utils/scheduler.py) retains timestep construction and noise addition.
- [`utils/lora_utils.py`](utils/lora_utils.py) adapts NVIDIA's LoRA helpers. Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.

### Wan2.1 and Transformers

We adapted Wan2.1 for [single-GPU inference](wan/modules/model.py) and [fixed-length FlashAttention-2](wan/modules/attention.py), retaining its [tokenizer](wan/modules/tokenizers.py). The [VAE](wan/modules/vae.py) credits Stable Diffusion 1.x, 2.x and XL. The [text encoder](wan/modules/t5.py) also derives from [Transformers T5](https://github.com/huggingface/transformers/blob/6da93f5580e109fad5f7b523cf2b6e8a5bafb623/src/transformers/models/t5/modeling_t5.py). Both projects use [Apache-2.0](LICENSES/Apache-2.0.txt).

- [Wan2.1](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/LICENSE.txt) · Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
- [Transformers](https://github.com/huggingface/transformers/blob/6da93f5580e109fad5f7b523cf2b6e8a5bafb623/LICENSE) · Copyright 2018- The Hugging Face team. All rights reserved.
- T5 · Copyright 2018 Mesh TensorFlow authors, T5 Authors and HuggingFace Inc. team.

### Triton 3D RoPE

We adapted the [Forcing-KV](https://github.com/zju-jiyicheng/Forcing-KV/blob/50ac1f454348e7f0a2e54bde71e1652b20c09fe6/wan/modules/rope_triton.py) kernel, based on [Dummy Forcing](https://github.com/csguoh/DummyForcing/blob/c9b5920e26559198a01f4e08b68d8debaa90b98b/wan/modules/rope_triton.py), for raster-order inference and offline calibration. Both [`wan/modules/rope_triton.py`](wan/modules/rope_triton.py) and [`calibration/longlive/rope_triton.py`](calibration/longlive/rope_triton.py) use [Apache-2.0](LICENSES/Apache-2.0.txt).

[Forcing-KV license](https://github.com/zju-jiyicheng/Forcing-KV/blob/50ac1f454348e7f0a2e54bde71e1652b20c09fe6/LICENSE.txt) · [Dummy Forcing license](https://github.com/csguoh/DummyForcing/blob/c9b5920e26559198a01f4e08b68d8debaa90b98b/README.md#license)

### Causal model

[LongLive 1.0's causal model](https://github.com/NVlabs/LongLive/blob/7c662b8ff6ba22976fedd1205fd541e87ae1f247/LongLive1.0/wan/modules/causal_model.py) credits Self-Forcing. Both adaptations retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en). Use is limited to noncommercial purposes. When sharing adaptations, credit the sources, indicate changes and follow ShareAlike.

- [`wan/modules/causal_model.py`](wan/modules/causal_model.py) routes inference between dense and tile-aligned attention.
- [`calibration/longlive/causal_model.py`](calibration/longlive/causal_model.py) runs dense attention for calibration.

### torchvision

[`save_video` in `generate.py`](generate.py) follows [torchvision's video writer](https://github.com/pytorch/vision/blob/824e8c8726b65fd9d5abdc9702f81c2b0c4c0dc8/torchvision/io/video.py) for PyAV encoding and flushing. Copyright (c) Soumith Chintala 2016, All rights reserved. [BSD-3-Clause terms and disclaimer](LICENSES/BSD-3-Clause-torchvision.txt)

## Offline calibration

[Calibration notices](calibration/THIRD_PARTY_NOTICES.md) cover the dense rollout, scheduler, model components and tile ranking.

## Model weights

- [LongLive-1.3B](https://huggingface.co/Efficient-Large-Model/LongLive-1.3B/blob/cda9138d93872ef109d9a74c270184eb3a5acc6e/README.md) · Both checkpoints require noncommercial use.
- [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/blob/37ec512624d61f7aa208f7ea8140a131f93afc9a/LICENSE.txt) · Apache-2.0 covers the weights and tokenizer files. The tokenizer is based on [Google UMT5](https://huggingface.co/google/umt5-xxl/blob/66cb9e7e85526fe440a945569e42c72fb6cbc0ad/README.md).

## Benchmark prompts

[Inference](prompts/README.md) uses [Self-Forcing's expanded Movie Gen Video Bench](https://github.com/guandeh17/Self-Forcing/blob/33593df3e81fa3ec10239271dd2c100facac6de1/prompts/MovieGenVideoBench_extended.txt). [Calibration](calibration/THIRD_PARTY_NOTICES.md#calibration-prompts) also uses LongLive's expanded VidProM list. Both pipelines fetch missing inputs from pinned upstream revisions. Our Apache-2.0 grant excludes these texts.
