# Offline calibration notices

## Software

See the [main notices](../THIRD_PARTY_NOTICES.md) for copyright credits and [model terms](../THIRD_PARTY_NOTICES.md#model-weights). The following implementations use [Apache-2.0](LICENSES/Apache-2.0.txt).

- [LongLive and Self-Forcing](../THIRD_PARTY_NOTICES.md#longlive-and-self-forcing) · [`calibration/dense.py`](calibration/dense.py) and [`longlive/wrappers.py`](longlive/wrappers.py) adapt the dense rollout and staged KV cache. [`longlive/lora.py`](longlive/lora.py) adapts NVIDIA's LoRA loader. [`longlive/scheduler.py`](longlive/scheduler.py) retains timestep construction and noise addition from [Self-Forcing](https://github.com/guandeh17/Self-Forcing/blob/33593df3e81fa3ec10239271dd2c100facac6de1/utils/scheduler.py) via [LongLive](https://github.com/NVlabs/LongLive/blob/7c662b8ff6ba22976fedd1205fd541e87ae1f247/LongLive1.0/utils/scheduler.py).
- [Wan2.1 and Transformers](../THIRD_PARTY_NOTICES.md#wan21-and-transformers) · The [model](longlive/model.py), [attention wrapper](longlive/attention.py) and [tokenizer](longlive/tokenizers.py) derive from Wan2.1. The [text encoder](longlive/t5.py) adapts [Wan T5](https://github.com/Wan-Video/Wan2.1/blob/9737cba9c1c3c4d04b33fcad41c111989865d315/wan/modules/t5.py) and [Transformers T5](https://github.com/huggingface/transformers/blob/6da93f5580e109fad5f7b523cf2b6e8a5bafb623/src/transformers/models/t5/modeling_t5.py).
- [SLA](../THIRD_PARTY_NOTICES.md#sla) · `selector_rank` in [`calibration/kernels.py`](calibration/kernels.py) follows SLA's pooled tile scoring method and records the full ranking.
- [Triton 3D RoPE](../THIRD_PARTY_NOTICES.md#triton-3d-rope) · [`longlive/rope_triton.py`](longlive/rope_triton.py) applies raster-order rotations.

The [causal model](../THIRD_PARTY_NOTICES.md#causal-model) in [`longlive/causal_model.py`](longlive/causal_model.py) retains [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en).

## Calibration prompts

The [manifest](prompts/sources.json) pins revisions, line numbers and checksums. The program assembles the expanded texts locally under their upstream terms.

- **Lookup table** · 10 [Movie Gen prompts](https://github.com/guandeh17/Self-Forcing/blob/33593df3e81fa3ec10239271dd2c100facac6de1/prompts/MovieGenVideoBench_extended.txt) from Self-Forcing. Six replace prompts used in the paper.
- **Profiling** · The 20 Movie Gen timing prompts followed by 80 [VidProM prompts](https://huggingface.co/Efficient-Large-Model/LongLive-1.3B/blob/cda9138d93872ef109d9a74c270184eb3a5acc6e/prompts/vidprom_filtered_extended_switch.txt) from LongLive.

Meta's [Movie Gen Video Bench](https://github.com/facebookresearch/MovieGenBench/blob/bab7753fce1108def167a1efb4c1ae1d69b8f03a/LICENSE) and the [original VidProM prompts](https://huggingface.co/datasets/WenhaoWang/VidProM/blob/0c0900e6a037b058b1903bc1de9bcb6037d9fc24/README.md) use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Our Apache-2.0 grant excludes prompt texts.
