# LongLive tile-aligned calibration assets

Copyright 2026 AMAP CV LAB. AMAP CV LAB licenses all 18 calibration presets in this directory and their index under the Apache License, Version 2.0. The grant covers all six files in each preset directory (108 files in total) and `presets.json`. Model weights, calibration inputs and inference prompts have their own terms. [Apache-2.0](../../LICENSE) · [Third-party notices](../../THIRD_PARTY_NOTICES.md)

## Choose a preset

Use a directory name as the value of `asset_preset` in the inference YAML or pass it to `--asset-preset`. For the main experiment, use the name below. Each double underscore separates two fields. [Inference example](../../README.md#5-switch-calibration-presets-and-timing-modes) · [Index of all 18 presets](presets.json)

```text
tau_cal_0.90__tau_reuse_0.80__tau_dyn_0.90__tau_iou_0.70__lut_prompts_10__profiling_prompts_100
```

| Field | Meaning | Main experiment | Supplementary settings |
| --- | --- | ---: | --- |
| `tau_cal` | Attention mass target for constructing the lookup table (LUT) | 0.90 | 0.75, 0.80, 0.85, 0.95 |
| `tau_reuse` | Coverage threshold for assigning a head to reuse the LUT | 0.80 | 0.70, 0.75, 0.85, 0.90 |
| `tau_dyn` | Attention mass target for each query tile's dynamic-head budget | 0.90 | 0.80, 0.85, 0.95 |
| `tau_iou` | Spatial overlap (IoU) threshold for pruning historical tiles | 0.70 | 0.50, 0.60, 0.80, 0.90 |
| `lut_prompts` | Number of prompts used to build the LUT | 10 | 100, 200 |
| `profiling_prompts` | Number of separate prompts used to classify heads and calibrate budgets | 100 | 100 for every preset |

Each supplementary preset changes one field from the main experiment. To control the number of videos generated at inference time, use `prompt_limit`. Existing configurations can still use `default`, `lut90_median80_k90_iou70_n100`, or a previous single-parameter name. Each alias resolves to a full directory name. [Legacy name mapping](preset_aliases.json)

## Files in each preset

| File in each preset | Contents |
| --- | --- |
| `parent_lut.npz` | Lookup table before historical tile pruning |
| `derived_lut.npz` | Lookup table after whole-tile pruning |
| `budgets.npz` | Number of key tiles selected per query tile for content-guided heads |
| `lut_policy.json` | Head assignments and the name of the calibrated budget array |
| `latent_policy.json` | Heads selected for historical pruning |
| `manifest.json` | Calibration metadata and SHA-256 checksums for the five payloads |

The index pins each manifest by SHA-256. The loader checks the selected manifest and its five payloads before using the preset. Names inside the manifests identify the original calibration exports. All 90 payloads match the archived experiment files byte for byte. In 11 manifests, the release removes machine-specific provenance paths and records the original manifest digest. [Preset index](presets.json) · [Loader](../assets.py)
