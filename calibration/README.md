# LongLive tile-aligned offline calibration

Build six LongLive calibration assets from model weights and two prompt lists. Run the commands below from the **repository root**. The public configuration replaces six of the paper's ten lookup-table prompts and preserves all 100 profiling inputs. The 18 inference presets remain unchanged.

## Environment and weights

Use the Python environment and the `models/` directory prepared for inference. For a fresh checkout, follow the [H100 environment setup](../README.md#set-up-the-h100-environment) and [weight download](../README.md#download-the-model-weights) once. Calibration reads both LongLive checkpoints and the Wan generator, text encoder and tokenizer from the same paths. Only video decoding uses the VAE. [Model file manifest and SHA-256 checksums](../configs/model_files.json)

The reference calibration used CUDA 12.4, PyTorch 2.6.0, Triton 3.2.0 and FlashAttention 2.7.4.post1. Inference has been verified on the shared H100 stack. Calibration results can change with the inputs or software stack.

## Prepare prompts

The first calibration run prepares the lists automatically before loading the model. To prepare them separately on a connected machine, run the following command with Python and PyYAML. It requires no GPU or model weights.

```bash
python calibration/calibrate.py --prepare-prompts-only
```

The program checks for the inference list at `prompts/MovieGenVideoBench_extended.txt` and the LongLive list at `<model_root>/Longlive-1.3B/prompts/vidprom_filtered_extended_switch.txt`. It fetches missing inputs directly from the pinned upstreams and reads only the first 80 VidProM lines. The [manifest](prompts/sources.json) specifies the line selections and SHA-256 checksums for the source bytes and both assembled lists. [Sources and terms](THIRD_PARTY_NOTICES.md#calibration-prompts)

For offline use, copy the two verified files in `calibration/prompts/cache/` to the same directory on the target machine. Git ignores this cache. Each run checks its contents. If a checksum fails, move the affected file aside and run preparation again. Keep custom files outside the cache.

To supply your own lists, use `--calibration-prompt-file PATH` and `--profiling-prompt-file PATH`, or change the YAML paths. Each custom path bypasses its group's download. If you have the original ten paper prompts in order, override just the calibration file to reuse the unchanged profiling list.

## Build and compare the assets

```bash
python calibration/calibrate.py --config calibration/configs/tile_aligned.yaml
```

Omitting `--config` selects the same YAML. To use weights elsewhere, append `--model-root /path/to/models`. Paths inside the YAML resolve relative to the YAML file. Paths passed on the command line resolve relative to the current working directory. [Default calibration YAML](configs/tile_aligned.yaml)

The run uses one GPU. It prints the prompt and chunk range as it works and writes its results under `calibration/results/YYYYMMDD_HHMMSS/`. The `bundle/` subdirectory contains six files.

| File | Contents |
| --- | --- |
| `parent_lut.npz` | Initial lookup table at the first full attention window |
| `derived_lut.npz` | Fixed-head lookup table after pruning whole historical tiles |
| `lut_policy.json` | Head assignments and dynamic budget selection rules |
| `latent_policy.json` | Fixed heads selected for whole-tile historical pruning |
| `budgets.npz` | Number of key tiles selected per query tile for content-guided heads |
| `manifest.json` | Geometry, method parameters, array identities and file checksums |

The adjacent `report.json` records the device, software versions, prompt fingerprints, and per-file and per-array comparisons.

- `prompt_set` identifies the ordered input lists as `public`, `paper` or `custom`. The default is `public`.
- `published_recipe` is true only for the paper's original prompt fingerprints, seed, block count and method parameters.
- `verification.matches_published_bundle` is true only if all six files match the published main preset byte for byte. A mismatch fails the run only for the original paper recipe. All runs keep their outputs for comparison.

## Use the bundle for inference

Pass the directory printed after `Six assets` to `--asset-dir`. For example, replace the timestamp below with your run's timestamp.

```bash
python generate.py --config configs/longlive.yaml \
  --asset-dir calibration/results/YYYYMMDD_HHMMSS/bundle --prompt-limit 1
```

The path resolves from the current working directory and must contain `manifest.json` and the five payloads. It overrides the YAML preset. The CLI accepts only one of `--asset-dir` and `--asset-preset`.

Use bundles you generated or trust. Before loading model weights, inference checks the files and arrays against the bundle's own manifest, then validates the LongLive layout, tile lists, head assignments and budgets. A custom bundle can differ from the paper preset. Invalid bundles stop the run. The 18 bundled presets remain unchanged and use the [published checksums](../sparse_attn/data/presets.json).

## Parameters and implementation

| YAML option | Default | Role |
| --- | --- | --- |
| `prompts.calibration`, $P_{cal}$ | [10 prompts](prompts/sources.json) | Build the initial lookup table from dense attention mass at chunk 4 |
| `prompts.profiling`, $P_{prof}$ | [100 prompts](prompts/sources.json) | Measure coverage and selector ranks across chunks 4–40 |
| `seed` | 0 | Reset for each rollout and draw noise for 120 latent frames |
| `last_block` | 40 | Last profiling chunk, with 3 latent frames per chunk |
| `tau_cal`, $\tau_{cal}$ | 0.90 | Target mass for the initial lookup table |
| `tau_reuse`, $\tau_{reuse}$ | 0.80 | Classify fixed heads by the median across prompts of their worst-chunk coverage |
| `tau_dyn`, $\tau_{dyn}$ | 0.90 | Target mass for the content-guided budget $\kappa_q$ at each query tile |
| `dynamic_atol` | 0.000002 | Absolute tolerance when comparing dynamic coverage with its target |
| `tau_iou`, $\tau_{IoU}$ | 0.70 | Prune whole tiles for heads above the strict historical IoU threshold |

The [dense teacher](calibration/dense.py) uses the [local LongLive implementation](longlive/) and observes each layer during four denoising steps and one clean KV-cache update. The [observation kernels](calibration/kernels.py) compute tile masses and selector ranks. The [build loop](calibration/build.py) aggregates those observations in prompt order, applies the [calibration rules](calibration/build_math.py) and [exports the six files](calibration/export.py). The full run's FP64 accumulator uses about 2.9 GB of host memory in addition to model loading and GPU memory.

For a short end-to-end check, copy `calibration/configs/tile_aligned.yaml` to `calibration/configs/smoke.yaml`, set `last_block: 4`, and use the first prompt in each group. The resulting six files describe this small run. Set `prompt_limit: null` to use all nonempty lines in a custom prompt file.

```bash
python calibration/calibrate.py --config calibration/configs/smoke.yaml \
  --calibration-prompt-limit 1 --profiling-prompt-limit 1
```

Run the calibration unit tests from the calibration subdirectory.

```bash
(cd calibration && python -m unittest discover -s tests -v)
```

See the [calibration prompt and source notices](THIRD_PARTY_NOTICES.md).
