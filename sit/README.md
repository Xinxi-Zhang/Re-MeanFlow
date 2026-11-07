# SiT experiments on ImageNet 256

This directory contains the SiT code imported from the experimental `meanflow`
working tree on 2026-11-07. It includes the real-data MeanFlow baseline,
training on saved rectified pairs, plain flow matching, pair generation,
VAE preprocessing, and the original sampling/evaluation utilities.
The root-level code is the separate EDM2 implementation.

## Recorded experiments

The [ImageNet 256 SiT run log](experiments/README.md) records the W&B baseline
comparison, best and last FIDs, checkpoint labels, training configurations,
and links to the source runs. CSV and JSON exports include all 49 SiT runs
with FID measurements from the project audit on 2026-11-07.

## Entry points

| File | Purpose |
| --- | --- |
| `train_rectified.py` | MeanFlow baseline: loads a pair, then replaces its noise with fresh Gaussian noise. Use `--mode 1` for real-image latents. |
| `train_rectified_ablation_re.py` | Preserves the saved latent/noise coupling. Use `--mode 2` for generated RE pairs, or `--mode 1` for the real-image inversion-pair ablation. |
| `train_xinxi.py` | Earlier real-image MeanFlow trainer using the original/flip latent manifest, without requiring saved noise. Includes historical experimental flags. |
| `train_fm.py` | Earlier plain flow-matching SiT baseline, using the original/flip latent manifest. |
| `rectified_flow_noise.py` | Generates SiT latent/noise/label pairs under `RE_<round>`. |
| `rectified_flow.py` | Inverts existing real-image latents into noise couplings. |
| `tools/extract_vae_latent.py` | Extracts original and horizontally flipped VAE latents from preprocessed 256px images. |
| `eval_sit_single.py`, `eval_fid.py` | Historical sample-export scripts for one checkpoint or a checkpoint directory. Their standalone FID calculation is commented out in the imported source; see evaluation notes below. |
| `sit_models.py` | SiT model definitions and the additional time embeddings. |
| `meanflow.py`, `flowmatching.py`, `transport/` | Original losses, samplers, and ODE support. |
| `models.py` | DiT compatibility definitions used by the older shared entry points. |

## Environment and required files

Use Python 3.9 and a PyTorch CUDA build appropriate for your GPUs. The pinned
requirements record the packages installed in the source experiment environment.
Run commands from this directory so the SiT-specific modules are imported:

```bash
cd sit
python -m pip install -r requirements.txt
export USE_TF=0
```

The GPU training commands need:

- The pretrained `SiT-XL-2-256x256.pt` state dictionary from the
  [original SiT project](https://github.com/willisma/SiT).
- An existing local latent/noise manifest and its `.npy` files, described below.
- The original `imagenet256_stats.npz` used by the experiments, containing
  `mu` and `sigma` for the 2048-dimensional pytorch-fid Inception features.
  Supply this through `--fid_stats_path`; use matching reference statistics
  when comparing FID results.

Weights, datasets, FID statistics, and experiment outputs are external inputs.
The VAE is loaded from `stabilityai/sd-vae-ft-ema` by default. The scripts use
four-channel 32×32 latents, with VAE scaling factor `0.18215`.

## Existing data formats

The pair trainers retain the original loose-NPY loader. An example manifest is:

```json
{
  "root": "/path/to/imagenet_256/vae_latents",
  "latent_path": ["original/example.npy", "RE_1/class/example.npy"],
  "noise_path": ["original_XL_noise/example.npy", "RE_1/class/example_noise.npy"],
  "label": [7, 7],
  "type": [0, 2]
}
```

All arrays must have matching lengths. Labels are ImageNet class IDs 0–999.
Each latent and noise array has shape `(4, 32, 32)` or `(1, 4, 32, 32)`.
The existing loader interprets `type` values 0 and 1 as real original/flip
latents; other values are generated pairs. Mode 0 includes all entries,
mode 1 selects real entries, and mode 2 selects generated entries.
The legacy root-name substitution `real_imagenet_256` → `imagenet_256` is
preserved. Use the actual `imagenet_256` root in new manifests.

Even the `train_rectified.py` fresh-noise baseline opens the saved noise file
before replacing its contents, so it still requires valid noise paths.
Missing files are handled by the original loader: real mode raises an error;
other modes retry a random entry. Validate the manifest before a long run.

`train_xinxi.py`, `train_fm.py`, and the generation tools instead expect
`<data_path>/dataset.json` with entries of this form:

```json
{"labels": [{"latent": "/path/original/example.npy", "latent_flip": "/path/flip/example.npy", "label": 7}]}
```

The [prepared Hugging Face dataset](https://huggingface.co/datasets/Xinxi-Zhang/remeanflow-imagenet-pairs)
uses a separate sharded format. These historical trainers do not yet read those
tar shards directly. Loader integration is a later task; this branch preserves
the existing training data interface.

## Training recipes and recovered hyperparameters

[configs/recovered_runs.json](configs/recovered_runs.json) records arguments and
optimizer groups recovered from five existing checkpoints. Machine-specific
paths have been replaced with portable examples. Checkpoint metadata hashes,
saved epochs, and saved training counters are included for traceability.
These are checkpoint snapshots, not a reconstruction of every earlier resume.

```bash
export DATA_JSON=/path/to/dataset_256.json
export SIT_INIT_CKPT=/path/to/SiT-XL-2-256x256.pt
export FID_STATS_PATH=/path/to/imagenet256_stats.npz
export NUM_PROCESSES=8
export MIXED_PRECISION=bf16

# Real-image MeanFlow with fresh random noise (AB_MF).
bash scripts/train_256.sh baseline

# Real-image inversion pairs, retaining their saved noise (AB_RE).
bash scripts/train_256.sh rectified-real

# Generated rectified pairs, retaining their saved noise (mode 2).
bash scripts/train_256.sh rectified
```

The launcher accepts extra trainer arguments at the end, e.g.
`--exp_name my_run --model_ckpt /path/to/resume.pt`. Set `DRY_RUN=1` to print
the command without launching training. Set `WANDB_ENTITY` and append
`--wandb` if online experiment tracking is wanted.

| Parameter | AB_MF / AB_RE | Generated-pair recipe (`synthetic_2M` settings) |
| --- | --- | --- |
| Model / initialization | SiT-XL/2 / pretrained SiT | Same |
| Optimizer | Adam, lr 1e-4, betas (0.9, 0.95), weight decay 0 | Same |
| EMA | 0.9999 | Same |
| Configured global batch | 100 | 100 |
| Gradient accumulation | 2 | 1 |
| Time distribution | logit-normal, mean -0.4, std 1 | Same |
| Consistency ratio | 0.25 | Same |
| Adaptive loss | p=1, pc=0.01 | Same |
| Guidance settings | w=1, w_pi=1 | Same |
| JVP | autograd | Same |
| Clipping | grad_clip=0, distance_clip=0 | Same |
| Configured epochs | 1000 | 1000 |

The data loader calculates the per-process batch using integer division.
With 8 GPUs, configured batch 100 means 12 examples per GPU, or 96 per
microbatch; accumulation 2 gives 192 examples per optimizer update, before
any filtering. Training counters and checkpoint intervals count microbatches.
GPU count and precision are launcher settings, not saved checkpoint arguments.

The name `synthetic_2M` is historical; the current mode-2 loader uses every
generated entry in the supplied manifest. Likewise, older mode-0 runs should
not be rerun assuming their historical data selection matches today's loader.
`--RE` changes a sampling path; it does not select generated training data.

## Preprocessing, generation, and evaluation

The VAE extractor takes preprocessed 256×256 images and an ImageNet image index
`{"labels": [["class/image.jpg", 7], ...]}` under the input directory:

```bash
python tools/extract_vae_latent.py \
  --data_path /path/to/images --output_path /path/to/vae_latents --device cuda:0

torchrun --standalone --nproc_per_node=8 rectified_flow_noise.py \
  --data_path /path/to/vae_latents --output_path /path/to/generated \
  --data_round 1 --model SiT-XL/2 --ckpt_path "$SIT_INIT_CKPT" --bs 16
```

The generated-pair script preserves its historical CFG value of 1.5 and writes
latent, noise, and label NPY files. Generation and preprocessing write outputs;
use a separate output location when preparing a new dataset.

Both pair trainers compute FID during training with `--eval_every`, using the
supplied reference statistics and nominally 50,000 samples. The historical
batch loop can exceed 50,000; this import preserves that behavior. AB_RE uses
the original `sample_one_step_re_sit` path, while AB_MF uses `sample_one_step`.
These sampling paths have different time arguments; account for that when
comparing experiments.

The standalone `eval_fid.py` and `eval_sit_single.py` files retain their
experimental sample-export behavior, including disabled FID accumulation.
They now accept portable paths and finish after `--repeats` passes (default 1).
Do not treat a sample-export run as a newly computed FID. Historical W&B
evaluation runs may have used earlier versions of these files.

## Import notes and checks

`sit_models.py` and `meanflow.py` are byte-identical to the source working tree;
the two pair dataset classes are unchanged. Portability edits make checkpoint,
FID-statistics, output, device, and tracking settings usable on other machines.
They also allow saving checkpoints on one GPU and guard optional W&B logging.
Unused imports and an unrelated, broken EDM preset block were removed from the
SiT generation path. Earlier trainer flags remain available as historical code.

[source_manifest.json](source_manifest.json) records the original SHA-256 for
every imported source file. The source files themselves and the original
datasets were not modified by this import.

```bash
USE_TF=0 OMP_NUM_THREADS=1 python -m unittest discover -s tests -v
```

The checks exercise CPU SiT JVP/backpropagation with fresh and paired noise,
both sampling paths, the existing pair-manifest modes, and entry-point help.
They do not establish a reproduced GPU training curve or FID score.

The SiT/DiT-derived components retain their upstream notices; see
[LICENSE](LICENSE) and the [SiT project](https://github.com/willisma/SiT).
