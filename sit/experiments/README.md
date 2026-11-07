# ImageNet 256 SiT run log

Audit date: **2026-11-07**. Source: [ct_training / consistency training](https://forge.coreweave.com/wandb/ct_training/consistency%20training).

The W&B API audit covered 211 project runs: 133 SiT runs, including 49 with numeric FID metrics. The exports contain 55 run/metric summaries and 386 evaluation history records. The numbers below are historical measurements, not newly reproduced training or evaluations.

## Baselines and FID

Best FID is the minimum over the complete logged history for that run and metric. Last FID is the final history value. Every evaluation below was configured for 50,000 samples.

| Experiment | Evaluation run | Metric | Best FID | Best checkpoint label | Last FID | Last checkpoint label | Evaluations |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Real-data MeanFlow, XL/2 | [XL_init_eval](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/29ah5zqh) | `w_1.0_fid` | **26.3162** | 30,000 | 29.5612 | 110,000 | 10 |
| Velocity-distillation variant, XL/2 | [XL_distillv_eval](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/kpf94d99) | `w_1.0_fid` | **19.5714** | 400,000 | 19.5714 | 400,000 | 20 |
| Rectified pair variant, XL/2 | [XL_rectified_eval](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/hn06u4ly) | `w_1.0_fid` | **20.7100** | 20,000 | 20.7100 | 20,000 | 2 |
| Rectified + random noise variant, XL/2 | [XL_rectified_noiserandom_eval](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/k3wf3efb) | `w_1.0_fid` | **17.1013** | 60,000 | 17.5395 | 90,000 | 9 |
| Rectified + guided resume, XL/2 | [XL_rectified_noiserandom_resume_w25_eval](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/qzgspdks) | `w_1.0_fid` | **10.9646** | 70,000 | 10.9646 | 70,000 | 1 |
| Plain SiT flow matching, B/4 | [Sit_B4_lognorm_1000_eval](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/ufj8irv4) | `w_1.5_fid` | **8.5167** | 1,000 | 8.5167 | 1,000 | 6 |

The SiT-XL/2 evaluations use the MeanFlow sampler and record `two_step=false`. The SiT-B/4 flow-matching reference uses the SiT sampler at CFG 1.5, so its 8.5167 FID is not a directly matched comparison with the XL one-step results. No plain/pretrained SiT-XL/2 multi-step FID evaluation was found in this project.

The best observed XL result here is **10.9646** for `XL_rectified_noiserandom_resume_w25_eval`. That run contains one FID evaluation, at checkpoint label 70,000. Its evaluation metric is `w_1.0_fid`; the matched training run used `w=0.2` and `w_pi=2.5`. Training guidance and evaluation guidance are separate settings.

## Matched training runs

Evaluation and training runs were associated using experiment name, results directory, and architecture. This association is not a verified hash match between checkpoint files. Program names and Git commit IDs were read from the saved W&B run metadata.

| Experiment | Training run | Saved program | Learning rate | Configured batch | Training guidance | Noise ratio |
| --- | --- | --- | ---: | ---: | --- | --- |
| Real-data MeanFlow, XL/2 | [XL_init](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/a6u9y4r5) | `train_xinxi.py` | 0.0001 | 64 | w=1, w_pi=1 | not logged |
| Velocity-distillation variant, XL/2 | [XL_distillv](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/1x69ot83) | `train_xinxi.py` | 0.0001 | 64 | w=1 | not logged |
| Rectified pair variant, XL/2 | [XL_rectified](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/yayz5oww) | `train_rectified.py` | 0.0001 | 64 | w=1 | 0 |
| Rectified + random noise variant, XL/2 | [XL_rectified_noiserandom](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/7zptitnl) | `train_rectified.py` | 0.0001 | 64 | w=1 | -1 |
| Rectified + guided resume, XL/2 | [XL_rectified_noiserandom_resume_w25](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/61eimcav) | `train_rectified.py` | 0.0001 | 64 | w=0.2, w_pi=2.5 | -1 |
| Plain SiT flow matching, B/4 | [Sit_B4_lognorm_1000](https://forge.coreweave.com/wandb/ct_training/consistency%20training/runs/k0zj0kox) | `train_fm.py` | 0.0001 | 256 | w=1 | not logged |

The selected XL training configurations share Adam, learning rate 1e-4, weight decay 0, EMA 0.9999, configured batch 64, and logit-normal time sampling with mean -0.4 and standard deviation 1. They record consistency ratio 0.25, adaptive loss `p=1`, `pc=0.01`, and `delta_t=true`, `flip_t=true`. Their configured training duration is 1000 epochs; this is not a claim that 1000 epochs completed. See the JSON export for per-run configuration and termination state.

The guided-resume training run records an input checkpoint ending in `XL_rectified_noiserandom/checkpoints/0060000.pt`. The selected SiT-B/4 flow-matching training run is a resumed run with configured batch 256; its shared legacy configuration also includes flags that need not affect the plain flow-matching objective.

## Interpretation and reproducibility

- The evaluation field named `epoch` is a checkpoint filename label. The XL labels are iteration-style values; older B/4 labels are epoch-style values. W&B `_step` counts evaluation events, not training updates.
- The configured sample count is 50,000. Historical evaluation loops can overshoot this when rounding to batches; the exports do not prove an exact generated sample count.
- The real-data `XL_init` run used the historical `train_xinxi.py`. The historical rectified runs used versions of `train_rectified.py` that differ from the current working tree, where that script replaces saved noise with fresh noise. Current source plus old flags alone is not a complete reproduction recipe.
- Saved Git commit IDs may not capture uncommitted changes in the original runs. The audit preserves those identifiers without asserting that the commit alone contains the exact executed source.
- `AB_MF`, `AB_RE`, and `synthetic_2M` were not found in this specific W&B project. Their [checkpoint-recovered configurations](../configs/recovered_runs.json) are separate evidence from the earlier checkpoint inspection.
- A failed, crashed, or killed training run can have a separate completed evaluation. The exports preserve run states and keep repeated run names separate by ID.

## Recorded artifacts

| File | Contents |
| --- | --- |
| [sit256_baselines.json](sit256_baselines.json) | Six selected comparisons, training configurations, program metadata, run links, and interpretation notes. |
| [sit256_fid_runs.csv](sit256_fid_runs.csv) | All 55 run/metric summaries, with best and last FID, checkpoint labels, evaluation count, and source links. |
| [sit256_fid_history.json](sit256_fid_history.json) | Complete numeric FID histories for the 49 evaluation runs, with selected configuration fields and the audit date. |
| [sit256_report.html](sit256_report.html) | Downloadable report with expandable training configurations; open locally alongside the three exports above. |

Machine-specific checkpoint prefixes are omitted in the published exports. Where present, checkpoint names or relative path components identify the recorded initialization or resume checkpoint. The exports retain the numeric values from the original audit.
