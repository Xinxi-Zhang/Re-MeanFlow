#!/usr/bin/env bash
set -euo pipefail
export USE_TF="${USE_TF:-0}"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

recipe="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$recipe" in
  baseline)
    entry=train_rectified.py; mode=1; name=AB_MF
    accumulation=2; plot=100; evaluate=5000 ;;
  rectified-real)
    entry=train_rectified_ablation_re.py; mode=1; name=AB_RE
    accumulation=2; plot=100; evaluate=5000 ;;
  rectified)
    entry=train_rectified_ablation_re.py; mode=2; name=synthetic_2M
    accumulation=1; plot=1000; evaluate=2500 ;;
  *)
    echo "Usage: bash scripts/train_256.sh {baseline|rectified-real|rectified} [extra trainer arguments]" >&2
    exit 2 ;;
esac

: "${DATA_JSON:?Set DATA_JSON to the existing loose-NPY pair manifest}"
: "${SIT_INIT_CKPT:?Set SIT_INIT_CKPT to the pretrained SiT-XL-2-256x256.pt file}"
: "${FID_STATS_PATH:?Set FID_STATS_PATH to imagenet256_stats.npz}"

launch=(accelerate launch --num_processes "${NUM_PROCESSES:-8}"
  --mixed_precision "${MIXED_PRECISION:-bf16}")
if (( ${NUM_PROCESSES:-8} > 1 )); then launch+=(--multi_gpu); fi
command=("${launch[@]}" "$entry"
  --data_json "$DATA_JSON" --init_ckpt "$SIT_INIT_CKPT"
  --fid_stats_path "$FID_STATS_PATH" --results_dir "${RESULTS_DIR:-results/256}"
  --model SiT-XL/2 --mode "$mode" --exp_name "$name" --exp_group XL_256
  --delta_t --flip_t --vae ema --latent_size 32 --in_channels 4 --num_classes 1000
  --optimizer adam --lr 1e-4 --weight_decay 0 --ema_rate 0.9999
  --global_batch_size 100 --gradient_accumulation_steps "$accumulation"
  --t_r_schedule logit_normal --p_mean -0.4 --p_std 1.0
  --consistency_ratio 0.25 --jvp_api autograd --p 1 --pc 1e-2 --w 1 --w_pi 1
  --grad_clip 0 --distance_clip 0 --epochs 1000 --global_seed 0 --num_workers 4
  --log_by_iteration --log_every 100 --plot_every "$plot"
  --ckpt_every 5000 --eval_every "$evaluate" --save_latest 1000
  "$@")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
else
  exec "${command[@]}"
fi
