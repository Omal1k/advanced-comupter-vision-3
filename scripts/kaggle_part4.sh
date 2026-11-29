#!/usr/bin/env bash
# Part 4 on Kaggle (GPU T4 x2, Internet on). Inputs: shtvkumar/karpathy-splits, eeshawn/flickr30k,
# a COCO 2014 (or 2017) image dataset, and the Part 2 output that contains p2_mine/trainable.pt.
# Two GPUs: runs mine_3task -> mine_find on GPU 0, ready_3task -> Part 3 on GPU 1; one GPU: all in sequence.
#   !bash repo/scripts/kaggle_part4.sh --smoke --no-wandb    # a few minutes, checks every step
#   !bash repo/scripts/kaggle_part4.sh                       # full run (PART3=0 to skip the Part 3 evaluation)
set -euo pipefail

NANOVLM_COMMIT=4e0c0961846135c2217f95e54cb4c2d66eb55e42
cd "$(dirname "$0")/.."

pip install -q lightning wandb einops

if [ ! -d external/nanoVLM ]; then
  git init -q external/nanoVLM
  git -C external/nanoVLM remote add origin https://github.com/huggingface/nanoVLM.git
fi
git -C external/nanoVLM fetch -q --depth 1 origin "$NANOVLM_COMMIT"
git -C external/nanoVLM checkout -q FETCH_HEAD

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
mkdir -p results/part4 cache

[ -f cache/part4_tasks.json ] || python -m part4.data --out cache/part4_tasks.json

PART3=${PART3:-1}
SUMMARY_ARGS=()
case " $* " in *" --smoke "*) PART3=0 ;; esac
case " $* " in *" --no-wandb "*) SUMMARY_ARGS+=(--no-wandb) ;; esac

run() {
  python -m part4.train --config "configs/p4_$1.yaml" --out "results/part4/$1" "${@:2}"
}
part3() {
  if [ "$PART3" = 1 ]; then bash scripts/kaggle_part3.sh; fi
}

NGPU=$(nvidia-smi -L 2>/dev/null | wc -l)
if [ "$NGPU" -ge 2 ]; then
  (export CUDA_VISIBLE_DEVICES=0; run mine_3task "$@" || true; run mine_find "$@" || true) > results/part4/gpu0.log 2>&1 &
  (export CUDA_VISIBLE_DEVICES=1; run ready_3task "$@" || true; part3 || true) > results/part4/gpu1.log 2>&1 &
  echo "training in the background: tail -f results/part4/gpu0.log results/part4/gpu1.log"
  wait || true
else
  (run mine_3task "$@" || true; run ready_3task "$@" || true; run mine_find "$@" || true; part3 || true) 2>&1 \
    | tee results/part4/gpu0.log
fi

python -m part4.summary "${SUMMARY_ARGS[@]}" 2>&1 | tee results/part4/summary.log
