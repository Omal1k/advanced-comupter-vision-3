#!/usr/bin/env bash
# Part 3 on Kaggle (GPU T4, Internet on, datasets eeshawn/flickr30k + shtvkumar/karpathy-splits attached,
# secret WANDB_API_KEY optional). In a notebook cell:
#   !git clone -b parts-3-4 https://github.com/Omal1k/advanced-comupter-vision-3.git repo
#   !bash repo/scripts/kaggle_part3.sh                      # full run
#   !bash repo/scripts/kaggle_part3.sh --max-images 64 --no-wandb   # smoke test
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
mkdir -p results/part3
python -m part3.evaluate --config configs/p3_nanovlm.yaml --out results/part3/nanovlm "$@" 2>&1 \
  | tee results/part3/stdout.log
