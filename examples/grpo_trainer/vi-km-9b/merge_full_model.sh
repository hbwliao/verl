#!/usr/bin/env bash
set -euo pipefail

VERL_ROOT=${VERL_ROOT:-/home/work/mahaibo_data/git_project/verl/verl}
CONDA_ROOT=${CONDA_ROOT:-/home/work/mahaibo_data/miniconda3}
CONDA_ENV=${CONDA_ENV:-verl_cu129}

RUN_DIR=${RUN_DIR:-"${VERL_ROOT}/model/ame/vi_km/9b/gemma/full_rollout_grpo1.0"}
STEP=${STEP:-250}
LOCAL_DIR=${LOCAL_DIR:-"${RUN_DIR}/global_step_${STEP}/actor"}
TARGET_DIR=${TARGET_DIR:-"${RUN_DIR}/merge/global_step_${STEP}"}

if [ ! -d "${LOCAL_DIR}" ]; then
  echo "Missing LOCAL_DIR: ${LOCAL_DIR}" >&2
  exit 1
fi

if [ ! -d "${LOCAL_DIR}/huggingface" ]; then
  echo "Missing HuggingFace config/tokenizer dir: ${LOCAL_DIR}/huggingface" >&2
  exit 1
fi

mkdir -p "$(dirname "${TARGET_DIR}")"

cd "${VERL_ROOT}"
source "${CONDA_ROOT}/bin/activate"
conda activate "${CONDA_ENV}"

python scripts/legacy_model_merger.py merge \
  --backend fsdp \
  --local_dir "${LOCAL_DIR}" \
  --target_dir "${TARGET_DIR}"

echo "Merged full model saved to: ${TARGET_DIR}"
