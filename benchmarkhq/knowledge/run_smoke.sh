#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../_shared/env.sh"
mkdir -p "$(dirname "$0")/results"
lm_eval --model local-chat-completions \
  --model_args "model=baro,base_url=${BARO_BASE_URL}/chat/completions,api_key=${BARO_API_KEY},num_concurrent=1" \
  --tasks mmlu_abstract_algebra --num_fewshot 5 --limit 50 \
  --output_path "$(dirname "$0")/results/"
