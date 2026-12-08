#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../_shared/env.sh"
mkdir -p "$(dirname "$0")/results"
evalplus.evaluate --model baro --dataset humaneval --base-url "$BARO_BASE_URL" --api-key "$BARO_API_KEY" 2>&1 | tee "$(dirname "$0")/results/humaneval-$(date +%Y%m%d-%H%M).log"
