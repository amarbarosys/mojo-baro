#!/usr/bin/env bash
# Republish the Metis sleep pipeline page to the same art.amarbaro.com URL (run after every round result).
set -euo pipefail
cd "$(dirname "$0")"
~/iTools/web/art/art-prod.sh index.html --title "Metis Sleep Pipeline" --id "$(cat art.id)"
