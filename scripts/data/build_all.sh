#!/bin/bash
# Training records under $STAMPLUS_DATA/instructions/ from the datasets under $STAMPLUS_DATA/images/ (README.md).
#   bash scripts/data/setup_coco.sh      # COCO train2017, COCO panoptic and COCO-Stuff, once
#   bash scripts/data/build_all.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
python -m data_tools.builders.main --all --num_processes "${NPROC:-32}"
python -m data_tools.builders.llava
