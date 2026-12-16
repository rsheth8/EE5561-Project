#!/bin/bash
# Dec 16 chained post-processing for the M1/M1C seed runs (runs without the Claude session):
# validation eval of all 15 runs -> freeze v2 (validation-selected checkpoints + hashes) -> test eval.
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -m hdr.evaluate --config configs/dec15/val-eval-all-v2.json --out runs/dec16-val-eval
E=$(ls -d runs/dec16-val-eval/*/ | sort | tail -1)
F=runs/dec16-freeze/test_freeze_v2_$(date +%Y%m%d-%H%M%S).json
.venv/bin/python scripts/dec16_make_freeze.py "$E" "$F"
.venv/bin/python scripts/dec15_test_eval.py --freeze "$F" --out runs/dec16-test-eval
echo DEC16_POST_DONE
