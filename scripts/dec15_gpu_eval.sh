#!/bin/bash
# Dec 16 GPU job: (a) plan step 3.5 reproduction of frozen M2/M3, (b) plan step 8 validation
# evaluation of all completed runs in one environment. Run from a code snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
MAIN=$(readlink -f runs/..)
.venv/bin/python -m hdr.evaluate --config configs/dec15/repro-M2M3.json --out runs/dec15-repro-M2M3
E=$(ls -d runs/dec15-repro-M2M3/*/ | sort | tail -1)
.venv/bin/python scripts/dec15_compare_outputs.py "$E" runs/variants-eval-v1/20261123-223749 "$MAIN/results/dec15/repro_M2M3_vs_nov23.json"
.venv/bin/python -m hdr.evaluate --config configs/dec15/val-eval-all.json --out runs/dec15-val-eval
echo DEC15_GPU_EVAL_DONE
