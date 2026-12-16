#!/bin/bash
# Challenge123 phases 4-5 in one job: smoke on the disclosed first sample, then all 27 (stops if smoke crashes).
set -euo pipefail
cd "$(dirname "$0")/.."
F=${1:-results/dec15/c123/c123_freeze_v1.json}
S=$(python3 -c "import json;print(json.load(open('$F'))['c123']['samples'][0])")
.venv/bin/python scripts/c123_eval.py --freeze "$F" --out runs/c123-smoke --only "$S"
.venv/bin/python scripts/c123_eval.py --freeze "$F" --out runs/c123-eval
echo C123_RUN_DONE
