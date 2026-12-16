#!/bin/bash
# After scripts/dec16_post.sh: Challenge123 freeze v2 = the 4 new runs (M1/M1C seeds 5562/5563) with their
# validation-selected checkpoints from the newest runs/dec16-freeze file; identical rules to v1. Written before scoring.
set -euo pipefail
cd "$(dirname "$0")/.."
F2=$(ls runs/dec16-freeze/test_freeze_v2_*.json | sort | tail -1)
OUT=runs/dec16-freeze/c123_freeze_v2_$(date +%Y%m%d-%H%M%S).json
.venv/bin/python - "$F2" "$OUT" <<'PY'
import json,sys,datetime
v2=json.load(open(sys.argv[1])); v1=json.load(open("results/dec15/c123/c123_freeze_v1.json"))
new={k:r for k,r in v2["runs"].items() if k not in v1["runs"]}
assert set(new)=={"M1_s5562","M1_s5563","M1C_s5562","M1C_s5563"}, new.keys()
fz={**v1,"runs":new,"version":2,"frozen_at":datetime.datetime.now().isoformat(timespec="seconds"),
    "v2_note":"Same rules and samples as c123_freeze_v1.json; only the 4 new runs (validation-selected in "+sys.argv[1]+"). Tables combine v1 and v2 rows."}
json.dump(fz,open(sys.argv[2],"w"),indent=2); print("frozen", list(new))
PY
.venv/bin/python scripts/c123_eval.py --freeze "$OUT" --out runs/c123-eval-v2
echo C123_V2_DONE
