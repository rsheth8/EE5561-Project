"""Build test freeze v2 from a validation evaluate run (rules identical to results/dec15/test_freeze.json).

python scripts/dec16_make_freeze.py <val_eval_run> <out.json>
Only the run list changes (adds M1/M1C seeds 5562/5563); every checkpoint is the validation-selected
one recorded by that evaluate run, with its sha256. Written before any test scoring of the new runs.
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ev, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
v1 = json.loads((REPO / "results/dec15/test_freeze.json").read_text())
cfg = json.loads((ev / "config.json").read_text())
runs = {}
for e in cfg["resolved"]:
    rd = Path(e["run_dir_resolved"])
    ck = (rd / "checkpoints" / f"step_{e['selected_step']:06d}.pt").resolve()
    tc = json.loads((rd / "config.json").read_text())
    runs[e["name"]] = {"variant": e["variant"], "seed": tc["seed"], "selected_step": e["selected_step"],
                       "checkpoint": str(ck), "checkpoint_sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}
for k, r in v1["runs"].items():  # unchanged entries must keep their v1 checkpoint
    assert runs[k]["checkpoint_sha256"] == r["checkpoint_sha256"], k
fz = {**v1, "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"), "runs": runs,
      "version": 2, "v2_note": "Same rules as v1 (results/dec15/test_freeze.json); run list extended by M1/M1C seeds 5562/5563, "
      "selected on validation by " + str(ev) + " before any test scoring of these runs."}
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(fz, indent=2))
print(len(runs), "runs frozen ->", out)
