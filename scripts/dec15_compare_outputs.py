"""Compare float outputs of a new evaluate run with a reference evaluate run.

python scripts/dec15_compare_outputs.py <new_eval_run> <ref_eval_run> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

new, ref, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
res = {"new": str(new), "ref": str(ref), "items": {}}
mn = json.loads((new / "metrics.json").read_text())
mr = json.loads((ref / "metrics.json").read_text())
for name in mn["selection"]:
    for sid in mn["selection"][name]["output_sha256"]:
        a = np.load(new / "outputs" / name / f"{sid}.npy")
        b = np.load(ref / "outputs" / name / f"{sid}.npy")
        res["items"][f"{name}/{sid}"] = {"bit_identical": bool(np.array_equal(a, b)),
                                          "max_abs_diff": float(np.abs(a.astype(np.float64) - b).max())}
    res.setdefault("mean_metric_diff", {})[name] = {k: mn["mean"][name][k] - mr["mean"][name][k] for k in mn["mean"][name]}
res["all_bit_identical"] = all(v["bit_identical"] for v in res["items"].values())
out.write_text(json.dumps(res, indent=2))
print(json.dumps({"all_bit_identical": res["all_bit_identical"], "mean_metric_diff": res["mean_metric_diff"]}, indent=1))
