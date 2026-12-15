"""Smoke check for new variants on REAL data before full training (Dec 15 plan steps 6-7).

python scripts/dec15_smoke.py --variants M3E M3F M1C --out results/dec15/smoke.json
For each variant: parameter count, cue-channel contents seen by the gate, 3 updates on real
training crops (finite loss, nonzero/finite gradients on the added/changed path), g = 0
outside valid warp samples, and one full-resolution validation-scene inference.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hdr.data import CropSampler, SceneArrays, load_split  # noqa: E402
from hdr.metrics import all_metrics  # noqa: E402
from hdr.model import build_model, count_params, model_forward  # noqa: E402
from hdr.torchutil import setup_torch  # noqa: E402
from hdr.train import l1_mu, predict_full  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", nargs="+", default=["M3E", "M3F", "M1C"])
ap.add_argument("--out", required=True)
ap.add_argument("--n-train-scenes", type=int, default=6)
args = ap.parse_args()
dev = setup_torch(5561)
split = load_split()
train = [SceneArrays(s, True) for s in split["train"][: args.n_train_scenes]]
val = SceneArrays(split["val"][0], True)
res = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
       "train_scenes_used": split["train"][: args.n_train_scenes], "val_scene": split["val"][0], "variants": {}}
for var in args.variants:
    torch.manual_seed(5561)
    m = build_model(var).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-4)
    sampler = CropSampler(train, 256, True, 5561)
    r = {"n_params": count_params(m), "losses": []}
    added = {"M3E": ["gate1", "gate3"], "M3F": ["gate1", "gate3"], "M1C": ["adapt1", "adapt3"]}.get(var, [])
    for it in range(3):
        b = sampler.sample(4, dev)
        if it == 0 and var in ("M3E", "M3F"):
            gm = m
            keep = torch.tensor(gm._keep, device=dev).view(1, 4, 1, 1)
            seen = torch.where(keep, b["cues"][:, 0], torch.ones_like(b["cues"][:, 0]))
            r["gate_cue_channel_means_L1"] = [float(seen[:, c].mean()) for c in range(4)]
            r["raw_cue_channel_means_L1"] = [float(b["cues"][:, 0, c].mean()) for c in range(4)]
        pred, extra = model_forward(m, var, b)
        loss = l1_mu(pred, b["target"])
        opt.zero_grad()
        loss.backward()
        gn = {n: float(sum(p.grad.norm() ** 2 for p in getattr(m, n).parameters()) ** 0.5) for n in added}
        r.setdefault("added_path_grad_norm", []).append(gn)
        r["losses"].append(float(loss))
        opt.step()
        if extra is not None:
            v = b["valid"]
            r["gate_zero_outside_valid"] = bool(all((g[v[:, k] == 0] == 0).all() for k, g in enumerate(extra)))
    r["loss_finite"] = bool(np.isfinite(r["losses"]).all())
    r["added_path_grad_nonzero_after_step1"] = bool(all(x > 0 for gn in r["added_path_grad_norm"][1:] for x in gn.values()))
    t0 = time.time()
    m.eval()
    with torch.no_grad():
        p, gates = predict_full(m, var, val, dev)
    r["fullres_s"] = time.time() - t0
    r["fullres_finite"] = bool(np.isfinite(p).all())
    r["fullres_metrics_untrained"] = all_metrics(p, val.tgt.transpose(1, 2, 0))
    res["variants"][var] = r
    print(var, json.dumps({k: v for k, v in r.items() if k != "fullres_metrics_untrained"}), flush=True)
Path(args.out).write_text(json.dumps(res, indent=2))
bad = [v for v, r in res["variants"].items()
       if not (r["loss_finite"] and r["fullres_finite"] and r.get("gate_zero_outside_valid", True)
               and r["added_path_grad_nonzero_after_step1"])]
if bad:
    print("SMOKE FAILED for", bad, flush=True)
    sys.exit(1)
print("SMOKE OK", flush=True)
