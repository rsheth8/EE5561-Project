"""Plan step 8 (test part): score every frozen run + C0-C3 on the 15 test entries, one environment.

python scripts/dec15_test_eval.py --freeze results/dec15/test_freeze.json --out runs/dec15-test-eval
Follows results/dec15/test_freeze.json exactly: verifies the test input hashes against the
prepared manifest and every checkpoint against its frozen sha256, refuses a reused output
directory, saves float predictions (project space) and per-entry metrics. No selection,
tuning, resizing or target fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from hdr.alignment import align_scene  # noqa: E402
from hdr.classical import merge, radiance  # noqa: E402
from hdr.io import load_scene_raw  # noqa: E402
from hdr.metrics import METRIC_KEYS, all_metrics  # noqa: E402
from hdr.model import build_model  # noqa: E402
from hdr.runlog import big_dir, make_run_dir, write_notes  # noqa: E402
from hdr.torchutil import setup_torch  # noqa: E402
from hdr.train import predict_full  # noqa: E402


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class TestScene:
    """Same arrays as hdr.data.SceneArrays.full(), built from a raw test folder."""

    def __init__(self, folder: Path):
        s = load_scene_raw(folder)
        if not s["pairing_ok"]:
            raise RuntimeError(f"pairing check failed: {folder}")
        self.ldr_hwc = (s["ldr_raw"].astype(np.float32) / np.float32(65535))
        self.t = s["t"].astype(np.float32)
        self.tgt_hwc = s["hdr"].astype(np.float32)
        self.tgt = np.ascontiguousarray(self.tgt_hwc.transpose(2, 0, 1))
        cv2.setNumThreads(1)  # same as scripts/precompute_flow.py
        t0 = time.time()
        self.align = align_scene(self.ldr_hwc, self.t)
        self.align_s = time.time() - t0
        a = self.align
        self.lw = np.ascontiguousarray(a["Lw"].transpose(0, 3, 1, 2)).astype(np.float32)
        q_ref = a["q_ref"].astype(np.float32)
        self.cues = np.ascontiguousarray(np.stack([np.stack([q_ref, a["q_w"][k], a["v"][k].astype(np.float32), a["r"][k]])
                                                   for k in range(2)])).astype(np.float32)

    def full(self) -> dict:
        return {"ldr": np.ascontiguousarray(self.ldr_hwc.transpose(0, 3, 1, 2)), "target": self.tgt,
                "lw": self.lw, "cues": self.cues}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    fz = json.loads(Path(args.freeze).read_text())
    device = setup_torch(5561, deterministic=True)
    torch.backends.cudnn.deterministic = True
    inp = json.loads(Path(fz["test_inputs"]["input_manifest"]).read_text())
    entries = fz["test_inputs"]["entries"]
    assert [s["scene_key"] for s in inp["scenes"]] == entries
    root = Path(fz["test_inputs"]["root"])
    ccfg = json.loads((REPO / fz["classical"]["constants_file"]).read_text())

    models = {}
    for name, r in fz["runs"].items():
        if sha(r["checkpoint"]) != r["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint hash differs from freeze: {name} {r['checkpoint']}")
        ck = torch.load(r["checkpoint"], map_location=device, weights_only=False)
        if ck["step"] != r["selected_step"] or ck["config"]["variant"].upper() != r["variant"]:
            raise RuntimeError(f"step/variant mismatch for {name}")
        m = build_model(r["variant"]).to(device)
        m.load_state_dict(ck["model"], strict=True)
        models[name] = (r["variant"], m.eval())

    rd = make_run_dir(args.out, {"freeze": fz, "freeze_file": args.freeze, "freeze_sha256": sha(args.freeze)})
    if any(rd.glob("per_entry_metrics.csv")):
        raise RuntimeError("output dir reused")
    od = big_dir(rd, "outputs")
    rows, timing = [], []
    for sc in inp["scenes"]:
        key = sc["scene_key"]
        for rel, h in sc["input_hashes"].items():
            if sha(root / rel) != h:
                raise RuntimeError(f"test input hash mismatch: {rel}")
        t0 = time.time()
        s = TestScene(root / key)
        L, t = s.ldr_hwc, [float(x) for x in s.t]
        ones = np.ones(L.shape[1:3], np.float32)
        v = s.align["v"].astype(np.float32)
        preds = {"C0": radiance(L[1], t[1]).astype(np.float32),
                 "C1": merge([L[0], L[1], L[2]], t, [ones, ones, ones], ccfg, deghost=False)[0],
                 "C2": merge([L[0], L[1], L[2]], t, [ones, ones, ones], ccfg, deghost=True)[0],
                 "C3": merge([s.align["Lw"][0], L[1], s.align["Lw"][1]], t, [v[0], ones, v[1]], ccfg, deghost=True)[0]}
        gate_rows = {}
        for name, (var, m) in models.items():
            p, gates = predict_full(m, var, s, device)
            preds[name] = p
            if gates is not None:
                gate_rows[name] = gates
        sub = od / key.replace("/", "_")
        sub.mkdir(exist_ok=True)
        for name, p in preds.items():
            mt = all_metrics(p, s.tgt_hwc)
            rows.append({"entry": key, "subset": key.split("/")[0], "method": name, **mt})
            np.save(sub / f"{name}.npy", p.astype(np.float32))
        for name, g in gate_rows.items():
            np.savez_compressed(sub / f"{name}_gates.npz", g1=g[0], g3=g[1])
        np.savez_compressed(sub / "cues.npz", **{k: s.align[k] for k in ("v", "r", "q_w", "q_ref", "incons")})
        timing.append({"entry": key, "align_s": s.align_s, "total_s": time.time() - t0})
        print(key, {r["method"]: round(r["psnr_mu"], 3) for r in rows if r["entry"] == key}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(rd / "per_entry_metrics.csv", index=False)
    pd.DataFrame(timing).to_csv(rd / "timing.csv", index=False)
    means = df.groupby("method")[METRIC_KEYS].mean()
    (rd / "metrics.json").write_text(json.dumps({"n_entries": len(entries), "n_rows": len(df),
                                                 "all15_mean": means.to_dict(orient="index")}, indent=2))
    (rd / "COMPLETE").write_text(f"{len(entries)} entries x {df.method.nunique()} methods = {len(df)} rows\n")
    write_notes(rd, [f"test evaluation per {args.freeze} (sha {sha(args.freeze)[:12]}); {len(entries)} entries, {df.method.nunique()} methods",
                     "float predictions under outputs/<entry>/<method>.npy; gates and cues saved for the gated models",
                     f"runtime torch {torch.__version__}, OpenCV {cv2.__version__}"])
    print(means["psnr_mu"].to_string())


if __name__ == "__main__":
    main()
