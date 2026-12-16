"""Challenge123 phases 4-5: frozen evaluation of Kalantari-trained checkpoints and C0-C3.

python scripts/c123_eval.py --freeze <c123_freeze.json> --out runs/c123-eval [--only <sample>]
Reads the split-folder layout (xxx_1/ldr_img_1.tif, xxx_2/ldr_img_2.tif + exposure.txt +
hdr_img.hdr, xxx_3/ldr_img_3.tif); LDR / 65535; t = 2^(e - min e); DIS alignment and cues on the
full image exactly as for Kalantari (hdr.alignment.align_scene, cv2 1 thread); C0-C3 with the
unchanged constants; networks on the full image, or, if the image exceeds TILE_MP megapixels,
on TILE x TILE tiles with MARGIN pixels of context on each side whose centres are stitched
(rule fixed before any output was seen). Verifies checkpoint hashes; refuses reused output dirs.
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
from hdr.data import to_batch  # noqa: E402
from hdr.metrics import METRIC_KEYS, all_metrics  # noqa: E402
from hdr.model import build_model, model_forward  # noqa: E402
from hdr.runlog import big_dir, make_run_dir, write_notes  # noqa: E402
from hdr.torchutil import setup_torch  # noqa: E402

TILE_MP, TILE, MARGIN = 6.0, 1024, 64


def sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_rgb(p: Path) -> np.ndarray:
    x = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if x is None:
        raise RuntimeError(f"unreadable {p}")
    return np.ascontiguousarray(x[..., ::-1])


class C123Scene:
    def __init__(self, test: Path, q: str):
        raw = [read_rgb(test / f"{q}_{k}" / f"ldr_img_{k}.tif") for k in (1, 2, 3)]
        if not all(r.dtype == np.uint16 for r in raw):
            raise RuntimeError(f"{q}: inputs not uint16")
        self.ldr_hwc = np.stack(raw).astype(np.float32) / np.float32(65535)
        e = np.loadtxt(test / f"{q}_2" / "exposure.txt").reshape(-1)
        self.t = (2.0 ** (e - e.min())).astype(np.float32)
        self.tgt_hwc = read_rgb(test / f"{q}_2" / "hdr_img.hdr").astype(np.float32)
        cv2.setNumThreads(1)
        t0 = time.time()
        self.align = align_scene(self.ldr_hwc, self.t)
        self.align_s = time.time() - t0
        a = self.align
        self.lw = np.ascontiguousarray(a["Lw"].transpose(0, 3, 1, 2)).astype(np.float32)
        q_ref = a["q_ref"].astype(np.float32)
        self.cues = np.ascontiguousarray(np.stack([np.stack([q_ref, a["q_w"][k], a["v"][k].astype(np.float32), a["r"][k]])
                                                   for k in range(2)])).astype(np.float32)
        self.ldr = np.ascontiguousarray(self.ldr_hwc.transpose(0, 3, 1, 2))
        self.tgt = np.ascontiguousarray(self.tgt_hwc.transpose(2, 0, 1))

    def window(self, y0, y1, x0, x1) -> dict:
        s = (Ellipsis, slice(y0, y1), slice(x0, x1))
        return {"ldr": np.ascontiguousarray(self.ldr[s]), "target": np.ascontiguousarray(self.tgt[s]),
                "lw": np.ascontiguousarray(self.lw[s]), "cues": np.ascontiguousarray(self.cues[s])}


@torch.no_grad()
def predict(model, var, sc: C123Scene, device):
    H, W = sc.tgt.shape[1:]
    if H * W <= TILE_MP * 1e6:
        b = to_batch([sc.window(0, H, 0, W)], [sc.t], device)
        p, g = model_forward(model, var, b)
        gates = None if g is None else [x[0, 0].cpu().numpy() for x in g]
        return p[0].permute(1, 2, 0).cpu().numpy(), gates, 1
    out = np.zeros((H, W, 3), np.float32)
    gates = [np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)]
    n = 0
    for y in range(0, H, TILE):
        for x in range(0, W, TILE):
            y0, y1 = max(0, y - MARGIN), min(H, y + TILE + MARGIN)
            x0, x1 = max(0, x - MARGIN), min(W, x + TILE + MARGIN)
            b = to_batch([sc.window(y0, y1, x0, x1)], [sc.t], device)
            p, g = model_forward(model, var, b)
            p = p[0].permute(1, 2, 0).cpu().numpy()
            yy, xx = slice(y - y0, y - y0 + min(TILE, H - y)), slice(x - x0, x - x0 + min(TILE, W - x))
            out[y:y + TILE, x:x + TILE] = p[yy, xx]
            if g is not None:
                for k in range(2):
                    gates[k][y:y + TILE, x:x + TILE] = g[k][0, 0].cpu().numpy()[yy, xx]
            n += 1
    return out, (gates if var.startswith("M2") or var.startswith("M3") else None), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="evaluate one sample (smoke test)")
    args = ap.parse_args()
    fz = json.loads(Path(args.freeze).read_text())
    device = setup_torch(5561, deterministic=True)
    torch.backends.cudnn.deterministic = True
    test = Path(fz["c123"]["test_dir"])
    samples = fz["c123"]["samples"] if args.only is None else [args.only]
    ccfg = json.loads((REPO / fz["classical"]["constants_file"]).read_text())
    models = {}
    for name, r in fz["runs"].items():
        if sha(r["checkpoint"]) != r["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint hash differs from freeze: {name}")
        ck = torch.load(r["checkpoint"], map_location=device, weights_only=False)
        m = build_model(r["variant"]).to(device)
        m.load_state_dict(ck["model"], strict=True)
        models[name] = (r["variant"], m.eval())
    rd = make_run_dir(args.out, {"freeze": fz, "freeze_file": args.freeze, "freeze_sha256": sha(args.freeze), "only": args.only})
    od = big_dir(rd, "outputs")
    rows, timing = [], []
    for q in samples:
        t0 = time.time()
        sc = C123Scene(test, q)
        L, t = sc.ldr_hwc, [float(x) for x in sc.t]
        ones = np.ones(L.shape[1:3], np.float32)
        v = sc.align["v"].astype(np.float32)
        preds = {"C0": radiance(L[1], t[1]).astype(np.float32),
                 "C1": merge([L[0], L[1], L[2]], t, [ones] * 3, ccfg, deghost=False)[0],
                 "C2": merge([L[0], L[1], L[2]], t, [ones] * 3, ccfg, deghost=True)[0],
                 "C3": merge([sc.align["Lw"][0], L[1], sc.align["Lw"][1]], t, [v[0], ones, v[1]], ccfg, deghost=True)[0]}
        sub = od / q
        sub.mkdir(exist_ok=True)
        ntiles = 1
        for name, (var, m) in models.items():
            p, g, ntiles = predict(m, var, sc, device)
            preds[name] = p
            if g is not None:
                np.savez_compressed(sub / f"{name}_gates.npz", g1=g[0], g3=g[1])
        for name, p in preds.items():
            mt = all_metrics(p, sc.tgt_hwc)
            rows.append({"sample": q, "method": name, **mt, "finite": bool(np.isfinite(p).all())})
            np.save(sub / f"{name}.npy", p.astype(np.float32))
        np.savez_compressed(sub / "cues.npz", **{k: sc.align[k] for k in ("v", "r", "q_w", "q_ref", "incons")})
        timing.append({"sample": q, "shape": "x".join(map(str, sc.tgt.shape[1:])), "tiles": ntiles, "align_s": sc.align_s,
                       "total_s": time.time() - t0, "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0})
        print(q, {r["method"]: round(r["psnr_mu"], 2) for r in rows if r["sample"] == q}, timing[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(rd / "per_sample_metrics.csv", index=False)
    pd.DataFrame(timing).to_csv(rd / "timing.csv", index=False)
    if args.only is None:
        (rd / "COMPLETE").write_text(f"{len(samples)} samples x {df.method.nunique()} methods = {len(df)} rows\n")
    (rd / "metrics.json").write_text(json.dumps({"n_samples": len(samples), "mean": df.groupby("method")[METRIC_KEYS].mean().to_dict(orient="index")}, indent=2))
    write_notes(rd, [f"Challenge123 frozen evaluation per {args.freeze}; samples {len(samples)} ({'smoke ' + args.only if args.only else 'all'})",
                     f"tiling rule: > {TILE_MP} MP -> {TILE}px tiles with {MARGIN}px margin", f"torch {torch.__version__}, OpenCV {cv2.__version__}"])
    print(df.groupby("method").psnr_mu.mean().to_string())


if __name__ == "__main__":
    main()
