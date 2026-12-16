"""Challenge123 phase 2: convention audit of the TEST split (inputs and targets only, no model outputs).

python -I scripts/c123_audit.py --root $HDR_STORE/challenge123/raw --out results/dec15/c123/audit
Gate thresholds are fixed here BEFORE looking at the data (Dec 16 plan, notes/dec15/CHALLENGE123_PLAN.md):
  G1 layout     every sample: xxx_1/ldr_img_1.tif, xxx_2/ldr_img_2.tif, xxx_3/ldr_img_3.tif,
                xxx_2/exposure.txt with 3 values, xxx_2/hdr_img.hdr
  G2 encoding   uint16 RGB inputs of equal shape; target float of the same shape
  G3 ordering   exposure values strictly increasing; mean brightness over pixels unclipped in all
                three frames strictly increasing (pairing check, as Kalantari Exp 2)
  G4 target     finite and >= 0
  G5 reference  best k (smallest median relative error of H_gt ~ s_k * L_k^2.2 / t_k on static,
                unclipped pixels) is the middle frame for >= 24 of 27 samples
  G6 radiometry median over samples of s_2 within [0.8, 1.25] with gamma 2.2, and gamma 2.2 fits
                better (lower median relative error) than linear (gamma 1.0)
  G7 overlap    no exact input-file hash shared with the 74 Kalantari training scenes
                (thumbnail NCC > 0.97 is reported as a flag for inspection, not a failure)
Informational: resolution, exposure steps (ratio between frames), target max and fraction > 1,
whether tiling is needed (pixels > 6 MP), saturation of the reference.
Inputs are divided by 65535 and t = 2^(e - min e), the same conventions as our Kalantari pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from hdr import GAMMA  # noqa: E402
from hdr.data import load_scene_np  # noqa: E402

TILE_MP = 6.0


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_ldr(p: Path):
    x = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if x is None:
        raise RuntimeError(f"unreadable {p}")
    return np.ascontiguousarray(x[..., ::-1]) if x.ndim == 3 else x


def thumb(l2: np.ndarray) -> np.ndarray:
    g = cv2.resize(cv2.cvtColor((np.clip(l2, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), (72, 48), interpolation=cv2.INTER_AREA).astype(np.float64)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-9)


def find_test_dir(root: Path) -> Path:
    cands = sorted({p.parent.parent for p in root.rglob("exposure.txt") if p.parent.name.endswith("_2") and "test" in str(p).lower()})
    if len(cands) != 1:
        raise RuntimeError(f"expected one Test dir with xxx_2/exposure.txt, found {cands}")
    return cands[0]


def fit(Lk, tk, gt, mask, gamma):
    h = Lk.astype(np.float64) ** gamma / tk
    m = mask & (h > 1e-6) & (gt > 1e-6)
    if m.sum() < 1000:
        return np.nan, np.nan
    s = np.median(gt[m] / h[m])
    rel = np.median(np.abs(s * h[m] - gt[m]) / gt[m])
    return float(s), float(rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test = find_test_dir(Path(args.root))
    seqs = sorted({p.name[:-2] for p in test.iterdir() if p.is_dir() and p.name[-2:] in ("_1", "_2", "_3")})
    # Kalantari training thumbnails + input hashes for the overlap check
    kal_thumbs, kal_hashes = {}, set()
    for sid in [f"{i:03d}" for i in range(1, 75)]:
        try:
            kal_thumbs[sid] = thumb(load_scene_np(sid)["ldr_hwc"][1])
        except Exception:
            continue
        for tif in (REPO / "raw" / "Training" / sid).glob("*.tif"):
            kal_hashes.add(sha(tif))
    rows, fails = [], []
    for q in seqs:
        r = {"sample": q}
        f = {"L1": test / f"{q}_1" / "ldr_img_1.tif", "L2": test / f"{q}_2" / "ldr_img_2.tif", "L3": test / f"{q}_3" / "ldr_img_3.tif",
             "exp": test / f"{q}_2" / "exposure.txt", "hdr": test / f"{q}_2" / "hdr_img.hdr"}
        r["G1_layout"] = all(p.exists() for p in f.values())
        if not r["G1_layout"]:
            rows.append(r)
            continue
        raw = [read_ldr(f[k]) for k in ("L1", "L2", "L3")]
        e = np.loadtxt(f["exp"]).reshape(-1)
        r["G1_layout"] = r["G1_layout"] and len(e) == 3
        gt = cv2.imread(str(f["hdr"]), cv2.IMREAD_UNCHANGED)
        gt = np.ascontiguousarray(gt[..., ::-1]).astype(np.float64) if gt is not None else None
        r["dtype"] = str(raw[0].dtype)
        r["shape"] = "x".join(map(str, raw[0].shape))
        r["G2_encoding"] = all(x.dtype == np.uint16 and x.ndim == 3 and x.shape == raw[0].shape for x in raw) and gt is not None and gt.shape == raw[0].shape
        r["megapixels"] = raw[0].shape[0] * raw[0].shape[1] / 1e6
        r["needs_tiling"] = r["megapixels"] > TILE_MP
        r["exposure_e"] = " ".join(f"{x:g}" for x in e)
        t = 2.0 ** (e - e.min())
        r["t"] = " ".join(f"{x:g}" for x in t)
        r["ratio_t2_t1"], r["ratio_t3_t2"] = float(t[1] / t[0]), float(t[2] / t[1])
        L = [x.astype(np.float32) / 65535.0 for x in raw]
        ok = np.all([(x > 0.05) & (x < 0.95) for x in L], axis=0).all(-1)
        means = [float(x[ok].mean()) if ok.any() else np.nan for x in L]
        r["G3_ordering"] = bool(np.all(np.diff(e) > 0) and np.all(np.diff(means) > 0))
        r["G4_target"] = bool(gt is not None and np.isfinite(gt).all() and gt.min() >= 0)
        r["target_max"] = float(gt.max())
        r["target_frac_gt1"] = float((gt > 1).mean())
        r["ref_frac_m_gt_0p95"] = float((L[1].max(-1) > 0.95).mean())
        fits = {}
        for k in range(3):
            unc = np.repeat(((L[k] > 0.05) & (L[k] < 0.95)).all(-1, keepdims=True), 3, -1)
            fits[k] = fit(L[k], t[k], gt, unc, GAMMA)
        r["best_k"] = int(np.nanargmin([fits[k][1] for k in range(3)]) + 1)
        r["s2_gamma2.2"], r["relerr2_gamma2.2"] = fits[1]
        unc2 = np.repeat(((L[1] > 0.05) & (L[1] < 0.95)).all(-1, keepdims=True), 3, -1)
        r["s2_linear"], r["relerr2_linear"] = fit(L[1], t[1], gt, unc2, 1.0)
        th = thumb(L[1])
        ncc = {sid: float((th * v).sum()) for sid, v in kal_thumbs.items()}
        best = max(ncc, key=ncc.get) if ncc else None
        r["max_thumb_ncc_kalantari"], r["max_ncc_scene"] = (ncc[best], best) if best else (np.nan, None)
        r["exact_hash_overlap"] = any(sha(f[k]) in kal_hashes for k in ("L1", "L2", "L3"))
        rows.append(r)
        print(q, r["shape"], r["t"], r["best_k"], round(r["s2_gamma2.2"], 3), flush=True)
    df = pd.DataFrame(rows)
    n = len(df)
    gates = {
        "G1_layout": bool(df.G1_layout.all()),
        "G2_encoding": bool(df.G2_encoding.all()),
        "G3_ordering": bool(df.G3_ordering.all()),
        "G4_target": bool(df.G4_target.all()),
        "G5_reference": bool((df.best_k == 2).sum() >= min(24, n - 3)),
        "G6_radiometry": bool(0.8 <= df["s2_gamma2.2"].median() <= 1.25 and df["relerr2_gamma2.2"].median() < df["relerr2_linear"].median()),
        "G7_overlap": bool(not df.exact_hash_overlap.any()),
    }
    summary = {"test_dir": str(test), "n_samples": n, "gates": gates, "GATE_PASS": all(gates.values()),
               "info": {"shapes": df["shape"].value_counts().to_dict(), "t_sets": df["t"].value_counts().to_dict(),
                        "needs_tiling_any": bool(df.needs_tiling.any()), "median_s2": float(df["s2_gamma2.2"].median()),
                        "median_relerr_gamma2.2": float(df["relerr2_gamma2.2"].median()), "median_relerr_linear": float(df["relerr2_linear"].median()),
                        "best_k_counts": df.best_k.value_counts().to_dict(), "target_max_max": float(df.target_max.max()),
                        "thumb_ncc_flags_gt_0.97": df[df.max_thumb_ncc_kalantari > 0.97][["sample", "max_ncc_scene", "max_thumb_ncc_kalantari"]].to_dict("records")},
               "conventions": "LDR / 65535; t = 2^(e - min e); radiance L^2.2 / t; middle frame = reference"}
    df.to_csv(out / "audit_per_sample.csv", index=False)
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
