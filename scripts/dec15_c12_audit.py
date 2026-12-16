"""Plan step 5: evidence for the C1/C2 audit (prepared for Rahil's review; the finding is his).

python scripts/dec15_c12_audit.py          -> results/dec15/c12_audit/
A. Synthetic static scene with the declared forward model (L_i = clip(R t_i, 0, 1)^(1/2.2),
   16-bit quantised): recovery error of C1/C2 where >= 1 exposure is unclipped; then controlled
   disagreement (a moved patch in L_3), clipping and an invalid warp strip, to exercise rejection
   and fallback.
B. Hand trace of single pixels/channels of a real validation scene through every quantity in
   hdr.classical.merge (weights, radiances, disagreement, rejected weights, denominator,
   fallback), checked against merge()'s output.
C. Real validation scenes: where the C0/C1/C2 error comes from. Regions (input proxies, not
   motion ground truth): agree = reference channel in [0.1, 0.9] and both non-reference
   radiances within the 0.25 relative-disagreement threshold; disagree = reference usable but
   at least one non-reference sample beyond the threshold (C2 rejects it); bright = m(L_2) > 0.95;
   dark = m(L_2) < 0.1 elsewhere; border = 16-pixel frame. Pixel counts, mean mu-domain error,
   share of the total error, rejected-weight and fallback fractions.
Validates radiometry and arithmetic only; says nothing about robustness on other data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from hdr import GAMMA  # noqa: E402
from hdr.classical import hat, merge, radiance  # noqa: E402
from hdr.data import load_scene_np, load_split  # noqa: E402
from hdr.metrics import mu_law  # noqa: E402

OUT = REPO / "results" / "dec15" / "c12_audit"
CFG = json.loads((REPO / "configs" / "classical.json").read_text())
T = [1.0, 4.0, 16.0]


def forward(R, t):
    return np.round(np.clip(R * t, 0, 1) ** (1 / GAMMA) * 65535) / 65535


def part_a(rng):
    H, W = 200, 300
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.exp(np.linspace(np.log(0.002), np.log(2.0), W))[None, :, None] * np.ones((H, 1, 3))
    R = base * (0.8 + 0.2 * np.sin(yy / 7.0)[..., None]) * np.array([1.0, 0.9, 0.7])
    L = [forward(R, t) for t in T]
    ones = np.ones((H, W))
    rows = []
    usable_any = np.zeros_like(R, bool)
    for i in range(3):
        usable_any |= (L[i] > 0.02) & (L[i] < 0.98)
    for name, deghost in (("C1", False), ("C2", True)):
        out, fb = merge(L, T, [ones, ones, ones], CFG, deghost)
        rel = np.abs(out - R) / R
        rows.append({"case": "static", "method": name, "max_rel_err_usable": float(rel[usable_any].max()),
                     "median_rel_err_usable": float(np.median(rel[usable_any])), "fallback_frac": fb,
                     "n_usable": int(usable_any.sum()), "n_total": int(R.size)})
    # controlled disagreement: content of L3 shifted by 20 px in a patch (a "moving object")
    L3m = L[2].copy()
    L3m[80:140, 40:100] = forward(R[80:140, 60:120] * 1.0, T[2])
    patch = np.zeros((H, W), bool)
    patch[80:140, 40:100] = True
    for name, deghost in (("C1", False), ("C2", True)):
        out, fb = merge([L[0], L[1], L3m], T, [ones, ones, ones], CFG, deghost)
        rel = np.abs(out - R) / R
        ref_ok = (L[1] >= 0.1) & (L[1] <= 0.9)
        sel = patch[..., None] & ref_ok
        rows.append({"case": "moved patch in L3 (ref usable pixels)", "method": name,
                     "max_rel_err_usable": float(rel[sel].max()), "median_rel_err_usable": float(np.median(rel[sel])),
                     "fallback_frac": fb, "n_usable": int(sel.sum()), "n_total": int(R.size)})
    # invalid warp strip in L1/L3: weight must be 0 there, output = L2-based where usable
    v = ones.copy()
    v[:, :30] = 0
    L1g, L3g = L[0].copy(), L[2].copy()
    L1g[:, :30] = 0.7
    L3g[:, :30] = 0.3   # garbage values where invalid
    out, fb = merge([L1g, L[1], L3g], T, [v, ones, v], CFG, True)
    ref = merge([L[0], L[1], L[2]], T, [ones, ones, ones], CFG, True)[0]
    h2 = radiance(L[1], T[1])
    w2 = hat(L[1])
    strip = (slice(None), slice(0, 30))
    exact = np.where(w2[strip] >= CFG["eps_weight"], h2[strip], 0)
    rows.append({"case": "invalid strip (v=0, garbage values)", "method": "C2",
                 "max_rel_err_usable": float(np.abs(out[strip] - exact).max() / max(exact.max(), 1e-12)),
                 "median_rel_err_usable": float(np.median(np.abs(out[strip] - exact))),
                 "fallback_frac": fb, "n_usable": int(30 * H * 3), "n_total": int(R.size),
                 "note": "error vs reference-only radiance inside the strip; should be ~0 (garbage ignored)"})
    rows.append({"case": "invalid strip: outside strip unchanged", "method": "C2",
                 "max_rel_err_usable": float(np.abs(out[:, 30:] - ref[:, 30:]).max()), "median_rel_err_usable": 0.0,
                 "fallback_frac": fb, "n_usable": int((W - 30) * H * 3), "n_total": int(R.size)})
    return pd.DataFrame(rows)


def trace_pixel(L, t, y, x, c, deghost):
    lo, hi, thr, eps = CFG["ref_lo"], CFG["ref_hi"], CFG["disagree_thr"], CFG["eps_weight"]
    z = [float(L[i][y, x, c]) for i in range(3)]
    Hs = [z[i] ** GAMMA / t[i] for i in range(3)]
    w = [1 - abs(2 * z[i] - 1) for i in range(3)]
    tr = {"pixel": [y, x], "channel": "RGB"[c], "method": "C2" if deghost else "C1", "z": z, "t": list(t),
          "H_i = z^2.2/t": Hs, "w_i = 1-|2z-1|": list(w)}
    if deghost:
        ref_ok = lo <= z[1] <= hi
        rel = [abs(Hs[i] - Hs[1]) / max(Hs[i], Hs[1], 1e-4) for i in (0, 2)]
        tr["ref_ok (0.1<=z2<=0.9)"] = ref_ok
        tr["rel_disagreement (L1, L3)"] = rel
        for j, i in enumerate((0, 2)):
            if ref_ok and rel[j] > thr:
                w[i] = 0.0
        tr["w_i after rejection"] = list(w)
    den = sum(w)
    tr["denominator"] = den
    if den >= eps:
        tr["output"] = sum(w[i] * Hs[i] for i in range(3)) / den
        tr["fallback_used"] = False
    else:
        m2 = float(L[1][y, x].max())
        tr["fallback_used"] = True
        tr["output"] = Hs[0] if m2 >= 0.5 else Hs[2]
    return tr


def part_b(sid):
    s = load_scene_np(sid)
    L, t = list(s["ldr_hwc"]), [float(x) for x in s["t"]]
    ones = np.ones(L[0].shape[:2])
    c1 = merge(L, t, [ones] * 3, CFG, False)[0]
    c2 = merge(L, t, [ones] * 3, CFG, True)[0]
    H2 = radiance(L[1], t[1])
    H3 = radiance(L[2], t[2])
    rel3 = np.abs(H3 - H2) / np.maximum(np.maximum(H3, H2), 1e-4)
    ok = (L[1] >= 0.1) & (L[1] <= 0.9)
    pick = {}
    cand = np.argwhere(ok[..., 1] & (rel3[..., 1] > 0.5) & (L[2][..., 1] < 0.9))
    pick["disagreeing (C2 rejects L3)"] = tuple(cand[len(cand) // 2]) if len(cand) else None
    cand = np.argwhere(ok[..., 1] & (rel3[..., 1] < 0.05) & (L[2][..., 1] < 0.9))
    pick["agreeing static-like"] = tuple(cand[len(cand) // 2]) if len(cand) else None
    cand = np.argwhere(L[1][..., 1] > 0.97)
    pick["bright reference (no rejection possible)"] = tuple(cand[len(cand) // 2]) if len(cand) else None
    out = []
    for label, yx in pick.items():
        if yx is None:
            continue
        y, x = map(int, yx)
        for deghost, arr in ((False, c1), (True, c2)):
            tr = trace_pixel(L, t, y, x, 1, deghost)
            tr["case"] = label
            tr["scene"] = sid
            tr["merge() output"] = float(arr[y, x, 1])
            tr["target H_gt"] = float(s["target_hwc"][y, x, 1])
            tr["trace_matches_merge"] = bool(abs(tr["output"] - tr["merge() output"]) <= 1e-6 * max(1.0, abs(tr["output"])))
            out.append(tr)
    return out


def part_c(scenes):
    rows = []
    for sid in scenes:
        s = load_scene_np(sid)
        L, t = list(s["ldr_hwc"]), [float(x) for x in s["t"]]
        gt = s["target_hwc"]
        ones = np.ones(L[0].shape[:2])
        H = [radiance(L[i], t[i]) for i in range(3)]
        ok = (L[1] >= 0.1) & (L[1] <= 0.9)
        rel = [np.abs(H[i] - H[1]) / np.maximum(np.maximum(H[i], H[1]), 1e-4) for i in (0, 2)]
        dis = ok & ((rel[0] > CFG["disagree_thr"]) | (rel[1] > CFG["disagree_thr"]))
        m2 = L[1].max(-1)
        hh, ww = m2.shape
        border = np.zeros_like(m2, bool)
        border[:16], border[-16:], border[:, :16], border[:, -16:] = True, True, True, True
        bright = (m2 > 0.95)[..., None] & ~border[..., None]
        dark = (m2 < 0.1)[..., None] & ~border[..., None] & ~bright
        agree = ok & ~dis & ~border[..., None] & ~bright & ~dark
        disr = dis & ~border[..., None] & ~bright & ~dark
        other = ~(agree | disr | bright | dark | border[..., None])
        shp = L[1].shape
        regions = {k: np.broadcast_to(v, shp) for k, v in
                   {"agree": agree, "disagree": disr, "bright_ref": bright, "dark_ref": dark,
                    "border16": border[..., None], "other": other}.items()}
        preds = {"C0": radiance(L[1], t[1]), "C1": merge(L, t, [ones] * 3, CFG, False), "C2": merge(L, t, [ones] * 3, CFG, True)}
        # rejected weights in C2: weight that C1 would give but C2 zeroes
        rej = np.zeros_like(L[1], bool)
        for i, r in zip((0, 2), rel):
            rej |= ok & (r > CFG["disagree_thr"]) & (hat(L[i]) > 0)
        _, fb1 = preds["C1"]
        _, fb2 = preds["C2"]
        tgt = mu_law(gt)
        for meth, p in preds.items():
            arr = p if meth == "C0" else p[0]
            err = np.abs(mu_law(arr.astype(np.float32)) - tgt)
            tot = err.sum()
            for rn, msk in regions.items():
                n = int(msk.sum())
                rows.append({"scene": sid, "method": meth, "region": rn, "n_samples": n, "frac_samples": n / msk.size,
                             "mean_mu_abs_err": float(err[msk].mean()) if n else np.nan,
                             "share_of_total_err": float(err[msk].sum() / tot) if tot else np.nan,
                             "c2_rejected_frac": float(rej[msk].mean()) if n and meth == "C2" else np.nan})
        rows.append({"scene": sid, "method": "C1", "region": "ALL", "fallback_frac": fb1})
        rows.append({"scene": sid, "method": "C2", "region": "ALL", "fallback_frac": fb2})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5561)
    a = part_a(rng)
    a.to_csv(OUT / "A_synthetic.csv", index=False)
    val = load_split()["val"]
    b = part_b(val[-1])
    (OUT / "B_pixel_trace.json").write_text(json.dumps(b, indent=2, default=float))
    c = part_c(val)
    with (OUT / "C_regions_val.csv").open("w") as fh:
        fh.write("# 5 validation scenes; regions are input proxies (not motion ground truth); per-channel samples; "
                 "error = |mu(H) - mu(H_gt)|, mu = 5000; share_of_total_err = this region's share of the method's summed error in that scene\n")
        c.to_csv(fh, index=False)
    pooled = c[c.region != "ALL"].groupby(["method", "region"]).apply(
        lambda g: pd.Series({"n_samples": g.n_samples.sum(), "mean_mu_abs_err": (g.mean_mu_abs_err * g.n_samples).sum() / g.n_samples.sum()})).reset_index()
    pooled.to_csv(OUT / "C_regions_pooled.csv", index=False)
    (OUT / "README.md").write_text(
        "# C1/C2 audit evidence (prepared by the coding assistant for Rahil's review)\n\n"
        "Produced by `scripts/dec15_c12_audit.py`; see its docstring for definitions. This folder holds evidence only. "
        "The audit finding (confirmed bug / correct implementation of a weak method / unresolved) is for Rahil to state "
        "after checking these numbers and the code in `hdr/classical.py`.\n\n"
        "- `A_synthetic.csv`: forward-model round trip and controlled disagreement / invalid-warp cases.\n"
        "- `B_pixel_trace.json`: step-by-step trace of single pixels (green channel) on a validation scene, checked against `merge()`.\n"
        "- `C_regions_val.csv`, `C_regions_pooled.csv`: where C0/C1/C2 error comes from on the 5 validation scenes.\n"
        "- Also relevant: `results/dec15/test/cross_check_vs_nov.csv` shows C0-C2 test scores reproduce November's exactly (max 7e-15 dB) in a different runtime.\n")
    print(a.to_string(index=False))
    print(json.dumps([{k: v for k, v in x.items() if k in ("case", "method", "output", "merge() output", "target H_gt", "trace_matches_merge", "fallback_used")} for x in b], indent=1))
    print(pooled.pivot(index="region", columns="method", values="mean_mu_abs_err").round(4).to_string())
    print(pooled.pivot(index="region", columns="method", values="n_samples").iloc[:, :1].to_string())


if __name__ == "__main__":
    main()
