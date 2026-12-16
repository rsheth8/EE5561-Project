"""Plan step 5, item 6: C3 checks on real validation scenes (prepared for Rahil's review).

python scripts/dec15_c3_checks.py   -> results/dec15/c12_audit/D_c3_checks.csv
Per validation scene and non-reference frame i (L1 short, L3 long), on pixels where the
reference and the source are both unclipped (0.05 < value < 0.95 in every channel) and the warp is valid:
  direction  : mean |mu(H_ref) - mu(H_i)| for unwarped, warped with the cached flow, and warped with
               the NEGATED flow; the cached direction should give the smallest error
  ordering   : median of H-domain ratio L_i^w^2.2 / L_2^2.2 vs the exposure ratio t_i / t_2
               (L1 must be darker, L3 brighter)
  validity   : fraction valid; max |L_i^w| where v = 0 (must be 0)
  order      : C3 output with warp-then-convert (as implemented) vs convert-then-warp (warp the
               radiance H_i instead): mean |mu difference| and its value at strong edges
Checks consistency of the code path only; flow can still fail on hard motion or clipping.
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
from hdr.alignment import backward_warp  # noqa: E402
from hdr.classical import merge, radiance  # noqa: E402
from hdr.data import load_flow_np, load_scene_np, load_split  # noqa: E402
from hdr.metrics import mu_law  # noqa: E402

CFG = json.loads((REPO / "configs" / "classical.json").read_text())


def main():
    rows = []
    for sid in load_split()["val"]:
        s, f = load_scene_np(sid), load_flow_np(sid)
        L, t = s["ldr_hwc"], [float(x) for x in s["t"]]
        H2 = radiance(L[1], t[1])
        ref_ok = ((L[1] > 0.05) & (L[1] < 0.95)).all(-1)
        for k, i in ((0, 0), (1, 2)):
            flow = f["F_f"][k]
            lw = f["Lw"][k]
            lneg = backward_warp(L[i], -flow)
            v = f["v"][k] == 1
            src_ok = ((lw > 0.05) & (lw < 0.95)).all(-1)
            m = ref_ok & v & src_ok
            e = {}
            for name, img in (("unwarped", L[i]), ("warped", lw), ("negated_flow", lneg)):
                e[name] = float(np.abs(mu_law(radiance(img, t[i])) - mu_law(H2)).mean(-1)[m].mean())
            ratio = np.median((lw[m].astype(np.float64) ** GAMMA) / np.maximum(L[1][m].astype(np.float64) ** GAMMA, 1e-8))
            ones = np.ones(L.shape[1:3], np.float32)
            vv = [f["v"][0].astype(np.float32), ones, f["v"][1].astype(np.float32)]
            c3 = merge([f["Lw"][0], L[1], f["Lw"][1]], t, vv, CFG, True)[0] if k == 1 else None
            row = {"scene": sid, "frame": f"L{i + 1}", "n_check_pixels": int(m.sum()),
                   "err_unwarped": e["unwarped"], "err_warped": e["warped"], "err_negated_flow": e["negated_flow"],
                   "direction_ok": e["warped"] < min(e["unwarped"], e["negated_flow"]),
                   "median_ratio_Hw_over_H2": float(ratio), "expected_ratio_t_i_over_t2": t[i] / t[1],
                   "ordering_ok": (ratio < 1) == (t[i] < t[1]),
                   "frac_valid": float(v.mean()), "max_abs_Lw_where_invalid": float(np.abs(lw[~v]).max()) if (~v).any() else 0.0}
            if c3 is not None:
                # convert-then-warp: warp radiance instead of LDR, then feed equivalent LDR
                hw = [backward_warp(radiance(L[j], t[j]).astype(np.float32), f["F_f"][kk]) for kk, j in ((0, 0), (1, 2))]
                lw_alt = [np.clip(hw[0] * t[0], 0, 1) ** (1 / GAMMA), np.clip(hw[1] * t[2], 0, 1) ** (1 / GAMMA)]
                c3b = merge([lw_alt[0].astype(np.float32), L[1], lw_alt[1].astype(np.float32)], t, vv, CFG, True)[0]
                d = np.abs(mu_law(c3) - mu_law(c3b)).mean(-1)
                gy, gx = np.gradient(mu_law(H2).mean(-1))
                edge = np.hypot(gx, gy) > np.quantile(np.hypot(gx, gy), 0.99)
                row.update({"c3_order_mean_abs_mu_diff": float(d.mean()), "c3_order_diff_at_top1pct_edges": float(d[edge].mean()),
                            "c3_err_warp_then_convert": float(np.abs(mu_law(c3) - mu_law(s["target_hwc"])).mean()),
                            "c3_err_convert_then_warp": float(np.abs(mu_law(c3b) - mu_law(s["target_hwc"])).mean())})
            rows.append(row)
    df = pd.DataFrame(rows)
    out = REPO / "results" / "dec15" / "c12_audit" / "D_c3_checks.csv"
    with out.open("w") as fh:
        fh.write("# 5 validation scenes; check pixels = reference and warped source unclipped (0.05..0.95 all channels) and valid warp; "
                 "errors = mean |mu(H_i or H_i^w) - mu(H_2)| (mu=5000); C3 order rows only on the L3 line of each scene\n")
        df.to_csv(fh, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
