"""Plan step 9: gate behaviour statistics on validation scenes.

python scripts/dec15_gate_stats.py runs/dec15-val-eval/<ts>
For every gated run (M2/M3 all seeds, M3E, M3F) and each non-reference frame i in {1, 3}:
pixel counts and mean g / fraction g<0.1 / fraction g>0.9 / quartiles, separately for
  invalid warp samples (v_i = 0; g is forced to 0 there),
  valid & bright reference   (m(L_2) > 0.95),
  valid & usable reference   (0.1 <= m(L_2) <= 0.9),
  valid & other              (the rest: dark or near-bright reference),
plus the Pearson correlation of g with each cue on valid pixels (descriptive only).
m(L_2) is a brightness proxy, not verified clipping ground truth. Validation scenes are the
checkpoint-selection scenes, so this is exploratory. Writes results/dec15/gates/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from hdr.data import load_flow_np, load_scene_np  # noqa: E402

OUT = REPO / "results" / "dec15" / "gates"


def stats(g: np.ndarray) -> dict:
    if g.size == 0:
        return {"n_pix": 0, "mean_g": np.nan, "frac_lt_0p1": np.nan, "frac_gt_0p9": np.nan, "q25": np.nan, "q50": np.nan, "q75": np.nan}
    q = np.quantile(g, [0.25, 0.5, 0.75])
    return {"n_pix": int(g.size), "mean_g": float(g.mean()), "frac_lt_0p1": float((g < 0.1).mean()),
            "frac_gt_0p9": float((g > 0.9).mean()), "q25": float(q[0]), "q50": float(q[1]), "q75": float(q[2])}


def test_main(ev: Path):
    """Same statistics on the test evaluation (runs/dec15-test-eval/<ts>), using its saved
    gates and cues; m(L_2) from the raw test inputs. Test entries are correlated and were
    inspected in November: descriptive only."""
    from hdr.io import load_scene_raw
    fz = json.loads((ev / "config.json").read_text())["freeze"]
    root = Path(fz["test_inputs"]["root"])
    gated = [n for n, r in fz["runs"].items() if r["variant"] in ("M2", "M3", "M3E", "M3F")]
    rows, corr = [], []
    for key in fz["test_inputs"]["entries"]:
        sub = ev / "outputs" / key.replace("/", "_")
        cz = np.load(sub / "cues.npz")
        s = load_scene_raw(root / key)
        m2 = (s["ldr_raw"][1].astype(np.float32) / 65535).max(-1)
        bright, usable = m2 > 0.95, (m2 >= 0.1) & (m2 <= 0.9)
        for name in gated:
            z = np.load(sub / f"{name}_gates.npz")
            for k, gk in ((0, "g1"), (1, "g3")):
                g, v = z[gk], cz["v"][k] == 1
                for region, msk in (("invalid", ~v), ("valid_bright_ref", v & bright), ("valid_usable_ref", v & usable),
                                    ("valid_other", v & ~bright & ~usable), ("valid_all", v)):
                    rows.append({"run": name, "variant": fz["runs"][name]["variant"], "entry": key, "frame": f"L{2 * k + 1}", "region": region, **stats(g[msk])})
                gv = g[v]
                for cue, arr in (("q_ref", cz["q_ref"]), ("q_w", cz["q_w"][k]), ("r", cz["r"][k])):
                    a = arr[v]
                    c = float(np.corrcoef(gv, a)[0, 1]) if gv.std() > 0 and a.std() > 0 else np.nan
                    corr.append({"run": name, "variant": fz["runs"][name]["variant"], "entry": key, "frame": f"L{2 * k + 1}", "cue": cue, "pearson_r_valid": c})
    df, cdf = pd.DataFrame(rows), pd.DataFrame(corr)
    head = (f"# 15 test entries (inspected in November; correlated entries): descriptive only; gates/cues from "
            f"{ev.relative_to(REPO.resolve()) if ev.is_relative_to(REPO.resolve()) else ev}; bright = m(L_2)>0.95, usable = 0.1..0.9 (proxies)\n")
    for name, d in (("test_gate_stats_per_entry.csv", df), ("test_gate_cue_correlation.csv", cdf)):
        with (OUT / name).open("w") as fh:
            fh.write(head)
            d.to_csv(fh, index=False)
    pooled = df.groupby(["run", "variant", "frame", "region"]).apply(
        lambda g: pd.Series({"n_pix": int(g.n_pix.sum()), "mean_g": float((g.mean_g * g.n_pix).sum() / g.n_pix.sum()) if g.n_pix.sum() else np.nan})).reset_index()
    with (OUT / "test_gate_stats_pooled.csv").open("w") as fh:
        fh.write(head)
        pooled.to_csv(fh, index=False)
    print(pooled[pooled.region.isin(["valid_bright_ref", "valid_usable_ref"])].pivot_table(index=["run", "frame"], columns="region", values="mean_g").round(3).to_string())
    print(cdf.groupby(["variant", "cue"]).pearson_r_valid.mean().round(3).unstack().to_string())


def main():
    ev = Path(sys.argv[1]).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if (ev / "per_entry_metrics.csv").exists():
        return test_main(ev)
    mj = json.loads((ev / "metrics.json").read_text())
    cfg = json.loads((ev / "config.json").read_text())
    var = {e["name"]: e["variant"] for e in cfg["resolved"]}
    gated = [n for n, v in var.items() if v in ("M2", "M3", "M3E", "M3F")]
    scenes = list(next(iter(mj["selection"].values()))["output_sha256"])
    OUT.mkdir(parents=True, exist_ok=True)
    rows, corr = [], []
    for sid in scenes:
        s, f = load_scene_np(sid), load_flow_np(sid)
        m2 = s["ldr_hwc"][1].max(-1)
        bright, usable = m2 > 0.95, (m2 >= 0.1) & (m2 <= 0.9)
        for name in gated:
            z = np.load(ev / "outputs" / name / f"{sid}_gates.npz")
            for k, gk in ((0, "g1"), (1, "g3")):
                g, v = z[gk], f["v"][k] == 1
                for region, msk in (("invalid", ~v), ("valid_bright_ref", v & bright), ("valid_usable_ref", v & usable),
                                    ("valid_other", v & ~bright & ~usable), ("valid_all", v)):
                    rows.append({"run": name, "variant": var[name], "scene": sid, "frame": f"L{2 * k + 1}", "region": region, **stats(g[msk])})
                gv = g[v]
                for cue, arr in (("q_ref", f["q_ref"]), ("q_w", f["q_w"][k]), ("r", f["r"][k])):
                    a = arr[v]
                    c = float(np.corrcoef(gv, a)[0, 1]) if gv.std() > 0 and a.std() > 0 else np.nan
                    corr.append({"run": name, "variant": var[name], "scene": sid, "frame": f"L{2 * k + 1}", "cue": cue, "pearson_r_valid": c})
    df = pd.DataFrame(rows)
    head = (f"# 5 validation scenes (checkpoint-selection scenes: exploratory); gates from {ev.relative_to(REPO.resolve()) if ev.is_relative_to(REPO.resolve()) else ev}; "
            "bright reference = m(L_2)>0.95, usable = 0.1<=m(L_2)<=0.9 (brightness proxies, not clipping ground truth); "
            "g forced to 0 on invalid warp samples by design\n")
    with (OUT / "gate_stats_per_scene.csv").open("w") as fh:
        fh.write(head)
        df.to_csv(fh, index=False)
    # pooled over scenes (pixel-weighted), per run / frame / region
    def pool(g):
        n = g.n_pix.sum()
        out = {"n_pix": int(n)}
        for c in ("mean_g", "frac_lt_0p1", "frac_gt_0p9"):
            out[c] = float((g[c] * g.n_pix).sum() / n) if n else np.nan
        return pd.Series(out)
    pooled = df.groupby(["run", "variant", "frame", "region"]).apply(pool).reset_index()
    with (OUT / "gate_stats_pooled.csv").open("w") as fh:
        fh.write(head.replace("\n", "; pooled over the 5 scenes, pixel-weighted\n"))
        pooled.to_csv(fh, index=False)
    cdf = pd.DataFrame(corr)
    with (OUT / "gate_cue_correlation.csv").open("w") as fh:
        fh.write(head.replace("\n", "; Pearson r between g and each cue on valid pixels: descriptive, not evidence of causal correctness\n"))
        cdf.to_csv(fh, index=False)
    show = pooled[pooled.region.isin(["valid_bright_ref", "valid_usable_ref", "valid_all"])]
    print(show.pivot_table(index=["run", "frame"], columns="region", values="mean_g").round(3).to_string())
    print(cdf.groupby(["variant", "cue"]).pearson_r_valid.mean().round(3).unstack().to_string())


if __name__ == "__main__":
    main()
