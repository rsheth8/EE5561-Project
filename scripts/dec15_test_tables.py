"""Plan step 8 (test part): tables from runs/dec15-test-eval/<ts> following results/dec15/test_freeze.json.

python scripts/dec15_test_tables.py runs/dec15-test-eval/<ts>
Writes results/dec15/test/: per_entry.csv, summary.csv (ALL15 / PAPER / EXTRA / 13-group / post-hoc),
paired_M3_minus_M2.csv, seed_summary.csv, controls.csv, cross_check_vs_nov.csv, paired_seeds.png (+txt).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from hdr.metrics import METRIC_KEYS  # noqa: E402

OUT = REPO / "results" / "dec15" / "test"
SEEDS_ALL = (5561, 5562, 5563)
GROUPS = {"EXTRA/003": "LadySitting-pair", "PAPER/LadySitting": "LadySitting-pair",
          "EXTRA/005": "PeopleStanding-pair", "PAPER/PeopleStanding": "PeopleStanding-pair"}
HEAD = ("15-entry Kalantari test archive (5 PAPER + 10 EXTRA), full image, mu = 5000, equal-entry means; "
        "runtime torch 2.7.1+cu126 / OpenCV 5.1.0 (differs from November cu118 / OpenCV 4.10.0 test run); "
        "test entries were already inspected in November (not an untouched holdout); "
        "run list and rules frozen in results/dec15/test_freeze.json before scoring; source {src}")


def ms(name):
    if "_s" in name:
        m, s = name.rsplit("_s", 1)
        return m, int(s)
    return (name, 5561) if name.startswith("M") else (name, np.nan)


def write(df, name, src, extra=""):
    with (OUT / name).open("w") as fh:
        fh.write("# " + HEAD.format(src=src) + (f"; {extra}" if extra else "") + "\n")
        df.to_csv(fh, index=False)


def main():
    ev = Path(sys.argv[1]).resolve()
    src = str(ev.relative_to(REPO.resolve())) if ev.is_relative_to(REPO.resolve()) else str(ev)
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ev / "per_entry_metrics.csv")
    assert df.entry.nunique() == 15 and df.groupby("method").size().eq(15).all()
    df[["model", "seed"]] = df.method.apply(lambda n: pd.Series(ms(n)))
    df["group"] = df.entry.map(lambda e: GROUPS.get(e, e))
    write(df, "per_entry.csv", src)

    summ = []
    for meth, g in df.groupby("method", sort=False):
        r = {"method": meth}
        for k in METRIC_KEYS:
            r[f"{k}_all15"] = g[k].mean()
            r[f"{k}_paper5"] = g[g.subset == "PAPER"][k].mean()
            r[f"{k}_extra10"] = g[g.subset == "EXTRA"][k].mean()
            r[f"{k}_13groups"] = g.groupby("group")[k].mean().mean()
            r[f"{k}_posthoc_excl_ManStanding"] = g[g.entry != "PAPER/ManStanding"][k].mean()
        summ.append(r)
    write(pd.DataFrame(summ), "summary.csv", src,
          "all15 = primary; 13groups = known duplicate reference/target pairs counted once (sensitivity); posthoc_excl_ManStanding = post-hoc diagnostic only")

    piv = df.pivot(index="entry", columns="method", values="psnr_mu")
    seeds = sorted(s for s in df[df.model == "M2"].seed.unique() if not np.isnan(s) and f"M3_s{int(s)}" in piv.columns)
    def col(m, s):
        return f"{m}_s{int(s)}"
    rows, ent = [], []
    for s in seeds:
        d = piv[col("M3", s)] - piv[col("M2", s)]
        dg = d.groupby(d.index.map(lambda e: GROUPS.get(e, e))).mean()
        rows.append({"seed": int(s), "d_psnr_mu_all15": d.mean(), "d_psnr_mu_13groups": dg.mean(),
                     "d_psnr_mu_posthoc_excl_ManStanding": d.drop("PAPER/ManStanding").mean(),
                     "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "ties": int((d == 0).sum())})
        for e, x in d.items():
            ent.append({"seed": int(s), "entry": e, "d_psnr_mu": x})
    pdf = pd.DataFrame(rows)
    write(pdf, "paired_M3_minus_M2.csv", src, "d_s = mean over entries of PSNRmu(M3_s) - PSNRmu(M2_s)")
    write(pd.DataFrame(ent), "paired_M3_minus_M2_per_entry.csv", src, "per-entry differences; entries are correlated, not independent repetitions")

    ss = []
    for m in ("M2", "M3"):
        x = np.array([piv[col(m, s)].mean() for s in seeds])
        ss.append({"model": m, "n_seeds": len(x), "psnr_mu_all15_mean": x.mean(), "psnr_mu_all15_sd": x.std(ddof=1) if len(x) > 1 else np.nan})
    if len(pdf):
        x = pdf.d_psnr_mu_all15.values
        ss.append({"model": "d = M3 - M2", "n_seeds": len(x), "psnr_mu_all15_mean": x.mean(), "psnr_mu_all15_sd": x.std(ddof=1) if len(x) > 1 else np.nan})
        x = pdf.d_psnr_mu_13groups.values
        ss.append({"model": "d = M3 - M2 (13 groups)", "n_seeds": len(x), "psnr_mu_all15_mean": x.mean(), "psnr_mu_all15_sd": x.std(ddof=1) if len(x) > 1 else np.nan})
    write(pd.DataFrame(ss), "seed_summary.csv", src, "sd = sample SD across seeds (n-1)")

    def runcol(m, s_):
        c = f"{m}_s{int(s_)}"
        if c in piv.columns:
            return c
        return m if (m in piv.columns and int(s_) == 5561) else None
    PAIRS = [("M3", "M2"), ("M1C", "M1"), ("M2", "M1C"), ("M2", "M1")]
    prow = []
    for a, b in PAIRS:
        ds = []
        for s_ in SEEDS_ALL:
            ca, cb = runcol(a, s_), runcol(b, s_)
            if ca is None or cb is None:
                continue
            x = piv[ca] - piv[cb]
            xg = x.groupby(x.index.map(lambda e: GROUPS.get(e, e))).mean()
            ds.append(x.mean())
            prow.append({"comparison": f"{a} - {b}", "seed": int(s_), "d_psnr_mu_all15": x.mean(), "d_psnr_mu_13groups": xg.mean(),
                         "wins": int((x > 0).sum()), "losses": int((x < 0).sum())})
        if ds:
            prow.append({"comparison": f"{a} - {b}", "seed": "mean", "d_psnr_mu_all15": float(np.mean(ds)),
                         "sd_across_seeds": float(np.std(ds, ddof=1)) if len(ds) > 1 else np.nan, "n_seeds": len(ds)})
    write(pd.DataFrame(prow), "paired_all.csv", src, "per-seed paired differences over all 15 entries; sd = sample SD across seeds (n-1)")

    m15 = piv.mean()
    ctrl = []
    for a, b in (("M3E_s5561", "M2_s5561"), ("M3F_s5561", "M2_s5561"), ("M3E_s5561", "M3_s5561"), ("M3F_s5561", "M3_s5561"),
                 ("M1C_s5561", "M1"), ("M2_s5561", "M1C_s5561"), ("M1", "M0")):
        if a in m15 and b in m15:
            ctrl.append({"comparison": f"{a} - {b}", "d_psnr_mu_all15": m15[a] - m15[b],
                         "wins": int((piv[a] > piv[b]).sum()), "status": "exploratory, one seed"})
    write(pd.DataFrame(ctrl), "controls.csv", src)

    nov = pd.read_csv(REPO / "results/rahil/frozen-test/per_scene_metrics.csv")
    nmap = {"M2": "M2_s5561", "M3": "M3_s5561"}
    nov["dec_name"] = nov.method.map(lambda m: nmap.get(m, m))
    x = nov.merge(df, left_on=["scene", "dec_name"], right_on=["entry", "method"], suffixes=("_nov", "_dec"))
    cc = x.groupby("dec_name").apply(lambda g: pd.Series({
        "n": len(g), "max_abs_d_psnr_mu": (g.psnr_mu_dec - g.psnr_mu_nov).abs().max(),
        "mean_psnr_mu_nov": g.psnr_mu_nov.mean(), "mean_psnr_mu_dec": g.psnr_mu_dec.mean()})).reset_index()
    write(cc, "cross_check_vs_nov.csv", src, "November = results/rahil/frozen-test (cu118/OpenCV 4.10.0); differences reflect runtime, reported not corrected")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m, mk in (("M2", "o"), ("M3", "s")):
        ax[0].scatter(seeds, [piv[col(m, s)].mean() for s in seeds], marker=mk, s=40, label=m)
    for s in seeds:
        ax[0].plot([s, s], [piv[col("M2", s)].mean(), piv[col("M3", s)].mean()], color="gray", lw=0.8)
    ax[0].set_xticks(seeds)
    ax[0].set_xlabel("seed")
    ax[0].set_ylabel("test PSNR-mu (dB), mean of 15 entries")
    ax[0].legend()
    ax[0].set_title("test: M2 vs M3 per seed")
    if len(pdf):
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].scatter(pdf.seed, pdf.d_psnr_mu_all15, s=50, color="C3", zorder=3, label="d_s (all 15)")
        ax[1].scatter(pdf.seed, pdf.d_psnr_mu_13groups, s=30, color="C3", marker="x", label="d_s (13 groups)")
        mu, sd = pdf.d_psnr_mu_all15.mean(), pdf.d_psnr_mu_all15.std(ddof=1)
        ax[1].axhline(mu, color="C3", ls="--", lw=1, label=f"mean {mu:+.3f} dB (sample SD {sd:.3f}, n={len(pdf)})")
        ax[1].set_xticks(seeds)
        ax[1].set_xlabel("seed")
        ax[1].set_ylabel("d_s PSNR-mu (dB)")
        ax[1].legend(fontsize=8)
        ax[1].set_title("test: paired difference per seed")
    fig.tight_layout()
    fp = OUT / "paired_seeds.png"
    fig.savefig(fp, dpi=110)
    plt.close(fig)
    fp.with_suffix(".txt").write_text(HEAD.format(src=src) + ". Each point = one trained run's equal-entry mean; right panel paired d_s, crosses = 13-group sensitivity.\n")
    print(pd.DataFrame(summ)[["method", "psnr_mu_all15", "psnr_mu_paper5", "psnr_mu_extra10", "psnr_mu_13groups"]].to_string(index=False))
    print(pdf.to_string(index=False))
    print(pd.DataFrame(ss).to_string(index=False))
    print(pd.DataFrame(ctrl).to_string(index=False))
    print(cc.to_string(index=False))


if __name__ == "__main__":
    main()
