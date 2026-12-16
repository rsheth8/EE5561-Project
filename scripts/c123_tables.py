"""Challenge123 tables (rules in results/dec15/c123/c123_freeze_v*.json).

python scripts/c123_tables.py runs/c123-eval/<ts> [more eval runs whose rows are added, e.g. the v2 run]
Writes results/dec15/c123/: per_sample.csv, summary.csv, paired_all.csv, seed_summary.csv, paired_seeds.png (+txt).
"""
from __future__ import annotations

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

OUT = REPO / "results" / "dec15" / "c123"
SEEDS = (5561, 5562, 5563)
HEAD = ("Challenge123 TEST split (27 samples, 1080x1920, t = 1/4/16), full image, mu = 5000, equal-sample means; "
        "checkpoints trained only on Kalantari (frozen cross-dataset evaluation, no tuning; not comparable to SAFNet's published scores); "
        "rules frozen before any output (results/dec15/c123/c123_freeze_v*.json); runtime torch 2.7.1+cu126 / OpenCV 5.1.0; sources {src}")


def write(df, name, src, extra=""):
    with (OUT / name).open("w") as fh:
        fh.write("# " + HEAD.format(src=src) + (f"; {extra}" if extra else "") + "\n")
        df.to_csv(fh, index=False)


def col(piv, m, s):
    c = f"{m}_s{s}"
    if c in piv.columns:
        return c
    return m if (m in piv.columns and s == 5561) else None


def main():
    runs = [Path(p).resolve() for p in sys.argv[1:]]
    src = ", ".join(str(r.relative_to(REPO.resolve())) if r.is_relative_to(REPO.resolve()) else str(r) for r in runs)
    dfs = [pd.read_csv(r / "per_sample_metrics.csv", dtype={"sample": str}) for r in runs]
    df = pd.concat(dfs).drop_duplicates(["sample", "method"], keep="first")
    n = df["sample"].nunique()
    assert df.groupby("method").size().eq(n).all(), "incomplete method coverage"
    assert df.finite.all(), "non-finite outputs"
    OUT.mkdir(parents=True, exist_ok=True)
    write(df, "per_sample.csv", src)
    summ = df.groupby("method", sort=False)[METRIC_KEYS].mean().reset_index()
    write(summ, "summary.csv", src)
    piv = df.pivot(index="sample", columns="method", values="psnr_mu")
    prow = []
    for a, b in (("M3", "M2"), ("M1C", "M1"), ("M2", "M1C"), ("M2", "M1"), ("M3E", "M2"), ("M3F", "M2")):
        ds = []
        for s in SEEDS:
            ca, cb = col(piv, a, s), col(piv, b, s)
            if ca is None or cb is None:
                continue
            x = piv[ca] - piv[cb]
            ds.append(x.mean())
            prow.append({"comparison": f"{a} - {b}", "seed": s, "d_psnr_mu": x.mean(), "wins": int((x > 0).sum()), "losses": int((x < 0).sum())})
        if ds:
            prow.append({"comparison": f"{a} - {b}", "seed": "mean", "d_psnr_mu": float(np.mean(ds)),
                         "sd_across_seeds": float(np.std(ds, ddof=1)) if len(ds) > 1 else np.nan, "n_seeds": len(ds)})
    pdf = pd.DataFrame(prow)
    write(pdf, "paired_all.csv", src, "d = mean over samples of PSNR-mu(a) - PSNR-mu(b) per seed; sd = sample SD across seeds (n-1); single-seed rows are exploratory")
    ss = []
    for m in ("M1", "M1C", "M2", "M3"):
        x = [piv[c].mean() for s in SEEDS if (c := col(piv, m, s))]
        if x:
            ss.append({"model": m, "n_seeds": len(x), "psnr_mu_mean": float(np.mean(x)), "psnr_mu_sd": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan})
    write(pd.DataFrame(ss), "seed_summary.csv", src, "sd = sample SD across seeds (n-1)")
    seeds = [s for s in SEEDS if col(piv, "M2", s) and col(piv, "M3", s)]
    if seeds:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for m, mk in (("M2", "o"), ("M3", "s")):
            ax[0].scatter(seeds, [piv[col(piv, m, s)].mean() for s in seeds], marker=mk, s=40, label=m)
        for s in seeds:
            ax[0].plot([s, s], [piv[col(piv, "M2", s)].mean(), piv[col(piv, "M3", s)].mean()], color="gray", lw=0.8)
        ax[0].set_xticks(seeds)
        ax[0].set_xlabel("seed")
        ax[0].set_ylabel(f"Challenge123 PSNR-mu (dB), mean of {n}")
        ax[0].legend()
        ax[0].set_title("Challenge123: M2 vs M3 per seed")
        d = [piv[col(piv, "M3", s)].mean() - piv[col(piv, "M2", s)].mean() for s in seeds]
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].scatter(seeds, d, s=50, color="C3", zorder=3)
        if len(d) > 1:
            ax[1].axhline(np.mean(d), color="C3", ls="--", lw=1, label=f"mean {np.mean(d):+.3f} dB (sample SD {np.std(d, ddof=1):.3f}, n={len(d)})")
            ax[1].legend(fontsize=8)
        ax[1].set_xticks(seeds)
        ax[1].set_xlabel("seed")
        ax[1].set_ylabel("d_s PSNR-mu (dB)")
        ax[1].set_title("Challenge123: paired M3 - M2")
        fig.tight_layout()
        fp = OUT / "paired_seeds.png"
        fig.savefig(fp, dpi=110)
        plt.close(fig)
        fp.with_suffix(".txt").write_text(HEAD.format(src=src) + ". Each point = one trained run's equal-sample mean.\n")
    print(summ[["method", "psnr_mu", "psnr_l", "ssim_mu"]].to_string(index=False))
    print(pdf.to_string(index=False))


if __name__ == "__main__":
    main()
