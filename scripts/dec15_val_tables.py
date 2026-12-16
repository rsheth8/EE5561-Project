"""Plan step 8 (validation part): tables and paired-seed plot from one evaluate run of all models.

python scripts/dec15_val_tables.py runs/dec15-val-eval/<ts>
Writes results/dec15/val/:
  per_scene.csv         every model x scene x metric (from the evaluate run)
  per_run_mean.csv      one dataset mean per trained run (mean over the 5 scene values)
  paired_M3_minus_M2.csv  d_s per seed (mean over scenes of M3_s - M2_s) + per-scene diffs
  seed_summary.csv      per model: n seeds, mean, sample SD (n-1), and d_s mean / sample SD
  controls.csv          single-seed controls vs their references (labelled exploratory)
  paired_seeds.png (+ .txt sidecar)
  manifest.json         row -> config / run dir / selected step / checkpoint sha256
"""
from __future__ import annotations

import hashlib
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

OUT = REPO / "results" / "dec15" / "val"
HEAD = ("5 validation scenes (025, 045, 051, 056, 062), full image, no border excluded, mu = 5000; "
        "checkpoint = best mean val PSNR-mu among eval steps <= 50000; single evaluation environment "
        "(torch 2.7.1+cu126, OpenCV 5.1.0, A100, cuDNN deterministic); source run {src}")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write(df: pd.DataFrame, name: str, src: str, extra: str = ""):
    with (OUT / name).open("w") as fh:
        fh.write("# " + HEAD.format(src=src) + (f"; {extra}" if extra else "") + "\n")
        df.to_csv(fh, index=False)


def model_seed(name: str) -> tuple[str, int]:
    if "_s" in name:
        m, s = name.rsplit("_s", 1)
        return m, int(s)
    return name, 5561


def main():
    ev = Path(sys.argv[1]).resolve()
    src = str(ev.relative_to(REPO.resolve())) if ev.is_relative_to(REPO.resolve()) else str(ev)
    OUT.mkdir(parents=True, exist_ok=True)
    met = pd.read_csv(ev / "metrics.csv", dtype={"scene": str})
    mj = json.loads((ev / "metrics.json").read_text())
    cfg = json.loads((ev / "config.json").read_text())
    per = met[met.scene != "mean"].copy()
    per[["model", "seed"]] = per.name.apply(lambda n: pd.Series(model_seed(n)))
    write(per[["model", "seed", "name", "step", "scene"] + METRIC_KEYS], "per_scene.csv", src)
    runm = per.groupby(["model", "seed", "name", "step"])[METRIC_KEYS].mean().reset_index()
    write(runm, "per_run_mean.csv", src, "mean over the 5 scene values per trained run")

    # paired M3 - M2
    rows, scene_rows = [], []
    for s in sorted(set(runm[runm.model == "M2"].seed) & set(runm[runm.model == "M3"].seed)):
        a = per[(per.model == "M3") & (per.seed == s)].set_index("scene")
        b = per[(per.model == "M2") & (per.seed == s)].set_index("scene")
        d = a[METRIC_KEYS] - b[METRIC_KEYS]
        rows.append({"seed": s, **{f"d_{k}": float(d[k].mean()) for k in METRIC_KEYS},
                     "scene_wins_psnr_mu": int((d.psnr_mu > 0).sum()), "n_scenes": len(d)})
        for sid, r in d.iterrows():
            scene_rows.append({"seed": s, "scene": sid, **{f"d_{k}": float(r[k]) for k in METRIC_KEYS}})
    pd_ = pd.DataFrame(rows)
    write(pd.concat([pd_, pd.DataFrame(scene_rows).assign(n_scenes=np.nan, scene_wins_psnr_mu=np.nan)], ignore_index=True)
          .sort_values(["seed"], kind="stable"), "paired_M3_minus_M2.csv", src,
          "rows without scene = d_s (mean over scenes of M3_s - M2_s); rows with scene = per-scene differences (not independent repetitions)")

    summ = []
    for m, g in runm.groupby("model"):
        r = {"model": m, "n_seeds": len(g), "seeds": " ".join(map(str, sorted(g.seed)))}
        for k in METRIC_KEYS:
            r[f"{k}_mean"] = float(g[k].mean())
            r[f"{k}_sd"] = float(g[k].std(ddof=1)) if len(g) > 1 else np.nan
        summ.append(r)
    if len(pd_):
        r = {"model": "d = M3 - M2 (paired)", "n_seeds": len(pd_), "seeds": " ".join(map(str, pd_.seed))}
        for k in METRIC_KEYS:
            r[f"{k}_mean"] = float(pd_[f"d_{k}"].mean())
            r[f"{k}_sd"] = float(pd_[f"d_{k}"].std(ddof=1)) if len(pd_) > 1 else np.nan
        summ.append(r)
    write(pd.DataFrame(summ), "seed_summary.csv", src, "sd = sample standard deviation across seeds (denominator n-1); not a standard error")

    # generic per-seed paired comparisons (every seed where both models exist)
    PAIRS = [("M3", "M2", "measured vs constant cues (same capacity)"), ("M1C", "M1", "capacity-matched adapter vs aligned baseline"),
             ("M2", "M1C", "dual path + gate vs capacity-matched aligned"), ("M2", "M1", "dual path + gate vs aligned baseline (capacity confounded)")]
    prow = []
    for a, b, what in PAIRS:
        ds = []
        for s_ in sorted(set(runm[runm.model == a].seed) & set(runm[runm.model == b].seed)):
            x = per[(per.model == a) & (per.seed == s_)].set_index("scene")["psnr_mu"] - per[(per.model == b) & (per.seed == s_)].set_index("scene")["psnr_mu"]
            ds.append(x.mean())
            prow.append({"comparison": f"{a} - {b}", "meaning": what, "seed": s_, "d_psnr_mu": float(x.mean()), "scene_wins": int((x > 0).sum())})
        if ds:
            prow.append({"comparison": f"{a} - {b}", "meaning": what, "seed": "mean", "d_psnr_mu": float(np.mean(ds)),
                         "sd_across_seeds": float(np.std(ds, ddof=1)) if len(ds) > 1 else np.nan, "n_seeds": len(ds)})
    write(pd.DataFrame(prow), "paired_all.csv", src, "d = mean over the 5 scenes of PSNR-mu(a) - PSNR-mu(b) per seed; sd = sample SD across seeds (n-1)")

    # single-seed controls (seed 5561)
    s1 = runm[runm.seed == 5561].set_index("model")
    ctrl = []
    for a, b, what in (("M3E", "M2", "exposure cues only vs constant cues"), ("M3F", "M2", "flow-related cues only vs constant cues"),
                       ("M3E", "M3", "exposure only vs all cues"), ("M3F", "M3", "flow-related only vs all cues"),
                       ("M1C", "M1", "capacity-matched adapter vs aligned baseline"), ("M2", "M1C", "dual path + gate vs capacity-matched aligned")):
        if a in s1.index and b in s1.index:
            ctrl.append({"comparison": f"{a} - {b}", "meaning": what, "seed": 5561,
                         **{f"d_{k}": float(s1.loc[a, k] - s1.loc[b, k]) for k in METRIC_KEYS}, "status": "exploratory, one seed"})
    write(pd.DataFrame(ctrl), "controls.csv", src, "single seed 5561; same budget and selection rule")

    # plot
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for m, mk in (("M2", "o"), ("M3", "s")):
        g = runm[runm.model == m]
        ax[0].scatter(g.seed, g.psnr_mu, marker=mk, s=40, label=m)
    for s in pd_.seed if len(pd_) else []:
        g = runm[runm.seed == s].set_index("model")
        ax[0].plot([s, s], [g.loc["M2", "psnr_mu"], g.loc["M3", "psnr_mu"]], color="gray", lw=0.8)
    ax[0].set_xlabel("seed")
    ax[0].set_ylabel("val PSNR-mu (dB), mean of 5 scenes")
    ax[0].set_xticks(sorted(runm[runm.model.isin(["M2", "M3"])].seed.unique()))
    ax[0].legend()
    ax[0].set_title("M2 (constant cues) vs M3 (measured cues), per seed")
    if len(pd_):
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].scatter(pd_.seed, pd_.d_psnr_mu, s=50, color="C3", zorder=3, label="d_s")
        mu, sd = pd_.d_psnr_mu.mean(), pd_.d_psnr_mu.std(ddof=1)
        ax[1].axhline(mu, color="C3", ls="--", lw=1, label=f"mean {mu:+.3f} dB (sample SD {sd:.3f}, n={len(pd_)})")
        ax[1].set_xticks(list(pd_.seed))
        ax[1].set_xlabel("seed")
        ax[1].set_ylabel("d_s = mean_scene(M3 - M2) PSNR-mu (dB)")
        ax[1].legend(fontsize=8)
        ax[1].set_title("paired difference per seed")
    fig.tight_layout()
    fp = OUT / "paired_seeds.png"
    fig.savefig(fp, dpi=110)
    plt.close(fig)
    fp.with_suffix(".txt").write_text(
        "Validation (5 scenes, full image, mu=5000), M2 vs M3 per training seed; each point is one trained run's dataset mean. "
        "Right: paired difference d_s with its mean and sample SD (n-1). Few seeds: show all points, no significance claim. "
        f"Checkpoints: best val PSNR-mu within 50000 updates. Source: {src}; tables in results/dec15/val/.\n")

    # manifest
    man = {"source_eval_run": src, "selection_rule": "best mean val PSNR-mu among eval steps <= 50000", "runs": {}}
    for e in cfg["resolved"]:
        rd = Path(e["run_dir_resolved"])
        ck = rd / "checkpoints" / f"step_{e['selected_step']:06d}.pt"
        tc = json.loads((rd / "config.json").read_text())
        man["runs"][e["name"]] = {"variant": e["variant"], "exp": e["exp"], "run_dir": mj["selection"][e["name"]]["run_dir"],
                                  "config_file": tc.get("config_file"), "seed": tc.get("seed"),
                                  "selected_step": e["selected_step"], "checkpoint": str(ck.resolve()), "checkpoint_sha256": sha(ck),
                                  "train_git": (rd / "git_commit.txt").read_text().split("\n")[0] if (rd / "git_commit.txt").exists() else None,
                                  "slurm_job": tc.get("_gpu", {}).get("SLURM_JOB_ID")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=2))
    print(pd.DataFrame(summ)[["model", "n_seeds", "psnr_mu_mean", "psnr_mu_sd"]].to_string(index=False))
    print(pd_.to_string(index=False) if len(pd_) else "")
    print(pd.DataFrame(ctrl)[["comparison", "d_psnr_mu", "d_psnr_l"]].to_string(index=False))


if __name__ == "__main__":
    main()
