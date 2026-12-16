"""Plan step 9: diagnostic case panels on the test set (prepared for Rahil's review).

python scripts/dec15_case_figures.py runs/dec15-test-eval/<ts>
Writes results/dec15/cases/case_<tag>.png (+ .txt) and crop_manifest.json.

Case choice (post-hoc: uses test scores, which the plan allows for illustration if stated;
both directions are shown and all 15 entries stay in the tables):
  people_talking     PAPER/PeopleTalking (continuity with the November report)
  align_helps        entry with the largest PSNR-mu(M1) - PSNR-mu(M0)   (seed 5561 models)
  align_hurts        entry with the most negative PSNR-mu(M1) - PSNR-mu(M0)
  bright_reference   entry with the largest fraction of m(L_2) > 0.95
  m3_loses           entry with the most negative mean over seeds of PSNR-mu(M3_s) - PSNR-mu(M2_s)
  m3_wins            entry with the most positive such mean
Crops (input-only, chosen without outputs): the November input-only crop of that entry from
the prepared test manifest (Rahil's rule, stored there before any prediction), except
bright_reference: the 256x256 window (32-px grid) with the largest bright-reference fraction.
Display: mu-law (mu = 5000) of clip(H, 0, 1) for every HDR panel; inputs as gamma-encoded LDR;
error maps |mu(H) - mu(H_gt)| channel mean on one shared scale; gate/cue maps on [0, 1].
Models shown: seed 5561 checkpoints (M0, M1, M2_s5561, M3_s5561); crop mu-MAE in titles.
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
from hdr.display import ldr_to_uint8, to_uint8  # noqa: E402
from hdr.io import load_scene_raw  # noqa: E402
from hdr.metrics import mu_law  # noqa: E402

OUT = REPO / "results" / "dec15" / "cases"
ERR_VMAX = 0.15
DIFF_VMAX = 0.02
SEEDS = (5561, 5562, 5563)


def bright_window(m2, size=256, step=32):
    best = (-1, 0, 0)
    H, W = m2.shape
    b = (m2 > 0.95).astype(np.float32)
    for y in range(0, H - size + 1, step):
        for x in range(0, W - size + 1, step):
            f = float(b[y:y + size, x:x + size].mean())
            if f > best[0]:
                best = (f, x, y)
    return [best[1], best[2], size, size], best[0]


def main():
    ev = Path(sys.argv[1]).resolve()
    fz = json.loads((ev / "config.json").read_text())["freeze"]
    root = Path(fz["test_inputs"]["root"])
    inp = json.loads(Path(fz["test_inputs"]["input_manifest"]).read_text())
    crops = {s["scene_key"]: s["crop"]["xywh"] for s in inp["scenes"]}
    df = pd.read_csv(ev / "per_entry_metrics.csv")
    piv = df.pivot(index="entry", columns="method", values="psnr_mu")
    d_align = piv["M1"] - piv["M0"]
    d_cue = sum(piv[f"M3_s{s}"] - piv[f"M2_s{s}"] for s in SEEDS) / len(SEEDS)
    bright_frac = {}
    for key in piv.index:
        s = load_scene_raw(root / key)
        bright_frac[key] = float(((s["ldr_raw"][1].astype(np.float32) / 65535).max(-1) > 0.95).mean())
    cases = {
        "people_talking": ("PAPER/PeopleTalking", "continuity with the November report figure"),
        "align_helps": (d_align.idxmax(), f"largest M1-M0 PSNR-mu ({d_align.max():+.3f} dB)"),
        "align_hurts": (d_align.idxmin(), f"most negative M1-M0 PSNR-mu ({d_align.min():+.3f} dB)"),
        "bright_reference": (max(bright_frac, key=bright_frac.get), f"largest m(L_2)>0.95 fraction ({max(bright_frac.values()):.3f})"),
        "m3_loses": (d_cue.idxmin(), f"most negative mean over 3 seeds of M3-M2 PSNR-mu ({d_cue.min():+.3f} dB)"),
        "m3_wins": (d_cue.idxmax(), f"most positive mean over 3 seeds of M3-M2 PSNR-mu ({d_cue.max():+.3f} dB)"),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"source_eval_run": str(ev), "display": "mu-law mu=5000 of clip(H,0,1); LDR inputs gamma-encoded as stored",
                "error_scale": [0, ERR_VMAX], "models": ["C0", "C1", "C3", "M0", "M1", "M2_s5561", "M3_s5561"],
                "selection_is_post_hoc": True, "cases": {}}
    for tag, (key, why) in cases.items():
        s = load_scene_raw(root / key)
        L = s["ldr_raw"].astype(np.float32) / 65535
        gt = s["hdr"].astype(np.float32)
        m2 = L[1].max(-1)
        if tag == "bright_reference":
            box, bf = bright_window(m2)
            crop_rule = f"input-only: 256x256 window (32-px grid) with largest m(L_2)>0.95 fraction ({bf:.3f})"
        else:
            box = crops[key]
            crop_rule = "input-only crop from the prepared test manifest (fixed before predictions)"
        x, y, w, h = box
        sl = (slice(y, y + h), slice(x, x + w))
        sub = ev / "outputs" / key.replace("/", "_")
        P = {m: np.load(sub / f"{m}.npy") for m in manifest["models"]}
        cz = np.load(sub / "cues.npz")
        G = {m: np.load(sub / f"{m}_gates.npz") for m in ("M2_s5561", "M3_s5561")}
        tgt_mu = mu_law(gt)
        err = {m: np.abs(mu_law(P[m]) - tgt_mu).mean(-1) for m in P}
        # show the non-reference frame whose M3 gate deviates more from 1 inside the crop
        k = int(np.argmin([G["M3_s5561"][g][sl].mean() for g in ("g1", "g3")]))
        gk = ("g1", "g3")[k]
        fig, ax = plt.subplots(3, 7, figsize=(24, 11))
        ax[0, 0].imshow(ldr_to_uint8(L[1]))
        ax[0, 0].add_patch(plt.Rectangle((x, y), w, h, fill=False, ec="yellow", lw=1.5))
        ax[0, 0].set_title(f"{key}: L_2 + crop", fontsize=9)
        for c, (im, t) in enumerate([(ldr_to_uint8(L[0][sl]), "L_1 (short)"), (ldr_to_uint8(L[1][sl]), "L_2 (reference)"),
                                     (ldr_to_uint8(L[2][sl]), "L_3 (long)"), (to_uint8(gt[sl]), "target H_gt"),
                                     (to_uint8(P["C0"][sl]), f"C0 (crop mu-MAE {err['C0'][sl].mean():.4f})"),
                                     (to_uint8(P["C1"][sl]), f"C1 ({err['C1'][sl].mean():.4f})")], start=1):
            ax[0, c].imshow(im)
            ax[0, c].set_title(t, fontsize=9)
        for c, m in enumerate(["C3", "M0", "M1", "M2_s5561", "M3_s5561"]):
            ax[1, c].imshow(to_uint8(P[m][sl]))
            ax[1, c].set_title(f"{m.replace('_s5561', '')}  crop {err[m][sl].mean():.4f} / entry {piv.loc[key, m]:.2f} dB", fontsize=8)
        ax[1, 5].imshow(cz["r"][k][sl], cmap="gray", vmin=0, vmax=1)
        ax[1, 5].set_title(f"cue r (FB consistency), L{2 * k + 1}", fontsize=9)
        ax[1, 6].imshow(cz["q_w"][k][sl], cmap="gray", vmin=0, vmax=1)
        ax[1, 6].set_title(f"cue q^w (exposure), L{2 * k + 1}", fontsize=9)
        for c, m in enumerate(["M0", "M1", "M2_s5561", "M3_s5561"]):
            hm = ax[2, c].imshow(err[m][sl], cmap="inferno", vmin=0, vmax=ERR_VMAX)
            ax[2, c].set_title(f"|mu err| {m.replace('_s5561', '')}", fontsize=9)
        dd = err["M3_s5561"][sl] - err["M2_s5561"][sl]
        ax[2, 4].imshow(dd, cmap="coolwarm", vmin=-DIFF_VMAX, vmax=DIFF_VMAX)
        ax[2, 4].set_title(f"err(M3) - err(M2): blue = M3 better (+-{DIFF_VMAX})", fontsize=8)
        for c, m in enumerate(["M2_s5561", "M3_s5561"], start=5):
            gm = G[m][gk][sl]
            ax[2, c].imshow(gm, cmap="viridis", vmin=0, vmax=1)
            ax[2, c].set_title(f"gate {gk} {m} (mean {gm.mean():.3f})", fontsize=9)
        for a in ax.ravel():
            a.axis("off")
        fig.colorbar(hm, ax=ax[2, :4], fraction=0.02, label=f"|mu(H)-mu(H_gt)| (0..{ERR_VMAX})")
        fig.suptitle(f"{tag}: {key} - case chosen because: {why} (post-hoc); crop x={x}, y={y}, {w}x{h} ({crop_rule})", fontsize=11)
        fp = OUT / f"case_{tag}.png"
        fig.savefig(fp, dpi=70)
        plt.close(fig)
        info = {"entry": key, "why_case": why, "crop_xywh": box, "crop_rule": crop_rule, "frame_shown_for_gates": f"L{2 * k + 1}",
                "crop_mu_mae": {m: float(err[m][sl].mean()) for m in err}, "entry_psnr_mu": {m: float(piv.loc[key, m]) for m in P},
                "mean_d_M3_minus_M2_3seeds": float(d_cue[key]), "d_M1_minus_M0": float(d_align[key]),
                "crop_bright_ref_fraction": float((m2[sl] > 0.95).mean())}
        manifest["cases"][tag] = info
        fp.with_suffix(".txt").write_text(
            f"Test entry {key}; case '{tag}' chosen post-hoc because {why}. Crop x={x}, y={y}, {w}x{h}: {crop_rule}.\n"
            f"Rows: inputs/target/C0/C1; C3, M0, M1, M2 (seed 5561), M3 (seed 5561), cues r and q^w of L{2 * k + 1}; "
            f"mu-error maps (shared 0..{ERR_VMAX}), M3-minus-M2 error difference (diverging, +-{DIFF_VMAX}; blue = M3 lower error), and gates {gk} of M2/M3. Titles give crop mu-MAE and whole-entry PSNR-mu.\n"
            f"Display: mu-law (mu=5000) of clip(H,0,1), identical for all HDR panels. Cues are estimated (DIS flow), not motion ground truth. "
            f"Source: {ev}. Prepared by the coding assistant for Rahil's review.\n")
        print(tag, key, why, box)
    (OUT / "crop_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
