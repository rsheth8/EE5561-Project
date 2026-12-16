# FOR RAHIL: items that need your review or agreement (Dec 15-17 work)

Written for Rahil by Zijian's coding assistant (Claude Code), Dec 16, 2026. Zijian asked for the
experiments to be run first and for everything that needs your input to be marked here.
**Nothing below is final until you agree.** Each item says what was done, what is undecided,
and what happens if you disagree. All numbers come from files named in each item.

Status legend: **NEEDS YOUR AGREEMENT** (team decision) · **YOUR FINDING TO WRITE** (plan makes you the lead) · **FYI / CHECK** (factual, please spot-check)

---

## 1. M1C capacity control: NEEDS YOUR AGREEMENT

**Why it exists.** M2 has 227,074 more parameters than M1 (the two gates), so "M2 beats M1" mixes
the dual-path/gate design with extra capacity (plan step 6).

**What was implemented (a proposal, Zijian's side).** `hdr/capacity.py`, tests in `tests/test_capacity.py`.
Same inputs as M1 (aligned frames only, no original path, no gate, no cues). For each non-reference
frame i, a residual adapter after the shared encoder:

    Z_i = Z_i^w + Conv3x3(66->64)( LeakyReLU( Conv3x3(128->66)( cat(Z_2, Z_i^w) ) ) )

- 1,669,639 parameters vs M2's 1,668,357 (+1,282, +0.077%; plan target was within 1%).
- Shape deliberately mirrors the gate (two 3x3 convs conditioned on the reference features Z_2).
- Last conv zero-initialised (like the gate), so M1C starts identical to M1. All added parameters
  feed the output; gradients through the adapter are finite and nonzero after the first update on a
  real batch (`results/dec15/smoke.json`).

**Design choices you may want to change:**

| Choice made | Alternatives considered | Why this one |
|---|---|---|
| Adapter after the encoder, before attention | inside the merger (extra DRDB layers); wider encoder | keeps the merger identical to M0-M3; the gate sits at the same place |
| Conditioned on Z_2 and Z_i^w | Z_i^w only | the gate also sees Z_2; same information access except the original frame and cues |
| Width 66 | 64 (1,662,723 params, -0.34%) | closest count to M2 |
| Zero-init last layer | random init | mirrors the gate; M1C starts as M1 |

**What it does not control.** Compute is not matched (M2 encodes each non-reference frame twice;
M1C once plus the adapter) and the architecture differs, so it does not isolate every design choice.

**Results so far (seed 5561 only, exploratory)** (`results/dec15/val/controls.csv`, `results/dec15/test/controls.csv`):

| PSNR-mu (dB) | validation (5 scenes) | test (15 entries) |
|---|---|---|
| M1 | 43.221 | 42.801 |
| M1C | 43.563 | 43.269 |
| M2 | 44.134 | 43.281 |
| M1C - M1 | +0.342 | +0.468 (12/15 entries better) |
| M2 - M1C | +0.571 | +0.012 (9/15 entries better) |

**Running now (Dec 16):** M1 and M1C seeds 5562 and 5563 (Slurm jobs 10201801-10201804), then an
automatic validation + test evaluation (job 10201805). After that, M1, M1C and M2 all have seeds
5561-5563 and the comparison gets per-seed paired differences like M2/M3.

**If you disagree with the design:** drop M1C from the report (or label it as one possible control)
and state that the M1-vs-M2 difference is confounded by capacity. If you prefer a different design,
it can be trained (about 7 GPU-hours per seed) if time allows.

---

## 2. C1/C2 audit: YOUR FINDING TO WRITE

The plan makes you the lead. Evidence only (no conclusion written for you): `results/dec15/c12_audit/`
(`README.md` there explains each file).

- Synthetic static scene: C1/C2 recover radiance with max relative error 1.7e-4 where an exposure is usable;
  a moved patch gives C1 35% error and C2 1.8e-4; invalid-warp samples are ignored (`A_synthetic.csv`).
- Six single-pixel traces on a validation scene match `merge()` exactly (`B_pixel_trace.json`).
- Validation regions (`C_regions_val.csv`, `C_regions_pooled.csv`): where the reference is usable but
  exposures disagree, C2 lowers mu error from 0.054 (C1) to 0.0048 and rejects 95.5% of those samples.
  Where the reference is dark (m(L_2) < 0.1) or mixed, C2 cannot reject (rule needs the reference
  channel in [0.1, 0.9]) and keeps C1-level error (0.086 vs C0 0.009): 41% of C2's total error.
- C3 checks (`D_c3_checks.csv`): flow direction, source ordering, validity, warp/convert order all consistent.
- C0-C2 test scores reproduce your November numbers exactly in a different runtime
  (`results/dec15/test/cross_check_vs_nov.csv`).

Please decide which of the plan's three outcomes applies (confirmed bug / correct implementation of a
weak rule / unresolved) and write it in your own words.

---

## 3. Diagnostic case panels: FYI / CHECK (plan step 9 is yours to lead)

`results/dec15/cases/` (6 panels, each with a `.txt` caption; `crop_manifest.json`).
Cases were chosen **post-hoc from test scores** (allowed for illustration if stated; both directions shown);
crops use **input-only** rules (your November input crops from the test manifest, or the brightest window).
Please check the selection rules and whether you want different examples. Note: ManStanding is both the
"alignment hurts" (M1-M0 = -1.77 dB) and "M3 wins" (+1.39 dB) case; in EXTRA/006 the input-only crop
slightly favours M3 although M3 loses on the whole entry.

---

## 4. New results to check before they go into the report: FYI / CHECK

- Paired seeds M2/M3 (`results/dec15/val/seed_summary.csv`, `results/dec15/test/seed_summary.csv`):
  M3-M2 = -0.084 +/- 0.069 dB on validation (all three seeds negative), +0.058 +/- 0.140 dB on test
  (signs differ across seeds). Sample SD across seeds (n-1), not a standard error.
- Cue ablations M3E / M3F, one seed (`controls.csv`): on test both are below M2 (-0.27, -0.47 dB).
- Test protocol: run list and rules frozen in `results/dec15/test_freeze.json` (git commit f86ba43) before scoring.
  This December test run uses torch cu126 / OpenCV 5.1.0; your November run used cu118 / OpenCV 4.10.0.
  Flow-dependent methods (C3, M1-M3) differ by up to 0.21 dB per entry between the two runtimes;
  C0-C2 and M0 match exactly. Keep the two runtimes as separate partitions.

---

## 5. Contributions and authorship: NEEDS YOUR AGREEMENT

Both of you must confirm the contribution statements. For accuracy: the December code, runs, tables and
figures listed above were produced by the coding assistant at Zijian's direction (log:
`notes/dec15/STATE.md`). Report prose must be written by you two.

---

## 6. Challenge123 frozen external evaluation: FYI / CHECK (originally your proposed follow-up)

Zijian decided on Dec 16 to run it (plan and decisions: `notes/dec15/CHALLENGE123_PLAN.md`).
Convention audit of the 27 test samples passed all pre-set gates before any model output
(`results/dec15/c123/audit/`): 1080x1920, t = 1/4/16, H_gt = L_2^2.2/t_2 with median scale 0.999,
middle frame = reference for 27/27, no overlap with Kalantari training. Rules frozen first
(`results/dec15/c123/c123_freeze_v1.json`, commit f80d5a4). Results (`results/dec15/c123/summary.csv`,
`paired_all.csv`): Kalantari-trained models, no tuning; not comparable to SAFNet's published numbers.
M3-M2 per seed -0.249 / -0.285 / +0.242 dB (mean -0.097, sample SD 0.295). Please check the audit
and whether you agree with including it. The dataset card states no licence; it is used with citation.
