# Challenge123 frozen external evaluation: plan

**DECISION 2026-12-16 15:00 CST (Zijian): GO. Open questions 1-3 answered "as recommended": evaluate with citation despite no licence on the dataset card; evaluate even if exposure steps differ (label out of distribution, only t_1 = 1 normalisation); fixed-rule overlapping tiles if images exceed GPU memory, no downscaling.** Rahil should still confirm ownership (his proposed follow-up in the Nov 24 handoff).

Plan step 11 of the Dec 15 plan (optional, lowest priority). The Nov 24 handoff lists the
Challenge123 convention audit as Rahil's proposed follow-up; if he is not doing it, agree who does.

## What we know (checked Dec 16 from public sources)

- Source: SAFNet repository README (github.com/ltkong218/SAFNet) and its `datasets.py` /
  `eval_SAFNet_challenge123.py`; download at huggingface.co/datasets/ltkong218/Challenge123
  (one file, `Challenge123_Dataset.zip`, 11,510,734,573 bytes; the dataset card states no licence).
- 96 training + 27 test samples, built to have larger motion and more saturation than Kalantari.
- Layout differs from Kalantari: each sample is split into three folders
  `Test/xxx_1/ldr_img_1.tif`, `xxx_2/ldr_img_2.tif`, `xxx_3/ldr_img_3.tif`; `exposure.txt` and the
  target `hdr_img.hdr` are in `xxx_2` (target in the middle-exposure frame, like ours).
- SAFNet's loader: LDR / 2^16 (we use / 65535), t = 2^(e - min e), radiance L^2.2 / t, full images.
- Unknown until inspected: resolution, bit depth, exposure steps, target range, gamma, overlap.

## Purpose and what it is not

A frozen cross-dataset check of the EXISTING checkpoints (trained only on Kalantari) and C0-C3:
does the M2/M3 ordering and the size of differences hold on harder captured motion?
No training or fine-tuning on Challenge123, no threshold or checkpoint changes, and no ranking
against SAFNet's published numbers (SAFNet was trained on Challenge123's training split).

## Phases, gates and time

| Phase | Work | Time | Gate |
|---|---|---|---|
| 0 Decide | Zijian/Rahil agree to run it, who owns it, and the cut-off below | - | explicit go |
| 1 Download | 11.5 GB into project space, sha256 recorded, `unzip -t`, extract (inputs read-only) | ~1 h (network) | zip test passes |
| 2 Convention audit (inputs + targets only, no model outputs) | file pairing and brightness order (_1 short, _3 long); dtype/bit depth; exposure.txt values and steps (relative t with t_1 = 1, as in Kalantari); gamma check and target scale on static, unclipped pixels (H_gt vs L_2^2.2/t_2, s close to 1, as in our Exp 2); target range and finiteness; reference = middle frame (per-k fit like Exp 2); resolution and GPU memory; thumbnail/hash overlap with Kalantari training | ~2 h CPU | all checks pass; any mismatch -> stop and report, never decode blindly |
| 3 Freeze | commit a freeze file BEFORE any model output: all 27 test samples (no subset), preprocessing, run list = the frozen Kalantari checkpoints (11 now, 15 after the M1/M1C seeds), C0-C3 constants unchanged, metrics, equal-sample mean, paired M3-M2 per seed, tiling rule if images exceed GPU memory | 30 min | committed |
| 4 Smoke | one sample, all methods: finite outputs, memory, timing (pipeline check only; that sample is disclosed as seen) | 15 min GPU | no failure |
| 5 Full eval | all 27 samples x all methods in one runtime; tables like results/dec15/test/; 2-3 panels with input-only crops | ~1 h GPU + 1 h | complete, no partial means |
| 6 Hand-off | results labelled "frozen cross-dataset evaluation, Kalantari-trained models, no tuning"; expected drop from larger motion/saturation and possibly different exposure steps (out of distribution) | - | - |

Total: about 6-8 h wall time including the download and queue; about 1-2 GPU-hours.

## Cut-off

If the Phase 2 gate has not passed by **Dec 17, 12:00 CST**, stop and move Challenge123 to future
work, so the report and package are not put at risk (plan step 11 and the "if time is tight" order).

## Open questions for the team

1. Is a missing licence on the dataset card acceptable for a course evaluation with citation (SAFNet, ECCV 2024)?
2. If exposure steps differ from Kalantari's (ratios 4 or 8), evaluate anyway and label as out of
   distribution? (Recommended: yes, no rescaling beyond t_1 = 1.)
3. If the images are much larger than 1000x1500, use non-overlapping tiles with a fixed overlap rule,
   or downscale? (Recommended: tiles with fixed overlap, decided in the freeze, no downscaling.)
