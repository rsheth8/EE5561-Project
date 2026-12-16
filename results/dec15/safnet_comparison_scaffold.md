# SAFNet vs our pipeline: comparison scaffold (plan step 10)

Our column = facts taken from this repository's code, with file pointers. The SAFNet column is
left empty on purpose: the plan asks both students to read SAFNet (especially Section 3 and its
equations, https://arxiv.org/html/2407.16308v1) and write the comparison themselves, citing the
exact section/equation for each SAFNet entry. Published SAFNet scores are not comparable to ours
unless data, preprocessing, checkpoint and metrics match; do not rank against them.

| Aspect | Our pipeline (M2/M3) | SAFNet (fill in, cite section/eq.) |
|---|---|---|
| Motion estimation | Fixed classical DIS optical flow (OpenCV, preset MEDIUM) on exposure-matched 8-bit gray images, reference -> source; not learned, not refined (`hdr/alignment.py`) | |
| Where selection happens | Feature level, once per non-reference frame: scalar spatial gate g_i in [0,1] blends original and warped encoder features before the AHDRNet-style merger (`hdr/gate.py`, Eq. in docstring) | |
| What is fused | 64-channel encoder features Z_i^o and Z_i^w (g_i * Z_i^w + (1 - g_i) * Z_i^o); then AHDRNet attention + dilated residual dense blocks reconstruct H (`hdr/model.py`) | |
| Reliability inputs | M3: q_ref, q_i^w (exposure cues 1-|2m-1|), v_i (warp validity), r_i = exp(-e/2) (forward-backward consistency); M2: four constant 1 channels; hard mask g_i = 0 where v_i = 0 in all variants | |
| Learned components | Shared 6->64 encoder, two gates (2 x 113,537 params), merger; 1,668,357 params total (M2 = M3) | |
| Objective of the study | Controlled test of whether measured cues help the gate at fixed capacity and budget (M2 vs M3, 3 paired seeds; M3E/M3F cue ablations; M1C capacity control) | |
| Training protocol | Kalantari training set, 69 train / 5 val scenes, 256x256 crops, batch 8, 50,000 updates, Adam 1e-4, mu-law L1, FP32, checkpoint = best val PSNR-mu within budget (`hdr/train.py`, `configs/`) | |
| Evaluation protocol | Full-resolution PSNR/SSIM in linear and mu-law (mu = 5000) domains, no border exclusion; 15-entry Kalantari test archive, equal-entry mean (`hdr/metrics.py`, `results/dec15/test_freeze.json`) | |
