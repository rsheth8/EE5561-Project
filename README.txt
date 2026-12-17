EE 5561 Team HDR final project: implementation package
=======================================================

Ghost-free multi-exposure HDR on the Kalantari SIGGRAPH 2017 dataset. The code trains and
evaluates an AHDRNet-style baseline (M0), an aligned-input baseline (M1), and a dual-path
original/aligned feature gate with constant cues (M2) or measured reliability cues (M3), plus
classical merges C0-C3, cue ablations (M3E exposure cues only, M3F flow-related cues only) and a
capacity control (M1C; design is a proposal awaiting team agreement, see
notes/dec15/FOR_RAHIL_REVIEW.md). All paths below are relative to this folder.


1. WHAT EACH COMMAND REPRODUCES
-------------------------------
  demo.py                              one prediction from one weight file and one scene (section 6)
  python -m hdr.classical ...          classical C0-C3 on the 5 validation scenes
  python -m hdr.train ...              training of any model/seed (section 8)
  python -m hdr.evaluate ...           validation metrics of trained runs
  scripts/dec15_val_tables.py          validation tables + paired-seed plot (results/dec15/val/)
  scripts/dec15_test_eval.py           test metrics of the frozen run list (results/dec15/test_freeze.json)
  scripts/dec15_test_tables.py         test tables + paired-seed plot (results/dec15/test/)
  scripts/dec15_gate_stats.py          gate statistics (results/dec15/gates/)
  pytest tests/                        unit tests (radiometry, data pairing, warp direction, gate, cue modes, capacity)

The report's tables are the CSV files under results/ (each file's first line states the scenes,
metric conventions and source run). results/dec15/val/manifest.json maps every reported model/seed
to its config, run directory, selected step and checkpoint SHA-256.


2. TESTED ENVIRONMENT AND HARDWARE
----------------------------------
  Tested: MSI (University of Minnesota) Slurm cluster, NVIDIA A100-SXM4-40GB, Rocky Linux 8,
  Python 3.11.13, torch 2.7.1+cu126 (CUDA 12.6, cuDNN 9.5), OpenCV 5.1.0, NumPy 2.4.6.
  Exact package list: requirements.txt (frozen from the environment that produced the results).
  GPU memory: training (batch 8, 256x256 crops) peaks at about 13 GB; full-resolution
  (1000x1500) inference about 6 GB. Host RAM: 96 GB was requested for training (all 69
  training scenes are held in RAM); inference/evaluation needs about 8 GB.
  CPU: demo.py runs on CPU (slow). Training was only run on GPU.
  Precision: FP32 everywhere, TF32 disabled.
  Note: the November test numbers in results/rahil/ came from a different runtime
  (torch cu118, OpenCV 4.10.0). Compare methods within one runtime.


3. ENVIRONMENT SETUP
--------------------
  Using uv (https://docs.astral.sh/uv/) and Python 3.11 on Linux x86_64 with an NVIDIA driver
  that supports CUDA 12.6:

    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python -r requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match

  requirements.txt pins torch==2.7.1+cu126 and the NVIDIA runtime wheels; the extra index is
  where that CUDA build is published, and --index-strategy unsafe-best-match lets uv take every
  other package from PyPI (without it uv stops at the PyTorch index and fails on "packaging"). On a machine without CUDA 12.6, install torch 2.7.1 for your
  platform from https://pytorch.org/get-started/previous-versions/ first, then the remaining
  packages; numbers can then differ slightly from ours (different kernels).
  Commands below use .venv/bin/python; "uv run" works as well.


4. DATA
-------
  Source (original authors): https://cseweb.ucsd.edu/~viscomp/projects/SIG17HDR/
    Training set: .../PaperData/SIGGRAPH17_HDR_Trainingset.zip  (74 scenes, about 1.9 GB)
    Test set:     .../PaperData/SIGGRAPH17_HDR_Testset.zip      (15 entries: PAPER 5, EXTRA 10)
  SHA-256 of our Training archive: notes/download_sha256.txt.
  Expected layout (create once):
    mkdir -p downloads raw
    curl -fL -C - -o downloads/SIGGRAPH17_HDR_Trainingset.zip \
         https://cseweb.ucsd.edu/~viscomp/projects/SIG17HDR/PaperData/SIGGRAPH17_HDR_Trainingset.zip
    unzip -n downloads/SIGGRAPH17_HDR_Trainingset.zip -d raw     # -> raw/Training/001 ... 074
    (test set likewise -> raw/Test/PAPER/<name>, raw/Test/EXTRA/<nnn>)
  Each scene folder: three 16-bit TIFFs (sorted file name = increasing exposure), exposure.txt
  (log2 relative exposure e; t = 2^e, e.g. 1, 4, 16), HDRImg.hdr (target radiance, aligned to the
  middle exposure). Inputs are divided by 65535; radiance H_i = L_i^2.2 / t_i.
  Split: configs/split.json (69 train / 5 validation: 025 045 051 056 062; fixed, seed 5561).
  Caches needed for training/validation (not for demo.py), about 12 GB:
    .venv/bin/python scripts/exp2_dataset.py      # checks pairing, writes cache/<id>.npz (~5 min)
    .venv/bin/python scripts/precompute_flow.py   # DIS flow + cues, cache/flow/<id>.npz (~10 min, CPU)
  Optional: set HDR_STORE=/some/large/disk to keep checkpoints/outputs outside the repository
  (they are then symlinked into runs/). If unset or missing, everything stays under runs/.


5. TRAINED WEIGHTS
------------------
  Google Drive folder: https://drive.google.com/drive/folders/1WvsxSViOn09b8Cw9JwMRC_Zrejqb6Tto?usp=sharing
  It contains one file per reported trained model, named <model>_s<seed>.pt, plus SHA256SUMS.
  weights/MANIFEST.csv (in this package) lists for each file: model, seed, config, training
  run, selected step, SHA-256. Check after download:
    cd weights && sha256sum -c SHA256SUMS
  Put the files in ./weights/. Each file holds the model and optimizer state, the update number
  and the training config (the variant is read from it). Selected step = best mean validation
  PSNR-mu among evaluations every 2000 updates within 50000 updates.


6. SMALL INFERENCE EXAMPLE (no training, no cache)
--------------------------------------------------
    .venv/bin/python demo.py --checkpoint weights/M3_s5561.pt \
        --scene raw/Test/PAPER/PeopleTalking --out demo_out
  Writes demo_out/PeopleTalking_M3.{hdr,npy,png,json}. The .json holds timing, the checkpoint
  hash and (because the folder has HDRImg.hdr) PSNR/SSIM. Time on an A100: about
  2 s alignment + under 3 s network; on CPU about a minute.
  Display PNGs use round(255 * mu_law(clip(H,0,1))), mu = 5000; never compute metrics from PNGs.


7. FULL EVALUATION
------------------
  Validation (needs caches and training-run directories, i.e. after section 8 or with the run
  records placed under runs/):
    .venv/bin/python -m hdr.evaluate --config configs/dec15/val-eval-all.json --out runs/val-eval
    .venv/bin/python scripts/dec15_val_tables.py runs/val-eval/<timestamp>
  Test (frozen run list; refuses checkpoints whose hash differs; about 15 min on an A100,
  about 25 GB for saved float predictions): edit the "checkpoint" paths and test "root" in a
  copy of results/dec15/test_freeze.json to your locations, then
    .venv/bin/python scripts/dec15_test_eval.py --freeze <your_freeze.json> --out runs/test-eval
    .venv/bin/python scripts/dec15_test_tables.py runs/test-eval/<timestamp>
  Classical baselines on validation:
    .venv/bin/python -m hdr.classical --config configs/classical.json --out runs/classical


8. TRAINING FROM SCRATCH (optional)
-----------------------------------
    .venv/bin/python -m hdr.train --config configs/pilot_M3.json           # M3, seed 5561
    .venv/bin/python -m hdr.train --config configs/dec15/seed_M3_s5562.json
  Every reported run has a config in configs/ (pilot_M0..M3 = seed 5561) and configs/dec15/
  (other seeds, M3E/M3F ablations, M1C). The seed is set in the config. 50000 updates, batch 8,
  256x256 crops, Adam lr 1e-4, mu-law L1 loss, validation every 2000 updates. Measured time on
  one A100-40GB: about 6.2 h (M0/M1) and 7.1 h (M2/M3/M3E/M3F/M1C) including validation.
  A run directory runs/<exp>/<timestamp>/ receives config, logs and checkpoints; an unfinished
  run of the same "exp" is resumed automatically, so give new experiments a new "exp" name.
  On Slurm: launch/run_on_gpu.sh <role> <log> <hours> <command...> (account/partition via env).


9. LIMITATIONS AND ATTRIBUTION
------------------------------
  Results use one dataset (Kalantari 2017); M0/M1, M3E, M3F and M1C have one training seed;
  M2/M3 have three. The 15 test entries were already evaluated in November, so they are not an
  untouched holdout, and two pairs of entries share reference/target files. M1C's adapter
  design is a capacity control, not an equal-compute or equal-architecture control.
  AHDRNet: Yan et al., CVPR 2019 (architecture re-implemented, no code copied).
  DIS optical flow: OpenCV implementation. Dataset: Kalantari and Ramamoorthi, SIGGRAPH 2017.
  AI assistance: code in this package was written with substantial help from an AI coding
  assistant (Claude Code), directed, run and checked by the team. See the report's contribution
  statement for who did what.
