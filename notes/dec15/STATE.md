# Dec 15-18 autonomous execution state (agent working file)

Authorized by Zijian on 2026-12-15 ~14:50 CST: "按照计划把能做的都先做了 自动运行至少48小时 每5分钟检查一次".
Plan = the Dec 15 -> Dec 18 plan pasted in that conversation (steps numbered as in it).
Branch: `dec-final` in ~/ee5561-hdr (fast-forwarded from origin/main 79edbd4). Nothing pushed.
Jobs are submitted with `launch/submit_snapshot.sh` (frozen code worktree per commit, in
/projects/standard/ee5561/shared/zha00175_hdr/code_snapshots/<sha>).

## Hard rules (from AGENTS.md + plan)
- Never overwrite original runs/, release/, split, frozen-test tools, results/rahil/. New outputs in new dirs only.
- No report prose written by the agent (students write it). Fact sheets / tables / figures / code only.
- No Canvas submission, no messages, no git push unless Zijian asks.
- Do not use test scores to choose anything. Freeze run list + eval rules before scoring test.
- C1/C2 audit and failure analysis are Rahil-led in the plan: agent prepares tooling/evidence, labelled as such.
- M1-capacity adapter design needs both students' agreement: agent implements a *proposal*, labelled exploratory.
- Partition: a100-4 (account ee5561). mhong partition refused ("group not permitted") as of 17:29 Dec 15; retest occasionally.

## Jobs
| what | config | job | run dir | status |
|---|---|---|---|---|
| M2 seed 5562 | configs/dec15/seed_M2_s5562.json | 10092055 | runs/seed_M2_s5562/20261215-170715 | running since 17:07 (aga06) |
| M3 seed 5562 | configs/dec15/seed_M3_s5562.json | 10092056 | runs/seed_M3_s5562/ | running since 17:08 (aga43) |
| M2 seed 5563 | configs/dec15/seed_M2_s5563.json | 10092057 | runs/seed_M2_s5563/ | running since 17:13 (aga06) |
| M3 seed 5563 | configs/dec15/seed_M3_s5563.json | 10092058 | runs/seed_M3_s5563/ | running since 17:13 (aga11) |

Note: these 4 run dirs physically live in code_snapshots/87e3935bcb18/runs/ (launcher bug, fixed in
the next commit); runs/seed_* in the main checkout are symlinks to them. Checkpoints are in
/projects/.../zha00175_hdr/checkpoints/seed_*/<ts>/ as usual.

## TODO (in priority order; mark [x] when done, with evidence path)
- [x] S3 inventory: all 4 frozen checkpoints match test_protocol_frozen.json in MSI store and release/ (results/dec15/inventory.json); env == requirements.txt
- [x] S3.5 reproduce M2 + M3 on val: PASS, all 10 outputs bit-identical to Nov 23, metric diffs 0 (results/dec15/repro_M2M3_vs_nov23.json; first try 10105554 failed on a path bug, fixed)
- [x] S7 M3E/M3F implemented (hdr/gate.py cue_mode), tests/test_cue_modes.py 12/12, smoke OK (results/dec15/smoke.json); trained 10106471/10106472, finished Dec 16 ~01:00
- [x] S6 M1C proposal (hdr/capacity.py, 1,669,639 params = M2 +0.077%), tests/test_capacity.py, smoke OK; trained 10106473, finished Dec 16 01:08. NEEDS TEAM AGREEMENT on design.
- [x] S5 C1/C2 audit EVIDENCE in results/dec15/c12_audit/ (for Rahil to review and state the finding): synthetic round trip max rel err 1.7e-4; moved patch C1 35% -> C2 1.8e-4; invalid strip ignored; 6 pixel traces match merge(). Val: C2 fixes 'disagree' region (0.054 -> 0.0048 mu-err) but dark-reference (m<0.1) and mixed regions keep C1-level error (0.086 vs C0 0.009) because rejection only acts where the reference channel is in [0.1,0.9]. No code bug found by these checks.
- [x] S8 val analysis: results/dec15/val/ (per_scene, per_run_mean, paired_M3_minus_M2, seed_summary, controls, paired_seeds.png, manifest.json) from runs/dec15-val-eval/20261216-125609 (eval == training val log, max diff 0). d_s = -0.043/-0.164/-0.045, mean -0.084, sample SD 0.069. Duplicate-group sensitivity is a TEST-set item, do with test eval.
- [x] S8 test eval: freeze committed f86ba43 (results/dec15/test_freeze.json) BEFORE scoring; scripts/dec15_test_eval.py + scripts/dec15_test_tables.py; job 10189587 COMPLETE (225 rows) -> results/dec15/test/. d_s(test) = +0.089/+0.179/-0.095, mean +0.058, SD 0.140 (sign flips). Cross-check vs Nov: C0-C2, M0 identical (<1e-5 dB); flow-dependent C3/M1/M2/M3 differ up to 0.21 dB/entry (OpenCV 4.10 vs 5.1 DIS).
- [x] S9 gate stats on VAL and TEST done (results/dec15/gates/test_*: same pattern, corr(g,r) M3 0.81 / M3F 0.85 / M2 0.11): results/dec15/gates/ (all gated runs mostly favour the aligned path, mean g ~0.88-0.98 on valid pixels; corr(g, r) ~0.78 M3 / 0.85 M3F vs 0.05 M2; M3E corr(g, q_w) 0.57). Repeat on test outputs after 10189587.
- [x] S14 package: ZIP built by scripts/build_package.sh; fresh-extract acceptance test PASS (10194173, results/dec15/package_fresh_test.log): env from README, 11 weight hashes OK, pytest 25 pass/4 data-skips, demo M2/M3 PeopleTalking == reported (diff 0), regenerated test tables identical. REMAINING (Zijian): upload weights_for_drive to Google Drive, put link in README.txt section 5, test download from another account, rebuild ZIP.
- [x] S10 scaffold results/dec15/safnet_comparison_scaffold.md: our-pipeline facts only; SAFNet column left for the students (plan: both read SAFNet Sec. 3 and write it)

- [x] S9b diagnostic figure panels DONE results/dec15/cases/ (6 cases + crop_manifest.json; ManStanding is both align_hurts and m3_wins; in EXTRA/006 the input-only crop favours M3 slightly although the entry loses -0.41 dB). Was: (plan step 9; prepared for Rahil): PeopleTalking crop + transparently chosen cases (useful aligned, harmful aligned, bright reference, M3 loss/ambiguous); inputs, target, C0-C3, M2/M3, mu error maps (shared scale), cue maps, g1/g3; crop manifest with selection rules
- [x] S5.6 C3 checks PASS on all 5 val scenes x 2 frames (results/dec15/c12_audit/D_c3_checks.csv): warped err << unwarped and << negated flow; H ratio matches t ratio; invalid samples 0; warp/convert order changes C3 by ~3e-4 mu
- [x] S11 Challenge123 v1+v2 DONE (results/dec15/c123/: 27x15=405 rows; M3-M2 = -0.249/-0.285/+0.242, mean -0.097 +/- 0.295; M1-M0 +2.80; C3 35.04 > C0 32.42; M1C 37.98 > M2 37.76 single seed). v2 (4 new runs) job 10207160 afterok 10201805. Was: GO (Zijian 15:00 Dec 16, all 3 questions as recommended). Phases in notes/dec15/CHALLENGE123_PLAN.md; data in $HDR_STORE/challenge123/ (own dir, untrusted); gate after audit; cut-off Dec 17 12:00

- [x] S6b M1/M1C seeds 5562/5563 DONE (trained by 21:58 Dec 16; val/test/C123 evaluated by 22:24 via chained Slurm jobs; tables regenerated Dec 17 14:20). Was: (Zijian Dec 16: run experiments first, mark for Rahil): jobs 10201801-04; post job 10201805 (val eval 15 runs -> freeze v2 -> test eval); then extend tables (paired M1C-M1, M2-M1C per seed)
- [x] FOR RAHIL: notes/dec15/FOR_RAHIL_REVIEW.md (M1C design NEEDS AGREEMENT, C1/C2 finding his, case panels, results to check, contributions); banner in README.md

## Log (newest last)
- 2026-12-15 14:58 submitted 4 paired-seed jobs.
- 2026-12-15 17:13 all 4 running; M2 s5562 step 2000 val PSNR-mu 35.454 (orig seed 5561: 35.359).
- 2026-12-15 17:35 fixed snapshot launcher runs/ link; linked the 4 run dirs into main runs/.
- 2026-12-15 17:50 smoke OK; M3E/M3F/M1C training started (afterok on smoke). Full pytest 29/29 (job 10106360).
- 2026-12-16 00:10-01:09 all 7 new training runs FINISHED (50000 updates each).
- GAP: the 5-minute session cron did NOT fire between 2026-12-15 17:50 and 2026-12-16 12:51 (it only runs while the Claude session is open and idle). No checks or follow-up happened in that window. From now on follow-up work is chained as Slurm dependency jobs so it does not rely on the session.
- 2026-12-16 13:00 fixed evaluate.py path bug; submitted 10188715 (repro M2/M3 + val eval of all 11 runs).
- 2026-12-16 12:57 repro M2/M3 PASS (bit-identical); val eval of 11 runs running in 10188715; wrote scripts/dec15_val_tables.py.
- 2026-12-16 13:03 val eval of 11 runs COMPLETED (10188715); val tables written. Next: test protocol for new runs.
- 2026-12-16 13:15 test freeze committed (f86ba43); test eval job 10189587 pending; tables script written.
- 2026-12-16 13:10 gate stats on val written (scripts/dec15_gate_stats.py); test job 10189587 est. start 14:19.
- 2026-12-16 13:13 test eval 10189587 running; demo.py drafted.
- 2026-12-16 13:18 README.txt drafted (placeholders: Drive link [Zijian], ALIGN_S [from test timing]); test eval 8/15.
- 2026-12-16 13:25 test eval COMPLETE; test tables written (results/dec15/test/).
- 2026-12-16 13:28 demo check job 10191045 submitted (demo.py vs test-eval float, + CPU run).
- 2026-12-16 13:26 demo check 10191045 failed (script cd'd to snapshot of a later HEAD); fixed, resubmitted.
- 2026-12-16 13:30 demo check PASS (10191220); C1/C2 audit script written, running on CPU node.
- 2026-12-16 13:31 c12 audit 10191269 failed (mask shape); fixed, resubmitted.
- 2026-12-16 13:35 weights_for_drive ready: /projects/standard/ee5561/shared/zha00175_hdr/weights_for_drive (11 files, 206 MB, SHA256SUMS OK); ZIJIAN must upload to Google Drive and put the link in README.txt.
- 2026-12-16 13:38 c12 audit COMPLETE (10191655).
- 2026-12-16 13:50 HDR_STORE now opt-in; package built (scripts/build_package.sh -> $HDR_STORE/package/HDR_finalproject_EE5561_F26.zip, 69 MB); fresh-extract test job 10193704 submitted.
- 2026-12-16 13:47 pkg test 10193704 failed (uv index strategy); README fixed, package rebuilt, rerun 10194173.
- 2026-12-16 13:58 package fresh-extract test PASS.
- 2026-12-16 14:02 test-set gate stats job 10195904 submitted.
- 2026-12-16 14:06 test gate stats done; SAFNet scaffold written. All agent TODOs done; remaining items need Zijian/Rahil.
- 2026-12-16 14:08 package rebuilt at 2e222d4 (still needs Drive link).
- 2026-12-16 14:25 Zijian asked why items remain: S9 figures and S5.6 were missed when I split the plan into TODOs (my error); added now.
- 2026-12-16 14:35 case panels job 10198324 and C3 checks job 10198433 submitted (CPU).
- 2026-12-16 14:32 C3 checks PASS; case panels v1 made, revising (diff map, titles).
- 2026-12-16 14:34 case panels final (10199171).
- 2026-12-16 14:55 submitted M1/M1C seeds 5562/5563 + chained post job; wrote FOR_RAHIL_REVIEW.md.
- 2026-12-16 15:05 Challenge123 plan written (not started).
- 2026-12-16 15:00 M1/M1C seed jobs running; table scripts extended with paired_all.csv (M3-M2, M1C-M1, M2-M1C, M2-M1 per seed); existing tables unchanged.
- 2026-12-16 15:00 Zijian: GO on Challenge123.
- 2026-12-16 15:15 Challenge123: download 10202577 (msilarge) -> audit (afterok) submitted. Gate decided by results/dec15/c123/audit/audit_summary.json.
- 2026-12-16 15:12 C123 zip downloaded (size OK, sha256 3d5af179...), unzip -t OK, extracting; evaluator scripts/c123_eval.py committed (tiling rule fixed: >6MP -> 1024 tiles, 64 margin).
- 2026-12-16 15:18 C123 extraction complete (1845/1845 files; download job marked FAILED only by find|head pipefail); audit resubmitted.
- 2026-12-16 15:25 C123 audit PASS (all 27: 1080x1920, t=1,4,16, s2 0.999, ref=middle, no overlap); freeze v1 committed f80d5a4; smoke+full eval job submitted (logs/dec15/c123_run.out).
- 2026-12-16 15:33 C123 eval job queued (est. start 17:09); tables script written.
- 2026-12-16 15:50 C123 smoke (010) OK and reproduced identically in the full run; full eval 3/27.
- 2026-12-16 16:12 C123 v1 eval COMPLETE + tables; v2 chained (10207160).
- 2026-12-16 16:20 C123 case panels job 10208865 submitted.
- 2026-12-16 16:20 C123 case panels done (results/dec15/c123/cases/: 091 align_helps +9.77 dB, 050 m3_loses -1.14, 073 m3_wins +0.98).
- GAP 2: session cron did not fire 2026-12-16 18:26 -> 2026-12-17 14:17 (session disconnected); Slurm chain completed everything meanwhile.
- 2026-12-17 14:20 tables regenerated with 15 runs (val, test, C123). Freeze v2 files (written by the jobs before scoring: test freeze 22:02:36 < test eval start 22:02:44; C123 freeze 22:14:08 < eval 22:14:14) copied to results/dec15/{test_freeze_v2.json,c123/c123_freeze_v2.json}; they were committed after scoring (job-generated), disclosed here.
- 2026-12-17 14:25 weights_for_drive now 15 files; package rebuilt.
- 2026-12-17 Drive link added to README.txt, package rebuilt; anonymous access redirects to Google sign-in (sharing not 'anyone with the link'?) - told Zijian.
- 2026-12-17 14:43 pushed to GitHub (Zijian's request): branch dec-final + main fast-forwarded 79edbd4..ff7f2e8; verify_handoff PASS before push.
