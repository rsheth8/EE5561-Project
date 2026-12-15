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
- [ ] S3 inventory: hash checkpoints vs tools/frozen-test/test_protocol_frozen.json; record envs; run ledger
- [ ] S3.5 reproduce one M2 + one M3 val scene from selected checkpoints (GPU job, fresh dir)
- [ ] S7 cue-ablation modes (exposure-only, flow-only) with hard validity preserved: code + tests + smoke; submit 2 jobs (seed 5561)
- [ ] S6 M1-capacity control (proposal): residual adapter to ~1,668,357 params, gradient check; submit 1 job (seed 5561)
- [ ] S5 C1/C2 audit tooling (synthetic radiometry, pixel trace, per-region counts) -> results/dec15/c12_audit/
- [ ] S8 analysis scripts: per-seed tables, paired d_s, mean +/- sample SD, plot; duplicate-group sensitivity
- [ ] S8 test evaluation of new runs: new protocol file (separate from frozen), fresh out dir, after run list frozen
- [ ] S9 gate statistics on valid pixels (mean g, near-0/1 fractions, bright vs usable reference)
- [ ] S14 package: README.txt, demo.py (standalone inference from a weight file), manifests, portable paths, fresh-extract test
- [ ] S10 SAFNet fact sheet (section-cited facts only, no prose for the report)

## Log (newest last)
- 2026-12-15 14:58 submitted 4 paired-seed jobs.
- 2026-12-15 17:13 all 4 running; M2 s5562 step 2000 val PSNR-mu 35.454 (orig seed 5561: 35.359).
- 2026-12-15 17:35 fixed snapshot launcher runs/ link; linked the 4 run dirs into main runs/.
