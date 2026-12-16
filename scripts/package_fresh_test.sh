#!/bin/bash
# Plan step 14 acceptance test: extract the candidate ZIP in a NEW directory and use only it.
# usage: scripts/package_fresh_test.sh <zip> <weights_dir> <test_scene_dir> <work_dir>
set -euo pipefail
ZIP=$(readlink -f "$1"); WEIGHTS=$(readlink -f "$2"); SCENE=$(readlink -f "$3"); WORK="$4"
rm -rf "$WORK"; mkdir -p "$WORK"; cd "$WORK"
echo "== extract"; unzip -q "$ZIP"; cd HDR_finalproject_EE5561_F26
echo "== env (README section 3)"
UV=$(command -v uv || echo ~/.local/bin/uv)
$UV venv -q --python 3.11 .venv
$UV pip install -q --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
.venv/bin/python -c "import torch,cv2;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'opencv',cv2.__version__)"
echo "== weights (README section 5)"
mkdir -p weights; cp "$WEIGHTS"/*.pt weights/; (cd weights && sha256sum -c SHA256SUMS)
echo "== tests"; .venv/bin/python -m pytest -q tests/ 2>&1 | tail -3
echo "== demo (README section 6)"
for m in M2_s5561 M3_s5561; do .venv/bin/python demo.py --checkpoint weights/$m.pt --scene "$SCENE" --out demo_out_$m > /dev/null; done
.venv/bin/python - "$SCENE" <<'PY'
import json,sys,pandas as pd
from pathlib import Path
scene=Path(sys.argv[1]); key=f"{scene.parent.name}/{scene.name}"
ref=pd.read_csv("results/dec15/test/per_entry.csv",comment="#")
for m,v in (("M2_s5561","M2"),("M3_s5561","M3")):
    got=json.load(open(f"demo_out_{m}/{scene.name}_{v}.json"))["metrics_vs_HDRImg"]["psnr_mu"]
    exp=float(ref[(ref.entry==key)&(ref.method==m)].psnr_mu.iloc[0])
    print(f"demo {m} {key}: psnr_mu {got:.6f} reported {exp:.6f} diff {got-exp:+.2e}", "OK" if abs(got-exp)<1e-4 else "MISMATCH")
PY
echo "== regenerate test tables from bundled per-entry CSV"
mkdir -p /tmp/pkgcheck_$$ && cp -r results/dec15/test /tmp/pkgcheck_$$/orig
E=$(ls -d runs/dec15-test-eval/*/ | tail -1)
.venv/bin/python scripts/dec15_test_tables.py "$E" > /dev/null
for f in summary.csv paired_M3_minus_M2.csv seed_summary.csv controls.csv; do
  if diff -q <(tail -n +2 /tmp/pkgcheck_$$/orig/$f) <(tail -n +2 results/dec15/test/$f) >/dev/null; then echo "$f identical"; else echo "$f DIFFERS"; fi
done
rm -rf /tmp/pkgcheck_$$
echo PACKAGE_FRESH_TEST_DONE
