#!/bin/bash
# Build HDR_finalproject_EE5561_F26.zip from the committed tree (plan step 14).
# usage: scripts/build_package.sh [out_dir]     (default: $HDR_STORE/package or ./package)
# Contents: git archive of HEAD minus release/ (weights come from Google Drive),
# results/by_step/ (duplicate copies), reports/ and AGENTS.md; plus the small record files
# (configs, logs, metrics, notes) of the December runs, which are not tracked in git.
# Never includes checkpoints, float outputs, data, caches or .venv.
set -euo pipefail
cd "$(dirname "$0")/.."
git diff --quiet HEAD || { echo "commit first: the package is built from HEAD" >&2; exit 1; }
OUT="${1:-${HDR_STORE:-.}/package}"
NAME=HDR_finalproject_EE5561_F26
STAGE="$OUT/$NAME"
rm -rf "$STAGE" "$OUT/$NAME.zip"
mkdir -p "$STAGE"
git archive HEAD | tar -x -C "$STAGE" --exclude=release --exclude=results/by_step --exclude=reports --exclude=AGENTS.md
for d in runs/seed_* runs/abl_* runs/cap_* runs/dec15-*; do
  [ -e "$d" ] || continue
  rsync -aL --exclude=checkpoints --exclude=outputs --exclude='*.npy' --exclude='*.npz' "$d/" "$STAGE/$d/"
done
find "$STAGE" -type l -print -delete > "$OUT/removed_symlinks.txt"  # MSI-only links (data, caches, checkpoints)
git rev-parse HEAD > "$STAGE/PACKAGE_COMMIT.txt"
date -Iseconds >> "$STAGE/PACKAGE_COMMIT.txt"
# no absolute personal paths in code (records/configs of past runs may still name where they ran)
if grep -rIl "zha00175_hdr" "$STAGE"/{hdr,demo.py,scripts/dec15_val_tables.py,scripts/dec15_test_tables.py} 2>/dev/null; then
  echo "personal path found in code" >&2; exit 1; fi
find "$STAGE" -type l | grep . && { echo "symlinks in package" >&2; exit 1; } || true
(cd "$OUT" && zip -qr "$NAME.zip" "$NAME")
du -sh "$STAGE" "$OUT/$NAME.zip"
