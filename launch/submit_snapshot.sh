#!/bin/bash
# usage: launch/submit_snapshot.sh <role> <log_file> <hours> <command...>
# Submits through launch/run_on_gpu.sh, but from a frozen code snapshot of the current
# commit (detached git worktree in project space), so editing hdr/ while a job waits in
# the Slurm queue cannot change what it runs. runs/, cache/, raw/, downloads/ and .venv
# are symlinks back to the main checkout, so run directories stay in one place.
# Refuses to run with uncommitted changes under hdr/, configs/ or launch/.
set -euo pipefail
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
cd "$MAIN"
if ! git diff --quiet HEAD -- hdr configs launch scripts || [ -n "$(git ls-files --others --exclude-standard hdr configs launch scripts)" ]; then
  echo "uncommitted changes under hdr/ configs/ launch/ scripts/: commit first" >&2; exit 1
fi
SHA=$(git rev-parse --short=12 HEAD)
STORE="${HDR_STORE:-/projects/standard/ee5561/shared/zha00175_hdr}"
SNAP="$STORE/code_snapshots/$SHA"
if [ ! -d "$SNAP" ]; then
  git worktree add --detach "$SNAP" "$SHA" >/dev/null
  # runs/ is tracked in git, so the worktree has a real runs/ dir: replace it with the link
  # (the worktree is disposable; its "deleted runs/" status is expected).
  for x in runs cache raw downloads .venv; do rm -rf "${SNAP:?}/$x"; ln -s "$MAIN/$x" "$SNAP/$x"; done
  [ "$(readlink -f "$SNAP/runs")" = "$(readlink -f "$MAIN/runs")" ] || { echo "runs link failed" >&2; exit 1; }
fi
exec "$SNAP/launch/run_on_gpu.sh" "$@"
