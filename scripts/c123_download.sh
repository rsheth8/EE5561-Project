#!/bin/bash
# Challenge123 phase 1: download, hash, zip test, extract into a new directory (inputs read-only).
set -euo pipefail
D="${HDR_STORE:?}/challenge123"
mkdir -p "$D/download"
URL="https://huggingface.co/datasets/ltkong218/Challenge123/resolve/main/Challenge123_Dataset.zip"
Z="$D/download/Challenge123_Dataset.zip"
curl -fL --retry 5 -C - -o "$Z" "$URL"
SIZE=$(stat -c %s "$Z"); echo "size $SIZE"; [ "$SIZE" = "11510734573" ] || { echo "size differs from HF (11510734573)"; exit 1; }
sha256sum "$Z" | tee "$D/download/sha256.txt"
unzip -tq "$Z" | tail -1
[ -e "$D/raw" ] && { echo "raw/ exists, not overwriting"; exit 1; }
mkdir "$D/raw" && unzip -q "$Z" -d "$D/raw"
chmod -R a-w "$D/raw"
find "$D/raw" -maxdepth 3 -type d > "$D/dirs.txt"; find "$D/raw" -type f | wc -l; du -sh "$D/raw"
echo C123_DOWNLOAD_DONE
