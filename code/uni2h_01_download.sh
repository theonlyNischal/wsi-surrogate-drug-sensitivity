#!/usr/bin/env bash
# UNI2-h precomputed TCGA-BRCA tile features (MahmoodLab/UNI2-h-features; gated, CC-BY-NC-ND 4.0,
# not to be redistributed). Downloads the two TCGA-BRCA archives (64.5 GB) to data/fast/uni2h_archives/,
# resumable, and verifies each against the SHA-256 that Hugging Face lists for the file.
# Needs a Hugging Face token with granted access in ~/.cache/huggingface/token (never printed).
# Run:  bash code/uni2h_01_download.sh      Log: data/fast/uni2h_archives/download.log
set -uo pipefail
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$PROJ/data/fast/uni2h_archives"
mkdir -p "$DEST"
LOG="$DEST/download.log"
TOKEN="$(tr -d '[:space:]' < "$HOME/.cache/huggingface/token")"
BASE="https://huggingface.co/datasets/MahmoodLab/UNI2-h-features/resolve/main/TCGA"
# The tree request must carry the token: for this gated dataset an anonymous request returns masked
# (asterisk) checksums, which made the first run (25 Nov) report FAIL sha256 on intact files.
curl -s -H "Authorization: Bearer $TOKEN" "https://huggingface.co/api/datasets/MahmoodLab/UNI2-h-features/tree/main/TCGA" \
  | python3 -c "import json,sys; [print(x['path'].split('/')[-1], x['size'], x['lfs']['oid']) for x in json.load(sys.stdin) if 'BRCA' in x['path']]" \
  > "$DEST/expected_sha256.txt"
if ! awk '$3 !~ /^[0-9a-f]{64}$/ {bad=1} END {exit bad}' "$DEST/expected_sha256.txt"; then
  echo "$(date '+%F %T') FAIL expected checksums are not 64-hex (masked?)" >> "$LOG"; exit 1
fi
fail=0
while read -r name size sha; do
  echo "$(date '+%F %T') start $name ($size bytes)" >> "$LOG"
  ok=0
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    curl -sSL --retry 5 --retry-delay 30 -C - -H "Authorization: Bearer $TOKEN" -o "$DEST/$name" "$BASE/$name" 2>> "$LOG"
    have=$(stat -c %s "$DEST/$name" 2>/dev/null || echo 0)
    echo "$(date '+%F %T') attempt $attempt: $have / $size bytes" >> "$LOG"
    if [ "$have" = "$size" ]; then ok=1; break; fi
    sleep 60
  done
  if [ $ok = 0 ]; then echo "$(date '+%F %T') FAIL size $name" >> "$LOG"; fail=1; continue; fi
  got=$(sha256sum "$DEST/$name" | cut -d' ' -f1)
  if [ "$got" = "$sha" ]; then echo "$(date '+%F %T') OK sha256 $name" >> "$LOG"
  else echo "$(date '+%F %T') FAIL sha256 $name" >> "$LOG"; fail=1; fi
done < "$DEST/expected_sha256.txt"
echo "$(date '+%F %T') FINISHED fail=$fail" >> "$LOG"
exit $fail
