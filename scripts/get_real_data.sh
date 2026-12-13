#!/usr/bin/env bash

set -euo pipefail

PMDATA_URL="https://datasets.simula.no/downloads/pmdata.zip"
PMDATA_BYTES=1416129266
PMDATA_SHA256="53a49d94a2e9713fb8a0fc57d4d9dec3e1e4d2ae866969cd1f7537a5bc125357"
WANTED=("*fitbit/resting_heart_rate.json" "*fitbit/steps.json" "*fitbit/sleep.json")

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

real_dir="${HEALTHTWIN_REAL_DIR:-}"
if [ -z "$real_dir" ] && [ -f "$here/.env" ]; then
    real_dir="$(grep -E '^[[:space:]]*(export[[:space:]]+)?HEALTHTWIN_REAL_DIR=' "$here/.env" | tail -1 | cut -d= -f2- | sed -e 's/^["'"'"']//' -e 's/["'"'"']$//')"
fi
if [ -z "$real_dir" ]; then
    echo "HEALTHTWIN_REAL_DIR is not set. Copy .env.example to .env and set it." >&2
    exit 1
fi

dest="$real_dir/pmdata"
zip="$dest/pmdata.zip"
mkdir -p "$dest"

have_bytes=0
[ -f "$zip" ] && have_bytes=$(wc -c < "$zip" | tr -d ' ')
if [ "$have_bytes" -ne "$PMDATA_BYTES" ]; then
    echo "downloading $PMDATA_URL ($PMDATA_BYTES bytes) ..."
    curl -fL --retry 3 -C - -A "curl" -o "$zip" "$PMDATA_URL"
else
    echo "archive already present: $zip"
fi

got_bytes=$(wc -c < "$zip" | tr -d ' ')
if [ "$got_bytes" -ne "$PMDATA_BYTES" ]; then
    echo "size mismatch: got $got_bytes bytes, expected $PMDATA_BYTES" >&2
    exit 1
fi

got_sha="$(shasum -a 256 "$zip" | cut -d' ' -f1)"
echo "sha256  $got_sha  pmdata.zip"
case "$PMDATA_SHA256" in
    "$got_sha") echo "checksum matches the recorded value" ;;
    *) echo "checksum differs from the recorded value $PMDATA_SHA256" >&2; exit 1 ;;
esac

echo "extracting resting heart rate, steps and sleep for each participant ..."
unzip -o -q "$zip" "${WANTED[@]}" -d "$dest"

echo "extracted files (sha256, bytes, path):"
( cd "$dest" && find . -type f -name '*.json' | LC_ALL=C sort | while IFS= read -r f; do
      printf '%s  %10d  %s\n' "$(shasum -a 256 "$f" | cut -d' ' -f1)" "$(wc -c < "$f" | tr -d ' ')" "${f#./}"
  done )
