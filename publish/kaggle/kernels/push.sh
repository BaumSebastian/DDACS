#!/usr/bin/env bash
# Publish the DDACS tutorials as Kaggle Notebooks (Code tab), each attached
# to the baumsebastian/ddacs-teaser dataset.
#
# Prereqs: the ddacs-teaser dataset already exists on Kaggle, and `kaggle` is on
# PATH (auth via ~/.kaggle/access_token). Kernels are pushed public (is_private
# false in build.py) so that release re-pushes keep them visible.
#
# Usage:  ./publish/kaggle/kernels/push.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # publish/kaggle/kernels
REPO="$(cd "$HERE/../../.." && pwd)"                      # repo root
OUT="$REPO/publish/.staging/kernels"

command -v kaggle >/dev/null 2>&1 || { echo "Kaggle CLI not found. Install it (uv tool install ...)." >&2; exit 1; }

python3 "$HERE/build.py"

# Kaggle caps concurrent batch sessions at 5; pushing all kernels back to back can
# hit "Maximum batch CPU session count reached". The CLI exits 0 even then, so
# detect the error in the output and retry with a pause.
for dir in "$OUT"/*/; do
  echo "=== kaggle kernels push -p $dir ==="
  for attempt in 1 2 3 4 5; do
    # capture without dying under set -e: newer CLIs exit non-zero on errors,
    # and a failing command substitution would swallow their message entirely
    rc=0; out="$(kaggle kernels push -p "$dir" 2>&1)" || rc=$?; echo "$out"
    if [ "$rc" -eq 0 ] && ! echo "$out" | grep -qi "error"; then break; fi
    # only the session cap is transient — anything else will not fix itself
    echo "$out" | grep -qi "Maximum batch" || { echo "non-retryable push error (exit $rc) on $dir" >&2; exit 1; }
    [ "$attempt" -lt 5 ] || { echo "giving up on $dir" >&2; exit 1; }
    echo "session cap hit (attempt $attempt) — waiting 180s for a free slot"
    sleep 180
  done
done

echo "All kernels pushed. Review at https://www.kaggle.com/${USER:-baumsebastian}/code."
