#!/usr/bin/env bash
# Assemble the teaser bundle under publish/.staging/.
#
# Layout mirrors the repo (data/ + notebooks/) so the notebooks' hard-coded
# DATA_DIR = '../data' keeps working with no edits:
#
#   .staging/
#     data/{metadata.json, process_parameters.csv, h5/258864.zip}
#     ddacs_documentation.pdf
#     README.md
#
# Notebooks are published separately as Kaggle kernels (publish/kaggle/kernels),
# so they are intentionally not bundled into the dataset.
#
# Source dir holding process_parameters.csv + h5/<id>.zip (metadata.json comes from docs/).
# Defaults to ./data; override with DDACS_TEASER_SRC when that symlink is stale.
# Files are dereferenced on copy. Only .staging/ is git-ignored; the scripts are committed.
set -euo pipefail

PUB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # publish/
ROOT="$(cd "$PUB/.." && pwd)"                          # repo root
STAGE="$PUB/.staging"
SAMPLE_ID=258864
SRC="${DDACS_TEASER_SRC:-$ROOT/data}"

rm -rf "$STAGE"
mkdir -p "$STAGE/data/h5"

# 1. Data bundle: require the two data files to resolve under $SRC.
missing=()
for rel in process_parameters.csv "h5/${SAMPLE_ID}.zip"; do
  [ -e "$SRC/$rel" ] || missing+=("$rel")
done
if [ "${#missing[@]}" -ne 0 ]; then
  echo "Missing under SRC='$SRC': ${missing[*]}" >&2
  echo "Point DDACS_TEASER_SRC at a dir with process_parameters.csv, h5/${SAMPLE_ID}.zip" >&2
  echo "(e.g. DDACS_TEASER_SRC=<data source dir> $0)" >&2
  exit 1
fi
echo "Staging data from $SRC ..."
# The manifest comes from the repo, the copy next to the data can be an older one.
cp "$ROOT/docs/metadata.json"       "$STAGE/data/metadata.json"
cp -L "$SRC/process_parameters.csv" "$STAGE/data/process_parameters.csv"
cp -L "$SRC/h5/${SAMPLE_ID}.zip"    "$STAGE/data/h5/${SAMPLE_ID}.zip"

# Documentation PDF: from the source dir, else the newest build in .helper, which is the
# one the upload puts on DaRUS. The check below compares it with the manifest.
PDF="$SRC/ddacs_documentation.pdf"
[ -e "$PDF" ] || PDF="$(ls "$ROOT"/.helper/v*/documentation/ddacs_documentation.pdf 2>/dev/null | sort -V | tail -n 1)"
if [ -z "$PDF" ] || [ ! -e "$PDF" ]; then
  echo "ddacs_documentation.pdf not found in $SRC or .helper/v*/documentation" >&2
  exit 1
fi
cp -L "$PDF" "$STAGE/ddacs_documentation.pdf"
echo "Included ddacs_documentation.pdf (from $PDF)"

# Refuse to stage files of another dataset version than the manifest describes.
python3 - "$STAGE" <<'PY'
import hashlib, json, sys
from pathlib import Path

stage = Path(sys.argv[1])
manifest = json.loads((stage / "data" / "metadata.json").read_text())
expected = {d["name"]: d.get("md5") for d in manifest["distribution"]}
staged = [p for p in stage.rglob("*") if p.is_file() and p.name in expected]
for path in staged:
    if hashlib.md5(path.read_bytes()).hexdigest() != expected[path.name]:
        sys.exit(f"{path.name} is not the file described in docs/metadata.json (old dataset version?)")
PY

# 2. Bundle-level readme (HF's upload overwrites this with the dataset card).
cp "$PUB/teaser/README.md" "$STAGE/README.md"

# Platform descriptions are generated from this README (single source).
python3 "$PUB/build_descriptions.py"

echo "Staged teaser at $STAGE"
du -sh "$STAGE"
