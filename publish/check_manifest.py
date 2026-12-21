#!/usr/bin/env python3
"""Check that the Croissant manifest matches the files it describes.

Compares the md5 (on DaRUS also the download link, and the size where the manifest
states one) of every file in docs/metadata.json with a local folder, DaRUS or Zenodo,
and checks that the manifest found there is the same file. Online it also checks that
DaRUS and Zenodo show the dataset version the manifest describes, and compares the copy in
the Croissant gallery of MLCommons if the dataset is listed there. Online checks only read
file listings, so they do not count as downloads. Exits nonzero on any mismatch.

Usage:
  python publish/check_manifest.py --folder DIR   # a local folder, e.g. the files for Zenodo
  python publish/check_manifest.py --draft        # the DaRUS draft, BEFORE publishing it
  python publish/check_manifest.py                # after publishing: DaRUS, Zenodo, Croissant gallery

--draft needs DARUS_API_TOKEN in the environment or in .env.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

from ddacs.croissant import fetch_darus_files
from ddacs.spec import DDACS_SPEC

ROOT = Path(__file__).resolve().parents[1]
ZENODO_RECORD = json.loads((ROOT / "publish" / "zenodo" / "metadata.json").read_text())["record_id"]
MANIFEST = "metadata.json"
ZENODO_NAMES = {"croissant.json": MANIFEST}  # publish/zenodo/upload.py renames the manifest
# The copy in the Croissant gallery of MLCommons, see publish/README.md.
GALLERY_URL = (
    "https://raw.githubusercontent.com/mlcommons/croissant/main/datasets/1.1/ddacs/metadata.json"
)


def api_token() -> str:
    if token := os.environ.get("DARUS_API_TOKEN"):
        return token
    env = ROOT / ".env"
    pattern = r"^(?:export\s+)?DARUS_API_TOKEN=(.+)$"
    match = re.search(pattern, env.read_text(), re.M) if env.is_file() else None
    if not match:
        sys.exit("DARUS_API_TOKEN is needed to read the draft")
    return match.group(1).strip().strip("\"'")


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def folder_files(folder: Path) -> dict[str, dict]:
    paths = [p for p in folder.rglob("*") if p.is_file()]
    return {p.name: {"md5": md5_of(p), "size": p.stat().st_size} for p in paths}


def zenodo_files() -> dict[str, dict]:
    url = f"https://zenodo.org/api/records/{ZENODO_RECORD}"
    headers = {"User-Agent": "manifest-check/1.0", "Accept": "application/json"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        files = json.load(r)["files"]
    return {
        ZENODO_NAMES.get(f["key"], f["key"]): {
            "md5": f["checksum"].removeprefix("md5:"),
            "size": f["size"],
        }
        for f in files
    }


def darus_version() -> str:
    """Version of the latest published dataset on DaRUS, e.g. ``"2.0"``."""
    url = (
        f"{DDACS_SPEC.darus_base_url}/api/datasets/:persistentId/versions/:latest-published"
        f"?persistentId={DDACS_SPEC.dataset_doi}"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "manifest-check/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.load(response)["data"]
    return f"{data['versionNumber']}.{data['versionMinorNumber']}"


def zenodo_version() -> str:
    """The Version field of the Zenodo record (empty when it is not set)."""
    url = f"https://zenodo.org/api/records/{ZENODO_RECORD}"
    headers = {"User-Agent": "manifest-check/1.0", "Accept": "application/json"}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
        return json.load(r)["metadata"].get("version", "")


def version_problems(manifest_path: Path, shown: str | None, major_only: bool) -> list[str]:
    """One line if a place shows another dataset version than the manifest describes.

    ``major_only``: DaRUS counts changes of the description as 2.1, 2.2, ...; the files, and
    with them the manifest, only change with the first number.
    """
    if shown is None:
        return []
    expected = json.loads(manifest_path.read_text())["version"]
    same = shown.split(".")[0] == expected.split(".")[0] if major_only else shown == expected
    if same:
        return []
    return [f"version: shows {shown or 'no version'}, the manifest describes {expected}"]


def gallery_problems(manifest_path: Path) -> list[str] | None:
    """Compare the copy in the Croissant gallery with the manifest. ``None``: no copy there."""
    request = urllib.request.Request(GALLERY_URL, headers={"User-Agent": "manifest-check/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            copy = json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    if copy == json.loads(manifest_path.read_text()):
        return []
    return ["metadata.json: not the content of metadata.json in the repository"]


def find_problems(manifest_path: Path, found: dict[str, dict], complete: bool) -> list[str]:
    """Return one line per mismatch. ``complete``: every file of the manifest must be there."""
    problems = []
    for item in json.loads(manifest_path.read_text())["distribution"]:
        if item["@type"] != "cr:FileObject":
            continue
        name = item["name"]
        if name not in found:
            if complete:
                problems.append(f"{name}: missing")
            continue
        actual = found[name]
        size = item.get("contentSize", f"{actual['size']} B")
        if actual["md5"] != item["md5"] or f"{actual['size']} B" != size:
            problems.append(
                f"{name}: not the file described in the manifest (different md5 or size)"
            )
        if actual.get("url", item["contentUrl"]) != item["contentUrl"]:
            problems.append(f"{name}: the manifest links to another file ({item['contentUrl']})")
    if MANIFEST not in found:
        problems.append(f"{MANIFEST}: missing")
    elif found[MANIFEST]["md5"] != md5_of(manifest_path):
        problems.append(f"{MANIFEST}: not the same file as {manifest_path.name} in the repository")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", type=Path, default=ROOT / "docs" / MANIFEST)
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--folder", type=Path, help="local folder with the files")
    where.add_argument("--draft", action="store_true", help="the unpublished DaRUS draft")
    args = parser.parse_args()

    if args.folder:
        if not args.folder.is_dir():
            sys.exit(f"{args.folder} is not a folder")
        places = [(str(args.folder), folder_files(args.folder), False, None)]
    elif args.draft:
        try:
            places = [("DaRUS draft", fetch_darus_files(":draft", api_token()), True, None)]
        except urllib.error.HTTPError as error:
            sys.exit(f"No DaRUS draft found, or the token may not read it ({error})")
    else:
        # Zenodo holds the teaser only, so the big zips are not expected there.
        places = [
            ("DaRUS", fetch_darus_files(), True, (darus_version(), True)),
            ("Zenodo", zenodo_files(), False, (zenodo_version(), False)),
        ]

    failed = False
    for place, found, complete, version in places:
        problems = find_problems(args.manifest, found, complete)
        if version:
            problems += version_problems(args.manifest, *version)
        print(f"{place}: {'PROBLEMS' if problems else 'OK'}")
        for problem in problems:
            print(f"  ! {problem}")
        failed |= bool(problems)
    if not args.folder and not args.draft:
        problems = gallery_problems(args.manifest)
        if problems is not None:  # None: the dataset is not in the gallery
            print(f"Croissant gallery: {'PROBLEMS' if problems else 'OK'}")
            for problem in problems:
                print(f"  ! {problem}")
            failed |= bool(problems)
    sys.exit(failed)


if __name__ == "__main__":
    main()
