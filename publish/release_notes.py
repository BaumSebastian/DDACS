"""Print the GitHub release notes of one version: its section of CHANGELOG.md.

    python publish/release_notes.py 3.3.0 > release_notes.md

The `github-release` job in .github/workflows/publish.yml uses it to create a release
page for every minor and major version (tags X.Y.0).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PACKAGE = "ddacs"
CHANGELOG = Path(__file__).resolve().parent.parent / "CHANGELOG.md"


def _unwrap(text: str) -> str:
    """Join wrapped lines, because GitHub keeps every line break of the release notes."""
    lines: list[str] = []
    fenced = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            fenced = not fenced
        starts_block = not stripped or re.match(r"#|[-*] |\d+\. |\||>|```", stripped)
        after_block = (
            not lines or not lines[-1].strip() or lines[-1].lstrip().startswith(("#", "|", "```"))
        )
        if fenced or starts_block or after_block:
            lines.append(line.rstrip())
        else:
            lines[-1] += " " + stripped
    return "\n".join(lines)


def release_notes(version: str, changelog: str) -> str:
    """The changelog section of ``version``, the install line and the link to all changes."""
    section = re.search(
        rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|^\[[^\]\n]+\]: |\Z)",
        changelog,
        re.M | re.S,
    )
    if not section or not section.group(1).strip():
        raise SystemExit(f"CHANGELOG.md has no entry for version {version}.")
    notes = _unwrap(section.group(1).strip())
    notes += f"\n\nInstall with `pip install {PACKAGE}=={version}`."
    link = re.search(rf"^\[{re.escape(version)}\]: (\S+)", changelog, re.M)
    if link:
        notes += f" All changes: {link.group(1)}"
    return notes + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: release_notes.py VERSION")
    print(release_notes(sys.argv[1], CHANGELOG.read_text(encoding="utf-8")), end="")
