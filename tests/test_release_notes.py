"""Tests for publish/release_notes.py, which writes the notes of a GitHub release page."""

import importlib.util
import re
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "release_notes", _REPO / "publish" / "release_notes.py"
)
release_notes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release_notes)

CHANGELOG = """# Changelog

## [1.2.0] - 2026-01-02

### Added
- A first item that is wrapped
  over two lines.
- A second item.

## [1.1.0] - 2026-01-01

### Fixed
- An older item.

[1.2.0]: https://example.org/compare/1.1.0...1.2.0
"""


def test_notes_are_the_section_of_that_version():
    notes = release_notes.release_notes("1.2.0", CHANGELOG)
    assert notes.startswith("### Added\n- A first item that is wrapped over two lines.\n- A second")
    assert "older item" not in notes
    assert f"pip install {release_notes.PACKAGE}==1.2.0" in notes
    assert notes.rstrip().endswith("https://example.org/compare/1.1.0...1.2.0")


def test_last_section_stops_before_the_link_list():
    notes = release_notes.release_notes("1.1.0", CHANGELOG)
    assert notes.startswith("### Fixed\n- An older item.\n\nInstall with")
    assert "example.org" not in notes


def test_unknown_version_stops():
    with pytest.raises(SystemExit):
        release_notes.release_notes("9.9.9", CHANGELOG)


def test_every_version_in_the_changelog_gives_notes():
    changelog = (_REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    versions = re.findall(r"^## \[(\d+\.\d+\.\d+)\]", changelog, re.M)
    assert versions
    for version in versions:
        assert release_notes.release_notes(version, changelog).strip()
