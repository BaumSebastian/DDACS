"""Tests for `ddacs.load`, `ddacs.add_view` and internal parsers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import ddacs
from ddacs import croissant
from ddacs.croissant import _normalize_field_spec, _slicing_to_jsonpath

# ---------------------------------------------------------------------------
# Pure parsers
# ---------------------------------------------------------------------------


class TestNormalizeFieldSpec:
    def test_bare_string_means_whole_field(self):
        assert _normalize_field_spec("foo") == ("foo", None)

    def test_tuple_explicit_none(self):
        assert _normalize_field_spec(("foo", None)) == ("foo", None)

    def test_tuple_integer(self):
        assert _normalize_field_spec(("foo", 2)) == ("foo", 2)

    def test_tuple_list(self):
        assert _normalize_field_spec(("foo", [1, 2, 3])) == ("foo", [1, 2, 3])

    def test_rejects_wrong_tuple_arity(self):
        with pytest.raises(TypeError):
            _normalize_field_spec(("foo",))

    def test_rejects_non_string_field_id(self):
        with pytest.raises(TypeError):
            _normalize_field_spec((42, 0))


class TestSlicingToJsonPath:
    def test_none_is_no_transform(self):
        assert _slicing_to_jsonpath(None) is None

    def test_integer_single_index(self):
        assert _slicing_to_jsonpath(2) == "$[2]"

    def test_list_multi_index(self):
        assert _slicing_to_jsonpath([2, 3]) == "$[2,3]"

    def test_rejects_bool(self):
        # bool is an int subclass; we don't want True/False to silently work.
        with pytest.raises(TypeError):
            _slicing_to_jsonpath(True)

    def test_rejects_mixed_list(self):
        with pytest.raises(TypeError):
            _slicing_to_jsonpath([1, "x"])


# ---------------------------------------------------------------------------
# `load` over the synthetic dataset
# ---------------------------------------------------------------------------


class TestLoadSynthetic:
    def test_returns_mlc_dataset(self, synthetic_data_dir):
        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        assert type(ds).__module__.startswith("mlcroissant")
        assert ds.metadata.name == "synthetic"

    def test_mapping_picks_up_local_files(self, synthetic_data_dir):
        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        # 3 zips + 1 csv
        assert len(ds.mapping or {}) == 4

    def test_record_sets_parsed(self, synthetic_data_dir):
        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        ids = {rs.id for rs in ds.metadata.record_sets}
        assert ids == {"process-parameters", "field-map", "springback-minimal"}

    def test_file_set_contained_in_parsed(self, synthetic_data_dir):
        """Regression check: `cr:containedIn` alias in the manifest's @context."""
        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        fs = next(n for n in ds.metadata.distribution if type(n).__name__ == "FileSet")
        assert len(fs.contained_in) == 3


# ---------------------------------------------------------------------------
# `add_view`
# ---------------------------------------------------------------------------


class TestAddView:
    def test_adds_record_set_in_place(self, synthetic_data_dir):
        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        before = {rs.id for rs in ds.metadata.record_sets}
        ddacs.add_view(
            ds,
            "my-view",
            fields={
                "forming": ("op10_blank_node_displacement", 2),
                "thickness": "op10_blank_element_shell_thickness",
            },
        )
        after = {rs.id for rs in ds.metadata.record_sets}
        assert after == before | {"my-view"}

    def test_field_specs_round_trip(self, synthetic_data_dir):
        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        ddacs.add_view(
            ds,
            "my-view",
            fields={
                "whole": "op10_blank_node_displacement",
                "one": ("op10_blank_node_displacement", 2),
                "subset": ("op10_blank_node_displacement", [2, 3]),
            },
        )
        rs = next(r for r in ds.metadata.record_sets if r.id == "my-view")
        by_name = {f.name: f for f in rs.fields}

        # "whole" should have no transform
        assert not by_name["whole"].source.transforms

        # "one" should have $[2]
        assert by_name["one"].source.transforms[0].json_path == "$[2]"

        # "subset" should have $[2,3]
        assert by_name["subset"].source.transforms[0].json_path == "$[2,3]"

    def test_returns_dataset_for_chaining(self, synthetic_data_dir):
        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        out = ddacs.add_view(ds, "tmp", fields={"x": "op10_blank_node_displacement"})
        assert out is ds


# ---------------------------------------------------------------------------
# Download links taken from DaRUS
# ---------------------------------------------------------------------------

DARUS_LISTING = {
    "process_parameters.csv": {
        "url": "https://darus.example/2?format=original",
        "md5": "b" * 32,
        "size": 20,
    },
}


class TestLiveLinks:
    @pytest.fixture
    def manifest_path(self, synthetic_data_dir):
        return synthetic_data_dir / "metadata.json"

    @pytest.fixture
    def darus(self, monkeypatch):
        monkeypatch.setattr(croissant, "fetch_darus_files", lambda **kwargs: DARUS_LISTING)

    def test_replaces_link_and_checksum_without_touching_the_input(self, darus, manifest_path):
        manifest = json.loads(manifest_path.read_text())
        before = json.dumps(manifest)
        nodes = {n["name"]: n for n in croissant.with_live_links(manifest)["distribution"]}
        node = nodes["process_parameters.csv"]
        assert node["contentUrl"] == "https://darus.example/2?format=original"
        assert (node["md5"], node["contentSize"]) == ("b" * 32, "20 B")
        assert json.dumps(manifest) == before

    def test_load_from_darus_uses_live_links(self, darus, monkeypatch, manifest_path):
        # A remote manifest with dead links, as shipped with dataset 3.0.
        manifest = json.loads(manifest_path.read_text())
        manifest["distribution"][0]["contentUrl"] = "https://darus.example/dead"
        monkeypatch.setattr(
            croissant, "resolve_source", lambda *a, **k: "https://darus.example/metadata.json"
        )
        monkeypatch.setattr(croissant, "_load_jsonld_dict", lambda source: manifest)
        ds = ddacs.load(data_dir=None)
        urls = {
            n.name: n.content_url for n in ds.metadata.distribution if hasattr(n, "content_url")
        }
        assert urls["process_parameters.csv"] == "https://darus.example/2?format=original"
        view = ddacs.add_view(ds, "v", fields={"f": "op10_blank_node_displacement"})
        assert view is ds

    def test_local_manifest_needs_no_network(self, monkeypatch, synthetic_data_dir):
        monkeypatch.setattr(
            croissant, "fetch_darus_files", lambda **kwargs: pytest.fail("contacted DaRUS")
        )
        ddacs.load(data_dir=str(synthetic_data_dir))


def test_darus_files_links_the_original_csv():
    """DaRUS converts an uploaded csv to .tab; the manifest needs the file as uploaded."""
    csv = {
        "id": 7,
        "filename": "p.tab",
        "originalFileName": "p.csv",
        "md5": "d",
        "filesize": 9,
        "originalFileSize": 5,
    }
    zip_file = {"id": 8, "filename": "a.zip", "md5": "e", "filesize": 3}
    files = croissant.darus_files([{"dataFile": csv}, {"dataFile": zip_file}])
    assert files["p.csv"]["url"].endswith("/datafile/7?format=original")
    assert files["p.csv"]["size"] == 5
    assert files["a.zip"]["url"].endswith("/datafile/8") and files["a.zip"]["size"] == 3


def test_repository_manifest_links_every_file():
    """Croissant tools load the data through these links, so each file needs a real one."""
    path = Path(__file__).resolve().parents[1] / "docs" / "metadata.json"
    nodes = [
        n for n in json.loads(path.read_text())["distribution"] if n["@type"] == "cr:FileObject"
    ]
    urls = [n["contentUrl"] for n in nodes]
    assert len(urls) == len(set(urls)) == 22
    prefix = "https://darus.uni-stuttgart.de/api/access/datafile/"
    assert all(url.removeprefix(prefix).split("?")[0].isdigit() for url in urls)
