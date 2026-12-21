"""Croissant manifest access via ``mlcroissant``.

Single source of truth for field/column descriptions, dataset name, etc. —
nothing is duplicated in the Python package.
"""

from __future__ import annotations

import copy
import json
import urllib.request
from pathlib import Path
from typing import Any

import mlcroissant as mlc

from .spec import DDACS_SPEC, DatasetSpec

DEFAULT_DATA_DIR = DDACS_SPEC.default_data_dir
# Manifest conventions shared by all sibling datasets (see spec.py).
FIELD_MAP_RECORD_SET = DDACS_SPEC.field_map_record_set
DEFAULT_FIELD_DATA_TYPE = DDACS_SPEC.default_field_data_type

# A field-spec value in `add_view(fields=...)`. See `add_view` docstring.
FieldSpec = str | tuple
TimestepSpec = None | int | list

_metadata_url_cache: dict[str, str] = {}


def metadata_url(spec: DatasetSpec = DDACS_SPEC) -> str:
    """Return the DaRUS download URL for the published ``metadata.json``.

    DaRUS assigns no per-file persistent ids (the by-name access form does
    not exist on that server), so the numeric file id is resolved once via
    the dataset API and cached for the process lifetime.
    """
    if spec.dataset_doi not in _metadata_url_cache:
        api = (
            f"{spec.darus_base_url}/api/datasets/:persistentId/versions/:latest"
            f"?persistentId={spec.dataset_doi}"
        )
        with urllib.request.urlopen(api) as r:
            files = json.load(r)["data"].get("files", [])
        for f in files:
            if f["dataFile"]["filename"] == spec.metadata_file:
                _metadata_url_cache[spec.dataset_doi] = (
                    f"{spec.darus_base_url}/api/access/datafile/{f['dataFile']['id']}"
                )
                break
        else:
            raise FileNotFoundError(
                f"{spec.metadata_file} not found in the published dataset {spec.dataset_doi}"
            )
    return _metadata_url_cache[spec.dataset_doi]


def darus_files(
    entries: list[dict[str, Any]], spec: DatasetSpec = DDACS_SPEC
) -> dict[str, dict[str, Any]]:
    """Map file name to download url, md5 and size for the ``files`` of a DaRUS version.

    The url uses the numeric file id, the only download form DaRUS serves.
    """
    files = {}
    for entry in entries:
        data = entry["dataFile"]
        name = data["filename"]
        url = f"{spec.darus_base_url}/api/access/datafile/{data['id']}"
        if data.get("originalFileName"):  # DaRUS lists an ingested csv as .tab
            name = data["originalFileName"]
            url += "?format=original"
        size = data.get("originalFileSize") or data["filesize"]
        files[name] = {"url": url, "md5": data["md5"], "size": size}
    return files


def fetch_darus_files(
    version: str = ":latest-published",
    token: str | None = None,
    spec: DatasetSpec = DDACS_SPEC,
) -> dict[str, dict[str, Any]]:
    """:func:`darus_files` of one dataset version, e.g. ``"3.0"`` or ``":draft"`` (needs a token)."""
    api = (
        f"{spec.darus_base_url}/api/datasets/:persistentId/versions/{version}"
        f"?persistentId={spec.dataset_doi}"
    )
    request = urllib.request.Request(api, headers={"X-Dataverse-key": token} if token else {})
    with urllib.request.urlopen(request, timeout=60) as response:
        return darus_files(json.load(response)["data"]["files"], spec)


def with_live_links(manifest: dict[str, Any], spec: DatasetSpec = DDACS_SPEC) -> dict[str, Any]:
    """Return a copy of ``manifest`` with the current DaRUS download links.

    Takes link, checksum and size of every file from the latest published version.
    The manifest published with dataset 3.0 needs this: its links have a form that
    DaRUS does not serve.
    """
    manifest = copy.deepcopy(manifest)
    files = fetch_darus_files(spec=spec)
    for node in manifest["distribution"]:
        live = files.get(node.get("name"))
        if node.get("@type") == "cr:FileObject" and live:
            node.update(contentUrl=live["url"], md5=live["md5"], contentSize=f"{live['size']} B")
    return manifest


def __getattr__(name: str):
    # Lazy module attribute (PEP 562): METADATA_URL kept for backward
    # compatibility, now resolving a URL that actually works on DaRUS.
    if name == "METADATA_URL":
        return metadata_url()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_source(
    source: str | Path | None = None,
    data_dir: str | Path | None = None,
    spec: DatasetSpec = DDACS_SPEC,
) -> str:
    """Return the source string (path or URL) that :func:`load` would use.

    Resolution order:
        1. ``source`` if given (local path or HTTP(S) URL).
        2. ``<data_dir>/metadata.json`` if it exists locally.
        3. The permanent DaRUS URL :data:`METADATA_URL`.
    """
    if source is not None:
        return str(source)
    if data_dir is not None:
        local = Path(data_dir) / spec.metadata_file
        if local.is_file():
            return str(local)
    return metadata_url(spec)


def _build_mapping(jsonld: str | dict[str, Any], data_dir: str | Path) -> dict[str, str] | None:
    """Map each ``FileObject`` UUID to a local file inside ``data_dir``.

    `mlcroissant` accepts a ``mapping`` dict at :class:`mlc.Dataset` construction
    time and uses the listed local paths instead of refetching via the
    manifest's ``contentUrl``. We populate it from whatever files the user has
    already downloaded under ``data_dir`` (typically via ``ddacs download``).

    Returns ``None`` if ``data_dir`` doesn't exist on disk so the caller can
    skip the ``mapping`` argument entirely and let `mlcroissant` fall back to
    its own cache.
    """
    root = Path(data_dir).expanduser()
    if not root.is_dir():
        return None
    # Discover candidate local files once. Keep the first match per filename
    # to avoid ambiguity if a user has multiple copies under data_dir.
    candidates: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.name not in candidates:
            candidates[path.name] = path

    # Walk the manifest once to find FileObject UUIDs and match by filename.
    # The manifest is parsed twice (here and inside mlc.Dataset) — cheap, and
    # avoids leaking mlcroissant internals into the caller.
    probe = mlc.Dataset(jsonld=jsonld)
    mapping: dict[str, str] = {}
    for node in probe.metadata.distribution:
        if not isinstance(node, mlc.FileObject):
            continue
        local = candidates.get(node.name)
        if local is not None:
            mapping[node.uuid] = str(local)
    return mapping or None


def load(
    source: str | Path | None = None,
    data_dir: str | Path | None = DEFAULT_DATA_DIR,
    spec: DatasetSpec = DDACS_SPEC,
) -> mlc.Dataset:
    """Return an :class:`mlcroissant.Dataset` for the DDACS manifest.

    Local-first, URL-fallback resolution — see :func:`resolve_source`. When
    ``data_dir`` points at a directory that contains files referenced by the
    manifest (e.g. zips written by ``ddacs download``), `mlcroissant` is told
    to use those local copies instead of refetching from DaRUS.

    Pass ``data_dir=None`` to opt out of local-file discovery and force
    `mlcroissant` to download via its own cache. A manifest fetched from DaRUS
    gets its download links from :func:`with_live_links`.
    """
    jsonld: str | dict[str, Any] = resolve_source(source, data_dir, spec=spec)
    if source is None and jsonld.startswith(("http://", "https://")):
        jsonld = with_live_links(_load_jsonld_dict(jsonld), spec=spec)
    mapping = _build_mapping(jsonld, data_dir) if data_dir is not None else None
    return mlc.Dataset(jsonld=jsonld, mapping=mapping)


def _record_set(dataset: mlc.Dataset, rs_id: str):
    for rs in dataset.metadata.record_sets:
        if rs.id == rs_id:
            return rs
    return None


def process_parameters_descriptions(dataset: mlc.Dataset) -> dict[str, str]:
    """Map each process_parameters column to its human-readable description.

    Pulled directly from the ``process-parameters`` RecordSet in the manifest.
    """
    rs = _record_set(dataset, "process-parameters")
    if rs is None:
        return {}
    return {f.name: (f.description or "") for f in rs.fields}


def field_map(dataset: mlc.Dataset) -> dict[str, Any]:
    """Map each HDF5 field name in the field-map RecordSet to its mlc Field."""
    rs = _record_set(dataset, FIELD_MAP_RECORD_SET)
    if rs is None:
        return {}
    return {f.name: f for f in rs.fields}


def dataset_name(dataset: mlc.Dataset) -> str:
    return dataset.metadata.name or ""


# ---------------------------------------------------------------------------
# add_view — extend a loaded dataset with a custom RecordSet
# ---------------------------------------------------------------------------


def _load_jsonld_dict(source: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Return the manifest's JSON-LD as a plain dict.

    Accepts a path, URL, or an already-parsed dict. The dict case is used
    by :func:`add_view` to accumulate multiple calls on the same dataset
    (each call writes the mutated dict back to ``ds.jsonld``); we deep-copy
    so the caller's later mutations do not leak back into the cached state.

    We don't go through ``ds.metadata.to_json()`` because that round-trip
    drops the original ``value`` payload on some fields and the rebuilt
    dataset fails validation.
    """
    if isinstance(source, dict):
        return copy.deepcopy(source)
    if str(source).startswith(("http://", "https://")):
        with urllib.request.urlopen(str(source)) as r:
            return json.load(r)
    with open(source) as f:
        return json.load(f)


def _slicing_to_jsonpath(slicing: TimestepSpec) -> str | None:
    """Convert a timestep spec to a JSONPath transform expression.

    ``None`` -> ``None`` (no transform, whole field is read).
    ``int``  -> ``$[N]``.
    ``list`` -> ``$[a,b,c,...]``.
    """
    if slicing is None:
        return None
    if isinstance(slicing, bool):
        # bool is a subclass of int — reject explicitly so True/False don't
        # silently become "$[1]" / "$[0]".
        raise TypeError("timestep slicing must be None, int, or list[int]")
    if isinstance(slicing, int):
        return f"$[{slicing}]"
    if isinstance(slicing, list):
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in slicing):
            raise TypeError("timestep slicing list must contain only ints")
        return "$[" + ",".join(str(i) for i in slicing) + "]"
    raise TypeError(f"unsupported timestep slicing: {slicing!r}")


def _normalize_field_spec(spec: FieldSpec) -> tuple[str, TimestepSpec]:
    """Return ``(field_id, slicing)`` from one entry of the ``fields`` dict.

    Bare string -> whole field.
    ``(field_id, None | int | list[int])`` -> explicit slicing.
    """
    if isinstance(spec, str):
        return spec, None
    if isinstance(spec, tuple) and len(spec) == 2:
        field_id, slicing = spec
        if not isinstance(field_id, str):
            raise TypeError(f"field_id must be a string, got {field_id!r}")
        return field_id, slicing
    raise TypeError(f"fields value must be a string or (field_id, slicing) tuple, got {spec!r}")


def _resolve_field_id(field_id: str) -> str:
    """Return a fully qualified ``<record_set>/<field>`` id.

    Bare ids ("op10_blank_node_displacement") are assumed to live under
    ``field-map`` for backward compatibility. Already-qualified ids
    ("process-parameters/sheet_metal_thickness") are returned unchanged.
    """
    if "/" in field_id:
        return field_id
    return f"{FIELD_MAP_RECORD_SET}/{field_id}"


def _lookup_data_type(jsonld: dict[str, Any], qualified_id: str) -> str:
    """Return the source field's `dataType`, searching across all RecordSets."""
    rs_id, _, field_name = qualified_id.partition("/")
    for rs in jsonld.get("recordSet", []):
        if rs.get("@id") != rs_id:
            continue
        for f in rs.get("field", []):
            if f.get("name") == field_name:
                dt = f.get("dataType")
                if isinstance(dt, list):
                    return dt[0]
                return dt or DEFAULT_FIELD_DATA_TYPE
    return DEFAULT_FIELD_DATA_TYPE


def _build_record_set(
    jsonld: dict[str, Any], name: str, fields: dict[str, FieldSpec]
) -> dict[str, Any]:
    """Build the JSON-LD fragment for a new RecordSet (mixed sources allowed)."""
    field_entries: list[dict[str, Any]] = []
    field_map_prefix = f"{FIELD_MAP_RECORD_SET}/"
    has_field_map = False
    has_process_params = False
    first_field_map_entry: dict[str, Any] | None = None

    for alias, spec in fields.items():
        field_id, slicing = _normalize_field_spec(spec)
        qualified = _resolve_field_id(field_id)
        is_field_map = qualified.startswith(field_map_prefix)
        is_process_params = qualified.startswith("process-parameters/")
        if slicing is not None and not is_field_map:
            raise ValueError(
                f"timestep slicing is only supported on {FIELD_MAP_RECORD_SET!r} "
                f"sources; field {alias!r} -> {field_id!r}"
            )
        source: dict[str, Any] = {"field": {"@id": qualified}}
        jsonpath = _slicing_to_jsonpath(slicing)
        if jsonpath is not None:
            source["transform"] = [{"jsonPath": jsonpath}]
        entry = {
            "@type": "cr:Field",
            "@id": f"{name}/{alias}",
            "name": alias,
            "dataType": _lookup_data_type(jsonld, qualified),
            "source": source,
        }
        field_entries.append(entry)
        if is_field_map:
            has_field_map = True
            if first_field_map_entry is None:
                first_field_map_entry = entry
        if is_process_params:
            has_process_params = True

    # mlcroissant requires an explicit cross-source join when a RecordSet pulls
    # from more than one source. Declare it once on the first field-map field;
    # streaming.iter_view ignores it and joins via the sim_id internally.
    if has_field_map and has_process_params and first_field_map_entry is not None:
        first_field_map_entry["references"] = {"field": {"@id": "process-parameters/index"}}

    return {
        "@type": "cr:RecordSet",
        "@id": name,
        "name": name,
        "field": field_entries,
    }


def add_view(
    ds: mlc.Dataset,
    name: str,
    fields: dict[str, FieldSpec],
) -> mlc.Dataset:
    """Add a custom RecordSet to a loaded dataset and rewire it in place.

    Each ``fields`` entry references a manifest field by name. Bare ids
    resolve to ``field-map`` (the h5 source); qualified ids of the form
    ``"<record-set>/<field>"`` can pull from any other RecordSet, e.g.
    ``"process-parameters/sheet_metal_thickness"``:

    - ``"name": "field_id"``                            — whole field-map field
    - ``"name": ("field_id", None | int | list[int])``   — explicit, with optional timestep slicing
    - ``"name": "process-parameters/<column>"``          — CSV column from the index

    Timestep slicing is only valid on field-map sources. The published
    manifest on DaRUS is untouched — only the in-memory representation
    grows. ``ds`` is mutated in place and returned for optional chaining.
    """
    jsonld = _load_jsonld_dict(ds.jsonld)
    jsonld.setdefault("recordSet", []).append(_build_record_set(jsonld, name, fields))
    rebuilt = mlc.Dataset(jsonld=jsonld, mapping=ds.mapping)
    ds.metadata = rebuilt.metadata
    ds.operations = rebuilt.operations
    # Persist the mutated dict so subsequent add_view calls accumulate
    # instead of clobbering each other.
    ds.jsonld = jsonld
    return ds
