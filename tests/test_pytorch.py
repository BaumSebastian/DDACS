"""Tests for `ddacs.pytorch.DDACSDataset`."""

from __future__ import annotations

import zipfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader  # noqa: E402

from ddacs.pytorch import DDACSDataset  # noqa: E402


class TestBasicIteration:
    def test_field_specs_resolved(self, synthetic_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        assert ds._field_specs == {
            "forming": ("OP10/blank/node_displacement", 2),
            "springback": ("OP10/blank/node_displacement", 3),
        }

    def test_sim_ids_loaded_from_csv(self, synthetic_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        assert ds._sim_ids == [1, 2, 3]

    def test_h5_index_built(self, synthetic_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        assert set(ds._h5_index.keys()) == {1, 2, 3}

    def test_iterates_one_record_per_sim(self, synthetic_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        records = list(ds)
        assert len(records) == 3
        for rec in records:
            assert set(rec.keys()) == {"forming", "springback"}
            assert rec["forming"].shape == (5, 3)
            assert rec["springback"].shape == (5, 3)

    def test_invalid_view_raises(self, synthetic_data_dir):
        with pytest.raises(ValueError):
            DDACSDataset(view="nonexistent", data_dir=str(synthetic_data_dir))


class TestDatasetKwarg:
    """Cover the `dataset=` entry point: add_view -> DDACSDataset(dataset=ds)."""

    def test_custom_view_via_dataset_kwarg(self, synthetic_data_dir):
        import ddacs

        ds = ddacs.load(data_dir=str(synthetic_data_dir))
        ddacs.add_view(
            ds,
            "trajectory-only",
            fields={"trajectory": ("op10_blank_node_displacement", None)},
        )

        # Without `dataset=`, the constructor reloads the on-disk manifest and
        # the custom view is invisible.
        with pytest.raises(ValueError):
            DDACSDataset(
                view="trajectory-only",
                data_dir=str(synthetic_data_dir),
            )

        # With `dataset=`, the mutation carries through and iteration works.
        ds_iter = DDACSDataset(
            view="trajectory-only",
            data_dir=str(synthetic_data_dir),
            dataset=ds,
        )
        records = list(ds_iter)
        assert len(records) >= 1
        for rec in records:
            assert "trajectory" in rec
            assert rec["trajectory"].ndim == 3  # (timesteps, n_nodes, 3)


class TestFilters:
    def test_sim_ids_allowlist(self, synthetic_data_dir):
        ds = DDACSDataset(
            view="springback-minimal",
            data_dir=str(synthetic_data_dir),
            sim_ids=[1, 3],
        )
        assert ds._sim_ids == [1, 3]
        assert len(list(ds)) == 2

    def test_where_predicate(self, synthetic_data_dir):
        # All synthetic rows have geometry=rectangular, so both filters
        # produce the expected counts.
        kept = DDACSDataset(
            view="springback-minimal",
            data_dir=str(synthetic_data_dir),
            where=lambda row: row["geometry"] == "rectangular",
        )
        assert kept._sim_ids == [1, 2, 3]

        dropped = DDACSDataset(
            view="springback-minimal",
            data_dir=str(synthetic_data_dir),
            where=lambda row: row["geometry"] == "concave",
        )
        assert dropped._sim_ids == []


class TestDataLoader:
    def test_batch_size_two(self, synthetic_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        loader = DataLoader(ds, batch_size=2, num_workers=0)
        batches = list(loader)
        # 3 records, batch_size=2 -> [2, 1]
        assert [tuple(b["forming"].shape) for b in batches] == [
            (2, 5, 3),
            (1, 5, 3),
        ]

    def test_num_workers_sharding_no_duplicates(self, synthetic_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        loader = DataLoader(ds, batch_size=1, num_workers=3)
        seen = set()
        for batch in loader:
            arr = batch["forming"].numpy()
            # Each batch carries one record; use the first element as a fingerprint.
            seen.add(float(arr[0, 0, 0]))
        assert len(seen) == 3, "expected exactly one record per sim_id, no duplicates"


class TestShuffle:
    def test_seeded_shuffle_is_reproducible(self, synthetic_data_dir):
        a = DDACSDataset(
            view="springback-minimal",
            data_dir=str(synthetic_data_dir),
            shuffle=True,
            seed=42,
        )
        b = DDACSDataset(
            view="springback-minimal",
            data_dir=str(synthetic_data_dir),
            shuffle=True,
            seed=42,
        )
        # Same seed + same epoch -> same shard order
        order_a = [rec["forming"][0, 0].item() for rec in a]
        order_b = [rec["forming"][0, 0].item() for rec in b]
        assert order_a == order_b

    def test_set_epoch_changes_order(self, synthetic_data_dir):
        ds = DDACSDataset(
            view="springback-minimal",
            data_dir=str(synthetic_data_dir),
            shuffle=True,
            seed=42,
        )
        ds.set_epoch(0)
        epoch0 = [rec["forming"][0, 0].item() for rec in ds]
        ds.set_epoch(1)
        epoch1 = [rec["forming"][0, 0].item() for rec in ds]
        # Either order may match by chance, but they should differ for at
        # least one of the synthetic ids (with seed=42 across 3 records).
        assert epoch0 != epoch1


class TestSharding:
    """Worker x DDP-rank partitioning, simulated without a process group."""

    @staticmethod
    def _fingerprints(ds):
        return {float(rec["forming"][0, 0]) for rec in ds}

    def test_shard_position_combines_worker_and_rank(self, synthetic_data_dir, monkeypatch):
        import ddacs.pytorch as mod

        class Worker:
            id, num_workers = 1, 3

        monkeypatch.setattr(mod, "get_worker_info", lambda: Worker())
        monkeypatch.setattr(DDACSDataset, "_ddp_info", staticmethod(lambda: (2, 4)))
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        assert ds._shard_position() == (2 * 3 + 1, 4 * 3)

    def test_ddp_ranks_partition_sims_exactly(self, synthetic_data_dir, monkeypatch):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir))
        monkeypatch.setattr(DDACSDataset, "_ddp_info", staticmethod(lambda: (0, 1)))
        everything = self._fingerprints(ds)
        assert len(everything) == 3

        shards = []
        for rank in range(2):
            monkeypatch.setattr(DDACSDataset, "_ddp_info", staticmethod(lambda r=rank: (r, 2)))
            shards.append(self._fingerprints(ds))
        assert shards[0] and shards[1], "every rank gets work"
        assert shards[0].isdisjoint(shards[1]), "no record is served twice"
        assert shards[0] | shards[1] == everything, "no record is dropped"

    def test_shuffle_is_deterministic_per_epoch(self, synthetic_data_dir):
        ds = DDACSDataset(
            view="springback-minimal", data_dir=str(synthetic_data_dir), shuffle=True, seed=7
        )
        ds.set_epoch(0)
        first = [float(rec["forming"][0, 0]) for rec in ds]
        ds.set_epoch(0)
        assert [float(rec["forming"][0, 0]) for rec in ds] == first
        assert set(first) == self._fingerprints(ds)


class TestLooseLayout:
    """Loose `<sim_id>.h5` files: an extracted download or a processed layer."""

    @pytest.fixture
    def loose_data_dir(self, synthetic_data_dir, tmp_path):
        """The synthetic dataset as `ddacs download --extract --remove-zip` leaves it."""
        out = tmp_path / "ddacs_loose"
        (out / "h5").mkdir(parents=True)
        for name in ("process_parameters.csv", "metadata.json"):
            (out / name).write_bytes((synthetic_data_dir / name).read_bytes())
        for zp in sorted((synthetic_data_dir / "h5").glob("*.zip")):
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(out / "h5")
        return out

    @staticmethod
    def _assert_same_records(got, expected):
        assert len(got) == len(expected)
        for a, b in zip(got, expected, strict=True):
            assert a.keys() == b.keys()
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_index_points_at_loose_files(self, loose_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(loose_data_dir))
        assert set(ds._h5_index) == {1, 2, 3}
        assert all(path.endswith(".h5") for path in ds._h5_index.values())

    def test_records_match_zip_layout(self, loose_data_dir, synthetic_data_dir):
        loose = list(DDACSDataset(view="springback-minimal", data_dir=str(loose_data_dir)))
        zipped = list(DDACSDataset(view="springback-minimal", data_dir=str(synthetic_data_dir)))
        assert len(loose) == 3
        self._assert_same_records(loose, zipped)

    def test_loose_wins_over_zip(self, loose_data_dir, synthetic_data_dir):
        for zp in (synthetic_data_dir / "h5").glob("*.zip"):
            (loose_data_dir / "h5" / zp.name).write_bytes(zp.read_bytes())
        ds = DDACSDataset(view="springback-minimal", data_dir=str(loose_data_dir))
        assert set(ds._h5_index) == {1, 2, 3}
        for sim_id, path in ds._h5_index.items():
            assert path.endswith(
                f"{sim_id}.h5"
            ), f"sim {sim_id} resolved to {path!r}; loose layout should win"
        assert len(list(ds)) == 3

    def test_processed_style_layout(self, synthetic_data_dir, tmp_path):
        """Zero-padded files directly in data_dir, manifest elsewhere, no CSV."""
        manifest = tmp_path / "manifest" / "metadata.json"
        manifest.parent.mkdir()
        manifest.write_bytes((synthetic_data_dir / "metadata.json").read_bytes())
        data_dir = tmp_path / "processed"
        data_dir.mkdir()
        for sid in (1, 2, 3):
            with zipfile.ZipFile(synthetic_data_dir / "h5" / f"{sid}.zip") as zf:
                (data_dir / f"{sid:04d}.h5").write_bytes(zf.read(f"{sid}.h5"))

        ds = DDACSDataset(
            view="springback-minimal",
            source=str(manifest),
            data_dir=str(data_dir),
            sim_ids=[3, 1],
        )
        assert ds._sim_ids == [3, 1]
        zipped = list(
            DDACSDataset(
                view="springback-minimal", data_dir=str(synthetic_data_dir), sim_ids=[1, 3]
            )
        )
        self._assert_same_records(list(ds), zipped[::-1])

    def test_num_workers_sharding_no_duplicates(self, loose_data_dir):
        ds = DDACSDataset(view="springback-minimal", data_dir=str(loose_data_dir))
        loader = DataLoader(ds, batch_size=1, num_workers=3)
        fingerprints = [float(batch["forming"].numpy()[0, 0, 0]) for batch in loader]
        assert len(fingerprints) == 3, "expected exactly one record per sim_id"
        assert len(set(fingerprints)) == 3, "no record is served twice"
