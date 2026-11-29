"""Byte identity must survive metadata collisions on mutable local files."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core.dataset_profiles import get_dataset_dir
from core.file_integrity import compute_file_sha256
from filters.breakout_quality import dataset_store, source_inventory


class SourceContentIdentityTests(unittest.TestCase):
    @staticmethod
    def _source(root: Path) -> Path:
        directory = Path(get_dataset_dir(str(root), "reduced"))
        directory.mkdir(parents=True)
        path = directory / "2330.csv"
        path.write_bytes(
            b"Time,Open,High,Low,Close,Volume\n"
            b"2021-01-04,100,100,100,100,10000\n"
        )
        return path

    @staticmethod
    def _rewrite_same_metadata(path: Path) -> None:
        before = path.stat()
        old = path.read_bytes()
        changed = old.replace(b"100,100,100,100", b"120,120,120,120")
        if changed == old:
            raise AssertionError("fixture did not change")
        path.write_bytes(changed)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

    def test_dataset_hash_rechecks_bytes_when_revision_hint_collides(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "array.npy"
            path.write_bytes(b"abcd")
            records = {"array": {"sha256": compute_file_sha256(path)}}
            with patch.object(dataset_store, "file_change_signature", return_value=("collision",)):
                self.assertEqual(dataset_store.dataset_artifact_content_reasons({"array": path}, records), [])
                path.write_bytes(b"efgh")
                reasons = dataset_store.dataset_artifact_content_reasons({"array": path}, records)
            self.assertTrue(any("SHA256 mismatch" in reason for reason in reasons), reasons)

    def test_published_price_rejects_same_metadata_source_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            revision = source_inventory._price_file_revision(root, "reduced")
            with patch.object(source_inventory, "_price_file_revision", return_value=revision):
                source_inventory.build_source_data_inventory(root, "reduced", publish_price_manifest=True)
                original = source_inventory.read_published_price_inventory(root, "reduced")
                self.assertIsNotNone(original)
                self._rewrite_same_metadata(source)
                with self.assertRaises(ValueError):
                    source_inventory.read_published_price_inventory(root, "reduced")

    def test_price_read_scope_rechecks_bytes_before_return(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self._source(root)
            revision = source_inventory._price_file_revision(root, "reduced")
            with patch.object(source_inventory, "_price_file_revision", return_value=revision):
                source_inventory.build_source_data_inventory(root, "reduced", publish_price_manifest=True)
                with self.assertRaises(ValueError):
                    with source_inventory.source_data_inventory_read_scope():
                        self.assertIsNotNone(source_inventory.read_published_price_inventory(root, "reduced"))
                        self._rewrite_same_metadata(source)

    def test_published_price_read_keeps_existing_identity_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._source(root)
            source_inventory.build_source_data_inventory(root, "reduced", publish_price_manifest=True)
            original = source_inventory.read_published_price_inventory(root, "reduced")
            before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            for _ in range(3):
                self.assertEqual(source_inventory.read_published_price_inventory(root, "reduced"), original)
            self.assertEqual(before, {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()})

    def test_read_does_not_recreate_missing_content_witness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._source(root)
            inventory = source_inventory.build_source_data_inventory(root, "reduced", publish_price_manifest=True)
            witness = (root / "outputs/filters/breakout_quality/source_integrity/reduced"
                       / (inventory["csv_inventory_sha256"] + ".json"))
            witness.unlink()
            with self.assertRaises(ValueError):
                source_inventory.read_published_price_inventory(root, "reduced")
            self.assertFalse(witness.exists())

    def test_upstream_content_and_linked_manifest_change_invalidate(self):
        from core import file_integrity
        from filters.breakout_quality import artifact_dependency_registry as owner
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "continuous_targets/derived" / owner.TARGET_MANIFEST_FILENAME
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps({"source_target": {"target_id": "aa"}}))
            linked = root / "continuous_targets/aa" / owner.TARGET_MANIFEST_FILENAME
            linked.parent.mkdir()
            linked.write_text('{"value":1}')
            array = root / "array.npy"
            array.write_bytes(b"abcd")
            with patch.object(owner, "_model_upstream_publication_paths", return_value=(target, array)), \
                 patch.object(owner, "file_change_signature", return_value=("collision",), create=True), \
                 patch.object(file_integrity, "file_change_signature",
                              side_effect=lambda p: ("collision",) if Path(p).is_file() else ("missing",)):
                kwargs = dict(filter_id="fixture", model_architecture="fixture", experiment_profile="fixture")
                first = owner.model_upstream_publication_signature(root, **kwargs)
                array.write_bytes(b"efgh")
                second = owner.model_upstream_publication_signature(root, **kwargs)
                self.assertNotEqual(first, second)
                linked.write_text('{"value":2}')
                third = owner.model_upstream_publication_signature(root, **kwargs)
                self.assertNotEqual(second, third)
                target.write_text(json.dumps({"source_target": {"target_id": "bb"}}))
                fourth = owner.model_upstream_publication_signature(root, **kwargs)
                self.assertNotEqual(third, fourth)
                self.assertEqual(fourth[-1], ("missing",))

    def test_warm_dataset_payload_rejects_collision_corruption(self):
        from core import file_integrity
        from filters.breakout_quality import workflow_io
        from tools.validate.test_research_input_reuse import make_dataset
        with tempfile.TemporaryDirectory() as tmp:
            paths, _ = make_dataset(Path(tmp))
            workflow_io._load_validated_dataset_payload.cache_clear()
            self.addCleanup(workflow_io._load_validated_dataset_payload.cache_clear)
            with patch.object(workflow_io, "dataset_paths", return_value=paths), \
                 patch.object(workflow_io, "file_change_signature", return_value=("collision",), create=True), \
                 patch.object(file_integrity, "file_change_signature", return_value=("collision",)):
                data = workflow_io.load_validated_dataset_bundle("fixture")
                del data
                before = paths.feature_bank.stat()
                with paths.feature_bank.open("r+b") as stream:
                    stream.seek(-4, os.SEEK_END)
                    stream.write(b"xxxx")
                os.utime(paths.feature_bank, ns=(before.st_atime_ns, before.st_mtime_ns))
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    workflow_io.load_validated_dataset_bundle("fixture")


if __name__ == "__main__":
    unittest.main()
