"""Behavioral bundle lifecycle checks using only temporary source snapshots."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
import ast
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from apps import package_zip, run_bundle
from services.research.oracle_build_attestation import ATTESTATION_RELATIVE_PATH, EVIDENCE_DIRECTORY, OracleBuildBlockedError
from tools.local_regression.formal_pipeline import FORMAL_STEP_ORDER


class RunBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="run_bundle_behavior_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.module = self.root / "module.py"
        self.module.write_text("VALUE = 1\n")
        self.package = self.root / "source.zip"
        self.events = []
        self.formal_rc = 0
        self.formal_effect = lambda: None
        self.commit = "a" * 40
        self.candidate = {"source_inventory": {}, "source_digest": "b" * 64,
                          "component_revisions": {"replay": 1}, "equivalence_evidence": {},
                          "evidence_files": {}, "evidence_artifacts": {}}
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        for obj, name, value in ((run_bundle, "REPO_ROOT", self.root), (package_zip, "PROJECT_ROOT", self.root)):
            self.stack.enter_context(patch.object(obj, name, value))
        self.stack.enter_context(patch.object(run_bundle, "_git_head", return_value=self.commit))
        self.stack.enter_context(patch.object(run_bundle, "warn_if_experiment_log_staged"))
        self.stack.enter_context(patch.object(run_bundle, "run_cmd", side_effect=self.command))
        self.stack.enter_context(patch.object(package_zip, "create_package_snapshot", side_effect=self.package_snapshot))
        self.prepare = self.stack.enter_context(patch.object(run_bundle, "prepare_oracle_build_candidate", return_value=self.candidate))
        self.finalize = self.stack.enter_context(patch.object(run_bundle, "finalize_oracle_build_attestation", side_effect=self.certificate))
        self.publish = self.stack.enter_context(patch.object(run_bundle, "publish_oracle_build_attestation", side_effect=lambda *a, **kw: self.events.append("publish")))
        self.inspect = self.stack.enter_context(patch.object(run_bundle, "require_oracle_build_attestation", side_effect=lambda *a: self.events.append("inspect")))
        self.summary = self.stack.enter_context(patch("services.research.target_dl_overview.load_target_dl_overview",
            side_effect=lambda *a, **kw: self.events.append("summary")))

    @contextmanager
    def _formal_evidence_fixture(self, *, preflight_status="FAIL"):
        from tools.local_regression import common, run_all
        output = self.root / "outputs/local_regression"
        stage = output / "_staging" / "fixture"
        stage.mkdir(parents=True, exist_ok=True)
        (stage / "original.log").write_text("original diagnostic evidence\n")
        manifest = {**common.MANIFEST_DEFAULTS, "retention_enabled": False}
        def preflight(directory, **kwargs):
            payload = {"status": preflight_status, "duration_sec": 0,
                       "failed_packages": ["fixture"] if preflight_status == "FAIL" else []}
            common.write_json(directory / "preflight_summary.json", payload)
            common.write_text(directory / "preflight_summary.txt", preflight_status)
            return payload
        with patch.object(run_all, "PROJECT_ROOT", self.root), \
             patch.object(common, "PROJECT_ROOT", self.root), \
             patch.object(common, "OUTPUT_ROOT", output), \
             patch.object(run_all, "create_staging_run_dir", return_value=stage), \
             patch.object(run_all, "load_manifest", return_value=manifest), \
             patch.object(run_all, "resolve_git_commit", return_value=self.commit), \
             patch.object(run_all, "_run_preflight", side_effect=preflight):
            yield run_all, stage

    def test_diagnostic_publication_failures_preserve_original_staging(self):
        for stage_name in ("build_bundle_zip", "archive_bundle_history", "publish_root_bundle_copy"):
            with self.subTest(stage=stage_name), self._formal_evidence_fixture() as (runner, stage):
                stderr = io.StringIO()
                with patch.object(runner, stage_name, side_effect=OSError("publisher unavailable")), \
                     redirect_stderr(stderr), self.assertRaisesRegex(OSError, "publisher unavailable"):
                    runner.main(["run_all.py", "--only", "meta_quality"])
                self.assertEqual((stage / "original.log").read_text(), "original diagnostic evidence\n")
                self.assertEqual(json.loads((stage / "master_summary.json").read_text())["overall_status"], "FAIL")
                self.assertEqual(json.loads((stage / "preflight_summary.json").read_text())["status"], "FAIL")
                self.assertIn(stage.relative_to(self.root).as_posix(), stderr.getvalue())
                self.assertNotIn(str(self.root), stderr.getvalue())

    def test_publication_receipt_rejects_corrupt_copy_and_success_cleans_staging(self):
        with self._formal_evidence_fixture() as (runner, stage):
            def corrupt_copy(_archive):
                destination = self.root / "to_chatgpt_bundle_corrupt.zip"
                destination.write_bytes(b"corrupt copied bundle")
                return destination
            with patch.object(runner, "publish_root_bundle_copy", side_effect=corrupt_copy), \
                 redirect_stderr(io.StringIO()), self.assertRaisesRegex(OSError, "differs"):
                runner.execute_all(selected_steps=["meta_quality"])
            self.assertTrue((stage / "master_summary.json").is_file())
            from core.artifact_lifecycle import MANIFEST_NAME
            self.assertFalse((stage / MANIFEST_NAME).exists(),
                             "Failed publication must not authorize a later cleaner")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(["run_all.py", "--only", "meta_quality"]), 1)
            self.assertFalse(stage.exists())
            published = list(self.root.glob("to_chatgpt_bundle_*.zip"))
            self.assertEqual(len(published), 1)
            with zipfile.ZipFile(published[0]) as archive:
                self.assertEqual(json.loads(archive.read("master_summary.json"))["overall_status"], "FAIL")

    def test_manifest_failure_publication_also_preserves_staging(self):
        with self._formal_evidence_fixture() as (runner, stage):
            with patch.object(runner, "load_manifest", side_effect=ValueError("bad manifest")), \
                 patch.object(runner, "publish_root_bundle_copy", side_effect=OSError("publisher unavailable")), \
                 redirect_stderr(io.StringIO()), self.assertRaisesRegex(OSError, "publisher unavailable"):
                runner.execute_all(selected_steps=["meta_quality"])
            self.assertEqual(json.loads((stage / "manifest_summary.json").read_text())["status"], "FAIL")
            self.assertEqual(json.loads((stage / "master_summary.json").read_text())["bundle_mode"], "manifest_failed")

    def test_invalid_built_zip_cannot_authorize_staging_cleanup(self):
        with self._formal_evidence_fixture() as (runner, stage):
            invalid = stage / "to_chatgpt_bundle.zip"
            invalid.write_bytes(b"not a zip; copying identical bytes is insufficient")
            with patch.object(runner, "build_bundle_zip", return_value=invalid), \
                 redirect_stderr(io.StringIO()), self.assertRaises(zipfile.BadZipFile):
                runner.execute_all(selected_steps=["meta_quality"])
            self.assertTrue((stage / "original.log").is_file())
            self.assertTrue((stage / "master_summary.json").is_file())

    def test_unpublished_failure_is_not_deleted_by_later_age_retention(self):
        from core.output_retention import expired_paths
        with self._formal_evidence_fixture() as (runner, stage):
            os.utime(stage, (0, 0))
            scratch = stage.parent / "validate_runtime" / "synthetic_fixture"
            scratch.mkdir(parents=True)
            os.utime(scratch, (0, 0))
            from tools.local_regression.common import MANIFEST_DEFAULTS
            planned = [p for rule in runner._build_retention_rules(dict(MANIFEST_DEFAULTS))
                       for p in expired_paths(rule)]
            self.assertNotIn(stage, planned)
            self.assertIn(scratch, planned)

    def test_unittest_failure_reaches_published_master_summary(self):
        import pandas as pd
        from tools.local_regression.common import LOCAL_REGRESSION_RUN_DIR_ENV
        from tools.validate.check_result_utils import run_unittest_capability_cases
        from tools.validate.reporting import write_local_regression_summary
        from tools.validate.validator_execution import run_entries
        class Probe(unittest.TestCase):
            def test_mixed(self):
                with self.subTest(part="optional"):
                    self.skipTest("CUDA unavailable")
                with self.subTest(part="required"):
                    self.fail("required invariant failed")
        def validator(_params):
            return run_unittest_capability_cases("fixture", "fixture", [Probe])
        with self._formal_evidence_fixture(preflight_status="PASS") as (runner, stage):
            def run_synthetic_step(**kwargs):
                rows, summaries = run_entries(None, [SimpleNamespace(name="fixture", validator=validator,
                    layer="meta_contract", cost_class="fast")])
                frame = pd.DataFrame(rows)
                with patch.dict(os.environ, {LOCAL_REGRESSION_RUN_DIR_ENV: str(stage)}):
                    write_local_regression_summary(dataset_profile_key="fixture", dataset_source="fixture", data_dir="fixture",
                        csv_path=None, xlsx_path=None, elapsed_time=0, selected_tickers=[], df_results=frame,
                        df_failed=frame[frame.status == "FAIL"], output_dir="fixture", real_data_coverage_ok=True,
                        peak_process_memory_mb=0, synthetic_summaries=summaries)
                return {"returncode": 0, "duration_sec": 0, "timed_out": False}
            with patch.object(runner, "DATASET_REQUIRED_STEPS", set()), \
                 patch.object(runner, "_run_script", side_effect=run_synthetic_step):
                result = runner.execute_all(selected_steps=["consistency"])
            self.assertEqual(result["overall_status"], "FAIL")
            self.assertIn("consistency", result["failed_step_names"])
            self.assertFalse(stage.exists())
            with zipfile.ZipFile(result["bundle"]) as archive:
                master = json.loads(archive.read("master_summary.json"))
                self.assertEqual(master["overall_status"], "FAIL")
                self.assertEqual(master["scripts"][0]["status"], "FAIL")
                self.assertIn("fail_count=1", master["scripts"][0]["failure_reasons"])
                self.assertEqual(json.loads(archive.read("validate_consistency_summary.json"))["fail_count"], 1)

    def package_snapshot(self):
        self.events.append("package")
        with zipfile.ZipFile(self.package, "w") as archive:
            archive.write(self.module, "module.py")
        self.original_zip = self.package.read_bytes()
        return package_zip.freeze_package_snapshot(self.package)

    def command(self, cmd, name, **kwargs):
        if cmd[:2] == ["git", "commit"]:
            self.events.append("commit")
        elif cmd == ["git", "diff", "--cached", "--quiet", "--", *package_zip.PRIVATE_NOTE_PATHS]:
            return SimpleNamespace(returncode=0)
        elif cmd[:3] == ["git", "diff", "--cached"]:
            return SimpleNamespace(returncode=1)
        elif "apps/test_suite.py" in cmd:
            self.events.append("test")
            self.formal_effect()
            summary = {"overall_status": "PASS" if self.formal_rc == 0 else "FAIL",
                       "git_commit": self.commit[:8], "failures": self.formal_rc,
                       "selected_steps": list(FORMAL_STEP_ORDER),
                       "scripts": [{"name": name, "status": "PASS"} for name in FORMAL_STEP_ORDER]}
            with zipfile.ZipFile(self.root / "to_chatgpt_bundle_test.zip", "w") as archive:
                archive.writestr("master_summary.json", json.dumps(summary))
            return SimpleNamespace(returncode=self.formal_rc)
        return SimpleNamespace(returncode=0)

    def certificate(self, root, **kwargs):
        self.events.append("certify")
        self.assertEqual(kwargs["formal_summary"]["git_commit"], self.commit[:8])
        return {"schema": "test-certificate", "evidence_artifacts": dict(self.candidate["evidence_artifacts"])}

    def invoke(self):
        with redirect_stdout(io.StringIO()):
            return run_bundle.main([])

    def test_commit_package_formal_then_finalize_and_readonly_inspection(self):
        self.assertEqual(self.invoke(), 0)
        self.assertEqual(self.events, ["commit", "package", "test", "certify", "publish", "inspect", "summary"])
        self.summary.assert_called_once_with(self.root, refresh=True)
        with zipfile.ZipFile(self.package) as archive:
            self.assertEqual(set(archive.namelist()), {"module.py", ATTESTATION_RELATIVE_PATH})
            self.assertEqual(archive.read("module.py"), self.module.read_bytes())
            certificate = json.loads(archive.read(ATTESTATION_RELATIVE_PATH))
        for name, digest in certificate["evidence_artifacts"].items():
            record = self.candidate["evidence_files"][name]
            self.assertEqual(sha256(Path(record["path"]).read_bytes()).hexdigest(), digest)
        self.assertFalse(list(self.root.glob("*.tar*")))

    def test_personal_notes_are_excluded_before_staging_and_packaging(self):
        self.assertEqual(self.invoke(), 0)
        stage_calls = [call.args[0] for call in run_bundle.run_cmd.call_args_list
                       if call.args[0][:2] == ["git", "add"]]
        self.assertEqual(stage_calls, [["git", *package_zip.stage_project_arguments()]])
        for name in package_zip.PRIVATE_NOTE_PATHS:
            self.assertIn(":(exclude)" + name, stage_calls[0])
            self.assertTrue(package_zip._should_skip(Path(name)))

    def test_preexisting_staged_personal_notes_stop_without_index_mutation(self):
        original = self.command
        def command(cmd, name, **kwargs):
            if cmd[:5] == ["git", "diff", "--cached", "--quiet", "--"]:
                return SimpleNamespace(returncode=1)
            return original(cmd, name, **kwargs)
        run_bundle.run_cmd.side_effect = command
        with self.assertRaisesRegex(SystemExit, "Personal notes are already staged"):
            self.invoke()
        self.assertFalse(self.events)
        self.assertFalse(any(call.args[0][:2] == ["git", "add"] for call in run_bundle.run_cmd.call_args_list))

    def test_formal_failure_retains_commit_and_original_package(self):
        self.formal_rc = 3
        self.assertEqual(self.invoke(), 3)
        self.assertEqual(self.package.read_bytes(), self.original_zip)
        self.assertEqual(self.events, ["commit", "package", "test"])
        self.publish.assert_not_called()
        self.summary.assert_not_called()

    def test_unknown_source_proof_does_not_become_verified_from_formal_pass(self):
        self.prepare.side_effect = OracleBuildBlockedError("review required")
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.package.read_bytes(), self.original_zip)
        self.finalize.assert_not_called()
        self.publish.assert_not_called()
        self.summary.assert_not_called()

    def test_summary_refresh_failure_is_not_reported_as_successful_delivery(self):
        self.summary.side_effect = RuntimeError("Summary verification failed")
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(run_bundle.main([]), 1)
        self.assertIn("[Summary] 更新失敗", output.getvalue())
        self.assertNotIn("IMPLEMENTATION_UNVERIFIED", output.getvalue())
        self.assertNotIn("已更新摘要", output.getvalue())
        self.summary.assert_called_once_with(self.root, refresh=True)

    def test_source_changed_during_formal_rejects_finalization(self):
        self.formal_effect = lambda: self.module.write_text("VALUE = 2\n")
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.package.read_bytes(), self.original_zip)
        self.publish.assert_not_called()

    def test_finalization_does_not_recollect_new_working_tree_files(self):
        self.formal_effect = lambda: (self.root / "late.py").write_text("not part of tested package\n")
        self.assertEqual(self.invoke(), 0)
        with zipfile.ZipFile(self.package) as archive:
            self.assertNotIn("late.py", archive.namelist())

    def test_finalization_preserves_level_nine_compression_for_frozen_members(self):
        content = b"".join(f"# record={index % 193:03d} group={index % 31:02d} value={index % 47:02d}\n".encode()
                           for index in range(20000))
        self.module.write_bytes(content)
        with zipfile.ZipFile(self.package, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            archive.write(self.module, "module.py")
        with zipfile.ZipFile(self.package) as archive:
            compressed_size = archive.getinfo("module.py").compress_size
        default_level = io.BytesIO()
        with zipfile.ZipFile(default_level, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("module.py", content)
        with zipfile.ZipFile(default_level) as archive:
            self.assertGreater(archive.getinfo("module.py").compress_size, compressed_size)
        snapshot = package_zip.freeze_package_snapshot(self.package)
        package_zip.finalize_frozen_package(snapshot, attestation={"evidence_artifacts": {}})
        with zipfile.ZipFile(self.package) as archive:
            self.assertEqual(archive.read("module.py"), content)
            self.assertEqual(archive.getinfo("module.py").compress_size, compressed_size)

    def test_finalization_io_failure_returns_nonzero_without_publishing(self):
        with patch.object(package_zip, "atomic_replace_with_retry", side_effect=OSError("busy")):
            self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.package.read_bytes(), self.original_zip)
        self.publish.assert_not_called()
        self.assertFalse(self.package.with_suffix(".zip.certifying").exists())
        self.assertFalse(self.package.with_suffix(".oracle-evidence.tar.xz.certifying").exists())

    def test_primary_replace_failure_retains_frozen_package_and_local_evidence(self):
        original_replace = package_zip.atomic_replace_with_retry
        def fail_primary(source, destination, **kwargs):
            if Path(destination) == self.package:
                raise OSError("primary package busy")
            return original_replace(source, destination, **kwargs)
        with patch.object(package_zip, "atomic_replace_with_retry", side_effect=fail_primary):
            self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.package.read_bytes(), self.original_zip)
        self.publish.assert_not_called()
        self.assertFalse(list(self.root.glob("*.tar*")))
        for name, record in self.candidate["evidence_files"].items():
            self.assertEqual(sha256(Path(record["path"]).read_bytes()).hexdigest(), record["sha256"])
        self.assertFalse(self.package.with_suffix(".zip.certifying").exists())
        self.assertFalse(self.package.with_suffix(".oracle-evidence.tar.xz.certifying").exists())

    def test_complete_evidence_remains_local_without_inflating_source_package(self):
        name = f"{EVIDENCE_DIRECTORY}/current_parity.json"
        content = b'current\r\n' + bytes(range(256)) * 8192
        path = self.root / name
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        digest = sha256(content).hexdigest()
        self.candidate["evidence_files"][name] = {"path": str(path), "sha256": digest}
        self.candidate["evidence_artifacts"][name] = digest
        self.assertEqual(self.invoke(), 0)
        with zipfile.ZipFile(self.package) as archive:
            self.assertEqual(set(archive.namelist()), {"module.py", ATTESTATION_RELATIVE_PATH})
            self.assertEqual(json.loads(archive.read(ATTESTATION_RELATIVE_PATH))["evidence_artifacts"][name], digest)
        self.assertEqual(path.read_bytes(), content)
        self.assertFalse(list(self.root.glob("*.tar*")))
        self.assertFalse(list(self.root.glob("*.certifying")))

    def test_ambiguous_formal_evidence_is_rejected(self):
        self.formal_effect = lambda: (self.root / "to_chatgpt_bundle_other.zip").write_bytes(b"ambiguous")
        self.assertEqual(self.invoke(), 1)
        self.assertEqual(self.package.read_bytes(), self.original_zip)
        self.publish.assert_not_called()

    def test_tampered_zip_rejected_even_when_source_is_unchanged(self):
        self.formal_effect = lambda: self.package.write_bytes(self.package.read_bytes() + b"changed")
        self.assertEqual(self.invoke(), 1)
        self.publish.assert_not_called()

    def test_package_rejects_accidental_baseline_or_accumulated_formal_evidence(self):
        snapshot = self.package_snapshot()
        for names, message in (([f"{EVIDENCE_DIRECTORY}/baseline_sources_{'a' * 16}.zip"], "external audit"),
                               ([f"{EVIDENCE_DIRECTORY}/formal_bundle_{'a' * 16}.zip",
                                 f"{EVIDENCE_DIRECTORY}/formal_bundle_{'b' * 16}.zip"], "only the current formal")):
            with self.subTest(names=names):
                records = {name: {"path": "not_read", "sha256": "a" * 64} for name in names}
                certificate = {"evidence_artifacts": {name: record["sha256"] for name, record in records.items()}}
                with self.assertRaisesRegex(RuntimeError, message):
                    package_zip.finalize_frozen_package(snapshot, attestation=certificate, evidence_files=records)
                self.assertEqual(self.package.read_bytes(), self.original_zip)

    def formal_child_summary(self, payload, **outcome_overrides):
        from tools.local_regression import run_all
        summary_path = self.root / "child_summary.json"
        summary_path.write_text(json.dumps(payload), encoding="utf-8")
        outcome = {"returncode": 0, "duration_sec": 0.01, "timed_out": False, **outcome_overrides}
        return run_all._build_script_summary(
            run_dir=self.root, name="probe", summary_name=summary_path.name, run_result=outcome,
        )

    def test_formal_pass_label_cannot_hide_failure_evidence(self):
        from tools.local_regression import run_all
        contradictions = (
            ("fail_count", 1), ("failed_count", "1"), ("failure_count", 1),
            ("blocked_count", 1), ("fail_count", -1), ("fail_count", 0.5),
            ("fail_count", "unknown"), ("fail_count", True),
            ("failures", ["assertion failed"]), ("failures", "assertion failed"),
            ("failures", 1), ("failed_steps", ["replay"]),
            ("failed_packages", ["numpy"]), ("blocked", ["missing evidence"]),
            ("error_type", "RuntimeError"), ("error_message", "failed replay"),
            ("runtime_error", "failed replay"), ("summary_write_error", "disk full"),
        )
        for key, value in contradictions:
            with self.subTest(key=key, value=value):
                payload = {"status": "PASS", key: value}
                result = self.formal_child_summary(payload)
                self.assertEqual(result["reported_status"], "PASS")
                self.assertEqual(result["returncode"], 0)
                self.assertEqual(result["status"], "FAIL")
                self.assertTrue(any(reason.startswith(key + "=") for reason in result["failure_reasons"]))
                self.assertEqual(result["failure_reasons"], run_all._payload_failure_reasons(payload))
        result = self.formal_child_summary({"status": "PASS", "error_message": " ", "runtime_error": "crash"})
        self.assertEqual(result["status"], "FAIL")

    def test_formal_pass_preserves_empty_zero_and_advisory_diagnostics(self):
        from tools.local_regression import run_all
        for empty_failures in (None, [], "", 0):
            with self.subTest(failures=empty_failures):
                payload = {
                    "status": "PASS", "failures": empty_failures, "failed_steps": None,
                    "failed_packages": [], "blocked": [], "fail_count": 0,
                    "failed_count": "0", "failure_count": None, "blocked_count": 0,
                    "error_type": None, "error_message": "", "runtime_error": " ",
                    "summary_write_error": None, "skip_count": 3, "warn_count": 1,
                    "warnings": ["shared host timing"],
                    "results": [{"status": "WARN"}, {"status": "SKIP"}],
                }
                self.assertEqual(run_all._payload_failure_reasons(payload), [])
                self.assertEqual(self.formal_child_summary(payload)["status"], "PASS")
        self.assertEqual(self.formal_child_summary({"status": "PASS"})["status"], "PASS")
        self.assertEqual(self.formal_child_summary({"status": "PASS", "fail_count": " "})["status"], "PASS")

    def test_formal_required_step_still_rejects_incomplete_or_failed_process(self):
        for status in ("FAIL", "BLOCKED", "SKIP", "WARN", ""):
            with self.subTest(status=status):
                result = self.formal_child_summary({"status": status})
                self.assertEqual(result["status"], "FAIL")
        for override in ({"returncode": 1}, {"timed_out": True}, {"error_type": "OSError"}):
            with self.subTest(override=override):
                result = self.formal_child_summary({"status": "PASS", "fail_count": 0}, **override)
                self.assertEqual(result["status"], "FAIL")
        for payload in (None, [], ["PASS"], "PASS"):
            with self.subTest(payload=payload):
                self.assertEqual(self.formal_child_summary(payload)["status"], "FAIL")

    def orchestration_tree(self):
        tree = ast.parse(Path(run_bundle.__file__).read_text(encoding="utf-8"))
        main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
        package_index = next(index for index, node in enumerate(main.body)
                             if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                             and isinstance(node.value.func, ast.Attribute)
                             and node.value.func.attr == "create_package_snapshot")
        test_index = next(index for index, node in enumerate(main.body)
                          if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                          and isinstance(node.value.func, ast.Name) and node.value.func.id == "run_cmd"
                          and any(isinstance(child, ast.Constant) and child.value == "apps/test_suite.py"
                                  for child in ast.walk(node.value)))
        return tree, main, package_index, test_index

    def test_shared_entry_checker_accepts_frozen_api_and_ignores_console_text(self):
        from tools.validate.meta_contracts import summarize_bundle_orchestration_ast
        tree, main, _, _ = self.orchestration_tree()
        self.assertTrue(summarize_bundle_orchestration_ast(tree)["bundle_packages_before_tests"])
        for node in ast.walk(main):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                node.args = [ast.Constant(value="A different progress message")]
        self.assertTrue(summarize_bundle_orchestration_ast(tree)["bundle_packages_before_tests"])

    def test_shared_entry_checker_rejects_reversed_or_missing_package(self):
        from tools.validate.meta_contracts import summarize_bundle_orchestration_ast
        tree, main, package, formal = self.orchestration_tree()
        main.body[package], main.body[formal] = main.body[formal], main.body[package]
        self.assertFalse(summarize_bundle_orchestration_ast(tree)["bundle_packages_before_tests"])
        tree, main, package, _ = self.orchestration_tree()
        del main.body[package]
        self.assertFalse(summarize_bundle_orchestration_ast(tree)["bundle_packages_before_tests"])

    def test_shared_entry_checker_rejects_conditional_dead_package_and_duplicate_tests(self):
        from tools.validate.meta_contracts import summarize_bundle_orchestration_ast
        tree, main, package, _ = self.orchestration_tree()
        main.body[package] = ast.If(test=ast.Constant(value=False), body=[main.body[package]], orelse=[])
        self.assertFalse(summarize_bundle_orchestration_ast(tree)["bundle_packages_before_tests"])
        tree, main, package, _ = self.orchestration_tree()
        hidden = ast.parse("def never_called():\n    pass\n").body[0]
        hidden.body = [main.body.pop(package)]
        main.body.insert(package, hidden)
        self.assertFalse(summarize_bundle_orchestration_ast(tree)["bundle_packages_before_tests"])
        tree, main, _, formal = self.orchestration_tree()
        main.body.insert(0, deepcopy(main.body[formal]))
        contract = summarize_bundle_orchestration_ast(tree)
        self.assertFalse(contract["bundle_invokes_test_suite"])
        self.assertFalse(contract["bundle_packages_before_tests"])

    def test_shared_entry_checker_requires_canonical_package_binding(self):
        from tools.validate.meta_contracts import summarize_bundle_orchestration_ast
        tree, _, _, _ = self.orchestration_tree()
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module == "apps" and any(alias.name == "package_zip" for alias in node.names):
                node.module = "unrelated"
        self.assertFalse(summarize_bundle_orchestration_ast(tree)["bundle_packages_before_tests"])


if __name__ == "__main__":
    unittest.main()
