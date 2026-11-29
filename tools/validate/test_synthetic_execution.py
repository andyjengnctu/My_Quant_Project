"""Execution-only regressions; fixtures never use market/model artifacts."""
from __future__ import annotations

import importlib.util
import ast
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from tools.validate import validator_execution as execution


def _entry(fn):
    return SimpleNamespace(name=fn.__name__, validator=fn, layer="meta_contract", cost_class="fast")


def _first(params):
    return _rendezvous(params, "first", "second")


def _second(params):
    return _rendezvous(params, "second", "first")


def _rendezvous(params, own, other):
    root = Path(params["directory"])
    (root / own).write_text(str(os.getpid()))
    deadline = time.monotonic() + 5
    while not (root / other).exists():
        if time.monotonic() > deadline:
            raise RuntimeError("validators did not overlap")
        time.sleep(0.01)
    params["child_mutation"] = own
    return [{"status": "PASS", "metric": own, "pid": os.getpid(),
             "threads": os.environ["OMP_NUM_THREADS"]}], {"ticker": own}


def _pass(params):
    return [{"status": "PASS", "metric": params}], {"ticker": "pass"}


def _fail(_params):
    return [{"status": "FAIL", "metric": "injected"}], {"ticker": "fail"}


def _raise(_params):
    raise ValueError("injected validator fault")


def _cancel(_params):
    raise KeyboardInterrupt("injected cancel")


def _system_exit(_params):
    raise SystemExit(7)


def _exit(_params):
    os._exit(7)


def _hang(_params):
    time.sleep(30)


class SyntheticExecutionContractTests(unittest.TestCase):
    def test_report_fixture_runs_original_callable_and_preserves_frozen_ast(self):
        from tools.validate.ssot_regression_guard import read_approved_baseline, frozen_test_function_hash
        from services.research import breakout_quality_application as research_app

        project = Path(__file__).resolve().parents[2]
        case_name = "validate_research_report_contract_freeze_case"
        approved = next(item for item in read_approved_baseline(project)["protected_tests"]
                        if item["function"] == case_name)
        self.assertEqual(frozen_test_function_hash(project, approved["path"], case_name), approved["ast_sha256"])
        original_root = research_app.PROJECT_ROOT
        calls = []
        expected = [{"status": "PASS", "metric": "fixture"}, {"status": "FAIL", "metric": "unchanged failure"}]
        def case(params):
            calls.append((params, research_app.PROJECT_ROOT))
            self.assertNotEqual(research_app.PROJECT_ROOT, original_root)
            self.assertTrue(research_app.PROJECT_ROOT.is_dir())
            return expected, {"ticker": "fixture"}
        case.__module__ = "tools.validate.synthetic_meta_cases"
        case.__name__ = case_name
        params = object()
        rows, summaries = execution.run_entries(params, [_entry(case)])
        self.assertEqual(rows, expected)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][0], params)
        self.assertFalse(calls[0][1].exists())
        self.assertEqual(summaries[0]["validator_name"], case_name)
        self.assertEqual(research_app.PROJECT_ROOT, original_root)

    def test_report_fixture_restores_root_and_propagates_failure(self):
        from services.research import breakout_quality_application as research_app

        original_root = research_app.PROJECT_ROOT
        observed = []
        def case(_params):
            observed.append(research_app.PROJECT_ROOT)
            self.assertNotEqual(research_app.PROJECT_ROOT, original_root)
            self.assertTrue(research_app.PROJECT_ROOT.is_dir())
            raise ValueError("fixture failure")
        case.__module__ = "tools.validate.synthetic_meta_cases"
        case.__name__ = "validate_research_report_contract_freeze_case"
        with self.assertRaisesRegex(execution.SyntheticExecutionError, "fixture failure") as raised:
            execution.run_entries(None, [_entry(case)])
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertEqual(len(observed), 1)
        self.assertEqual(research_app.PROJECT_ROOT, original_root)
        self.assertFalse(observed[0].exists())
        # A matching short name in another module cannot acquire this fixture.
        def unrelated(_params):
            return None
        unrelated.__name__ = case.__name__
        with execution._validator_fixture(unrelated):
            self.assertEqual(research_app.PROJECT_ROOT, original_root)

    def test_unittest_bridge_runs_standard_module_class_and_cleanup_lifecycle(self):
        from tools.validate.check_result_utils import run_unittest_capability_cases
        events = []
        fixture_module = ModuleType("_stock_capability_fixture")
        fixture_module.setUpModule = lambda: events.append("module setup")
        fixture_module.tearDownModule = lambda: events.append("module teardown")
        class Probe(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                cls.ready = True
                cls.addClassCleanup(lambda: events.append("class cleanup"))
                events.append("class setup")
            @classmethod
            def tearDownClass(cls):
                events.append("class teardown")
            def setUp(self):
                events.append("setup")
                self.addCleanup(lambda: events.append("cleanup"))
            def test_first(self):
                self.assertTrue(self.ready)
                events.append("first")
            def test_second(self):
                self.assertTrue(self.ready)
                events.append("second")
            def tearDown(self):
                events.append("teardown")
        Probe.__module__ = fixture_module.__name__
        with patch.dict(sys.modules, {fixture_module.__name__: fixture_module}):
            rows, summary = run_unittest_capability_cases("fixture", "fixture", [Probe])
        self.assertEqual([row["status"] for row in rows], ["PASS", "PASS"])
        self.assertEqual(summary["test_count"], 2)
        self.assertEqual(events, ["module setup", "class setup", "setup", "first", "teardown", "cleanup",
                                  "setup", "second", "teardown", "cleanup", "class teardown", "class cleanup", "module teardown"])

    def test_unittest_bridge_failure_priority_fixture_errors_and_valid_skips(self):
        from tools.validate.check_result_utils import run_unittest_capability_cases
        class Mixed(unittest.TestCase):
            def test_subtests(self):
                with self.subTest(kind="skip"):
                    self.skipTest("optional capability absent")
                with self.subTest(kind="fail"):
                    self.fail("subtest failed")
            @unittest.expectedFailure
            def test_unexpected_success(self):
                pass
            @unittest.skip("CUDA unavailable")
            def test_cuda(self):
                self.fail("must not run")
        class SetupFailure(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                raise RuntimeError("class setup failed")
            def test_not_run(self):
                self.fail("must not run")
        class TeardownFailure(unittest.TestCase):
            def test_body(self):
                pass
            @classmethod
            def tearDownClass(cls):
                raise RuntimeError("class teardown failed")
        class SkipWithCleanupError(unittest.TestCase):
            def test_skip(self):
                self.addCleanup(lambda: (_ for _ in ()).throw(RuntimeError("cleanup failed")))
                self.skipTest("optional")
        rows, summary = run_unittest_capability_cases("fixture", "fixture",
            [Mixed, SetupFailure, TeardownFailure, SkipWithCleanupError])
        statuses = {row["metric"]: row["status"] for row in rows}
        self.assertEqual(statuses["Mixed.test_subtests"], "FAIL")
        self.assertEqual(statuses["Mixed.test_unexpected_success"], "FAIL")
        self.assertEqual(statuses["Mixed.test_cuda"], "SKIP")
        self.assertEqual(statuses["SkipWithCleanupError.test_skip"], "FAIL")
        self.assertNotIn("SetupFailure.test_not_run", statuses)
        self.assertEqual(len(summary["failures"]), 5)
        self.assertTrue(any(name.startswith("setUpClass (") and state == "FAIL" for name, state in statuses.items()))
        self.assertTrue(any(name.startswith("tearDownClass (") and state == "FAIL" for name, state in statuses.items()))
        self.assertTrue(all(not row["passed"] for row in rows if row["status"] == "FAIL"))

        fixture_module = ModuleType("_stock_capability_module_error")
        def fail_setup():
            raise RuntimeError("module setup failed")
        fixture_module.setUpModule = fail_setup
        Mixed.__module__ = fixture_module.__name__
        with patch.dict(sys.modules, {fixture_module.__name__: fixture_module}):
            rows, summary = run_unittest_capability_cases("fixture", "fixture", [Mixed])
        self.assertEqual(summary["test_count"], 0)
        self.assertEqual([row["status"] for row in rows], ["FAIL"])
        self.assertIn("setUpModule", rows[0]["metric"])

    def test_unittest_failure_survives_synthetic_execution_and_formal_summary(self):
        import pandas as pd
        from tools.validate.check_result_utils import run_unittest_capability_cases
        from tools.validate.reporting import write_local_regression_summary
        from tools.local_regression import run_all
        from tools.local_regression.common import LOCAL_REGRESSION_RUN_DIR_ENV
        class Mixed(unittest.TestCase):
            def test_mixed(self):
                with self.subTest(kind="skip"):
                    self.skipTest("optional")
                with self.subTest(kind="fail"):
                    self.fail("must reach formal summary")
        def validator(_params):
            return run_unittest_capability_cases("fixture", "fixture", [Mixed])
        rows, summaries = execution.run_entries(None, [_entry(validator)])
        frame = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {LOCAL_REGRESSION_RUN_DIR_ENV: temp}):
            write_local_regression_summary(dataset_profile_key="fixture", dataset_source="fixture", data_dir=temp,
                csv_path=None, xlsx_path=None, elapsed_time=0, selected_tickers=[], df_results=frame,
                df_failed=frame[frame.status == "FAIL"], output_dir=temp, real_data_coverage_ok=True,
                peak_process_memory_mb=0, synthetic_summaries=summaries)
            payload = json.loads((Path(temp) / "validate_consistency_summary.json").read_text())
            self.assertEqual(payload["status"], "FAIL")
            self.assertEqual(payload["fail_count"], 1)
            script_summary = run_all._build_script_summary(run_dir=Path(temp), name="consistency",
                summary_name="validate_consistency_summary.json",
                run_result={"returncode": 0, "duration_sec": 0, "timed_out": False})
            self.assertEqual(script_summary["status"], "FAIL")
            self.assertIn("fail_count=1", script_summary["failure_reasons"])

    def test_expression_guard_accepts_formatting_and_rejects_dependency_mutations(self):
        from tools.validate.source_index import contains_source_expression
        expression = "load_strategy_arm_planned_sidecars(project_root, source=source, arm_id=str(arm_id))"
        equivalent = "load_strategy_arm_planned_sidecars(\n project_root,\n source=source,\n arm_id=str(arm_id),\n)"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "source.py"
            for source in (expression, equivalent):
                path.write_text(source)
                self.assertTrue(contains_source_expression(path, expression))
            for source in ("# " + expression, expression.replace("planned", "pipeline"),
                           expression.replace("arm_id=str(arm_id)", "arm_id='wrong'")):
                path.write_text(source)
                self.assertFalse(contains_source_expression(path, expression))

    def test_source_index_keeps_small_facts_and_invalidates_changes(self):
        from tools.validate import source_index as index
        source = ("import os.path\nfrom math import sqrt as root\nVALUE = 1\n"
                  "class C:\n    pass\nasync def async_probe():\n    pass\n"
                  "def validate_probe():\n    try:\n        import json\n"
                  "    except ValueError as exc:\n        raise\n")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"source.py"
            path.write_text(source)
            tree = ast.parse(source)
            self.assertEqual(index.read_source_top_level_bindings(path), {
                "exports": frozenset({"path", "root", "VALUE", "C", "async_probe", "validate_probe"}),
                "functions": ("validate_probe",)})
            self.assertEqual([ast.dump(n) for n in index.read_source_import_nodes(path)],
                             [ast.dump(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))])
            self.assertEqual([ast.dump(n) for n in index.read_source_exception_handlers(path)],
                             [ast.dump(n) for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)])
            self.assertNotIn(path.resolve(), index._AST_CACHE)
            full = index.read_source_ast(path)
            self.assertIs(full, index.read_source_ast(path))
            path.write_text("def validate_changed():\n    pass\n")
            self.assertEqual(index.read_source_top_level_bindings(path)["functions"], ("validate_changed",))
            self.assertEqual(index.read_source_import_nodes(path), ())
            self.assertEqual(index.read_source_exception_handlers(path), ())
            self.assertNotIn(path.resolve(), index._AST_CACHE)
            self.assertIsNot(full, index.read_source_ast(path))
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                index.read_source_top_level_bindings(path)

    def test_planner_keeps_owners_together_and_all_cases_once(self):
        specs = [{"name": f"case_{i}", "module": module}
                 for i, module in enumerate(("a", "b", "a", "c", "b", "a", "d"))]
        batches = execution.plan_batches(specs, 3)
        self.assertEqual(sorted(i for batch in batches for i, _ in batch), list(range(len(specs))))
        for module in ("a", "b", "c", "d"):
            self.assertEqual(sum(any(s["module"] == module for _, s in batch) for batch in batches), 1)
        self.assertTrue(all([i for i, _ in b] == sorted(i for i, _ in b) for b in batches))

    def test_resource_bounds_and_invalid_budget(self):
        for cpus, expected in ((1, 1), (3, 1), (4, 1), (8, 4), (64, 4)):
            self.assertEqual(execution.worker_count(4, 10, cpu_count=cpus), expected)
        self.assertEqual(execution.worker_count(8, 2, cpu_count=64), 2)
        self.assertEqual(execution.worker_count(4, 20, cpu_count=8, threads=2), 1)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                execution.worker_count(bad, 10)

    def test_planner_balances_expensive_owners_instead_of_case_counts(self):
        specs = [
            {"name": "fit_a", "module": "model_a", "cost_class": "heavy"},
            {"name": "fit_b", "module": "model_b", "cost_class": "heavy"},
            *[{"name": f"scalar_{i}", "module": "scalar", "cost_class": "fast"}
              for i in range(8)],
        ]
        batches = execution.plan_batches(specs, 2)
        self.assertTrue(all(sum(spec["cost_class"] == "heavy" for _, spec in batch) == 1
                            for batch in batches))
        self.assertEqual(sorted(i for batch in batches for i, _ in batch), list(range(len(specs))))
        self.assertEqual(batches, execution.plan_batches(specs, 2))
        self.assertEqual(execution.plan_batches([], 2), [])

    def test_thread_budget_restores_loaded_torch_and_environment_on_error(self):
        state = [7]
        fake_torch = SimpleNamespace(get_num_threads=lambda: state[0],
                                    set_num_threads=lambda n: state.__setitem__(0, n))
        before = os.environ.copy()
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(ValueError, "fault"):
                with execution._worker_thread_budget(2):
                    self.assertEqual(state[0], 2)
                    self.assertEqual(os.environ["OMP_NUM_THREADS"], "2")
                    raise ValueError("fault")
        self.assertEqual(state[0], 7)
        self.assertEqual(dict(os.environ), before)

    def test_serial_checks_keep_failures_and_exception_identity(self):
        rows, summaries = execution.run_entries("input", [_entry(_pass), _entry(_fail)])
        self.assertEqual([row["status"] for row in rows], ["PASS", "FAIL"])
        self.assertEqual([s["validator_name"] for s in summaries], ["_pass", "_fail"])
        self.assertTrue(all(s["duration_sec"] >= 0 for s in summaries))
        with self.assertRaisesRegex(RuntimeError, "_raise: ValueError: injected"):
            execution.run_entries(None, [_entry(_raise)])
        with self.assertRaises(execution.SyntheticExecutionError) as raised:
            execution.run_entries(None, [_entry(_pass), _entry(_fail), _entry(_raise)])
        self.assertEqual([s["validator_name"] for s in raised.exception.completed_summaries], ["_pass", "_fail"])
        self.assertEqual([r["status"] for r in raised.exception.completed_results], ["PASS", "FAIL"])
        for fn, error in ((_cancel, KeyboardInterrupt), (_system_exit, SystemExit)):
            with self.subTest(fn=fn.__name__), self.assertRaises(error) as cancelled:
                execution.run_entries(None, [_entry(_pass), _entry(fn)])
            self.assertEqual([s["validator_name"] for s in cancelled.exception.completed_summaries], ["_pass"])

    def test_registry_descriptors_reject_duplicate_names(self):
        with self.assertRaises(ValueError):
            execution.describe_entries([_entry(_pass), _entry(_pass)])
        self.assertEqual(execution.describe_entries([_entry(_pass)])[0]["module"], __name__)

    def test_report_snapshots_preserve_verdicts_scalars_and_nested_diagnostics(self):
        import math
        import numpy as np
        from tools.validate.check_result_utils import add_check

        def factory():
            def probe():
                return None
            return probe

        first, other = factory(), factory()
        diagnostics = {"nested": [first, {"module": os}], "tuple": (first, 3),
                       "set": {1, 2}, "frozen": frozenset({3, 4}), "path": Path("probe")}
        raw_rows = []
        add_check(raw_rows, "transport", "fixture", "same_object", first, first)
        add_check(raw_rows, "transport", "fixture", "different_objects", first, other)
        add_check(raw_rows, "transport", "fixture", "numpy_false", np.bool_(True), np.bool_(False))
        raw_rows.append({"status": "SKIP", "passed": True, "note": "fixture skip",
                         "expected": diagnostics, "actual": None, "abs_diff": float("nan")})

        def report(_params):
            return raw_rows, {"diagnostics": diagnostics, "count": np.int64(4),
                              "value": np.float32(1.25), "infinite": float("inf")}

        def mutate(_params):
            diagnostics["nested"].append("later mutation")
            return [], {}

        rows, summaries = execution.run_entries(None, [_entry(report), _entry(mutate)])
        transported_rows, transported_summaries = pickle.loads(pickle.dumps((rows, summaries)))
        self.assertEqual([row["status"] for row in transported_rows], ["PASS", "FAIL", "FAIL", "SKIP"])
        self.assertEqual([row["passed"] for row in transported_rows], [True, False, False, True])
        self.assertIs(type(transported_rows[2]["passed"]), bool)
        self.assertEqual(transported_rows[0]["expected"], str(first))
        self.assertEqual(transported_rows[1]["actual"], str(other))
        self.assertIs(raw_rows[0]["expected"], first)  # Original comparison data is untouched.
        snapshot = transported_summaries[0]
        self.assertEqual(snapshot["diagnostics"]["nested"], [str(first), {"module": str(os)}])
        self.assertEqual(snapshot["diagnostics"]["tuple"], (str(first), 3))
        self.assertEqual(snapshot["diagnostics"]["set"], {1, 2})
        self.assertEqual(snapshot["diagnostics"]["frozen"], frozenset({3, 4}))
        self.assertEqual(snapshot["diagnostics"]["path"], "probe")
        self.assertEqual((snapshot["count"], snapshot["value"]), (4, 1.25))
        self.assertIs(type(snapshot["count"]), int)
        self.assertIs(type(snapshot["value"]), float)
        self.assertTrue(math.isinf(snapshot["infinite"]))
        self.assertTrue(math.isnan(transported_rows[3]["abs_diff"]))

    def test_receipts_restore_order_and_reject_missing_duplicate_wrong_identity(self):
        specs = execution.describe_entries([_entry(_pass), _entry(_fail)])
        receipts = [(1, [{"status": "FAIL"}], {"validator_name": "_fail"}),
                    (0, [{"status": "PASS"}], {"validator_name": "_pass"})]
        self.assertEqual([r["status"] for r in execution.assemble_results(specs, receipts)[0]], ["PASS", "FAIL"])
        for invalid in (receipts[:1], receipts + receipts[:1],
                        [(9, [], {"validator_name": "_pass"})],
                        [(0, [], {"validator_name": "wrong"})]):
            with self.assertRaises(RuntimeError):
                execution.assemble_results(specs, invalid)

    def test_coverage_merge_checks_each_file_and_preserves_errors(self):
        imported = []
        class Data:
            def __init__(self, basename):
                self.path = basename
            def read(self):
                imported.append(self.path)
                if Path(self.path).read_text() == "corrupt":
                    raise ValueError("corrupt coverage")
            def has_arcs(self):
                return Path(self.path).read_text() == "arcs"
        combined = []
        cov = SimpleNamespace(get_data=lambda: SimpleNamespace(update=lambda d: combined.append(d.path)))
        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"coverage": SimpleNamespace(CoverageData=Data)}):
            a, b = Path(temp)/"a", Path(temp)/"b"
            a.write_text("arcs"); b.write_text("arcs")
            execution.merge_coverage(cov, [str(a), str(b)])
            self.assertEqual(imported, [str(a), str(b)])
            self.assertEqual(combined, imported)
            b.write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                execution.merge_coverage(cov, [str(b)])
            b.write_text("lines")
            with self.assertRaisesRegex(RuntimeError, "branch coverage"):
                execution.merge_coverage(cov, [str(b)])
            b.unlink()
            with self.assertRaisesRegex(RuntimeError, "missing"):
                execution.merge_coverage(cov, [str(b)])

    def test_batch_branch_collection_saves_even_when_validator_crashes(self):
        calls = []
        class Coverage:
            def __init__(self, **kwargs): calls.append(kwargs)
            def start(self): calls.append("start")
            def stop(self): calls.append("stop")
            def save(self): calls.append("save")
        specs = execution.describe_entries([_entry(_raise)])
        with patch.dict(sys.modules, {"coverage": SimpleNamespace(Coverage=Coverage)}):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                execution._run_batch(None, list(enumerate(specs)), {"branch": True}, "isolated", 1)
        self.assertEqual(calls, [{"data_file": "isolated", "branch": True}, "start", "stop", "save"])

    def test_coverage_wrapper_uses_config_and_invalidates_previous_report(self):
        launcher = importlib.import_module("tools.validate.main")
        from tools.local_regression.common import load_manifest
        manifest = {**load_manifest(), "synthetic_workers": 2, "test_cpu_threads": 1}
        calls = []
        class Coverage:
            def __init__(self, **kwargs): self.path = Path(kwargs["data_file"])
            def get_option(self, name): return None
            def start(self): calls.append("start")
            def stop(self): calls.append("stop")
            def save(self): self.path.write_text("fixture"); calls.append("save")
            def json_report(self, *, outfile, pretty_print):
                Path(outfile).write_text("{}"); calls.append("json")
        entries = [_entry(_pass), _entry(_fail)]
        expected = ([{"status": "PASS"}, {"status": "FAIL"}],
                    [{"validator_name": "_pass"}, {"validator_name": "_fail"}])
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict(sys.modules, {"coverage": SimpleNamespace(Coverage=Coverage)}), \
             patch("tools.local_regression.common.load_manifest", return_value=manifest), \
             patch.object(execution.os, "cpu_count", return_value=8), \
             patch.object(execution, "merge_coverage", side_effect=lambda *a: calls.append("merge")), \
             patch.object(execution, "run_parallel", return_value=(*expected, [])) as runner:
            got = launcher._run_synthetic_suite_with_optional_coverage(
                temp, None, lambda _: self.fail("unexpected serial fallback"),
                (RuntimeError,), validator_entries=entries)
            self.assertEqual(got, expected)
            self.assertEqual(runner.call_args.kwargs["workers"], 2)
            self.assertEqual(calls, ["start", "stop", "merge", "save", "json"])
            info = json.loads((Path(temp)/"coverage_artifacts/coverage_run_info.json").read_text())
            self.assertEqual(info["returncode"], 1)  # The failing assertion survives.
            self.assertEqual(info["synthetic_case_count"], 2)
            report = Path(temp)/"coverage_artifacts/coverage_synthetic.json"
            report.write_text('{"old_pass":true}')
            runner.side_effect = execution.SyntheticExecutionError("worker failed", results=expected[0], summaries=expected[1])
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                launcher._run_synthetic_suite_with_optional_coverage(
                    temp, None, lambda _: self.fail("unexpected serial retry"),
                    (RuntimeError,), validator_entries=entries)
            self.assertNotIn("old_pass", report.read_text())
            info = json.loads((report.parent/"coverage_run_info.json").read_text())
            self.assertFalse(info["suite_completed"])
            self.assertEqual(info["returncode"], 1)
            self.assertEqual(info["completed_validator_names"], ["_pass", "_fail"])
            diagnostic = report.parent / "synthetic_completed_receipts.json"
            self.assertEqual(json.loads(diagnostic.read_text())["results"], expected[0])
            manifest["synthetic_workers"] = 1
            runner.side_effect = AssertionError("serial setting must not spawn")
            self.assertEqual(launcher._run_synthetic_suite_with_optional_coverage(
                temp, None, lambda _: expected, (RuntimeError,), validator_entries=entries), expected)
            info = json.loads((report.parent/"coverage_run_info.json").read_text())
            self.assertEqual(info["synthetic_workers"], 1)
            self.assertFalse(diagnostic.exists())
            for fn, error in ((_cancel, KeyboardInterrupt), (_system_exit, SystemExit)):
                with self.subTest(fn=fn.__name__), self.assertRaises(error):
                    launcher._run_synthetic_suite_with_optional_coverage(
                        temp, None, lambda _: execution.run_entries(None, [_entry(_pass), _entry(fn)]),
                        (RuntimeError,), validator_entries=entries)
                info = json.loads((report.parent / "coverage_run_info.json").read_text())
                self.assertFalse(info["suite_completed"])
                self.assertEqual(info["returncode"], 1)
                self.assertEqual(info["completed_validator_names"], ["_pass"])
                self.assertFalse(json.loads(diagnostic.read_text())["suite_completed"])

    def test_serial_config_keeps_original_runner(self):
        launcher = importlib.import_module("tools.validate.main")
        from tools.local_regression.common import load_manifest
        # No run directory is the original direct, coverage-free path.
        expected = ([{"status": "PASS"}], [{"validator_name": "fixture"}])
        self.assertEqual(launcher._run_synthetic_suite_with_optional_coverage(
            "", None, lambda _: expected, (RuntimeError,)), expected)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"manifest.json"
            path.write_text(json.dumps({"synthetic_workers": 1}))
            self.assertEqual(load_manifest(path)["synthetic_workers"], 1)
            for invalid in (0, -1, True, "4"):
                path.write_text(json.dumps({"synthetic_workers": invalid}))
                with self.assertRaises(RuntimeError):
                    load_manifest(path)

    @unittest.skipUnless(importlib.util.find_spec("coverage"), "coverage is not installed")
    def test_real_coverage_union_keeps_both_sides_of_branch(self):
        from coverage import Coverage, CoverageData
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            filename = str(Path(temp) / "fixture.py")
            for index, arcs in enumerate(({(-1, 1), (1, 2), (2, -1)}, {(-1, 1), (1, 3), (3, -1)})):
                path = str(Path(temp)/f".coverage.synthetic.{index}")
                data = CoverageData(basename=path)
                data.add_arcs({filename: arcs}); data.write(); paths.append(path)
            cov = Coverage(data_file=str(Path(temp)/"combined"), branch=True)
            execution.merge_coverage(cov, paths)
            self.assertEqual(set(cov.get_data().arcs(filename)),
                             {(-1, 1), (1, 2), (2, -1), (1, 3), (3, -1)})


class SyntheticExecutionSpawnTests(unittest.TestCase):
    """Actual process lifecycle probes, also usable independently of formal tests."""
    def test_spawn_transports_callable_receipts_after_module_rebinding(self):
        source = '''
def main():
    return None

def capture(_params):
    def local():
        return None
    return [
        {"metric": "same", "expected": main, "actual": main, "passed": True, "status": "PASS"},
        {"metric": "different", "expected": main, "actual": local, "passed": False, "status": "FAIL"},
        {"metric": "numeric", "expected": 2.0, "actual": 3.0, "abs_diff": 1.0,
         "passed": False, "status": "FAIL"},
    ], {"callback": main, "nested": [local], "total_checks": 3}

def rebind(_params):
    global main
    def main():
        return "reloaded"
    return [{"metric": "skip", "status": "SKIP", "passed": True}], {}
'''
        with tempfile.TemporaryDirectory() as temp:
            module_name = "_execution_rebound_report_fixture"
            (Path(temp)/f"{module_name}.py").write_text(source)
            with patch.object(sys, "path", [temp, *sys.path]):
                module = importlib.import_module(module_name)
                self.addCleanup(sys.modules.pop, module_name, None)
                entries = [_entry(module.capture), _entry(module.rebind)]
                # Reproduce the original transport failure before exercising
                # the fixed runner: later rebinding invalidates stored main.
                raw_rows, _ = module.capture(None)
                module.rebind(None)
                with self.assertRaises(pickle.PicklingError):
                    pickle.dumps(raw_rows)
                expected_rows, expected_summaries = execution.run_entries(None, entries)
                rows, summaries, files = execution.run_parallel(
                    None, execution.describe_entries(entries), workers=2, timeout=15, threads=1)
            verdict_keys = ("metric", "status", "passed", "abs_diff")
            self.assertEqual([{key: row.get(key) for key in verdict_keys} for row in rows],
                             [{key: row.get(key) for key in verdict_keys} for row in expected_rows])
            self.assertEqual([row["status"] for row in rows], ["PASS", "FAIL", "FAIL", "SKIP"])
            self.assertEqual([s["validator_name"] for s in summaries],
                             [s["validator_name"] for s in expected_summaries])
            self.assertIn("function main", rows[0]["expected"])
            self.assertIn("capture.<locals>.local", rows[1]["actual"])
            self.assertEqual(rows[0]["expected"], rows[0]["actual"])
            self.assertIsInstance(summaries[0]["callback"], str)
            self.assertIsInstance(summaries[0]["nested"][0], str)
            self.assertEqual(summaries[0]["total_checks"], 3)
            self.assertEqual(files, [])

    def test_spawn_overlap_order_environment_and_parent_isolation(self):
        parent_env = os.environ.get("OMP_NUM_THREADS")
        with tempfile.TemporaryDirectory() as temp:
            params = {"directory": temp}
            specs = execution.describe_entries([_entry(_first), _entry(_second)])
            for spec in specs:
                module = f"_execution_fixture{spec['name']}"
                (Path(temp)/f"{module}.py").write_text(
                    f"from tools.validate.test_synthetic_execution import {spec['name']}\n")
                spec["module"] = module
            with patch.object(sys, "path", [temp, *sys.path]):
                rows, summaries, files = execution.run_parallel(params, specs,
                    workers=2, timeout=15, threads=2)
            self.assertEqual([r["metric"] for r in rows], ["first", "second"])
            self.assertEqual(len({r["pid"] for r in rows}), 2)
            self.assertEqual([r["threads"] for r in rows], ["2", "2"])
            self.assertNotIn("child_mutation", params)
            self.assertEqual([s["validator_name"] for s in summaries], ["_first", "_second"])
            self.assertEqual(files, [])
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), parent_env)

    def test_spawn_failure_exit_timeout_leave_no_children(self):
        original = {p.pid for p in multiprocessing.active_children()}
        for fn, error, timeout in ((_raise, RuntimeError, 10), (_exit, RuntimeError, 10), (_hang, TimeoutError, 0.3)):
            with self.subTest(fn=fn.__name__), self.assertRaises(error):
                execution.run_parallel(None, execution.describe_entries([_entry(fn)]),
                                       workers=1, timeout=timeout, threads=1)
            self.assertEqual({p.pid for p in multiprocessing.active_children()}, original)

    def test_spawn_retains_completed_receipts_when_later_case_crashes_or_exits(self):
        for fn in (_raise, _exit):
            with self.subTest(fn=fn.__name__), self.assertRaises(RuntimeError) as raised:
                execution.run_parallel(None, execution.describe_entries([_entry(_pass), _entry(_fail), _entry(fn)]),
                                       workers=1, timeout=10, threads=1)
            self.assertEqual([s["validator_name"] for s in raised.exception.completed_summaries], ["_pass", "_fail"])
            self.assertEqual([r["status"] for r in raised.exception.completed_results], ["PASS", "FAIL"])

    @unittest.skipUnless(importlib.util.find_spec("coverage"), "coverage is not installed")
    def test_actual_worker_coverage_matches_serial_branch_union(self):
        from coverage import Coverage
        with tempfile.TemporaryDirectory() as temp:
            paths, entries = [], []
            with patch.object(sys, "path", [temp, *sys.path]):
                for index in range(2):
                    module = f"_coverage_execution_fixture_{index}"
                    path = Path(temp)/f"{module}.py"
                    condition = "value" if index == 0 else "not value"
                    path.write_text(f"def probe_{index}(value):\n    if {condition}:\n        status = 'PASS'\n    else:\n        status = 'FAIL'\n    return [{{'status': status}}], {{}}\n")
                    paths.append(str(path))
                    fn = getattr(importlib.import_module(module), f"probe_{index}")
                    self.addCleanup(sys.modules.pop, module, None)
                    entries.append(SimpleNamespace(name=f"probe_{index}", validator=fn,
                                                    layer="meta_contract", cost_class="fast"))
                serial = Coverage(data_file=str(Path(temp)/"serial"), branch=True, include=paths)
                serial.start()
                expected = execution.run_entries(True, entries)
                serial.stop(); serial.save()
                rows, summaries, files = execution.run_parallel(True, execution.describe_entries(entries),
                    workers=2, timeout=15, threads=1, coverage_options={"branch": True, "include": paths}, coverage_dir=temp)
                merged = Coverage(data_file=str(Path(temp)/"merged"), branch=True, include=paths)
                execution.merge_coverage(merged, files)
                self.assertEqual(rows, expected[0])
                self.assertEqual([s["validator_name"] for s in summaries], [s["validator_name"] for s in expected[1]])
                for path in paths:
                    self.assertEqual(set(merged.get_data().arcs(path)), set(serial.get_data().arcs(path)))


if __name__ == "__main__":
    unittest.main()
