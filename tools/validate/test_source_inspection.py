"""Source-inspection invariants, independent of market/model artifacts."""
from __future__ import annotations

import ast
import gc
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.validate import source_index as index
from tools.validate import transient_code_maintenance as maintenance


class _IsolatedSourceCacheTest(unittest.TestCase):
    def setUp(self):
        # These probes run inside the metadata validator too. Cache invalidation
        # fixtures must not discard the enclosing worker's real source index.
        for name in ('_TEXT_CACHE', '_AST_CACHE', '_STRUCTURE_CACHE'):
            cache = patch.object(index, name, {})
            cache.start()
            self.addCleanup(cache.stop)


class SourceInspectionContractTests(_IsolatedSourceCacheTest):
    def test_cache_identity_follows_bytes_even_when_metadata_is_restored(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.py"
            path.write_text("VALUE = 1\ndef before(): return 1\n", newline="\n")
            original_stat = path.stat()
            first = index.read_source_ast(path)
            self.assertEqual(index.read_source_definitions(path)[0].name, "before")
            # Same-length in-place edit with restored metadata is still new source.
            changed = "VALUE = 2\ndef after_(): return 2\n"
            self.assertEqual(len(changed.encode()), original_stat.st_size)
            path.write_text(changed, newline="\n")
            os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            second = index.read_source_ast(path)
            self.assertIsNot(second, first)
            self.assertEqual(second.body[0].value.value, 2)
            self.assertEqual(index.read_source_text(path), changed)
            self.assertEqual(index.read_source_definitions(path)[0].name, "after_")
            # Replacement and deletion/recreation do not preserve a stale tree.
            replacement = Path(temp) / "replacement.py"
            replacement.write_text("VALUE = 3\ndef third_(): return 3\n", newline="\n")
            os.utime(replacement, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            replacement.replace(path)
            third = index.read_source_ast(path)
            self.assertEqual(third.body[0].value.value, 3)
            path.unlink()
            for reader in (index.read_source_text, index.read_source_ast, index.read_source_definitions):
                with self.assertRaises(FileNotFoundError):
                    reader(path)
            path.write_text(changed, newline="\n")
            os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            self.assertEqual(index.read_source_ast(path).body[0].value.value, 2)
            stable = index.read_source_ast(path)
            os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns + 1))
            self.assertIs(index.read_source_ast(path), stable)

    def test_source_snapshot_is_single_read_and_encoding_part_of_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.py"
            path.write_bytes(b"VALUE = '\xc3\xa9'\r\n")
            self.assertEqual(index.read_source_ast(path).body[0].value.value, "é")
            self.assertEqual(index.read_source_ast(path, encoding="latin-1").body[0].value.value, "Ã©")
            self.assertEqual(index.read_source_text(path), "VALUE = 'é'\n")
            original_read = Path.read_bytes
            def mutate_after_snapshot(target):
                snapshot = original_read(target)
                target.write_bytes(b"VALUE = 9\n")
                return snapshot
            with patch.object(Path, "read_bytes", mutate_after_snapshot):
                self.assertEqual(index.read_source_ast(path).body[0].value.value, "é")
            self.assertEqual(index.read_source_ast(path).body[0].value.value, 9)

    def test_exception_guards_share_inventory_and_reject_discarded_errors(self):
        from tools.validate.exception_traceability import scan_exception_handlers
        from tools.validate.meta_contracts import _load_project_module_index
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for directory in ("apps", "config", "core", "filters", "services", "strategies", "tools"):
                path = root / directory / "probe.py"
                path.parent.mkdir()
                path.write_text("try:\n    work()\nexcept Exception as exc:\n    _ = exc\n")
            errors, failures, scanned = scan_exception_handlers(
                project_root=root, accepted_names={"Exception", "BaseException"},
            )
            self.assertEqual(errors, [])
            self.assertEqual(len(scanned), len(_load_project_module_index(root)))
            self.assertEqual(len(failures), 7)
            self.assertTrue(any(item.startswith("filters/") for item in failures))
            self.assertTrue(any(item.startswith("services/") for item in failures))
            path = root / "services/probe.py"
            path.write_text("try:\n    work()\nexcept BaseException:\n    pass\n")
            _errors, failures, _paths = scan_exception_handlers(project_root=root, paths=[path], pass_only=True)
            self.assertEqual(len(failures), 1)
            path.write_text("try:\n    import optional\nexcept ImportError:\n    pass\n")
            self.assertEqual(scan_exception_handlers(project_root=root, paths=[path], pass_only=True)[1], [])

    def test_exception_trace_requires_observable_sink_and_follows_helpers(self):
        from tools.validate.exception_traceability import scan_exception_handlers
        cases = {
            "discard": ("_ = exc", False),
            "format_only": ("str(exc)", False),
            "unused_local": ("message = str(exc)", False),
            "unused_formatter": ("format_error(exc)", False),
            "reraise": ("raise", True),
            "logging": ("logger.warning('%s', exc)", True),
            "record": ("result['error'] = str(exc)", True),
            "returned": ("return {'error': str(exc)}", True),
            "helper": ("emit_error(exc)", True),
            "queue": ("error = exc\n    queue.put(error)", True),
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "probe.py"
            prefix = ("def format_error(exc):\n    return str(exc)\n"
                      "def emit_error(exc):\n    logger.debug('%s', exc)\n"
                      "def worker():\n    try:\n        work()\n    except Exception as exc:\n")
            for name, (body, expected) in cases.items():
                with self.subTest(name=name):
                    path.write_text(prefix + "        " + body.replace("\n", "\n    ") + "\n")
                    errors, failures, _paths = scan_exception_handlers(
                        project_root=root, paths=[path], accepted_names={"Exception"},
                    )
                    self.assertEqual(errors, [])
                    self.assertEqual(not failures, expected)

    def test_optional_probes_and_cleanup_failures_have_log_receipts(self):
        from apps.test_suite import ConsoleProgress
        from services.optimizer.outer_rolling_performance import _mark_resource_probe_fallback
        from services.optimizer.outer_rolling_parallel_runner import _cancel_parallel_fold_executor_after_failure
        progress = object.__new__(ConsoleProgress)
        with self.assertLogs("apps.test_suite", level="DEBUG") as receipt, \
             patch("apps.test_suite.os.get_terminal_size", side_effect=OSError("no terminal")):
            self.assertEqual(progress._get_console_width(), 120)
        self.assertIn("no terminal", "\n".join(receipt.output))
        with self.assertLogs("services.optimizer.outer_rolling_performance", level="DEBUG") as receipt:
            _mark_resource_probe_fallback(RuntimeError("probe unavailable"))
        self.assertIn("probe unavailable", "\n".join(receipt.output))
        future = SimpleNamespace(cancel=lambda: (_ for _ in ()).throw(OSError("cancel blocked")))
        with self.assertLogs("services.optimizer.outer_rolling_parallel_runner", level="WARNING") as receipt:
            _cancel_parallel_fold_executor_after_failure(SimpleNamespace(), [future])
        self.assertIn("cancel blocked", "\n".join(receipt.output))

    def test_local_error_containers_must_escape_to_an_observer(self):
        from tools.validate.exception_traceability import scan_exception_handlers
        cases = (
            ("errors.append(str(exc))", "return None", False),
            ("details['error'] = str(exc)", "return None", False),
            ("errors.append(str(exc))", "return errors", True),
            ("details['error'] = str(exc)", "logger.error('%s', details)", True),
            ("sink.append(str(exc))", "return None", False),
            ("sink.append(str(exc))", "return errors", True),
            ("errors.append(str(exc))", "errors.clear()\n    return errors", False),
            ("details['inner']['error'] = str(exc)", "return None", False),
            ("details['inner']['error'] = str(exc)", "return details", True),
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "probe.py"
            for handler, continuation, expected in cases:
                with self.subTest(handler=handler, continuation=continuation):
                    path.write_text(
                        "def worker():\n    errors = []\n    sink = errors\n    details = {'inner': {}}\n"
                        "    try:\n        work()\n    except Exception as exc:\n"
                        f"        {handler}\n    {continuation}\n", encoding="utf-8")
                    errors, failures, _ = scan_exception_handlers(
                        project_root=root, paths=[path], accepted_names={"Exception"})
                    self.assertEqual(errors, [])
                    self.assertEqual(not failures, expected)

    def test_import_ownership_accepts_equivalent_syntax_but_rejects_shadow_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "consumer.py"
            for statement in (
                "from core.walk_forward_policy import filter_search_train_dates",
                "from core.walk_forward_policy import (\n    filter_search_train_dates,\n)",
                "from core.walk_forward_policy import filter_search_train_dates as filter_dates",
            ):
                path.write_text(statement, encoding="utf-8")
                self.assertTrue(index.imports_symbol_from(path, "core.walk_forward_policy", "filter_search_train_dates"))
            for statement in (
                '# from core.walk_forward_policy import filter_search_train_dates\n',
                'TEXT = "from core.walk_forward_policy import filter_search_train_dates"',
                "from another_owner import filter_search_train_dates",
                "from core.walk_forward_policy import different_function",
            ):
                path.write_text(statement, encoding="utf-8")
                self.assertFalse(index.imports_symbol_from(path, "core.walk_forward_policy", "filter_search_train_dates"))

    def test_compact_structure_matches_ast_for_nested_language_constructs(self):
        source = '''import os as operating
from . import child
@decorate("on" if mode == "MR-71" else "off")
async def probe(value=(1 if mode == "C72" else 2)):
    async with context():
        async for item in items:
            try:
                from pkg import one
            except ValueError:
                import fallback
            else:
                from pkg import two
            finally:
                import finalizer
    while mode == ("S" "R-73"):
        break
    match value:
        case {"kind": "C74"} if (True if mode == "MR-75" else False):
            import matched
    return ["yes" if mode == "MR-76" else "no" for item in items]
class Plain:
    pass
'''
        tree = ast.parse(source)
        expected_branches = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Match):
                tests = [case.pattern for case in node.cases]
            elif isinstance(node, (ast.If, ast.IfExp, ast.While)):
                tests = [node.test]
            else:
                continue
            expected_branches.append((node.lineno, tuple(
                child.value for test in tests for child in ast.walk(test)
                if isinstance(child, ast.Constant) and isinstance(child.value, str))))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"probe.py"
            path.write_text(source)
            with patch.object(index.ast, "parse", wraps=ast.parse) as parse:
                self.assertEqual(index.read_source_branch_literals(path), tuple(expected_branches))
                self.assertEqual([ast.dump(n) for n in index.read_source_import_nodes(path)],
                                 [ast.dump(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))])
                self.assertEqual([ast.dump(n) for n in index.read_source_exception_handlers(path)],
                                 [ast.dump(n) for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)])
                definitions = index.read_source_definitions(path)
                self.assertEqual([(d.name, d.kind, d.decorated) for d in definitions],
                                 [("probe", "AsyncFunctionDef", True), ("Plain", "ClassDef", False)])
                self.assertEqual(index.read_source_top_level_function_names(path), ("probe",))
                self.assertEqual(parse.call_count, 1)
            self.assertNotIn(path.resolve(), index._AST_CACHE)
            index.clear_source_index_cache()
            # The faster statements-only path must discover the same imports.
            self.assertEqual([ast.dump(n) for n in index.read_source_import_nodes(path)],
                             [ast.dump(n) for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))])

    def test_definition_and_branch_facts_refresh_on_edit_and_delete(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"probe.py"
            path.write_text('def before():\n    if label == "MR-7":\n        return 1\n')
            self.assertEqual(index.read_source_definitions(path)[0].name, "before")
            self.assertEqual(index.read_source_branch_literals(path), ((2, ("MR-7",)),))
            path.write_text('async def after():\n    return "new"\n')
            self.assertEqual(index.read_source_branch_literals(path), ())
            self.assertEqual(index.read_source_definitions(path)[0].kind, "AsyncFunctionDef")
            self.assertEqual(index.read_source_definitions(path)[0].name, "after")
            path.unlink()
            for reader in (index.read_source_branch_literals, index.read_source_definitions):
                with self.assertRaises(FileNotFoundError):
                    reader(path)

    def test_gc_state_restored_for_success_syntax_error_and_caller_disabled(self):
        original_gc = gc.isenabled()
        original_parse = ast.parse
        states = []
        def observe_parse(*args, **kwargs):
            states.append(gc.isenabled())
            return original_parse(*args, **kwargs)
        try:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/"probe.py"
                for enabled in (True, False):
                    gc.enable() if enabled else gc.disable()
                    with patch.object(index.ast, "parse", side_effect=observe_parse):
                        path.write_text("def valid():\n    pass\n")
                        index.clear_source_index_cache()
                        self.assertEqual(index.read_source_definitions(path)[0].name, "valid")
                        self.assertEqual(gc.isenabled(), enabled)
                        self.assertNotIn(path.resolve(), index._AST_CACHE)
                        index.read_source_ast(path, retain=False)
                        self.assertNotIn(path.resolve(), index._AST_CACHE)
                        self.assertEqual(gc.isenabled(), enabled)
                        path.write_text("if broken\n")
                        with self.assertRaises(SyntaxError):
                            index.read_source_definitions(path)
                        self.assertEqual(gc.isenabled(), enabled)
            self.assertTrue(states)
            self.assertFalse(any(states))
        finally:
            gc.enable() if original_gc else gc.disable()


class MaintenanceInspectionContractTests(_IsolatedSourceCacheTest):
    def test_retirement_scan_requires_explicit_decision_and_live_registration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            registry = root / "doc/BREAKOUT_QUALITY_EXPERIMENT_REGISTRY.md"
            registry.parent.mkdir()
            registry.write_text(
                "Historical narrative: SR-C701 also compared with SR-C700.\n"
                "<!-- implementation-lifecycle -->\n"
                "| Identities | Research status | Implementation status |\n"
                "| --- | --- | --- |\n"
                "| SR-C701, MR-71A | RETIRED | PENDING_DEPENDENCY_REVIEW |\n"
                "| SR-C702 | CANCELLED | REMOVED |\n"
                "| SR-C703 | RETIRED | REMOVED |\n"
                "| SR-C700 | ACTIVE | RETAINED |\n"
                "<!-- /implementation-lifecycle -->\n", encoding="utf-8")
            findings = maintenance._retired_registration_candidates(
                root, registered_ids={"SR-C700", "SR-C701", "MR-71A", "SR-C702", "SR-C704"})
            self.assertEqual([item["identities"] for item in findings],
                             [["MR-71A", "SR-C701"], ["SR-C702"]])
            # A disabled/shared witness without a retirement decision is kept.
            self.assertFalse(maintenance._retired_registration_candidates(
                root, registered_ids={"SR-C700", "SR-C704"}))
            self.assertIn("PENDING_DEPENDENCY_REVIEW", registry.read_text())

    def test_branch_prefilter_preserves_decoded_and_concatenated_literals(self):
        spellings = [
            '"MR-71"', '"M" "R-71"', '("M" # split\n "R-71")',
            '"M" r"R-71"', '"M" f"R-71"', '"\\x4dR-71"',
            "'''M''' \"R-71\"", '\"M\" """R-71"""',
            '("""M"""\n """R-71""")',
        ]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/'core/probe.py'
            path.parent.mkdir()
            for spelling in spellings:
                with self.subTest(spelling=spelling):
                    path.write_text('if mode == '+spelling+':\n    pass\n')
                    _graph, findings = maintenance._analyze_static_python_tree(root, {'core.probe': path})
                    self.assertEqual([r['identities'] for r in findings], [['MR-71']])
            path.write_text('if value > 0:\n    result = value\n')
            with patch.object(maintenance, 'read_source_branch_literals', side_effect=AssertionError('unneeded expression walk')):
                _graph, findings = maintenance._analyze_static_python_tree(root, {'core.probe': path})
            self.assertEqual(findings, [])

    def test_advisory_findings_preserve_reachability_literals_and_private_definitions(self):
        sources = {
            "core/main.py": 'import tools.audit.live\nif mode == ("M" "R-71"):\n    pass\n'
                            'value = "a" if mode == "\\x53R-72" else "b"\n'
                            'match mode:\n    case "C73":\n        pass\n'
                            'def _unused():\n    pass\n'
                            '@decorate\ndef _decorated():\n    pass\n'
                            'def _referenced():\n    pass\n_ref = _referenced\n'
                            'def __excluded():\n    pass\n',
            "tools/audit/live.py": 'VALUE = 1\n',
            "tools/audit/unused.py": 'VALUE = 2\n',
            "tools/audit/alias.py": 'import sys\nsys.modules[__name__] = _impl\n',
            "tools/validate/synthetic_fixture_cases.py":
                'def validate_fixture(path):\n    return path.read_text()\n',
            "doc/TEST_SUITE_CHECKLIST.md": '# fixture\n',
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, text in sources.items():
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            with patch.object(maintenance, "_active_dynamic_audit_modules", return_value=set()), \
                 patch.object(maintenance, "_catalog_modes_by_module", return_value={}), \
                 patch.object(maintenance, "_git_parent_available", return_value=False):
                result = maintenance.summarize_transient_code_maintenance(root)
                self.assertEqual([r["module"] for r in result["stale_modules"]], ["tools.audit.unused"])
                self.assertEqual([r["name"] for r in result["private_zero_callers"]], ["_unused"])
                self.assertEqual({v for r in result["experiment_execution_branches"] for v in r["identities"]},
                                 {"MR-71", "SR-72", "C73"})
                self.assertEqual(result["source_shape_inventory"], {"line_count": 2, "validator_count": 1})
                self.assertTrue(result["advisory_only"])
                # A later invocation must discover changed membership/content.
                (root/"tools/audit/unused.py").unlink()
                (root/"core/main.py").write_text('import tools.audit.live\n')
                updated = maintenance.summarize_transient_code_maintenance(root)
                self.assertEqual(updated["stale_modules"], [])
                self.assertEqual(updated["private_zero_callers"], [])
                self.assertEqual(updated["experiment_execution_branches"], [])

    def test_git_growth_keeps_previous_and_current_validator_semantics(self):
        old = 'def validate_old(path):\n    return path.read_text()\n'
        current = 'async def validate_mr99_probe(path):\n    return path.read_text()\n'
        relative = 'tools/validate/synthetic_fixture_cases.py'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/relative
            path.parent.mkdir(parents=True)
            path.write_text(current)
            with patch.object(maintenance, '_git_parent_available', return_value=True), \
                 patch.object(maintenance, '_git_text', return_value=old), \
                 patch.object(maintenance.subprocess, 'run', return_value=SimpleNamespace(
                     returncode=0, stdout='2\t2\t'+relative+'\n')):
                result = maintenance._git_growth_summary(root, maintenance._source_shape_validator_inventory(root))
            self.assertTrue(result['available'])
            self.assertEqual(result['source_shape_delta'], 0)
            self.assertEqual(result['new_experiment_validators'],
                             [{'path': relative, 'validator': 'validate_mr99_probe'}])
            self.assertIn('new_experiment_specific_validator', result['review_reasons'])


if __name__ == '__main__':
    unittest.main()
