"""Reviewed optimizer proof: exact source reconstruction and unknown-edit rejection."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

from core import research_execution_equivalence as proof
from core.execution_source_dependencies import execution_source_inventory
from services.research import oracle_artifact_contract as contracts

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def isolated_reviewed_group():
    """Exercise reconstruction with toy sources, never certify live repairs.

    The historical optimizer certificate belongs to exact pre-repair bytes.
    Its positive algorithm tests need an isolated complete graph now that the
    live origin-context/history calculations intentionally have a new identity.
    """
    sources = {}
    predecessors = {}
    certificates = {}
    current = {}
    for number, name in enumerate((
        'core/entry_plans.py', 'core/extended_signals.py', 'core/price_utils.py',
    ), 1):
        raw = f'def fixture_value():\n    return {number + 1}\n'.encode()
        previous = f'def fixture_value():\n    return {number}\n'
        sources[ROOT / name] = raw
        predecessors[name] = previous
        current[name] = contracts._source_content_attestation(raw, is_python=True)[1]
        certificates[name] = {
            'new_physical_pins': [sha256(raw).hexdigest()],
            'new_lf_sha256': sha256(raw).hexdigest(),
            'predecessor_lf_sha256': sha256(previous.encode()).hexdigest(),
            'predecessor_module_calculation_sha256':
                contracts._source_content_attestation(previous, is_python=True)[1],
            'reverse_edits': [{
                'candidate_start_line': 1, 'candidate_end_line': 2,
                'predecessor_lines': [f'    return {number}\n'],
            }],
        }
    helper = 'core/portfolio_entry_selection_common.py'
    current[helper] = sha256(b'isolated helper calculation').hexdigest()
    graph = contracts.canonical_json_sha256(list(current))
    groups = {
        'portfolio_candidates': {'current': current},
        'replay_numerics': {'current': {'@execution_sources': graph}},
    }
    parts = {**current, '@execution_sources': graph,
             'core/portfolio_benchmark.py': proof._ORACLE_BENCHMARK_SOURCE[0]}
    read_bytes = Path.read_bytes

    def fixture_bytes(path):
        return sources[path] if path in sources else read_bytes(path)

    with (patch.object(proof, '_OPTIMIZER_EXECUTION_REVIEW_ENABLED', True),
          patch.object(proof, '_OPTIMIZER_LEGACY_SOURCE_RECONSTRUCTIONS', certificates),
          patch.object(proof, '_reviewed_source_group', side_effect=lambda scope: groups[scope]),
          patch.object(Path, 'read_bytes', fixture_bytes)):
        yield parts, predecessors


class OptimizerExecutionEquivalenceTests(unittest.TestCase):
    def tearDown(self):
        contracts.replay_implementation_sha256.cache_clear()
        contracts.portfolio_candidate_execution_sha256.cache_clear()

    def _source_parts(self):
        owners = execution_source_inventory('replay')
        parts = {name: contracts._source_owner_attestation(ROOT / name)[1] for name in owners}
        parts['@execution_sources'] = contracts.canonical_json_sha256(list(owners))
        parts['core/ranking_policy.py'] = proof.reviewed_ranking_source_sha256(
            parts['core/ranking_policy.py'], project_root=ROOT)
        return parts

    def test_disabled_candidate_cannot_authorize_any_source(self):
        with patch.object(proof, '_OPTIMIZER_EXECUTION_REVIEW_ENABLED', False):
            for name, pins in proof._OPTIMIZER_EXECUTION_PHYSICAL_PINS.items():
                for current in pins:
                    self.assertEqual(proof._reviewed_optimizer_execution_sha256(name, current), current)
            self.assertEqual(proof.reviewed_replay_predecessor_sources({}, project_root=ROOT), {})

    def test_known_physical_sources_and_unknown_mutations(self):
        with patch.object(proof, '_OPTIMIZER_EXECUTION_REVIEW_ENABLED', True):
            for name, pins in proof._OPTIMIZER_EXECUTION_PHYSICAL_PINS.items():
                for admitted, previous in pins.items():
                    self.assertEqual(proof._reviewed_optimizer_execution_sha256(name, admitted), previous)
                raw = (ROOT / name).read_bytes()
                current = sha256(raw).hexdigest()
                resource = proof._independent_queue_resource_predecessor(name, raw)
                syntax_owner = proof._calculation_syntax_owner_certificate(name)
                if syntax_owner is not None:
                    resource = syntax_owner[1]
                predecessor = current if resource is None else resource
                # A later correctness repair is not required to match a past
                # engineering equivalence certificate. Unknown bytes stay live.
                self.assertEqual(proof.reviewed_execution_source_sha256(name, current),
                                 pins.get(predecessor, predecessor), name)
                mutation = sha256(raw + b'\n_UNKNOWN_EXECUTION_EDIT = True\n').hexdigest()
                self.assertNotEqual(current, mutation)
                self.assertEqual(proof.reviewed_execution_source_sha256(name, mutation), mutation)

    def test_queue_capacity_is_literal_only_and_cannot_hide_unknown_config(self):
        name = 'config/training_performance_policy.py'
        raw = (ROOT / name).read_bytes()
        import ast
        tree = ast.parse(raw)
        knob = 'OPTIMIZER_INDEPENDENT_SEED_FOLD_GLOBAL_WORKERS'
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == knob
                                  for target in node.targets))
        declaration = ast.get_source_segment(raw.decode(), assignment).encode()
        expected = proof._independent_queue_resource_predecessor(name, raw)
        self.assertIsNotNone(expected)
        for value, admitted in ((1, True), (64, True), ('int(6)', False),
                                ('True', False), (0, False), (65, False)):
            changed = raw.replace(declaration, f'{knob} = {value}'.encode())
            observed = proof._independent_queue_resource_predecessor(name, changed)
            self.assertEqual(observed, expected if admitted else None)
        for tail in (b'\n_UNKNOWN_TRAINING_SETTING = 1\n', b'\n' + declaration + b'\n'):
            self.assertIsNone(proof._independent_queue_resource_predecessor(name, raw + tail))

    def test_queue_resolver_requires_exact_body_and_complete_predecessor(self):
        name = 'core/training_performance.py'
        raw = (ROOT / name).read_bytes()
        self.assertIsNotNone(proof._independent_queue_resource_predecessor(name, raw))
        resolver = b'def resolve_optimizer_independent_seed_fold_global_workers(environ=None) -> int:'
        changed = raw.replace(resolver, resolver + b'\n    return 2')
        self.assertIsNone(proof._independent_queue_resource_predecessor(name, changed))
        self.assertIsNone(proof._independent_queue_resource_predecessor(
            name, raw + b'\n_UNKNOWN_RESOURCE_CONSUMER = True\n'))
        self.assertIsNone(proof._independent_queue_resource_predecessor(
            name, raw.replace(b'"OPTIMIZER_ROLLING_FOLD_WORKERS"', b'"UNKNOWN_WORKER_OVERRIDE"')))

    def test_unknown_resource_source_cannot_inherit_syntax_group(self):
        name = 'core/training_performance.py'
        path = ROOT / name
        raw = path.read_bytes()
        mutate = raw + b'\n_UNKNOWN_RESOURCE_CONSUMER = True\n'
        # Warm the live group first; a cached known version cannot admit edits.
        proof._reviewed_source_group('portfolio_candidates')
        original = Path.read_bytes
        with patch.object(Path, 'read_bytes', lambda p: mutate if p == path else original(p)):
            self.assertEqual(proof.reviewed_execution_source_sha256(name, sha256(mutate).hexdigest()),
                             sha256(mutate).hexdigest())
            self.assertNotEqual(proof._reviewed_source_group('portfolio_candidates')['current'][name],
                                contracts._source_content_attestation(mutate, is_python=True)[1])

    def test_resource_syntax_cache_keys_complete_bytes_and_returns_immutable_digest(self):
        from core import source_calculation_syntax as syntax
        calculate = proof._independent_queue_resource_syntax_sha256
        calculate.cache_clear()
        first, changed = b'VALUE = 1\n', b'VALUE = 2\n'
        self.assertEqual(len(first), len(changed))
        try:
            with patch.object(syntax, 'calculation_syntax_attestation', wraps=syntax.calculation_syntax_attestation) as parse:
                expected = calculate(first)
                for _ in range(5):
                    self.assertEqual(calculate(bytes(bytearray(first))), expected)
                self.assertEqual(parse.call_count, 1)
                self.assertIsInstance(expected, str)
                self.assertNotEqual(calculate(changed), expected)
                self.assertEqual(parse.call_count, 2)
                # Exercise the real group reader as well: bypassing this cache
                # at the call site must not reintroduce repeated AST work.
                scope = 'portfolio_candidates'
                snapshot = proof._reviewed_source_group(scope)
                admitted = sum(relative in snapshot['current']
                               and proof._independent_queue_resource_certificate(relative) is not None
                               for relative in proof._INDEPENDENT_QUEUE_RESOURCE_PREDECESSORS)
                self.assertGreater(admitted, 0)
                for _ in range(5):
                    self.assertEqual(proof._reviewed_source_group(scope), snapshot)
                self.assertEqual(parse.call_count, 2 + admitted)
        finally:
            calculate.cache_clear()

    def test_calculation_owner_extraction_requires_entire_helper_and_provider(self):
        owner = (ROOT / 'services/research/oracle_artifact_contract.py').read_bytes()
        helper = (ROOT / 'core/source_calculation_syntax.py').read_bytes()
        # AI註: The current owner includes the approved market execution and
        # receipt contract, so its real semantic change cannot inherit the
        # historical extraction-only proof. Historical pins stay unchanged.
        self.assertIn(b"market_execution_inputs", owner)
        self.assertIsNone(proof._calculation_syntax_owner_predecessor(owner, helper))
        for mutation in (
            helper + b'\n_UNKNOWN_HELPER_GLOBAL = True\n',
            helper.replace(b'return payload, canonical_json_sha256(payload)', b'return payload, "0" * 64'),
        ):
            self.assertIsNone(proof._calculation_syntax_owner_predecessor(owner, mutation))
        self.assertIsNone(proof._calculation_syntax_owner_predecessor(
            owner + b'\n_UNKNOWN_SOURCE_SCOPE = True\n', helper))

    def test_calculation_source_aliases_share_one_low_level_owner(self):
        from core import source_calculation_syntax as owner
        self.assertIs(contracts._CalculationSyntax, owner._CalculationSyntax)
        self.assertIs(contracts._syntax_payload, owner._syntax_payload)

    def test_complete_group_reconstructs_only_certified_predecessor(self):
        with isolated_reviewed_group() as (parts, predecessors):
            restored = proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT)
            self.assertEqual(set(restored), set(predecessors))
            for name, (source, syntax) in restored.items():
                self.assertEqual(source, predecessors[name])
                self.assertEqual(sha256(source.encode()).hexdigest(),
                                 proof._OPTIMIZER_LEGACY_SOURCE_RECONSTRUCTIONS[name]['predecessor_lf_sha256'])
                self.assertEqual(contracts._source_content_attestation(source, is_python=True)[1], syntax)

    def test_origin_and_history_correctness_revision_does_not_inherit_old_proof(self):
        with patch.object(proof, '_OPTIMIZER_EXECUTION_REVIEW_ENABLED', True):
            parts = self._source_parts()
            self.assertIn('core/portfolio_origin_context.py', parts)
            self.assertEqual(proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT), {})

    def test_unknown_owner_helper_or_dependency_graph_is_live(self):
        with isolated_reviewed_group() as (parts, _):
            self.assertTrue(proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT))
            for name in ('core/price_utils.py', 'core/portfolio_entry_selection_common.py', '@execution_sources'):
                altered = {**parts, name: 'f' * 64}
                self.assertNotEqual(parts, altered)
                self.assertEqual(proof.reviewed_replay_predecessor_sources(altered, project_root=ROOT), {})
            self.assertEqual(proof.reviewed_replay_predecessor_sources(
                {**parts, 'core/new_helper.py': 'f' * 64}, project_root=ROOT), {})
            missing = dict(parts); missing.pop('core/price_utils.py')
            self.assertEqual(proof.reviewed_replay_predecessor_sources(missing, project_root=ROOT), {})
            self.assertEqual(proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT.parent), {})

    def test_physical_unknown_edit_cannot_inherit_known_syntax(self):
        path = ROOT / 'core/price_utils.py'
        with isolated_reviewed_group() as (parts, _):
            original = Path.read_bytes
            raw = original(path)
            mutation = raw + b'\n_UNKNOWN_PHYSICAL_EDIT = True\n'
            self.assertNotEqual(raw, mutation)
            self.assertTrue(proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT))
            with patch.object(Path, 'read_bytes', lambda p: mutation if p == path else original(p)):
                self.assertEqual(proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT), {})

    def test_reconstruction_hash_mismatch_fails_closed(self):
        name = 'core/price_utils.py'
        with isolated_reviewed_group() as (parts, _):
            self.assertTrue(proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT))
            corrupt = {**proof._OPTIMIZER_LEGACY_SOURCE_RECONSTRUCTIONS[name], 'predecessor_lf_sha256': '0' * 64}
            with patch.dict(proof._OPTIMIZER_LEGACY_SOURCE_RECONSTRUCTIONS, {name: corrupt}):
                self.assertEqual(proof.reviewed_replay_predecessor_sources(parts, project_root=ROOT), {})


if __name__ == '__main__':
    unittest.main()
