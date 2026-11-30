"""Explicit build admission for isolated Oracle fixtures, never production IO.

Runtime gate tests use unittest.TestCase directly. Numerical/source mutation
tests retain all real contract and legacy-origin validators; this fixture seam
only avoids depending on a developer checkout's published current certificate.
"""
from contextlib import contextmanager
from unittest import TestCase
from unittest.mock import patch


@contextmanager
def oracle_fixture_build():
    from services.research.oracle_result_contract import oracle_component_revisions
    with patch("services.research.oracle_build_attestation.require_oracle_build_attestation",
               return_value={"component_revisions": oracle_component_revisions(),
                             "legacy_origins": {}, "fixture_only": True}):
        yield


class OracleFixtureTestCase(TestCase):
    def run(self, result=None):
        with oracle_fixture_build():
            return super().run(result)


def historical_mintrade40_oracle_definition(testcase):
    """AI: Isolate archived 40D recipes without reviving retired model arms."""
    from dataclasses import replace
    from config import research_summary as summary_cfg
    from core.audit_policy import get_reusable_audit_definitions
    from services.audit import target_oracle_romd as oracle
    from services.audit import oracle_execution_policy as execution_policy

    retired = {"DailyUniversal_MinTrade40_NetR",
               "DailyUniversal_MinTrade40_NetR_Direct"}
    archived = tuple(dict(row["oracle"]) for row in summary_cfg.RESEARCH_SUMMARY_ROWS
                     if not row.get("enabled", True)
                     and row.get("oracle", {}).get("target") in retired)
    testcase.assertEqual({row["target"] for row in archived}, retired)
    active = next(d for d in get_reusable_audit_definitions("breakout_quality")
                  if d.audit_type == oracle.SUPPORTED_AUDIT_TYPE)
    original = next(definition for scope, definition in oracle._oracle_strategy_scopes(active)
                    if scope == "Breakout")
    settings, baseline, exact = oracle._contract(original)
    direct = oracle._direct_arm(original, settings, baseline, exact)
    source = {
        **original.source,
        "exact_arm_id": exact.arm_id, "direct_arm_id": direct.arm_id,
        "historical_only_oracle_targets": {
            key: value for key, value in original.source["historical_only_oracle_targets"].items()
            if key not in retired},
        "oracle_comparisons": (*original.source["oracle_comparisons"], *archived),
    }
    registry = execution_policy.AUDIT_REUSABLE_REPORTS
    historical_registry = {**registry, "breakout_quality": {
        **registry["breakout_quality"], "target_oracle_romd": {
            **registry["breakout_quality"]["target_oracle_romd"], "source": source}}}
    # AI: A perfect-score fixture needs the immutable Target recipe, not a
    # historical fitted-model binding or an enabled C119/C120 strategy.
    rows = tuple({"enabled": True, "oracle": dict(group["oracle"])}
                 if group.get("oracle", {}).get("target") in retired else group
                 for group in summary_cfg.RESEARCH_SUMMARY_ROWS)
    for obj, attr, value in (
        (execution_policy, "AUDIT_REUSABLE_REPORTS", historical_registry),
        (summary_cfg, "RESEARCH_SUMMARY_ROWS", rows),
        (oracle, "_ORACLE_DEFAULT_COMPARISONS", (*oracle._ORACLE_DEFAULT_COMPARISONS, *archived)),
        (oracle, "_ORACLE_RETIRED_TARGETS", frozenset(
            name for name in oracle._ORACLE_RETIRED_TARGETS if name not in retired)),
    ):
        handle = patch.object(obj, attr, value)
        handle.start()
        testcase.addCleanup(handle.stop)
    return replace(original, source=source)
