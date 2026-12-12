from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from .checks import raises_expected, bind_synthetic_case, bind_checks

from .synthetic_breakout_quality_support import add_check


def validate_breakout_quality_audit_framework_contract_case(_base_params):
    from config.audit import AUDIT_OUTPUT_ROOT
    from core.audit_policy import (
        get_audit_definitions,
        get_audit_module_ids,
        get_enabled_audit_definitions,
        get_reusable_audit_definitions,
        validate_audit_config,
    )
    from services.audit.catalog import (
        AUDIT_CATALOG,
        get_domain_cli_commands,
        get_audit_method,
        validate_audit_catalog,
    )
    from services.audit.runner import (
        collect_audit_status, collect_audit_preparation_plan, run_enabled_audits,
    )

    case_id = "AUDIT_FRAMEWORK"
    results, summary, check, check_true = bind_synthetic_case(case_id, "synthetic_breakout_quality")

    validate_audit_config()
    definitions = get_audit_definitions("breakout_quality")
    enabled = get_enabled_audit_definitions("breakout_quality")
    validate_audit_catalog(definitions)

    import config.audit as audit_cfg
    import core.audit_registry as audit_registry

    # AI: Exercise every registered route, including non-formal Audit CLIs.
    # This checks catalog authorization, not an arbitrary-Python sandbox.
    from dataclasses import replace
    for audit_type, entry in AUDIT_CATALOG.items():
        with patch.dict(AUDIT_CATALOG, {
            audit_type: replace(entry, read_only=False),
        }):
            rejected = raises_expected(ValueError, validate_audit_catalog)
        check_true(f"audit_catalog_rejects_non_read_only_{audit_type}", rejected)

    from core.audit_policy import AuditDefinition
    from services.audit.catalog import get_audit_handler
    unknown = "unregistered_candidate_model_comparison"
    while unknown in AUDIT_CATALOG:
        unknown += "_new"
    candidate = AuditDefinition(
        module_id="breakout_quality", audit_id="synthetic_unregistered_candidate",
        enabled=True, audit_type=unknown, description="synthetic candidate",
        source={}, dimensions={}, outcomes={}, output_subdir="synthetic/one_time",
    )
    check_true(
        "one_time_output_path_does_not_register_a_candidate_comparison_handler",
        raises_expected(ValueError, lambda: get_audit_handler(candidate)),
    )

    # AI: Registry-driven authorization checks use isolated evidence only.
    # A missing/stale source cannot dispatch even a registered Audit handler.
    registered = tuple(
        definition
        for module_id in get_audit_module_ids()
        for definition in (*get_audit_definitions(module_id),
                           *get_reusable_audit_definitions(module_id))
    )
    for definition in registered:
        with TemporaryDirectory(prefix="synthetic_audit_authorization_") as root_text:
            source_path = Path(root_text) / "existing_source.json"
            source_path.write_text("{}", encoding="utf-8")
            for source_state in ("MISSING", "STALE", "INCOMPATIBLE"):
                snapshot = {
                    "module_id": definition.module_id, "method_id": None,
                    "audit_id": definition.audit_id, "overall_status": "BLOCKED",
                    "rows": [{"audit_id": definition.audit_id, "enabled": True,
                              "status": source_state, "reason": source_state,
                              "source": {"path": str(source_path)}}],
                }
                with patch("services.audit.runner._definitions_for_method",
                           return_value=(definition,)), patch(
                    "services.audit.runner.collect_audit_status", return_value=snapshot,
                ), patch("services.audit.catalog.AuditCatalogEntry.load_run_handler") as dispatch:
                    plan = collect_audit_preparation_plan(
                        definition.module_id, project_root=Path(root_text),
                        audit_id=definition.audit_id, status_snapshot=snapshot,
                    )
                    blocked = raises_expected(RuntimeError, lambda: run_enabled_audits(
                        definition.module_id, project_root=Path(root_text),
                        audit_id=definition.audit_id, quiet=True,
                    ))
                check_true(
                    f"audit_existing_source_{definition.audit_id}_{source_state}_cannot_build_or_dispatch",
                    bool(plan.actions)
                    and all(action.action == "BLOCKED" and action.builder_type is None
                            for action in plan.actions)
                    and blocked and dispatch.call_count == 0,
                )

    check_true(
        "formal_audit_registry_and_user_policy_have_single_owners",
        bool(
            get_audit_module_ids()[0] == "breakout_quality"
            and len(definitions) >= len(enabled)
            and AUDIT_OUTPUT_ROOT == "outputs/audit"
            and not hasattr(audit_cfg, "AUDIT_MODULES")
            and hasattr(audit_registry, "AUDIT_MODULES")
        ),
    )

    # Synthetic contract checks must not read the developer's current research artifacts.
    # Using an isolated root keeps runtime status validation deterministic and bounded even
    # when the real project contains large Strategy Compare / Audit sidecars.
    with TemporaryDirectory(prefix="synthetic_audit_status_") as status_root_text:
        status = collect_audit_status(
            module_id="breakout_quality",
            project_root=Path(status_root_text),
        )
    expected_overall = (
        "DISABLED"
        if not enabled
        else "READY"
        if all(
            row.get("status") == "READY"
            for row in (status.get("rows") or [])
            if bool(row.get("enabled"))
        )
        else "BLOCKED"
    )
    check(
        "audit_runner_overall_status_follows_current_enabled_definitions_without_fixed_audit_id",
        expected_overall,
        status.get("overall_status"),
    )

    commands = get_domain_cli_commands("breakout_quality")
    check_true(
        "research_point_in_time_score_validation_remains_catalogued",
        "audit-point-in-time-scores" in commands,
    )
    # Registered formal capabilities, rather than a fixed list of historical
    # report names, define the reusable inventory. One-time Audit may be empty.
    expected_reusable_types = {
        item.audit_type for item in AUDIT_CATALOG.values()
        if item.formal and item.domain == "breakout_quality" and item.method_id
        and not get_audit_method(item.method_id).one_time_only
    }
    check_true(
        "retired_one_time_studies_do_not_change_reusable_audit_contract",
        len(definitions) == len(enabled)
        and {entry.report_type for entry in get_reusable_audit_definitions("breakout_quality")}
        == expected_reusable_types,
    )

    import apps.research as research_app

    import services.audit.runner as audit_runner

    audit_menu_console = io.StringIO()
    with patch.object(audit_runner, "get_audit_definitions", return_value=()), patch(
        "builtins.input", return_value="0"
    ), redirect_stdout(audit_menu_console):
        audit_menu_rc = research_app._audit_menu()
    audit_menu_text = audit_menu_console.getvalue()
    check_true(
        "research_audit_menu_separates_reusable_one_time_and_history_without_settings_submenu",
        audit_menu_rc == 0
        and "可重複使用的原因分析" in audit_menu_text
        and "一次性專題 Audit" in audit_menu_text
        and "最近結果／歷史 Evidence" in audit_menu_text
        and "查看全部 Audit 設定與工件狀態" not in audit_menu_text,
    )

    empty_one_time_console = io.StringIO()
    # The empty-state check must isolate the registry even if a new one-time
    # experiment is active; do not assert that the live project has zero Audits.
    with patch.object(research_app, "get_audit_definitions", return_value=()), patch(
        "builtins.input", return_value="0"
    ), redirect_stdout(empty_one_time_console):
        research_app._audit_one_time_menu("breakout_quality")
    check_true(
        "empty_one_time_audit_menu_keeps_existing_entry_and_exits_cleanly",
        "=== 一次性專題 Audit ===" in empty_one_time_console.getvalue()
        and "目前沒有一次性 Audit 設定。" in empty_one_time_console.getvalue()
        and "[0]" in empty_one_time_console.getvalue(),
    )

    reusable_console = io.StringIO()
    with patch.object(audit_runner, "get_audit_definitions", return_value=()), patch(
        "builtins.input", side_effect=["1", "0", "0"]
    ), redirect_stdout(reusable_console):
        research_app._audit_menu()
    reusable_text = reusable_console.getvalue()
    check_true(
        "reusable_audit_menu_keeps_registered_reports_visible",
        "Opportunity／Selection Attribution  [已設定]" in reusable_text
        and "Trade Outcome／Path Attribution  [已設定]" in reusable_text
        and "Portfolio／Drawdown Attribution  [已設定]" in reusable_text
        and "DL FIT 年度／有效樣本／Event-Daily Coverage  [已設定]" in reusable_text
        and "Target 驗證" not in reusable_text
        and "Regime／Stability Attribution" not in reusable_text,
    )
    # Target validation has exactly one interactive home at Research [1].
    # The reusable Audit menu no longer shows the same execution route.
    from services.audit.catalog import get_audit_methods
    oracle_method_id = "target_ground_truth_strategy_romd"
    method_ids = [method.method_id for method in get_audit_methods()]
    audit_method_ids = [method.method_id for method in get_audit_methods(menu_location="audit")]
    research_method_ids = [method.method_id for method in get_audit_methods(menu_location="research_root")]
    check_true(
        "oracle_formal_target_route_appears_only_at_research_root",
        method_ids.count(oracle_method_id) == 1
        and research_method_ids == [oracle_method_id]
        and oracle_method_id not in audit_method_ids,
    )
    # Research [1] -> Target Validation [1] shows the Target x Seed matrix
    # BEFORE the one execution approval, even if Min/Full inputs are missing.
    from services.audit import target_oracle_romd as oracle_handler
    from services.audit.target_oracle_romd import render_replay_preflight
    from services.research import target_oracle_application as oracle_application
    from core.audit_registry import (
        oracle_baseline_arm_ids, oracle_comparison_key, oracle_parameter_family,
        oracle_target_semantics, oracle_display_strategy,
        resolve_current_oracle_comparisons,
    )
    from core.training_policy import get_robustness_benchmark_policy_snapshot
    registered_oracle = oracle_application.get_formal_oracle_definition("breakout_quality")
    benchmark = get_robustness_benchmark_policy_snapshot()
    benchmark_seeds = tuple(benchmark["resolved_seeds"])
    assert benchmark_seeds, "Current Oracle benchmark requires at least one seed"

    # Research [1] owns a single approval for *every* registered Oracle
    # parameter family. Derive the fixture from the canonical family registry,
    # so independently fitted Daily/Min and future approved controls cannot
    # silently escape prerequisite verification.
    current_rows = resolve_current_oracle_comparisons(registered_oracle.source)
    baselines = oracle_baseline_arm_ids(registered_oracle.source)
    sampled_rows = {
        family: next(row for row in current_rows
                     if oracle_parameter_family(row) == family)
        for family in baselines
    }
    parameter_plans = {
        baselines[family]: {
            "seed_set": benchmark_seeds,
            "missing": (),
            "producer_kwargs": {"benchmark_id": benchmark["benchmark_id"],
                                "training_profile_id": f"synthetic_{family}"},
        }
        for family in sampled_rows
    }
    existing_targets = tuple(
        target for family, row in sampled_rows.items()
        for target in (baselines[family], oracle_comparison_key(row))
    )
    target_baselines = {
        target: baselines[family]
        for family, row in sampled_rows.items()
        for target in (baselines[family], oracle_comparison_key(row))
    }
    old_decisions = {
        (seed, target): (
            "REUSE" if target == target_baselines[target] else "RUN"
        )
        for seed in benchmark_seeds for target in existing_targets
    }
    min_plan = parameter_plans[baselines["min"]]
    preview_plan = {
        "status": "PREVIEW",
        "seed_set": benchmark_seeds,
        "missing_p16": min_plan["missing"],
        "producer_kwargs": min_plan["producer_kwargs"],
        "parameter_plans": parameter_plans,
        "targets": existing_targets, "preflight": old_decisions,
    }
    from core.strategy_compare_registry import STRATEGY_COMPARE_ARMS as current_arms
    names = {base: base for family, base in baselines.items() if family in sampled_rows}
    strategies = {
        base: oracle_display_strategy(
            strategy=str(current_arms[base].get("entry_strategy", "Breakout")),
            parameter_family=family,
        )
        for family, base in baselines.items() if family in sampled_rows
    }
    selectors = {base: "-" for base in names}
    for family, row in sampled_rows.items():
        key = oracle_comparison_key(row)
        names[key], selectors[key], entry = oracle_target_semantics(row)
        strategies[key] = oracle_display_strategy(
            strategy=entry, parameter_family=family,
        )
    preview = render_replay_preflight(
        label="Fixed", seeds=list(benchmark_seeds),
        targets=list(existing_targets), decisions=old_decisions,
        strategies=strategies, display_targets=names, selectors=selectors,
    )
    # The approved preview must be exactly the matrix printed by [1][1],
    # not an unrelated placeholder string that defeats menu/approval assertions.
    preview_plan["text"] = preview
    route_console = io.StringIO()
    prompts = []
    executions = []
    # Root Target -> Oracle approval Enter -> Research root 0.
    # Menu navigation must not count
    # as a second execution authorization.
    answers = iter(["2", "", "0"])

    def input_after_plan(prompt):
        prompts.append((prompt, preview in route_console.getvalue()))
        return next(answers)

    def fake_target_runner(*args, **kwargs):
        assert kwargs["preflight_display"] == "summary"
        assert kwargs["approved_replay_decisions"] == preview_plan["preflight"]
        assert kwargs["preflight_approval"](preview)
        executions.append("replayed missing arms")
        print("[RUN] Target seed=11 | no completed local result")
        return {"target_oracle_romd": {"status": "COMPLETED"}}

    with patch("builtins.input", side_effect=input_after_plan), \
         patch.object(research_app, "render_audit_status") as expensive_status, \
         patch.object(oracle_handler, "preview_oracle_replay_plan", return_value=preview_plan) as preview_owner, \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as ensure, \
         patch.object(research_app, "run_enabled_audits", side_effect=fake_target_runner) as oracle_runner, \
         patch.object(research_app, "render_latest_audit_summary", return_value="LATEST"), \
         redirect_stdout(route_console):
        route_rc = research_app._interactive_menu()
    root_text = route_console.getvalue()
    check_true(
        "target_validation_runs_once_from_research_target_root",
        route_rc == 0 and preview_owner.call_count == 1
        and ensure.call_count == 1 and oracle_runner.call_count == 1
        and oracle_runner.call_args.kwargs.get("method_id") == oracle_method_id
        and callable(oracle_runner.call_args.kwargs.get("preflight_approval"))
        and oracle_runner.call_args.kwargs.get("preflight_display") == "summary"
        and "before_replay" not in oracle_runner.call_args.kwargs
        and not expensive_status.called
        and "[1]" in root_text and "Target 驗證" in root_text
        and "Summary" in root_text
        and "[3]" in root_text and "模型訓練／驗證" in root_text
        and "[6]" in root_text and "Audit／診斷" in root_text
        and "[10]" in root_text and "策略升格" in root_text,
    )
    check_true(
        "target_validation_verifies_both_parameter_family_plans_before_replay",
        ensure.call_count == 1
        and ensure.call_args.kwargs.get("approved_plan") is preview_plan
        and set(preview_plan["parameter_plans"]) == set(baselines.values())
        and all(f"前置 {base}：" not in root_text for base in baselines.values())
        and preview_plan["parameter_plans"][baselines["min"]]["producer_kwargs"]
            != preview_plan["parameter_plans"][baselines["full"]]["producer_kwargs"],
    )
    check_true(
        "target_validation_only_one_confirm_even_if_verified_run_count_changes",
        len(prompts) == 3
        and not prompts[0][1] and prompts[1][1]
        and "必要參數自動補建" in prompts[1][0]
        and all("輸入 RUN" not in prompt for prompt, _ in prompts)
        and root_text.count(preview) == 1
        and "P16 前置工件計畫" not in root_text
        and root_text.index(preview) < root_text.index("[RUN] Target")
        and executions == ["replayed missing arms"]
        and "LATEST" in root_text,
    )

    # A missing legal Full/P17 seed is a canonical Optimizer prerequisite,
    # not an authorization failure.  The unchanged four-seed matrix and single
    # approval must authorize the producer before the Portfolio consumer.
    pending_seed = benchmark_seeds[-1]
    pending_plan = {
        **preview_plan,
        "parameter_plans": {
            **preview_plan["parameter_plans"],
            baselines["full"]: {
                **preview_plan["parameter_plans"][baselines["full"]],
                "missing": (pending_seed,),
            },
        },
    }
    pending_decisions = dict(preview_plan["preflight"])
    for target, base in target_baselines.items():
        if base == baselines["full"]:
            pending_decisions[(pending_seed, target)] = "RUN"
    pending_plan["preflight"] = pending_decisions
    pending_preview = render_replay_preflight(
        label="Fixed", seeds=list(benchmark_seeds),
        targets=list(existing_targets), decisions=pending_decisions,
        strategies=strategies, display_targets=names, selectors=selectors,
    )
    pending_plan["text"] = pending_preview
    pending_console = io.StringIO()
    pending_events = []

    def pending_input(prompt):
        pending_events.append(("approval", pending_preview in pending_console.getvalue()))
        return ""

    def pending_ensure(*args, **kwargs):
        assert kwargs["approved_plan"] is pending_plan
        pending_events.append(("optimizer", True))
        return {"reused": len(benchmark_seeds) * len(baselines) - 1,
                "built_or_repaired": 1}

    def pending_replay(*args, **kwargs):
        assert kwargs["approved_replay_decisions"] == pending_decisions
        pending_events.append(("replay", True))
        return {"target_oracle_romd": {"status": "COMPLETED"}}

    with patch.object(oracle_handler, "preview_oracle_replay_plan", return_value=pending_plan), \
         patch("builtins.input", side_effect=pending_input) as prompt, \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters",
                      side_effect=pending_ensure) as verifier, \
         patch.object(research_app, "run_enabled_audits", side_effect=pending_replay) as replay, \
         patch.object(research_app, "render_latest_audit_summary", return_value="LATEST"), \
         redirect_stdout(pending_console):
        research_app._run_reusable_audit_method("breakout_quality", oracle_method_id)
    check_true(
        "target_missing_full_parameter_delegates_to_optimizer_before_replay",
        prompt.call_count == 1 and verifier.call_count == 1 and replay.call_count == 1
        and pending_events == [("approval", True), ("optimizer", True), ("replay", True)]
        and f"[參數前置待補] {baselines['full']}" in pending_console.getvalue()
        and "Optimizer 自動補建" in pending_console.getvalue()
        and pending_console.getvalue().count(pending_preview) == 1,
    )

    # A genuine scientific/identity conflict must still prevent approval,
    # canonical Optimizer delegation and downstream Replay. Do not convert it
    # to an untrusted RUN just because a seed-specific file is unavailable.
    from services.audit.target_oracle_romd import OracleBlockedError
    blocked_console = io.StringIO()
    with patch.object(oracle_handler, "preview_oracle_replay_plan",
                      side_effect=OracleBlockedError("P17 parameter scientific identity conflict")), \
         patch("builtins.input", side_effect=AssertionError("conflict must not prompt")) as prompt, \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as verifier, \
         patch.object(research_app, "run_enabled_audits") as replay, \
         redirect_stdout(blocked_console):
        blocked_before_approval = raises_expected(
            OracleBlockedError,
            lambda: research_app._run_reusable_audit_method("breakout_quality", oracle_method_id),
        )
    check_true(
        "target_parameter_identity_conflict_blocks_before_optimizer_or_replay",
        blocked_before_approval and prompt.call_count == 0
        and verifier.call_count == 0 and replay.call_count == 0,
    )

    # The default root Summary must only consume existing reports; navigating
    # to the overview is not authorization to FIT, build P16, or run Replay.
    from services.research import target_dl_overview
    overview_console = io.StringIO()
    with patch("builtins.input", side_effect=["", "7", "9", "0", "0"]) as overview_input, \
         patch.object(target_dl_overview, "load_target_dl_overview", return_value={"rows": [], "verified_at": "fixture"}) as collector, \
         patch.object(target_dl_overview, "render_target_dl_overview", return_value="SYNTHETIC_OVERVIEW") as renderer, \
         patch.object(research_app, "_run_reusable_audit_method", side_effect=AssertionError("Unexpected Oracle")) as oracle_entry, \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as producer, \
         patch.object(research_app, "run_enabled_audits") as replay, \
         redirect_stdout(overview_console):
        overview_rc = research_app._interactive_menu()
    check_true(
        "summary_root_is_read_only_and_returns_to_research",
        overview_rc == 0 and overview_input.call_count == 5
        and collector.call_count == 1 and renderer.call_count == 3
        and collector.call_args.args == (research_app.PROJECT_ROOT,)
        and collector.call_args.kwargs == {"refresh": False}
        and all(call.args == ({"rows": [], "verified_at": "fixture"},) for call in renderer.call_args_list)
        and [call.kwargs.get("sort_by") for call in renderer.call_args_list]
            == ["oracle_romd", "rolling_robustness_mean_romd", "strategy"]
        and overview_console.getvalue().count("SYNTHETIC_OVERVIEW") == 3
        and len([line for line in overview_console.getvalue().splitlines()
                 if "[1]Strategy [2]Selector [3]DL Target [4]Rank DL" in line
                 and "[5]Positive DL [6]Rolling ρ [7]Mean RoMD [8]Oracle RoMD" in line
                 and "[9]策略編號 ↑" in line
                 and "[0]返回" in line]) == 3
        and "[9]Win Rate" not in overview_console.getvalue()
        and "[8]Oracle RoMD" in overview_console.getvalue()
        and "[7]Mean RoMD" in overview_console.getvalue()
        and "[4]Rank DL" in overview_console.getvalue()
        and "[5]Positive DL" in overview_console.getvalue()
        and "[6]Rolling ρ" in overview_console.getvalue()
        and "Summary" in overview_console.getvalue()
        and oracle_entry.call_count == 0
        and producer.call_count == 0 and replay.call_count == 0,
    )

    from core.research_report_contract import target_dl_summary_sort_columns
    check(
        "summary_visible_columns_and_sort_menu_match_authorized_order",
        (("策略編號", "Strategy", "Selector", "DL Target", "Rank DL", "Positive DL",
          "Rolling ρ", "Robustness ρ", "Rolling RoMD", "Robustness RoMD", "Mean RoMD",
          "Oracle RoMD", "Win Rate"),
         ("Strategy", "Selector", "DL Target", "Rank DL", "Positive DL",
          "Rolling ρ", "Mean RoMD", "Oracle RoMD", "策略編號")),
        (target_dl_overview.table_contract(
            target_dl_overview.REPORT_ID, "comparison", "target_dl").headers,
         tuple(col.label for col in target_dl_summary_sort_columns())),
    )
    # Oracle RoMD and Win Rate are the last two visible metrics. Win Rate must
    # remain display-only; Strategy ID follows the eight existing sort choices.
    oracle_sort_keys = [column.key for column in target_dl_summary_sort_columns()]
    check_true(
        "summary_oracle_visible_once_and_strategy_id_is_ninth_sort_choice",
        oracle_sort_keys.count("oracle_romd") == 1
        and "win_rate_pct" not in oracle_sort_keys
        and len(oracle_sort_keys) == len(set(oracle_sort_keys)) == 9
        and oracle_sort_keys[-1] == "strategy"
        and target_dl_overview.table_contract(
            target_dl_overview.REPORT_ID, "comparison", "target_dl"
        ).headers[-3:] == ("Mean RoMD", "Oracle RoMD", "Win Rate"),
    )
    oracle_example = target_dl_overview.render_target_dl_overview({
        "rows": [{
            "strategy": "SYNTHETIC", "entry_strategy": "Daily", "selector": "Direct",
            "target": "Synthetic", "rolling_robustness_mean_romd": 1.23,
            "oracle_romd": 987.65, "win_rate_pct": 99.71,
        }],
        "oracle": {"benchmark": "synthetic", "seeds": (), "period": "", "path": "synthetic"},
    })
    check_true(
        "summary_oracle_numeric_value_rendered_at_end",
        "987.65" in oracle_example and "1.23" in oracle_example
        and oracle_example.splitlines()[-1].split()[-3:] == ["1.23", "987.65", "99.71%"],
    )
    no_oracle_example = target_dl_overview.render_target_dl_overview({
        "rows": [{
            "strategy": "CONTROL", "entry_strategy": "Breakout", "selector": "Default",
            "target": "", "rolling_robustness_mean_romd": 2.0,
            "oracle_romd": None, "win_rate_pct": None,
        }],
        "oracle": {"benchmark": "synthetic", "seeds": (), "period": "", "path": "synthetic"},
    })
    check_true(
        "summary_missing_oracle_win_rate_remains_blank_not_zero",
        "0.00%" not in no_oracle_example
        and "Win Rate" in no_oracle_example
        and "CONTROL" in no_oracle_example,
    )
    # AI: 2026-11-09 console regression. The earlier Summary highlighted the
    # rolling-only subgroup's 6.29 and 3.28 although they were neither the
    # highest nor the lowest visible Mean RoMD. Keep subgroup scientific
    # eligibility, but never add a second colored pair within one column.
    mean_color_rows = []
    for arm_id, mean, robust, oracle, win_rate in (
        ("C106", 11.34, 12.17, 21.92, 50.49),
        ("C112", 2.64, 2.73, 98.76, 59.61),
        ("C168", 6.29, None, None, None),
        ("C172", 3.28, None, 2450.16, 100.0),
        ("C169", 3.71, None, 6087.97, 88.38),
        ("C153", 7.64, 6.22, 9.83, 43.25),
    ):
        comparable = robust is not None
        mean_color_rows.append({
            "strategy": arm_id, "entry_strategy": "Synthetic",
            "selector": "Direct", "target": "", "model": "",
            "positive_model": "", "rolling_rho": None,
            "robustness_rho": None, "rho_seeds": (),
            "rolling_romd": mean, "robustness_romd": robust,
            "romd_seeds": (1, 2, 3, 4) if comparable else (),
            "romd_benchmark": "end_to_end_v1" if comparable else "",
            "rolling_robustness_mean_romd": mean,
            "oracle_romd": oracle, "win_rate_pct": win_rate,
        })
    with patch.object(
        target_dl_overview, "styled_signal",
        side_effect=lambda value, signal, **kwargs: f"<{signal}>{value}</{signal}>",
    ):
        color_report = target_dl_overview.render_target_dl_overview({
            "rows": mean_color_rows,
            "oracle": {"benchmark": "end_to_end_v1", "seeds": (1, 2, 3, 4),
                       "period": "2021-2026", "path": "synthetic"},
        }, sort_by="rolling_robustness_mean_romd")
    colored_by_arm = {
        row.split()[0]: row for row in color_report.splitlines()
        if row.startswith(tuple(r["strategy"] for r in mean_color_rows))
    }
    check_true(
        "summary_only_global_extrema_colored_not_rolling_only_subgroup_extrema",
        len(colored_by_arm) == len(mean_color_rows)
        and "<positive>11.34</positive>" in colored_by_arm["C106"]
        and "<negative>2.64</negative>" in colored_by_arm["C112"]
        and "6.29" in colored_by_arm["C168"]
        and "3.28" in colored_by_arm["C172"]
        and "<positive>6.29</positive>" not in colored_by_arm["C168"]
        and "<negative>3.28</negative>" not in colored_by_arm["C172"]
        and "<positive>6087.97</positive>" in colored_by_arm["C169"]
        and "<negative>9.83</negative>" in colored_by_arm["C153"]
        and "2450.16" in colored_by_arm["C172"]
        and "<positive>2450.16</positive>" not in colored_by_arm["C172"]
        and "<positive>100.00%</positive>" in colored_by_arm["C172"],
    )

    # A requested sort remains the primary key; the approved Mean RoMD is
    # the secondary key for every other column, including text and missing.
    from core.report_metrics import weighted_rolling_robustness_romd
    synthetic_sort_rows = [
        {"target": "A", "oracle_romd": 9.0, "rolling_romd": 5.0,
         "rolling_robustness_mean_romd": -3.0},
        {"target": "B", "oracle_romd": 9.0, "rolling_romd": 5.0,
         "rolling_robustness_mean_romd": 4.0},
        {"target": "C", "oracle_romd": 9.0, "rolling_romd": 5.0,
         "rolling_robustness_mean_romd": None},
        {"target": "D", "oracle_romd": 10.0, "rolling_romd": None,
         "rolling_robustness_mean_romd": 5.0},
    ]
    ordered = lambda column: [row["target"] for row in
                            target_dl_overview.sort_target_dl_overview_rows(
                                synthetic_sort_rows, column_key=column)]
    check_true(
        "summary_selected_primary_then_mean_romd_descending_and_missing_last",
        ordered("oracle_romd") == ["D", "B", "A", "C"]
        and ordered("rolling_romd") == ["B", "A", "C", "D"]
        and ordered("rolling_robustness_mean_romd") == ["D", "B", "A", "C"]
        and ordered("target") == ["D", "C", "B", "A"]
        and all(
            len(target_dl_overview.sort_target_dl_overview_rows(
                synthetic_sort_rows, column_key=column.key)) == 4
            for column in target_dl_overview.table_contract(
                target_dl_overview.REPORT_ID, "comparison", "target_dl").columns
        ),
    )
    strategy_rows = [
        {"strategy": "C100", "rolling_robustness_mean_romd": 100.0},
        {"strategy": "C10", "rolling_robustness_mean_romd": 10.0},
        {"strategy": None, "rolling_robustness_mean_romd": 999.0},
        {"strategy": "C2", "rolling_robustness_mean_romd": 2.0},
        {"strategy": "C9", "rolling_robustness_mean_romd": None},
        {"strategy": "C2", "rolling_robustness_mean_romd": 20.0},
    ]
    strategy_order = target_dl_overview.sort_target_dl_overview_rows(
        strategy_rows, column_key="strategy",
    )
    check_true(
        "summary_strategy_ids_numeric_ascending_then_mean_descending_missing_last",
        [row["strategy"] for row in strategy_order] == ["C2", "C2", "C9", "C10", "C100", None]
        and [row["rolling_robustness_mean_romd"] for row in strategy_order[:2]] == [20.0, 2.0],
    )
    strategy_rendered = target_dl_overview.render_target_dl_overview({
        "rows": strategy_rows,
        "oracle": {"benchmark": "synthetic", "seeds": (), "period": "", "path": "synthetic"},
    }, sort_by="strategy")
    check_true("summary_strategy_id_sort_direction_is_visible", "策略編號 ↑" in strategy_rendered)
    selector_rows = [
        {"target": "Exact", "selector": "Exact", "rolling_robustness_mean_romd": 100.0},
        {"target": "DirectA", "selector": "Direct", "rolling_robustness_mean_romd": 1.0},
        {"target": "DirectB", "selector": "Direct", "rolling_robustness_mean_romd": 5.0},
        {"target": "Other", "selector": "-", "rolling_robustness_mean_romd": 200.0},
        {"target": "Missing", "selector": None, "rolling_robustness_mean_romd": 300.0},
    ]
    check_true(
        "summary_selector_direct_before_exact_then_mean_romd_descending",
        [row["target"] for row in target_dl_overview.sort_target_dl_overview_rows(
            selector_rows, column_key="selector"
        )] == ["DirectB", "DirectA", "Exact", "Other", "Missing"],
    )
    check_true(
        "summary_mean_romd_one_rolling_and_actual_seed_count",
        weighted_rolling_robustness_romd(4.0, 5.0, 4) == 4.8
        and abs(weighted_rolling_robustness_romd(4.0, 5.0, 8) - 44/9) < 1e-12
        and weighted_rolling_robustness_romd(4.0, None, 0) == 4.0
        and weighted_rolling_robustness_romd(None, 5.0, 4) is None,
    )
    compact = target_dl_overview.render_target_dl_overview({
        "rows": [], "oracle": {"benchmark": "", "seeds": (), "period": "", "path": None},
    })
    check_true(
        "summary_no_legacy_footer_or_duplicate_mean_label",
        "Mean RoMD" in compact
        and "Rolling/Robustness 均值" not in compact
        and "Model Robustness:" not in compact
        and "Strategy Robustness:" not in compact
        and "Source: Oracle audit.json" not in compact
        and "Only Rolling =>" not in compact,
    )

    # The roster, rather than artifact availability or a second model list,
    # defines every current workflow. Exercise both addition and removal in
    # isolation without writing a model, replay or scientific result.
    from config import research_summary as summary_cfg
    from core.research_summary import (
        get_research_summary_rows, get_research_summary_model_profiles,
        get_research_summary_strategy_arm_ids, get_research_summary_oracle_comparisons,
    )
    from core.breakout_quality_policy import get_breakout_quality_model_test_settings
    from core.breakout_quality_registry import (
        SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES,
        get_continuous_ranker_research_spec,
        get_breakout_quality_experiment_profile,
        CONTINUOUS_RANKER_TRAINING_OBJECTIVES,
    )
    from core.strategy_compare_policy import get_strategy_comparison_settings
    from config.strategy_compare import (
        STRATEGY_COMPARE_CURRENT_OOS_PROFILE, STRATEGY_COMPARE_CURRENT_ROLLING_PROFILE,
    )
    from core.audit_registry import resolve_current_oracle_comparisons
    import shutil

    original_rows = get_research_summary_rows()
    # AI: Keep disabled historical source recipes when overriding the current roster.
    registered_rows = tuple(summary_cfg.RESEARCH_SUMMARY_ROWS)
    pairs = get_research_summary_model_profiles()
    arms = set(get_research_summary_strategy_arm_ids())
    selected_profiles = {profile for _name, profile in pairs}
    extra_profile = next(profile for profile in SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES
                         if profile not in selected_profiles
                         and get_breakout_quality_experiment_profile(profile).training_objective
                         in CONTINUOUS_RANKER_TRAINING_OBJECTIVES)
    extra_pair = (get_continuous_ranker_research_spec(extra_profile).model_research_id, extra_profile)
    with TemporaryDirectory(prefix="synthetic_summary_roster_") as root_text:
        root = Path(root_text)
        ledger = Path("doc/scientific_contracts/REPORT_CONTRACT_VERSIONS.json")
        (root / ledger).parent.mkdir(parents=True)
        shutil.copy2(research_app.PROJECT_ROOT / ledger, root / ledger)
        before = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
        snapshot = target_dl_overview.collect_target_dl_overview(root)
        visible_models = {row[field] for row in snapshot["rows"]
                          for field in ("model", "positive_model") if row[field]}
        visible_arms = {row["strategy"] for row in snapshot["rows"] if row["strategy"]}
        check_true("summary_missing_artifacts_keep_all_declared_models_and_strategies",
                   visible_models == {name for name, _profile in pairs} and visible_arms == arms
                   and all(row["oracle_romd"] is None and row["rolling_romd"] is None
                           for row in snapshot["rows"])
                   and before == sorted(path.relative_to(root).as_posix() for path in root.rglob("*")))
        # A single display projection owns independent scientific Target,
        # Daily entry policy, selector, and model. Derive the expected current
        # Daily treatments from the active roster and the independent registry
        # owners; retired arms must never be required by this synthetic.
        from core.strategy_compare_registry import (
            STRATEGY_COMPARE_ARMS, STRATEGY_EXPERIMENTAL_PARAM_SOURCES,
        )
        from config.strategy_params import STRATEGY_PARAM_PROFILES
        from core.research_summary import (
            get_research_summary_baseline_arm_ids, research_summary_target_label,
        )
        from core.audit_registry import oracle_display_target

        by_arm = {row["strategy"]: row for row in snapshot["rows"] if row["strategy"]}
        expected_daily = {}
        for group in original_rows:
            bindings = tuple(group.get("bindings", ()))
            members = (({"arm_id": group["arm_id"]},) if "arm_id" in group else bindings)
            for binding in members:
                arm_id = binding.get("arm_id")
                if not arm_id:
                    continue
                arm = STRATEGY_COMPARE_ARMS[arm_id]
                if arm.get("entry_strategy") != "Daily":
                    continue
                source = STRATEGY_EXPERIMENTAL_PARAM_SOURCES[arm["param_source"]]
                profile_id = source["builder"]["options"]["training_profile_id"]
                profile = STRATEGY_PARAM_PROFILES[profile_id]
                param_set = profile["parameter_set_identity"]
                expected_daily[arm_id] = (
                    oracle_display_target(group["oracle"]) if "oracle" in group else
                    research_summary_target_label(
                        str(group.get("display_target") or ""),
                        parameter_version=param_set.removeprefix("PARAM-"),
                    ),
                    f"Daily ({profile['filter_profile'].capitalize()}/{param_set.removeprefix('PARAM-')})",
                    ("Default" if not arm.get("dl_enabled") else
                     "Direct" if arm.get("dl_runtime_mode") ==
                         "resource-aware-continuous-score-no-k-no-r0" else "Exact"),
                    binding.get("rank_model", ("",))[0],
                    binding.get("positive_model", ("",))[0],
                )
        actual_daily = {
            arm_id: tuple(by_arm[arm_id][key] for key in (
                "target", "entry_strategy", "selector", "model", "positive_model",
            )) if arm_id in by_arm else None
            for arm_id in expected_daily
        }
        check_true(
            "summary_daily_fitted_parameter_target_strategy_selector_separated",
            bool(expected_daily)
            and set(expected_daily) == {
                arm_id for arm_id in arms
                if STRATEGY_COMPARE_ARMS[arm_id].get("entry_strategy") == "Daily"
            }
            and actual_daily == expected_daily,
        )
        control_arms = tuple(get_research_summary_baseline_arm_ids().values())
        c98_source = STRATEGY_EXPERIMENTAL_PARAM_SOURCES[
            STRATEGY_COMPARE_ARMS["C98"]["param_source"]
        ]
        c98_profile = STRATEGY_PARAM_PROFILES[
            c98_source["builder"]["options"]["training_profile_id"]
        ]
        expected_unscored_breakout = (
            f"Breakout ({c98_profile['filter_profile'].capitalize()}/"
            f"{c98_profile['parameter_set_identity'].removeprefix('PARAM-')})"
        )
        check_true("summary_no_dl_controls_have_no_target_and_other_targets_preserved",
                   all(by_arm[arm]["target"] == ""
                           and by_arm[arm]["selector"] == "Default"
                           for arm in control_arms)
                   and by_arm["C98"]["entry_strategy"] == expected_unscored_breakout
                   and by_arm["C103"]["target"] == "D40 Safety + Conditional MFE")
        corrupted = tuple({**group, "display_target": "T40 × Daily (Full/P20)"}
                          if any(binding.get("arm_id") == "C169"
                                 for binding in group.get("bindings", ())) else group
                          for group in registered_rows)
        with patch.object(summary_cfg, "RESEARCH_SUMMARY_ROWS", corrupted):
            check_true("summary_composite_target_override_rejected_on_roster_load",
                       raises_expected(ValueError, get_research_summary_rows))
        wrong_target = tuple({**group, "display_target": "R40"}
                             if any(binding.get("arm_id") == "C169"
                                    for binding in group.get("bindings", ())) else group
                             for group in registered_rows)
        with patch.object(summary_cfg, "RESEARCH_SUMMARY_ROWS", wrong_target):
            check_true("summary_target_must_match_scientific_model_target",
                       raises_expected(ValueError, lambda: target_dl_overview.collect_target_dl_overview(root)))
        invalid_no_dl_target = tuple({**group, "display_target": "T40"}
                                     if group.get("arm_id") == "C168" else group
                                     for group in registered_rows)
        with patch.object(summary_cfg, "RESEARCH_SUMMARY_ROWS", invalid_no_dl_target):
            check_true("summary_no_dl_arm_must_not_fabricate_target",
                       raises_expected(ValueError, lambda: target_dl_overview.collect_target_dl_overview(root)))
        from services.research.target_dl_overview import _summary_entry_label
        daily_arm = STRATEGY_COMPARE_ARMS["C169"]
        param_source_id = daily_arm["param_source"]
        param_source = STRATEGY_EXPERIMENTAL_PARAM_SOURCES[param_source_id]
        profile_id = param_source["builder"]["options"]["training_profile_id"]
        original_profile = STRATEGY_PARAM_PROFILES[profile_id]
        # Use a currently registered, different Daily parameter set rather
        # than assuming that P19 is a future, unused scientific identity.
        alternative_parameter_set = next(
            profile["parameter_set_identity"]
            for key, profile in STRATEGY_PARAM_PROFILES.items()
            if key != profile_id and profile.get("strategy_id") == "daily"
            and profile.get("parameter_set_identity") != original_profile["parameter_set_identity"]
        )
        with patch.dict(STRATEGY_PARAM_PROFILES, {profile_id: {
                **original_profile, "parameter_set_identity": alternative_parameter_set,
        }}):
            check_true("summary_daily_parameter_profile_source_mismatch_fails_closed",
                       raises_expected(ValueError, lambda: _summary_entry_label(daily_arm, family="min")))
        # The display name follows new legitimate registered parameter IDs;
        # it is not hardwired to P18 or inferred from an arm's descriptive name.
        from copy import deepcopy
        upgraded_source = deepcopy(param_source)
        upgraded_source["artifact_contract"]["breakout_quality_param_adaptation"]["parameter_set"] = alternative_parameter_set
        with patch.dict(STRATEGY_EXPERIMENTAL_PARAM_SOURCES,
                        {param_source_id: upgraded_source}), patch.dict(
                            STRATEGY_PARAM_PROFILES, {profile_id: {
                                **original_profile, "parameter_set_identity": alternative_parameter_set,
                            }}):
            check("summary_new_registered_daily_parameter_id_auto_labels_strategy",
                  (f"Daily ({original_profile['filter_profile'].capitalize()}/{alternative_parameter_set.removeprefix('PARAM-')})", True),
                  _summary_entry_label(daily_arm, family="min"))
        # A model-only addition belongs in Summary and all model comparisons;
        # it does not invent an Oracle, strategy arm, or execution permission.
        with patch.object(summary_cfg, "RESEARCH_SUMMARY_ROWS", (
                *registered_rows, {"bindings": ({"rank_model": extra_pair},)},
        )):
            extra_report = target_dl_overview.collect_target_dl_overview(root)
            check_true("summary_model_only_addition_is_shared_without_inventing_strategy_or_oracle",
                       extra_pair in get_breakout_quality_model_test_settings().model_profiles
                       and set(get_research_summary_strategy_arm_ids()) == arms
                       and any(row["model"] == extra_pair[0] and not row["strategy"]
                               and row["entry_strategy"] == "" and row["selector"] == ""
                               and row["oracle_romd"] is None for row in extra_report["rows"]))
        # Pick a configured, isolated Oracle/model group dynamically. Removing
        # its source and Direct variants must change all three workflows once.
        from config.breakout_quality import BREAKOUT_QUALITY_MODEL_RESEARCH_MODEL_PROFILE
        active_profile = BREAKOUT_QUALITY_MODEL_RESEARCH_MODEL_PROFILE[1]
        # AI: Removing a Rank group also removes its Positive bindings. Keep
        # every group containing the selected Training Model in either role.
        protected_rank_profiles = {
            binding["rank_model"][1]
            for group in original_rows
            if any(binding.get(role, (None, None))[1] == active_profile
                   for binding in group.get("bindings", ())
                   for role in ("rank_model", "positive_model"))
            for binding in group.get("bindings", ()) if binding.get("rank_model")
        }
        removable = next(profile for _name, profile in pairs
                         if profile != active_profile and profile not in protected_rank_profiles
                         and any("oracle" in group and group.get("bindings")
                                 and all(binding.get("rank_model", (None, None))[1] == profile
                                         for binding in group["bindings"]) for group in original_rows)
                         and all(all(binding.get("rank_model", (None, None))[1] == profile
                                     for binding in group.get("bindings", ()))
                                 for group in original_rows
                                 if any(binding.get("rank_model", (None, None))[1] == profile
                                        for binding in group.get("bindings", ()))))
        removed = [group for group in original_rows if any(
            binding.get("rank_model", (None, None))[1] == removable
            for binding in group.get("bindings", ()))]
        # Expand active template bindings only for the expected ID set; mutate the
        # canonical raw roster by its model binding, not by expanded dict
        # equality (template normalization injects oracle metadata).
        remaining = tuple(group for group in registered_rows if not any(
            binding.get("rank_model", (None, None))[1] == removable
            for binding in group.get("bindings", ())
        ))
        removed_arms = {binding["arm_id"] for group in removed
                        for binding in group.get("bindings", ()) if binding.get("arm_id")}
        with patch.object(summary_cfg, "RESEARCH_SUMMARY_ROWS", remaining):
            check_true("summary_removal_preserves_selected_training_model_in_either_role",
                       tuple(BREAKOUT_QUALITY_MODEL_RESEARCH_MODEL_PROFILE)
                       in get_research_summary_model_profiles())
            current_definition = oracle_application.get_formal_oracle_definition("breakout_quality")
            updated = target_dl_overview.collect_target_dl_overview(root)
            updated_arms = {row["strategy"] for row in updated["rows"] if row["strategy"]}
            check_true("summary_unscored_controls_survive_removal_of_all_family_oracles",
                       set(get_research_summary_baseline_arm_ids().values()) <= updated_arms)
            check_true("summary_removal_updates_target_model_and_both_strategy_modes",
                       removable not in {profile for _name, profile
                                         in get_breakout_quality_model_test_settings().model_profiles}
                       and resolve_current_oracle_comparisons(current_definition.source)
                           == get_research_summary_oracle_comparisons()
                       and all({arm.arm_id for arm in get_strategy_comparison_settings(mode).enabled_arms}
                               == arms - removed_arms
                               for mode in (STRATEGY_COMPARE_CURRENT_OOS_PROFILE,
                                            STRATEGY_COMPARE_CURRENT_ROLLING_PROFILE))
                       and {row["strategy"] for row in updated["rows"] if row["strategy"]}
                           == arms - removed_arms)

    # A successful collection can still be partial. Never transplant old values
    # into a different binding or promote a partial refresh over a verified one.
    with TemporaryDirectory(prefix="summary_coverage_") as root_text:
        root = Path(root_text)
        path = root / target_dl_overview.SUMMARY_SNAPSHOT_PATH
        def publish(rows):
            with patch.object(target_dl_overview, "collect_target_dl_overview",
                              return_value={"rows": rows, "oracle": {}}):
                return target_dl_overview.load_target_dl_overview(root, refresh=True)

        first = {"strategy": "A", "model": "rank", "rolling_rho": 0.0,
                 "rolling_romd": 1.0, "robustness_rho": 0.2, "robustness_romd": 1.5}
        second = {"strategy": "B", "model": "other", "rolling_romd": 2.0}
        with patch.object(target_dl_overview, "get_research_summary_strategy_arm_ids", return_value=("A", "B")):
            publish([first])
            original = path.read_bytes()
            for key in ("rolling_rho", "rolling_romd", "robustness_rho", "robustness_romd"):
                check_true(f"summary_missing_prior_{key}_refuses_update",
                           raises_expected(RuntimeError, lambda: publish([second, {**first, key: None}]))
                           and path.read_bytes() == original)
            check_true("summary_dropped_active_row_refuses_update",
                       raises_expected(RuntimeError, lambda: publish([second])) and path.read_bytes() == original)
            with patch.object(target_dl_overview, "collect_target_dl_overview", side_effect=PermissionError):
                check_true("summary_denied_read_refuses_update",
                           raises_expected(RuntimeError, lambda: target_dl_overview.load_target_dl_overview(
                               root, refresh=True)) and path.read_bytes() == original)
            changed = {**first, "rolling_romd": -1.0}
            check_true("summary_new_single_seed_and_changed_value_publish",
                       publish([second, changed])["rows"] == [second, changed])
        with patch.object(target_dl_overview, "get_research_summary_strategy_arm_ids", return_value=("B",)):
            rebound = {"strategy": "B", "model": "replacement", "rolling_romd": None}
            check_true("summary_retired_and_rebound_do_not_inherit_evidence",
                       publish([rebound])["rows"] == [rebound])

    # Existing work types retain their menu keys when a retired entry is removed.
    root_handlers = {
        "1": "_show_research_summary",
        "2": "_target_validation_menu",
        "3": "_run_model_training_menu",
        "4": "_run_optimizer",
        "5": "_strategy_compare_menu",
        "6": "_audit_menu",
        "8": "_show_research_status",
        "9": "_market_data_menu",
        "10": "_strategy_promotion_menu",
    }
    from contextlib import ExitStack
    with ExitStack() as stack:
        handlers = [stack.enter_context(patch.object(research_app, name, return_value=0))
                    for name in root_handlers.values()]
        stack.enter_context(patch("builtins.input", side_effect=[*root_handlers, "7", "0"]))
        stack.enter_context(redirect_stdout(io.StringIO()))
        menu_rc = research_app._interactive_menu()
    check_true("research_root_menu_preserves_current_keys_without_dispatching_removed_key",
               menu_rc == 0 and all(handler.call_count == 1 for handler in handlers))

    # Drive the real menu: the Summary displayed after Target must be read anew.
    run_order = []
    def stage_result(name, result):
        run_order.append(name)
        print(f"report-{name}")
        return result

    with ExitStack() as stack:
        stack.enter_context(patch("builtins.input", side_effect=["1", "v", "0"]))
        collect = stack.enter_context(patch.object(
            target_dl_overview, "load_target_dl_overview", side_effect=[{"verified_at": "initial"}, {"verified_at": "updated"}]))
        stack.enter_context(patch.object(
            target_dl_overview, "render_target_dl_overview", side_effect=lambda report, **kw: report["verified_at"]))
        stack.enter_context(patch.object(research_app, "_run_model_cli",
            side_effect=lambda args: stage_result(args[-1], 0)))
        strategy_step = stack.enter_context(patch.object(research_app, "_run_current_comparison",
            side_effect=lambda **kw: stage_result("strategy", {"result": "ok"})))
        robustness_step = stack.enter_context(patch.object(research_app, "_run_current_robustness",
            side_effect=lambda **kw: stage_result("robustness", {"result": "ok"})))
        target_step = stack.enter_context(patch.object(research_app, "_run_reusable_audit_method",
            side_effect=lambda *args, **kw: stage_result("target", 0)))
        output = stack.enter_context(redirect_stdout(io.StringIO()))
        menu_rc = research_app._interactive_menu()
    _, rolling_mode = research_app._current_strategy_mode_rows()
    expected_order = ["rolling", "strategy", "rolling-robustness", "robustness", "target"]
    transcript = output.getvalue()
    check_true("summary_verify_dispatches_native_rolling_work_and_displays_each_result_before_next_step",
               menu_rc == 0 and run_order == expected_order and collect.call_count == 2
               and [call.kwargs for call in collect.call_args_list] == [{"refresh": False}, {"refresh": True}]
               and strategy_step.call_args.kwargs == {
                   "profile_id": rolling_mode["profile_id"], "confirm": False, "compact": True}
               and robustness_step.call_args.kwargs == {
                   "robustness_id": rolling_mode["robustness_id"], "confirm": False, "compact": True}
               and target_step.call_args.kwargs == {"one_click": True}
               and all(transcript.index(f"[{index}/6]") < transcript.index(f"report-{name}\n")
                       < transcript.index(f"[{index + 1}/6]")
                       for index, name in enumerate(expected_order, start=1))
               and transcript.index("[6/6]") < transcript.index("updated"))
    # Rolling-only uses the same native producers and fresh Summary, with no
    # Robustness or Oracle side effects even when those results are missing.
    run_order.clear()
    with ExitStack() as stack:
        stack.enter_context(patch("builtins.input", side_effect=["1", "R", "0"]))
        collect = stack.enter_context(patch.object(
            target_dl_overview, "load_target_dl_overview", side_effect=[{"verified_at": "initial"}, {"verified_at": "updated"}]))
        stack.enter_context(patch.object(
            target_dl_overview, "render_target_dl_overview", side_effect=lambda report, **kw: report["verified_at"]))
        model_step = stack.enter_context(patch.object(research_app, "_run_model_cli",
            side_effect=lambda args: stage_result(args[-1], 0)))
        strategy_step = stack.enter_context(patch.object(research_app, "_run_current_comparison",
            side_effect=lambda **kw: stage_result("strategy", {"result": "ok"})))
        robustness_step = stack.enter_context(patch.object(research_app, "_run_current_robustness"))
        target_step = stack.enter_context(patch.object(research_app, "_run_reusable_audit_method"))
        output = stack.enter_context(redirect_stdout(io.StringIO()))
        menu_rc = research_app._interactive_menu()
    transcript = output.getvalue()
    check_true("summary_rolling_only_menu_runs_native_rolling_then_fresh_summary_without_robustness_or_target",
               menu_rc == 0 and run_order == ["rolling", "strategy"] and collect.call_count == 2
               and [call.kwargs for call in collect.call_args_list] == [{"refresh": False}, {"refresh": True}]
               and model_step.call_count == 1 and model_step.call_args.args == (["compare", "rolling"],)
               and strategy_step.call_args.kwargs == {
                   "profile_id": rolling_mode["profile_id"], "confirm": False, "compact": True}
               and not robustness_step.called and not target_step.called
               and "[R]Rolling only 驗證" in transcript
               and all(transcript.index(f"[{index}/3]") < transcript.index(f"report-{name}\n")
                       < transcript.index(f"[{index + 1}/3]")
                       for index, name in enumerate(run_order, start=1))
               and transcript.index("[3/3]") < transcript.index("updated"))
    with patch.object(research_app, "_run_summary_verification", return_value=0) as verify:
        cli_rc = research_app.main(["research", "summary", "verify", "--rolling-only"])
    check_true("summary_rolling_only_cli_shares_menu_workflow",
               cli_rc == 0 and verify.call_args.kwargs == {"rolling_only": True})
    for suffix in ([], ["--rolling-only"]):
        with patch.object(research_app, "_run_model_cli", return_value=2), \
             patch.object(research_app, "_run_current_comparison") as later_step, \
             patch.object(research_app, "_show_research_summary") as final_step, \
             redirect_stdout(io.StringIO()):
            failed_rc = research_app.main(["research", "summary", "verify", *suffix])
        check_true("summary_verify_stops_after_unsuccessful_producer" + ("_rolling_only" if suffix else ""),
                   failed_rc == 2 and not later_step.called and not final_step.called)
    for failure in ("empty_result", "exception"):
        with patch.object(research_app, "_run_model_cli", return_value=0), \
             patch.object(research_app, "_run_current_comparison", return_value={},
                          side_effect=RuntimeError("producer failed") if failure == "exception" else None), \
             patch.object(research_app, "_show_research_summary") as final_step, \
             redirect_stdout(io.StringIO()):
            blocked = raises_expected(RuntimeError, lambda: research_app.main(
                ["research", "summary", "verify", "--rolling-only"]))
        check_true("summary_rolling_only_failed_strategy_stops_summary_" + failure,
                   blocked and not final_step.called)

    from services.research import breakout_quality_application as model_application
    from services.research import strategy_compare_application as strategy_application
    import sys

    class TerminalOutput(io.StringIO):
        def isatty(self):
            return True

    terminal = TerminalOutput()
    def failed_model(*args, **kwargs):
        assert sys.stdout.isatty()
        print("MODEL_FAILURE_DETAIL")
        return 2

    with redirect_stdout(terminal), patch.object(
        model_application, "_run_configured_model_comparison", side_effect=failed_model,
    ):
        compact_rc = model_application.run_summary_model_comparison(robustness=False)
        with strategy_application._strategy_console(True) as report_output:
            terminal_preserved = sys.stdout.isatty()
            print("HIDDEN_PRODUCER_CHATTER")
            report_output("OFFICIAL_STRATEGY_REPORT")
    check_true("summary_compact_output_preserves_terminal_and_failure_diagnostics",
               compact_rc == 2 and terminal_preserved
               and "MODEL_FAILURE_DETAIL" in terminal.getvalue()
               and "OFFICIAL_STRATEGY_REPORT" in terminal.getvalue()
               and "HIDDEN_PRODUCER_CHATTER" not in terminal.getvalue())

    # Cancel leaves both Optimizer and Replay untouched. The visible matrix is
    # a scientific read-only plan, not a parameter file-existence inventory.
    cancellation = io.StringIO()
    with patch("builtins.input", return_value="0") as cancel_input, \
         patch.object(oracle_handler, "preview_oracle_replay_plan", return_value=preview_plan), \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as producer, \
         patch.object(research_app, "render_audit_status") as status, \
         patch.object(research_app, "run_enabled_audits") as cancelled_runner, \
         patch.object(research_app, "render_latest_audit_summary") as latest, \
         redirect_stdout(cancellation):
        research_app._run_reusable_audit_method("breakout_quality", oracle_method_id)
    check_true(
        "target_single_enter_cancel_is_before_any_expensive_work",
        cancel_input.call_count == 1 and producer.call_count == 0
        and cancelled_runner.call_count == 0
        and not latest.called and not status.called
        and cancellation.getvalue().count(preview) == 1
        and "未授權執行" in cancellation.getvalue(),
    )

    # Interactive Target [1] route regression belongs to this explicit
    # application-entry contract, not the domain-only Oracle synthetic suite.
    # Keep the original one-prompt cancellation invariant separately asserted.
    check_true(
        "target_first_one_prompt_cancel_does_not_fit_or_replay",
        cancel_input.call_count == 1
        and producer.call_count == 0
        and cancelled_runner.call_count == 0
        and not latest.called
        and not status.called
        and cancellation.getvalue().count(preview) == 1
        and "未授權執行" in cancellation.getvalue(),
    )

    # The formal audit has to reconstruct full Replay identities after P16
    # BUILD. If that check requires new work outside the approved matrix,
    # block rather than implicitly expanding authorized RUN.
    verified_calls = []
    def changed_plan(*args, **kwargs):
        verified_calls.append(kwargs)
        assert kwargs["approved_replay_decisions"] == preview_plan["preflight"]
        raise RuntimeError("Target 授權後執行身份改變，Replay已停止")
    changed_plan_console = io.StringIO()
    with patch("builtins.input", return_value="") as single_input, \
         patch.object(oracle_handler, "preview_oracle_replay_plan", return_value=preview_plan), \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as producer, \
         patch.object(research_app, "run_enabled_audits", side_effect=changed_plan), \
         patch.object(research_app, "render_latest_audit_summary") as latest, \
         redirect_stdout(changed_plan_console):
        changed_plan_refused = raises_expected(
            RuntimeError,
            lambda: research_app._run_reusable_audit_method("breakout_quality", oracle_method_id),
        )
    check_true(
        "target_exact_verified_plan_runs_without_more_confirmation",
        changed_plan_refused and single_input.call_count == 1
        and producer.call_count == 1 and len(verified_calls) == 1
        and changed_plan_console.getvalue().count(preview) == 1
        and not latest.called,
    )

    # No Target/Portfolio execution is permitted on the preauthorization side.
    missing_truth_view = io.StringIO()
    truth_prompts = []
    def abort_after_matrix(prompt):
        truth_prompts.append((prompt, preview in missing_truth_view.getvalue()))
        return "0"
    with patch.object(oracle_handler, "preview_oracle_replay_plan", return_value=preview_plan) as planner, \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as producer, \
         patch.object(oracle_handler, "_execute_single_stage_missing") as expensive, \
         patch("builtins.input", side_effect=abort_after_matrix), \
         redirect_stdout(missing_truth_view):
        research_app._run_reusable_audit_method("breakout_quality", oracle_method_id)
    check_true(
        "target_missing_truth_shows_certified_reuse_run_matrix_before_first_and_only_approval",
        len(truth_prompts) == 1 and truth_prompts[0][1]
        and "必要參數自動補建" in truth_prompts[0][0]
        and "P16 前置工件計畫" not in missing_truth_view.getvalue()
        and missing_truth_view.getvalue().count(preview) == 1
        and planner.call_count == 1 and producer.call_count == 0 and expensive.call_count == 0,
    )

    one_stage = io.StringIO()
    approvals = []
    def one_stage_input(prompt):
        approvals.append((prompt, preview in one_stage.getvalue()))
        return ""
    def one_stage_runner(*args, **kwargs):
        assert kwargs["approved_replay_decisions"] == preview_plan["preflight"]
        assert kwargs["preflight_approval"](preview)
        print("[RUN] only missing Portfolio")
        return {"target_oracle_romd": {"status": "COMPLETED"}}
    with patch("builtins.input", side_effect=one_stage_input), \
         patch.object(oracle_handler, "preview_oracle_replay_plan", return_value=preview_plan), \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as producer, \
         patch.object(research_app, "run_enabled_audits", side_effect=one_stage_runner) as approved_runner, \
         patch.object(research_app, "render_latest_audit_summary", return_value="LATEST") as approved_latest, \
         redirect_stdout(one_stage):
        research_app._run_reusable_audit_method("breakout_quality", oracle_method_id)
    check_true(
        "target_truth_and_portfolio_are_owned_by_one_certified_approval_only",
        len(approvals) == 1 and approvals[0][1]
        and "必要參數自動補建" in approvals[0][0]
        and one_stage.getvalue().count(preview) == 1
        and producer.call_count == 1
        and one_stage.getvalue().index(preview)
            < one_stage.getvalue().index("[RUN] only missing Portfolio"),
    )

    check_true(
        "target_first_approval_checks_same_plan_without_second_prompt",
        len(approvals) == 1
        and approvals[0][1]
        and approved_runner.call_count == 1
        and approved_runner.call_args.kwargs.get("approved_replay_decisions") == preview_plan["preflight"]
        and approved_runner.call_args.kwargs.get("preflight_display") == "summary"
        and approved_latest.call_count == 1
        and producer.call_count == 1
        and one_stage.getvalue().count(preview) == 1
        and one_stage.getvalue().count("LATEST") == 1,
    )

    # Summary's one-click selection authorizes the same preview once. Only a
    # complete result from that invocation may be displayed before continuing.
    batch_console = io.StringIO()
    audit_id = oracle_application.get_formal_oracle_definition("breakout_quality").audit_id
    complete = {"status": "COMPLETED"}
    with patch("builtins.input", side_effect=AssertionError("unexpected second prompt")), \
         patch.object(oracle_handler, "preview_oracle_replay_plan", return_value=preview_plan), \
         patch.object(oracle_application, "ensure_authorized_oracle_parameters") as prepare, \
         patch.object(research_app, "run_enabled_audits", side_effect=[
             {audit_id: complete}, {audit_id: {"status": "CANCELLED"}},
         ]) as replay, \
         patch.object(oracle_handler, "render_result", return_value="CURRENT_TARGET_REPORT") as render, \
         redirect_stdout(batch_console):
        batch = lambda: research_app._run_reusable_audit_method(
            "breakout_quality", oracle_method_id, one_click=True,
        )
        completed = batch() == 0
        cancelled = raises_expected(RuntimeError, batch)
    check_true(
        "summary_target_runs_only_approved_cells_and_shows_completed_report",
        completed and cancelled
        and prepare.call_args.kwargs["approved_plan"] is preview_plan
        and replay.call_args.kwargs["approved_replay_decisions"] is preview_plan["preflight"]
        and replay.call_args.kwargs["quiet"]
        and render.call_count == 1 and render.call_args.args == (complete,)
        and render.call_args.kwargs["target"] == "console"
        and batch_console.getvalue().count("CURRENT_TARGET_REPORT") == 1,
    )

    # A read-only direct Audit invocation still blocks when its P16 is absent;
    # only authorized Research [1] may delegate dependency building.
    with TemporaryDirectory(prefix="synthetic_target_entry_no_fit_") as test_root:
        isolated_root = Path(test_root)
        missing_teacher_status = {
            "overall_status": "BLOCKED",
            "rows": [{
                "enabled": True, "audit_id": "target_oracle_romd",
                "status": "BLOCKED", "reason": "formal Min seed parameter source missing",
            }],
        }
        blocked_text = ""
        with patch.object(audit_runner, "collect_audit_status", return_value=missing_teacher_status), \
             patch("services.research.strategy_compare_preparation.prepare_strategy_parameter_artifacts", side_effect=AssertionError("Unexpected Optimizer")) as optimizer, \
             patch.object(oracle_handler, "run_formal_audit", side_effect=AssertionError("Unexpected Replay")) as replay:
            try:
                audit_runner.run_enabled_audits(
                    "breakout_quality", project_root=isolated_root,
                    method_id=oracle_method_id,
                )
            except RuntimeError as error:
                blocked_text = str(error)
        check_true(
            "research_target_enter_missing_param_source_is_blocked_without_optimizer_or_replay",
            "BLOCKED" in blocked_text and "formal Min seed" in blocked_text
            and optimizer.call_count == 0 and replay.call_count == 0
            and not (isolated_root / "models" / "missing_seed.json").exists(),
        )

    reusable_defs = get_reusable_audit_definitions("breakout_quality")
    check_true(
        "reusable_audit_reports_are_registry_driven_and_not_scientific_aud_ids",
        len(reusable_defs) == len(expected_reusable_types)
        and {item.report_type for item in reusable_defs} == expected_reusable_types
        and len({item.report_id for item in reusable_defs}) == len(reusable_defs)
        and all(not item.report_id.startswith("AUD-") for item in reusable_defs),
    )

    from filters.breakout_quality.mfe_safety_geometry import truth_geometry_5x5
    truth_fixture = pd.DataFrame(
        {
            "ticker": [f"T{i:02d}" for i in range(10)],
            "date": ["2025-01-02"] * 5 + ["2025-01-03"] * 5,
            "safety_percentile": [0.02, 0.22, 0.42, 0.62, 0.82] * 2,
            "mfe_percentile": [0.82, 0.62, 0.42, 0.22, 0.02, 0.02, 0.22, 0.42, 0.62, 0.82],
        }
    )
    subset_keys = truth_fixture.iloc[[0, 4, 5, 9]][["ticker", "date"]].copy()
    subset_geometry = truth_geometry_5x5(truth_fixture, subset_keys)
    subset_cells = subset_geometry.get("cells") or []
    check_true(
        "canonical_truth_5x5_filters_membership_without_subset_rerank",
        subset_geometry.get("percentile_policy")
        == "canonical_daily_universal_percentiles_no_subset_rerank"
        and int(subset_geometry.get("truth_covered_rows", 0) or 0) == 4
        and int(subset_cells[0][4].get("n", 0) or 0) == 1
        and int(subset_cells[4][0].get("n", 0) or 0) == 1
        and int(subset_cells[0][0].get("n", 0) or 0) == 1
        and int(subset_cells[4][4].get("n", 0) or 0) == 1,
    )

    from services.audit.reusable_report import audit_section, render_evidence_rows
    markdown_section = audit_section("Key Evidence", 7, target="markdown")
    markdown_evidence = render_evidence_rows(
        (("Actual joint support", "PRESENT", "Daily/Breakout truth support exists"),),
        target="markdown",
    )
    check_true(
        "reusable_audit_reports_use_shared_colored_sections_and_semantic_evidence_style",
        "#42A5F5" in markdown_section
        and "7. Key Evidence" in markdown_section
        and "#188038" in markdown_evidence
        and "PRESENT" in markdown_evidence,
    )

    from services.audit.selection_membership import build_planned_membership as build_reusable_planned
    no_k_orderable = pd.DataFrame({
        "ticker": ["A", "B"],
        "trade_date": ["2025-01-02", "2025-01-02"],
        "signal_date": ["2025-01-01", "2025-01-01"],
        "breakout_quality_score_date": ["2025-01-01", "2025-01-01"],
        "breakout_quality_score": [0.8, 0.7],
        "breakout_quality_daily_score_percentile": [0.9, 0.6],
    })
    no_k_execution = pd.DataFrame({
        "execution_order": [10, 11],
        "ticker": ["A", "B"],
        "trade_date": ["2025-01-02", "2025-01-02"],
        "signal_date": ["2025-01-01", "2025-01-01"],
        "chosen_qty": [1, 1],
        "entry_filled": [True, False],
    })
    no_k_trace = pd.DataFrame({
        "stage": ["raw_top_n"],
        "stage_rank": [1],
        "ticker": ["A"],
        "trade_date": ["2025-01-02"],
        "signal_date": ["2025-01-01"],
        "breakout_quality_score_date": ["2025-01-01"],
        "breakout_quality_score": [0.8],
        "breakout_quality_daily_score_percentile": [0.9],
    })
    reusable_planned = build_reusable_planned(
        orderable=no_k_orderable,
        execution=no_k_execution,
        selector_trace=no_k_trace,
        final_stage="feasible_ascent_final",
    )
    check_true(
        "reusable_planned_membership_uses_canonical_execution_and_does_not_require_max_dl_final_stage",
        len(reusable_planned) == 2
        and list(reusable_planned["ticker"]) == ["A", "B"]
        and list(reusable_planned["stage_rank"]) == [1, 2]
        and list(reusable_planned["score_percentile"]) == [0.9, 0.6]
        and list(reusable_planned["entry_filled_bool"]) == [True, False]
        and set(reusable_planned["stage"]) == {"planned_execution"},
    )

    from services.audit.selection_membership import event_key_series
    canonical_event_keys = event_key_series(pd.DataFrame({
        "ticker": ["A", "B"],
        "trade_date": ["2025-01-02", "2025-01-03"],
        "signal_date": ["2025-01-01", "2025-01-02"],
    }))
    check_true(
        "reusable_audit_event_identity_has_one_canonical_composition_helper",
        list(canonical_event_keys)
        == ["A|2025-01-02|2025-01-01", "B|2025-01-03|2025-01-02"],
    )

    from services.audit.strategy_compare_source import (
        AuditSourceBlockedError as StrategyAuditSourceBlockedError,
        resolve_strategy_compare_period,
    )
    period_source = SimpleNamespace(
        profile_id="synthetic_profile",
        result={
            "comparison_period": {
                "start": "2025-01-01T12:34:56",
                "end": "2025-01-31T23:59:59",
            }
        },
    )
    check(
        "reusable_audit_comparison_period_uses_one_canonical_source_helper",
        ("2025-01-01", "2025-01-31"),
        resolve_strategy_compare_period(period_source),
    )
    missing_period_blocked = raises_expected(StrategyAuditSourceBlockedError, lambda: resolve_strategy_compare_period(
            SimpleNamespace(profile_id="synthetic_profile", result={})
        ))
    check_true(
        "canonical_reusable_audit_comparison_period_missing_evidence_still_blocks",
        missing_period_blocked,
    )

    audit_root = Path(__file__).resolve().parents[2] / "services" / "audit"
    from tools.validate.source_index import (
        contains_source_expression, imports_symbol_from, read_source_top_level_function_names,
    )
    reusable_period_sources = [
        audit_root / name
        for name in (
            "opportunity_selection.py",
            "trade_outcome_path.py",
            "portfolio_drawdown.py",
        )
    ]
    check_true(
        "reusable_audit_period_consumers_do_not_reimplement_identical_private_period_helpers",
        all(
            contains_source_expression(source_path, "resolve_strategy_compare_period(source)")
            and "_period" not in read_source_top_level_function_names(source_path)
            for source_path in reusable_period_sources
        ),
    )
    trade_path_source = audit_root / "trade_outcome_path.py"
    membership_source = audit_root / "selection_membership.py"
    check_true(
        "trade_path_consumes_membership_event_identity_without_duplicate_event_key_builder",
        contains_source_expression(trade_path_source, "event_key_series(table)")
        and "_event_key" not in read_source_top_level_function_names(trade_path_source)
        and read_source_top_level_function_names(membership_source).count("event_key_series") == 1,
    )

    opportunity_source = (
        Path(__file__).resolve().parents[2]
        / "services"
        / "audit"
        / "opportunity_selection.py"
    )
    check_true(
        "reusable_opportunity_preflight_uses_selector_agnostic_planned_sidecars",
        contains_source_expression(opportunity_source,
            "load_strategy_arm_planned_sidecars(project_root, source=source, arm_id=str(arm_id))")
        and not imports_symbol_from(opportunity_source, "services.audit.strategy_compare_source",
                                    "load_strategy_arm_pipeline_sidecars"),
    )

    from core.strategy_compare_policy import get_strategy_comparison_settings
    from filters.breakout_quality.strategy_compare_contracts import (
        COMPARISON_MODE_SCORE_RANKING,
    )
    from services.audit.strategy_compare_source import (
        StrategyCompareAuditSource,
        load_strategy_arm_planned_sidecars,
        load_strategy_arm_pipeline_sidecars,
        load_strategy_arm_replay_sidecars,
        resolve_strategy_result_dir_for_fingerprint,
    )
    with TemporaryDirectory() as temp_dir_text:
        project_root = Path(temp_dir_text)
        run_dir = project_root / "outputs" / "strategy_compare" / "runs" / "synthetic"
        run_dir.mkdir(parents=True)
        baseline_rows = pd.DataFrame(
            {
                "ticker": ["2330"],
                "signal_date": ["2025-01-02"],
                "breakout_quality_score_date": ["2025-01-01"],
            }
        )
        pair_execution = {}
        for active_arm_id in ("C111", "C112"):
            pair_dir = run_dir / "pairs" / active_arm_id.lower()
            pair_dir.mkdir(parents=True)
            (pair_dir / "strategy_comparison.json").write_text(
                json.dumps({"metadata": {"comparison_mode": COMPARISON_MODE_SCORE_RANKING}}),
                encoding="utf-8",
            )
            baseline_rows.to_csv(
                pair_dir / "no_filter_orderable_candidates.csv",
                index=False,
                encoding="utf-8-sig",
            )
            baseline_rows.to_csv(
                pair_dir / "no_filter_selected_buys.csv",
                index=False,
                encoding="utf-8-sig",
            )
            baseline_rows.to_csv(
                pair_dir / "score_ranking_orderable_candidates.csv",
                index=False,
                encoding="utf-8-sig",
            )
            baseline_rows.to_csv(
                pair_dir / "score_ranking_selected_buys.csv",
                index=False,
                encoding="utf-8-sig",
            )
            pd.DataFrame({
                "Date": ["2025-01-02"],
                "Pre_Market_Free_Slots": [2],
                "Orderable_Candidates": [3],
                "Resource_Aware_Pre_Market_Order_Limit": [1],
                "Resource_Aware_Max_DL_Eligible": [True],
                "Resource_Aware_Direct_Score_Order_Feasible": [False],
                "Resource_Aware_Baseline_Reserved_Milli": [1000],
                "Resource_Aware_Reserved_Milli": [1000],
                "Resource_Aware_Selected": [1],
            }).to_csv(
                pair_dir / "score_ranking_daily_capacity.csv",
                index=False, encoding="utf-8-sig",
            )
            pd.DataFrame({
                "stage": ["raw_top_n"],
                "stage_rank": [1],
                "ticker": ["2330"],
                "trade_date": ["2025-01-02"],
                "signal_date": ["2025-01-02"],
                "breakout_quality_score_date": ["2025-01-01"],
                "pre_market_order_limit": [1],
            }).to_csv(
                pair_dir / "score_ranking_selector_trace.csv",
                index=False, encoding="utf-8-sig",
            )
            pd.DataFrame({
                "ticker": ["2330"],
                "trade_date": ["2025-01-02"],
                "signal_date": ["2025-01-02"],
                "chosen_qty": [1],
                "entry_filled": [True],
            }).to_csv(
                pair_dir / "score_ranking_execution.csv",
                index=False, encoding="utf-8-sig",
            )
            pair_execution[active_arm_id] = {
                "current_pair_dir": str(pair_dir.relative_to(project_root))
            }

        settings = get_strategy_comparison_settings("broker_cash_dl_conversion_oos")
        audit_source = StrategyCompareAuditSource(
            profile_id="broker_cash_dl_conversion_oos",
            settings=settings,
            result_dir=run_dir,
            run_dir=run_dir,
            result={"pair_execution": pair_execution},
            manifest=None,
            config_fingerprint="synthetic",
        )
        unknown_arm = "unregistered_candidate_arm"
        while unknown_arm in settings.arms:
            unknown_arm += "_new"
        candidate_source = replace(audit_source, result={"pair_execution": {
            unknown_arm: next(iter(pair_execution.values())),
        }})
        check_true(
            "audit_existing_pair_files_cannot_register_an_unknown_strategy_arm",
            raises_expected(StrategyAuditSourceBlockedError, lambda:
                load_strategy_arm_replay_sidecars(
                    project_root, source=candidate_source, arm_id=unknown_arm,
                )),
        )
        baseline_evidence = load_strategy_arm_replay_sidecars(
            project_root,
            source=audit_source,
            arm_id="C96",
        )
        active_evidence = load_strategy_arm_replay_sidecars(
            project_root,
            source=audit_source,
            arm_id="C112",
        )
        pipeline_evidence = load_strategy_arm_pipeline_sidecars(
            project_root,
            source=audit_source,
            arm_id="C112",
        )
        planned_evidence = load_strategy_arm_planned_sidecars(
            project_root,
            source=audit_source,
            arm_id="C112",
        )
        check_true(
            "formal_audit_resolves_shared_dl_off_baseline_via_canonical_execution_group_without_replay",
            bool(
                baseline_evidence["prefix"] == "no_filter"
                and baseline_evidence["paired_baseline_resolved"] is True
                and baseline_evidence["pair_execution_source_arm_id"] == "C111"
                and len(baseline_evidence["orderable"]) == 1
                and len(baseline_evidence["selected"]) == 1
                and active_evidence["prefix"] == "score_ranking"
                and active_evidence["paired_baseline_resolved"] is False
                and len(pipeline_evidence["daily_capacity"]) == 1
                and len(pipeline_evidence["selector_trace"]) == 1
                and len(pipeline_evidence["execution"]) == 1
                and "selector_trace" not in planned_evidence
                and "daily_capacity" not in planned_evidence
                and len(planned_evidence["execution"]) == 1
            ),
        )

    with TemporaryDirectory() as retained_temp_text:
        retained_root = Path(retained_temp_text)
        output_root = retained_root / "outputs" / "strategy_compare" / "extending_window" / "oos_2021_forward"
        old_run = output_root / "runs" / "20260825_old"
        new_run = output_root / "runs" / "20260825_new"
        old_run.mkdir(parents=True)
        new_run.mkdir(parents=True)
        (old_run / "strategy_comparison.json").write_text(
            json.dumps({"config_fingerprint": "aaaaaaaaaaaa"}), encoding="utf-8"
        )
        (new_run / "strategy_comparison.json").write_text(
            json.dumps({"config_fingerprint": "bbbbbbbbbbbb"}), encoding="utf-8"
        )
        pinned_run = resolve_strategy_result_dir_for_fingerprint(
            retained_root,
            "outputs/strategy_compare/extending_window/oos_2021_forward",
            config_fingerprint="aaaaaaaaaaaa",
        )
        check_true(
            "retained_audit_resolves_explicit_historical_strategy_fingerprint_instead_of_newer_current_run",
            pinned_run == old_run.resolve(),
        )



    from filters.breakout_quality.strategy_compare_diagnostics import render_mfe_safety_geometry_table
    import filters.breakout_quality.strategy_compare_diagnostics as strategy_diag
    with TemporaryDirectory() as geometry_temp_text:
        geometry_root = Path(geometry_temp_text)
        pair_dir = geometry_root / "outputs" / "strategy_compare" / "pair"
        pair_dir.mkdir(parents=True)
        sidecar_orderable = pd.DataFrame({
            "ticker": ["A", "B", "C"],
            "signal_date": ["2025-01-01"] * 3,
            "trade_date": ["2025-01-02"] * 3,
            "breakout_quality_score_date": ["2025-01-01"] * 3,
        })
        sidecar_selected_baseline = sidecar_orderable.iloc[[0]].copy()
        sidecar_selected_ranked = sidecar_orderable.copy()
        sidecar_orderable.to_csv(pair_dir / "no_filter_orderable_candidates.csv", index=False, encoding="utf-8-sig")
        sidecar_selected_baseline.to_csv(pair_dir / "no_filter_selected_buys.csv", index=False, encoding="utf-8-sig")
        sidecar_orderable.to_csv(pair_dir / "score_ranking_orderable_candidates.csv", index=False, encoding="utf-8-sig")
        sidecar_selected_ranked.to_csv(pair_dir / "score_ranking_selected_buys.csv", index=False, encoding="utf-8-sig")
        baseline_arm = SimpleNamespace(arm_id="C96", name="Control")
        ranked_arm = SimpleNamespace(arm_id="C112", name="Treatment")
        geometry_settings = SimpleNamespace(
            profile_id="broker_cash_dl_conversion_oos", enabled_arms=(baseline_arm, ranked_arm)
        )
        pair_payloads = {
            "pair": {
                "arm_contract": ("min_oos", "all_off", baseline_arm, ranked_arm),
                "payload": {
                    "metadata": {
                        "output_dir": str(pair_dir.relative_to(geometry_root)),
                        "comparison_period": {"start": "2025-01-01", "end": "2025-01-31"},
                    }
                },
            }
        }
        canonical_truth = pd.DataFrame({
            "ticker": ["A", "B", "C"],
            "date": ["2025-01-01"] * 3,
            "mfe_percentile": [0.20, 0.90, 0.80],
            "safety_percentile": [0.90, 0.20, 0.80],
        })
        with patch.object(
            strategy_diag, "STRATEGY_COMPARE_MFE_SAFETY_GEOMETRY_PROFILE_IDS",
            (geometry_settings.profile_id,),
        ), patch.object(
            strategy_diag,
            "build_mfe_safety_truth_geometry",
            return_value=(canonical_truth, {"provider": "synthetic"}),
        ), patch.object(
            strategy_diag,
            "load_official_breakout_candidate_keys",
            return_value={("B", pd.Timestamp("2025-01-01")), ("C", pd.Timestamp("2025-01-01"))},
        ):
            geometry_payload = strategy_diag._build_mfe_safety_main_report_geometry(
                project_root=geometry_root,
                settings=geometry_settings,
                pair_payloads=pair_payloads,
            )
        check_true(
            "strategy_compare_main_geometry_uses_breakout_truth_baseline_and_filled_buys",
            bool(
                geometry_payload["status"] == "AVAILABLE"
                and geometry_payload["cohort"] == "filled_buys"
                and geometry_payload["population"]["raw_rows"] == 2
                and geometry_payload["population"]["name"] == "Breakout candidate truth"
                and geometry_payload["arms"]["C96"]["raw_rows"] == 1
                and geometry_payload["arms"]["C112"]["raw_rows"] == 3
                and geometry_payload["arms"]["C112"]["high_mfe_total_pct"] > geometry_payload["arms"]["C96"]["high_mfe_total_pct"]
            ),
        )

    geometry_text = render_mfe_safety_geometry_table({
        "mfe_safety_geometry": {
            "status": "AVAILABLE",
            "percentile_cutoff": 0.50,
            "population": {
                "arm_id": "POP", "name": "All eligible truth", "raw_rows": 3,
                "truth_coverage_pct": 100.0, "high_mfe_high_safety_pct": 33.33,
                "high_mfe_low_safety_pct": 33.33, "low_mfe_high_safety_pct": 33.34,
                "low_mfe_low_safety_pct": 0.0, "high_mfe_total_pct": 66.66,
                "high_safety_total_pct": 66.67,
            },
            "arms": {
                "C96": {
                    "arm_id": "C96", "name": "Control", "raw_rows": 1,
                    "truth_coverage_pct": 100.0, "high_mfe_high_safety_pct": 0.0,
                    "high_mfe_low_safety_pct": 0.0, "low_mfe_high_safety_pct": 100.0,
                    "low_mfe_low_safety_pct": 0.0, "high_mfe_total_pct": 0.0,
                    "high_safety_total_pct": 100.0,
                },
                "C112": {
                    "arm_id": "C112", "name": "Treatment", "raw_rows": 3,
                    "truth_coverage_pct": 100.0, "high_mfe_high_safety_pct": 33.33,
                    "high_mfe_low_safety_pct": 33.33, "low_mfe_high_safety_pct": 33.34,
                    "low_mfe_low_safety_pct": 0.0, "high_mfe_total_pct": 66.66,
                    "high_safety_total_pct": 66.67,
                },
            },
        }
    })
    check_true(
        "strategy_compare_main_report_geometry_renderer_contains_population_and_arm_quadrants",
        "All eligible truth" in geometry_text
        and "C96" in geometry_text
        and "C112" in geometry_text
        and "HM/HS" in geometry_text
        and "High-MFE" in geometry_text
        and "Filled buys" in geometry_text,
    )

    from services.audit.portfolio_mtm import build_drawdown_analysis

    with TemporaryDirectory() as drawdown_temp_text:
        drawdown_root = Path(drawdown_temp_text)
        drawdown_pair_dir = drawdown_root / "pair"
        market_dir = drawdown_root / "market"
        drawdown_pair_dir.mkdir(parents=True)
        market_dir.mkdir(parents=True)
        pd.DataFrame({
            "Date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"],
            "Equity": [1000.0, 970.0, 950.0, 1010.0, 1020.0],
            "Exposure_Pct": [20.0, 20.0, 20.0, 10.0, 0.0],
        }).to_csv(drawdown_pair_dir / "score_ranking_equity.csv", index=False, encoding="utf-8-sig")
        drawdown_history = pd.DataFrame({
            "Date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02", "2025-01-04", "2025-01-05"],
            "Ticker": ["A", "C", "C", "B", "A", "B"],
            "Type": ["買進 (突破)", "買進 (突破)", "全倉結算", "買進 (突破)", "全倉結算", "全倉結算"],
            "進場類型": ["normal", "normal", "", "normal", "", ""],
            "買訊日": ["2025-01-01", "2025-01-01", "", "2025-01-01", "", ""],
            "候選日": ["2025-01-01", "2025-01-01", "", "2025-01-01", "", ""],
            "成交價": [100.0, 100.0, 90.0, 100.0, 120.0, 110.0],
            "停損價": [90.0, 90.0, 90.0, 90.0, 90.0, 90.0],
            "股數": [1, 1, 1, 1, 1, 1],
            "投入總金額": [100.0, 100.0, 0.0, 100.0, 0.0, 0.0],
            "該筆總損益": [0.0, 0.0, -10.0, 0.0, 20.0, 10.0],
            "R_Multiple": [0.0, 0.0, -1.0, 0.0, 2.0, 1.0],
        })
        drawdown_history.to_csv(
            drawdown_pair_dir / "score_ranking_trades.csv", index=False, encoding="utf-8-sig"
        )
        (drawdown_pair_dir / "strategy_comparison.json").write_text(
            json.dumps({
                "metadata": {
                    "score_ranking_params": {
                        "buy_fee": 0.0,
                        "sell_fee": 0.0,
                        "tax_rate": 0.0,
                        "min_fee": 0.0,
                        "fixed_risk": 0.01,
                    }
                }
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        market_closes = {
            "A": [100.0, 90.0, 80.0, 120.0, 120.0],
            "B": [100.0, 90.0, 80.0, 100.0, 110.0],
            "C": [100.0, 90.0, 90.0, 90.0, 90.0],
        }
        market_dates = ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04", "2025-01-05"]
        for ticker, closes in market_closes.items():
            pd.DataFrame({
                "Date": market_dates,
                "Open": closes,
                "High": closes,
                "Low": closes,
                "Close": closes,
                "Volume": [1000.0] * len(closes),
            }).to_csv(market_dir / f"{ticker}.csv", index=False)

        drawdown_path = pd.DataFrame({
            "match_key": ["A|2025-01-01|normal|1", "B|2025-01-02|normal|1", "C|2025-01-01|normal|1"],
            "ticker": ["A", "B", "C"],
            "score_event_date": ["2025-01-01"] * 3,
            "entry_date": ["2025-01-01", "2025-01-02", "2025-01-01"],
            "exit_date": ["2025-01-04", "2025-01-05", "2025-01-02"],
            # Deliberately positive in aggregate: this proves final realized R cannot
            # stand in for peak→trough drawdown contribution.
            "realized_r": [2.0, 1.0, -1.0],
        })
        drawdown_truth = pd.DataFrame({
            "ticker": ["A", "B", "C"],
            "date": ["2025-01-01"] * 3,
            "mfe_percentile": [0.9, 0.9, 0.2],
            "safety_percentile": [0.9, 0.2, 0.9],
        })
        drawdown = build_drawdown_analysis(
            {
                "pair_dir": drawdown_pair_dir,
                "active_trades": drawdown_history,
                "upside_realization": drawdown_path,
            },
            drawdown_truth,
            cutoff=0.50,
            top_n=2,
            market_data_dir=market_dir,
        )
        first_dd = drawdown["top_episodes"][0]
        contributions = pd.DataFrame(drawdown["position_contributions"])
        check_true(
            "canonical_portfolio_mtm_reconciles_true_peak_to_trough_instead_of_final_realized_r",
            bool(
                abs(drawdown["max_drawdown_pct"] - 5.0) < 1e-9
                and first_dd["peak_date"] == "2025-01-01"
                and first_dd["trough_date"] == "2025-01-03"
                and abs(first_dd["equity_change"] + 50.0) < 1e-9
                and abs(first_dd["position_mtm_contribution_sum"] + 50.0) < 1e-9
                and abs(first_dd["reconciliation_delta"]) < 1e-9
                and first_dd["peak_held_count"] == 2
                and first_dd["entered_during_drawdown_count"] == 1
                and first_dd["exited_during_drawdown_count"] == 1
                and first_dd["trough_held_count"] == 2
                and first_dd["negative_contributor_count"] == 3
                and abs(first_dd["hmhs_mtm_contribution"] + 20.0) < 1e-9
                and abs(first_dd["hmls_mtm_contribution"] + 20.0) < 1e-9
                and abs(first_dd["lmhs_mtm_contribution"] + 10.0) < 1e-9
                and abs(first_dd["lmls_mtm_contribution"]) < 1e-9
                and abs(float(drawdown_path["realized_r"].sum()) - 2.0) < 1e-9
                and len(contributions) == 3
            ),
        )

    # AUD-optimizer-score-zero-collapse was a one-time decision Audit.  Its
    # accepted finding is now encoded by the formal PARAM-P12/C91 producer contract,
    # so the dedicated implementation/registration synthetic is intentionally retired.

    _append_retained_strategy_source_checks(check_true)
    from .check_result_utils import run_unittest_capability_cases
    from .test_oracle_benchmark_scope import OracleBenchmarkScopeTests
    from .test_oracle_completed_reuse import OracleCompletedReuseTests
    from .test_mintrade_encoding_projection import MinTradeEncodingProjectionTests
    from .test_oracle_result_contract import OracleResultContractTests
    from .test_oracle_build_attestation import OracleBuildAttestationTests
    from .test_oracle_numerical_sources import OracleNumericalSourceTests
    from .test_oracle_truth_adoption import OracleTruthAdoptionTests, OracleRuntimeBuildGateTests
    oracle_rows, oracle_summary = run_unittest_capability_cases(
        case_id, "oracle_reuse_scope", [OracleBenchmarkScopeTests, OracleCompletedReuseTests,
                                      MinTradeEncodingProjectionTests, OracleResultContractTests,
                                      OracleBuildAttestationTests, OracleTruthAdoptionTests,
                                      OracleRuntimeBuildGateTests, OracleNumericalSourceTests],
    )
    results.extend(oracle_rows)
    summary["oracle_reuse_scope_tests"] = oracle_summary
    summary["workflow"] = "config_driven_formal_audit_topology"
    return results, summary


def _append_retained_strategy_source_checks(check_true):
    """Closed execution profiles remain readable only through a verified artifact pin."""
    from dataclasses import replace
    from core.strategy_compare_policy import get_strategy_comparison_settings
    from core.strategy_comparison import strategy_comparison_fingerprint
    from services.audit import strategy_compare_source as reader

    current = get_strategy_comparison_settings("broker_cash_dl_conversion_oos")
    dl_id = str(current.arms["C111"].dl_id)
    archived = replace(
        current, profile_id="closed_synthetic", profile_label="Closed scientific comparison",
        output_root="outputs/strategy_compare/retained_fixture", contrasts={},
        arms={
            "C58": replace(current.arms["C96"], arm_id="C58"),
            "C71": replace(current.arms["C111"], arm_id="C71"),
            "C74": replace(current.arms["C112"], arm_id="C74"),
        },
        dl_sources={**current.dl_sources, dl_id: replace(
            current.dl_sources[dl_id], model_architecture="retired_architecture",
            experiment_profile="retired_scientific_profile",
        )},
    )
    identities = {"param:source": {"path": "models/retained.json", "sha256": "a" * 64}}
    fingerprint = strategy_comparison_fingerprint(archived, artifact_identities=identities)
    with TemporaryDirectory(prefix="retained_audit_source_") as temp:
        root = Path(temp)
        run = root / archived.output_root / "runs" / "completed"
        pair = run / "pairs" / "original_C71"
        pair.mkdir(parents=True)
        (pair / "strategy_comparison.json").write_text(json.dumps({
            "metadata": {"comparison_mode": "score-ranking"},
        }), encoding="utf-8")
        for prefix in ("no_filter", "score_ranking"):
            for kind in ("orderable_candidates", "selected_buys"):
                pd.DataFrame({"ticker": ["2330"], "signal_date": ["2025-01-02"]}).to_csv(
                    pair / f"{prefix}_{kind}.csv", index=False,
                )
        execution = {"C71": {"current_pair_dir": pair.relative_to(root).as_posix()}}
        payload = {
            "status": "COMPLETED", "config_fingerprint": fingerprint,
            "settings": archived.as_dict(), "artifact_identities": identities,
            "pair_execution": execution,
        }
        manifest = {"config_fingerprint": fingerprint, "pair_execution": execution,
                    "artifact_identities": identities, "run_dir": run.relative_to(root).as_posix()}
        result_path, manifest_path = run / "strategy_comparison.json", run / "manifest.json"
        result_path.write_text(json.dumps(payload), encoding="utf-8")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        original_bytes = result_path.read_bytes(), manifest_path.read_bytes()
        def load(pin=fingerprint):
            return reader.load_strategy_compare_source(root, profile_id=archived.profile_id,
                                                       pinned_config_fingerprint=pin)
        source = load()
        baseline = reader.load_strategy_arm_replay_sidecars(root, source=source, arm_id="C58")
        active = reader.load_strategy_arm_replay_sidecars(root, source=source, arm_id="C71")
        check_true("retained_audit_restores_only_signed_read_descriptor_without_model_registry",
                   source.settings.profile_id == archived.profile_id
                   and set(source.settings.arms) == {"C58", "C71", "C74"}
                   and not hasattr(source.settings, "dl_sources")
                   and baseline["pair_execution_source_arm_id"] == "C71"
                   and baseline["paired_baseline_resolved"]
                   and active["prefix"] == "score_ranking"
                   and original_bytes == (result_path.read_bytes(), manifest_path.read_bytes()))
        check_true("retired_audit_without_explicit_pin_fails_closed",
                   raises_expected(reader.AuditSourceBlockedError, lambda: load(None)))
        mutations = {
            "incomplete_status": lambda value: value.update(status="RUNNING"),
            "missing_settings": lambda value: value.pop("settings"),
            "missing_source_contract": lambda value: value["settings"]["dl_sources"].pop(dl_id),
            "changed_legacy_calibration": lambda value: value["settings"]["dl_sources"][dl_id].update(calibration_id="altered"),
            "missing_param_policy": lambda value: value["settings"].pop("param_policy"),
            "changed_rule_group": lambda value: value["settings"]["arms"]["C71"].update(rule_policy="formal"),
            "escaped_output_root": lambda value: value["settings"].update(output_root="../escaped"),
            "artifact_identity_mismatch": lambda value: value.update(artifact_identities={}),
        }
        for label, mutate in mutations.items():
            changed = json.loads(json.dumps(payload))
            mutate(changed)
            result_path.write_text(json.dumps(changed), encoding="utf-8")
            check_true(f"retained_audit_rejects_{label}",
                       raises_expected(reader.AuditSourceBlockedError, load))
        result_path.write_bytes(original_bytes[0])
        inconsistent = {**manifest, "pair_execution": {}}
        manifest_path.write_text(json.dumps(inconsistent), encoding="utf-8")
        check_true("retained_audit_rejects_manifest_execution_mapping_drift",
                   raises_expected(reader.AuditSourceBlockedError, load))
        manifest_path.write_bytes(original_bytes[1])
        check_true("retained_audit_descriptor_does_not_enable_closed_execution_profile",
                   raises_expected(ValueError, lambda: get_strategy_comparison_settings(archived.profile_id)))
