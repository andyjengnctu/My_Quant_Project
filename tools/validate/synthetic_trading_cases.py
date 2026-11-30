from copy import deepcopy
from decimal import Decimal
import json
import re
from pathlib import Path
import tempfile
from unittest.mock import patch

import pandas as pd

from .trading_premarket_fixtures import (project_synthetic_trading_chart_payload, build_synthetic_trading_lifecycle_timeline, build_synthetic_trading_prefill_timeline)
from .checks import bind_synthetic_case, bind_checks, add_check, run_bound_checks
from .trading_panel_source import read_trading_account_panel_source
from core.file_integrity import atomic_write_json
from core.exact_accounting import (
    allocate_cost_basis_milli,
    build_buy_ledger_from_price,
    build_sell_ledger_from_price,
    money_to_milli,
)
from core.trading_account_state import (
    apply_confirmed_manual_managed_buy_fill,
    apply_confirmed_sell_fill,
    apply_confirmed_strategy_buy_fill,
    effective_trading_account_events,
    rebuild_trading_account_economics,
    validate_trading_account_state,
)
from core.trading_identity import normalize_trading_date, normalize_trading_ticker
from core.trading_state_paths import (
    resolve_trading_account_state_path as resolve_core_trading_account_state_path,
    resolve_trading_fill_transaction_path as resolve_core_trading_fill_transaction_path,
    resolve_trading_order_state_path as resolve_core_trading_order_state_path,
)
from services.trading.accounting_policy import build_standalone_trading_accounting_params, overlay_trading_accounting_params


def _source_references_identifier(source_text: str, identifier: str) -> bool:
    """Return True only for a standalone Python-style identifier reference.

    Guards that look for legacy variable/function names must not fire on larger
    identifiers such as ``market_low`` merely because they contain ``t_low``.
    """
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(str(identifier))}(?![A-Za-z0-9_])"
    return re.search(pattern, source_text) is not None


def _build_synthetic_trading_pit_param_payload(*, members, selector: str, meta=None) -> dict:
    """Build a minimal current Trading production static Params artifact.

    Trading lifecycle synthetics test state transitions rather than Optimizer
    training.  The production Workbench artifact is static and records the
    finalized data date in ``meta.walk_forward_policy.latest_data_date``.
    Historical rolling-runtime behavior is covered by explicit rolling fixtures.
    """
    from core.active_param_ensemble import build_static_active_param_ensemble_payload
    from core.trading_policy import get_trading_strategy_profile

    profile = get_trading_strategy_profile()
    meta_payload = dict(meta or {})
    walk_forward = dict(meta_payload.get("walk_forward_policy") or {})
    information_date = str(
        walk_forward.get("latest_data_date")
        or meta_payload.get("latest_data_date")
        or ""
    ).strip()
    if not information_date:
        raise ValueError("Synthetic Trading Params requires meta.walk_forward_policy.latest_data_date")
    walk_forward.setdefault("latest_data_date", information_date)
    walk_forward.setdefault("trade_train_window_months", int(profile.optimizer_train_window_months))
    meta_payload["walk_forward_policy"] = walk_forward
    meta_payload.setdefault("selected_model_mode", "trade")
    meta_payload.setdefault("trials_per_seed", int(profile.optimizer_trials_per_seed))
    # A synthetic artifact needs durable exact seed evidence without drawing
    # real random seeds. Production draws afresh only in the retrain producer.
    seed_policy = dict(meta_payload.get("requested_random_seed_ensemble") or profile.optimizer_seed_ensemble_policy())
    if not seed_policy.get("resolved_seeds"):
        if str(seed_policy.get("seed_mode")) == "random_n_each_training_run":
            seed_policy["resolved_seeds"] = [10_001 + idx for idx in range(int(profile.optimizer_seed_count))]
        else:
            seed_policy["resolved_seeds"] = [int(value) for value in profile.optimizer_resolved_seeds]
    meta_payload["requested_random_seed_ensemble"] = seed_policy
    meta_payload.setdefault("seeds", list(seed_policy["resolved_seeds"]))
    normalized_members = list(members)
    return build_static_active_param_ensemble_payload(
        members=normalized_members,
        random_seed_ensemble=seed_policy,
        selector=str(selector),
        meta=meta_payload,
    )



from services.trading.account_state import (
    TradingAccountRevisionConflict,
    adopt_existing_trading_position,
    correct_existing_trading_position,
    correct_trading_transaction,
    delete_trading_transaction,
    remove_existing_trading_position,
    record_manual_trading_buy,
    record_manual_trading_sell,
    record_strategy_trading_buy,
    get_trading_account_read_model,
    initialize_trading_account_state,
    load_trading_account_state,
    resolve_trading_account_state_path,
    set_trading_cash_balance,
)

def _publish_synthetic_trading_input_lineage(
    root: Path,
    *,
    market_date: str,
    required_position_tickers=(),
    current_universe_tickers=None,
):
    """Publish canonical V2 Trading data/param lineage for isolated synthetic fixtures."""
    from datetime import datetime, timedelta

    from core.data_utils import discover_unique_csv_inputs
    from core.file_integrity import canonical_json_sha256
    from core.market_data_bootstrap_requests import (
        BootstrapHttpRequest,
        BootstrapRequestManifest,
        build_registry_fingerprint,
    )
    from core.market_data_dataset_registry import (
        BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE,
        BOOTSTRAP_SINGLE_FULL_RANGE,
        BOOTSTRAP_SINGLE_NO_DATES,
        get_market_dataset_spec,
        get_market_dataset_specs,
    )
    from core.market_data_dataset_readiness import market_data_contract_requires_target_freshness
    from core.market_data_freshness_contract import get_market_data_freshness_contract
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from services.trading.market_data_consumer import publish_trading_v2_consumer_state, load_trading_v2_consumer_state
    from services.trading.market_data_dataset_state import (
        VALIDATION_STATUS_READY,
        build_initial_market_data_dataset_state,
        publish_market_data_dataset_state,
    )
    from services.trading.market_data_v2_view import TradingMarketDataV2View
    from services.trading.strategy_param_state import publish_trading_strategy_param_binding
    from services.trading.scanner_state import load_trading_scanner_runtime
    from .synthetic_market_data_cases import _publish_ready_provider_snapshot_fixture

    paths = resolve_runtime_domain_paths(root, domain=RUNTIME_DOMAIN_TRADING)
    csv_inputs, duplicate_issue_lines = discover_unique_csv_inputs(Path(paths.data_dir))
    if duplicate_issue_lines:
        raise RuntimeError(
            "Synthetic Trading fixture 存在同 ticker 重複 CSV："
            + " | ".join(duplicate_issue_lines)
        )
    if not csv_inputs:
        raise RuntimeError("Synthetic Trading fixture 必須先建立至少一個 canonical Trading CSV")

    csv_by_ticker = {str(ticker): Path(path) for ticker, path in csv_inputs}
    all_tickers = sorted(csv_by_ticker)
    if current_universe_tickers is None:
        current_universe_tickers = all_tickers
    current_universe = sorted({normalize_trading_ticker(item) for item in current_universe_tickers})
    unknown_current = sorted(set(current_universe) - set(all_tickers))
    if unknown_current:
        raise RuntimeError(f"Synthetic Trading current universe 缺 CSV fixture: {unknown_current}")

    price_adj_parts = []
    raw_price_parts = []
    trading_dates = {str(market_date)}
    for ticker, path in sorted(csv_by_ticker.items()):
        source = pd.read_csv(path)
        required = {"Date", "Open", "High", "Low", "Close", "Volume"}
        missing = sorted(required.difference(source.columns))
        if missing:
            raise RuntimeError(f"Synthetic Trading CSV 缺欄位: {ticker} {missing}")
        dates = pd.to_datetime(source["Date"], errors="raise").dt.strftime("%Y-%m-%d")
        trading_dates.update(dates.tolist())
        execution_volume = [
            10_000_000_000 if ticker in current_universe and date == str(market_date) else 1
            for date in dates.tolist()
        ]
        price_adj_parts.append(pd.DataFrame({
            "date": dates,
            "stock_id": ticker,
            "open": source["Open"].astype(float),
            "max": source["High"].astype(float),
            "min": source["Low"].astype(float),
            "close": source["Close"].astype(float),
            "Trading_Volume": execution_volume,
        }))
        raw_price_parts.append(pd.DataFrame({
            "date": dates,
            "stock_id": ticker,
            "open": source["Open"].astype(float),
            "max": source["High"].astype(float),
            "min": source["Low"].astype(float),
            "close": source["Close"].astype(float),
            "Trading_Volume": source["Volume"],
        }))

    # Synthetic published calendar explicitly includes its next session. No
    # production consumer derives that session from weekdays or ticker rows.
    trading_dates.add(pd.bdate_range(start=market_date, periods=2)[1].strftime("%Y-%m-%d"))
    from .trading_premarket_fixtures import publish_trading_premarket_fixture
    publish_trading_premarket_fixture(root, tickers=all_tickers, effective_from=min(trading_dates))
    provider_frames = {
        "TaiwanStockPriceAdj": pd.concat(price_adj_parts, ignore_index=True),
        "TaiwanStockPrice": pd.concat(raw_price_parts, ignore_index=True),
        "TaiwanStockMarketValue": pd.DataFrame({
            "date": [str(market_date)] * len(all_tickers),
            "stock_id": all_tickers,
            "market_value": [10_000_000_000_000 if ticker in current_universe else 1 for ticker in all_tickers],
        }),
        "TaiwanStockTradingDate": pd.DataFrame({"date": sorted(trading_dates)}),
        "TaiwanStockInfo": pd.DataFrame({
            "date": [str(market_date)] * len(all_tickers),
            "stock_id": all_tickers,
            "type": ["twse"] * len(all_tickers),
            "industry_category": ["ETF" if ticker.startswith("00") else "半導體業" for ticker in all_tickers],
        }),
        "TaiwanStockDelisting": pd.DataFrame({
            "date": pd.Series(dtype="string"),
            "stock_id": pd.Series(dtype="string"),
        }),
    }
    required_datasets = tuple(provider_frames)
    canonical_specs = get_market_dataset_specs(included_only=True)
    registry_fingerprint = build_registry_fingerprint(canonical_specs)
    provider_as_of = str(market_date)
    full_range_start = min(trading_dates)
    requests = []
    frames_by_request = {}
    for dataset in required_datasets:
        spec = get_market_dataset_spec(dataset)
        mode = spec.bootstrap_mode
        if mode == BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE:
            for ticker in all_tickers:
                request = BootstrapHttpRequest(
                    dataset=dataset,
                    bootstrap_mode=mode,
                    data_id=ticker,
                    start_date=full_range_start,
                    end_date=provider_as_of,
                )
                requests.append(request)
                frame = provider_frames[dataset]
                frames_by_request[request.request_id] = frame.loc[
                    frame["stock_id"].astype("string").str.strip() == ticker
                ].reset_index(drop=True)
        elif mode == BOOTSTRAP_SINGLE_NO_DATES:
            request = BootstrapHttpRequest(dataset, mode, None, None, None)
            requests.append(request)
            frames_by_request[request.request_id] = provider_frames[dataset].reset_index(drop=True)
        elif mode == BOOTSTRAP_SINGLE_FULL_RANGE:
            request = BootstrapHttpRequest(
                dataset, mode, None, full_range_start, provider_as_of
            )
            requests.append(request)
            frames_by_request[request.request_id] = provider_frames[dataset].reset_index(drop=True)
        else:
            raise RuntimeError(
                f"Synthetic Trading V2 fixture 尚未支援 canonical bootstrap mode: {dataset} -> {mode}"
            )
    requests = tuple(requests)
    manifest_core = {
        "as_of_date": provider_as_of,
        "registry_fingerprint": registry_fingerprint,
        "requests": [request.request_id for request in requests],
        "fixture": "trading_v2_direct_consumer",
    }
    manifest_fingerprint = canonical_json_sha256(manifest_core)
    manifest = BootstrapRequestManifest(
        as_of_date=provider_as_of,
        full_range_start=full_range_start,
        registry_fingerprint=registry_fingerprint,
        manifest_fingerprint=manifest_fingerprint,
        historical_instrument_count=len(all_tickers),
        requests=requests,
    )
    started_at = datetime.now().astimezone()
    provider_payload, frame_reader = _publish_ready_provider_snapshot_fixture(
        root=root,
        manifest=manifest,
        manifest_fingerprint=manifest_fingerprint,
        frame_by_request=frames_by_request,
        owner_id="synthetic-trading-v2",
        started_at=started_at,
        finalized_at=(started_at + timedelta(seconds=len(requests) + 1)).isoformat(),
        missing_columns_message="synthetic Trading V2 fixture 缺欄位",
    )
    from services.market_data.daily_pit_universe import build_market_data_v2_daily_pit_universe

    build_market_data_v2_daily_pit_universe(
        root,
        snapshot_fingerprint=str(provider_payload["snapshot_fingerprint"]),
        frame_reader=frame_reader,
    )

    dataset_state = build_initial_market_data_dataset_state(updated_at=started_at)
    for dataset in required_datasets:
        row = dataset_state["datasets"][dataset]
        row.update({
            "status": "READY",
            "last_attempt_target_date": str(market_date),
            "last_success_target_date": str(market_date),
            "last_ready_target_date": str(market_date),
            "latest_data_date": str(market_date),
            "latest_expected_date": str(market_date),
            "schema_status": VALIDATION_STATUS_READY,
            "coverage_status": VALIDATION_STATUS_READY,
        })
        contract = get_market_data_freshness_contract(dataset)
        if market_data_contract_requires_target_freshness(contract, row):
            row["last_exact_ready_target_date"] = str(market_date)
    publish_market_data_dataset_state(root, dataset_state)

    prior_consumer = load_trading_v2_consumer_state(root, required=False)
    view = TradingMarketDataV2View.open(root)
    publish_trading_v2_consumer_state(
        root,
        market_date=str(market_date),
        expected_state_fingerprint=None if prior_consumer is None else prior_consumer["state_fingerprint"],
        required_position_tickers=list(required_position_tickers),
        retained_training_tickers=all_tickers,
        view=view,
    )
    publish_trading_strategy_param_binding(root)
    return load_trading_scanner_runtime(root, verify_dataset_content=True)




def _mutate_synthetic_trading_v2_consumer_membership(root: Path, *, ticker: str = "9999"):
    """Change only V2 consumer-state membership while preserving the verified source view."""
    from core.file_integrity import canonical_json_sha256
    from services.trading.market_data_consumer import (
        TRADING_V2_CONSUMER_STATE_RELATIVE_PATH,
        load_trading_v2_consumer_state,
    )

    payload = dict(load_trading_v2_consumer_state(root, required=True, verify_current_view=False))
    required = sorted(set(payload.get("required_position_tickers") or []) | {normalize_trading_ticker(ticker)})
    retained = sorted(set(payload.get("retained_training_tickers") or []))
    execution = sorted(set(payload.get("current_execution_pool_tickers") or []))
    training = sorted(set(execution) | set(required) | set(retained))
    payload["required_position_tickers"] = required
    payload["training_tickers"] = training
    payload["training_ticker_count"] = len(training)
    payload["state_fingerprint"] = canonical_json_sha256(
        {key: value for key, value in payload.items() if key != "state_fingerprint"}
    )
    path = Path(root).resolve() / TRADING_V2_CONSUMER_STATE_RELATIVE_PATH
    atomic_write_json(path, payload)
    return payload


def _build_synthetic_candidate_snapshot_payload(root: Path, *, candidate_rows):
    """Build a schema-current Trading candidate fixture from canonical Params runtime identity.

    AI note: production Scanner annotates every candidate with immutable agreeing-voter
    Params lineage before persistence.  Synthetic fixtures that construct candidate rows
    directly must pass through the same identity seam instead of weakening snapshot
    validation or hard-coding current signatures.
    """
    from core.portfolio_ensemble import annotate_ensemble_candidate
    from services.trading.scanner_state import TRADING_CANDIDATE_SNAPSHOT_SCHEMA_VERSION, load_trading_scanner_runtime
    from services.trading.strategy_param_runtime import serialize_trading_candidate_row

    runtime = load_trading_scanner_runtime(root, verify_dataset_content=True)
    members = list(runtime.get("param_members") or [])
    normalized_rows = []
    for raw_row in list(candidate_rows or []):
        row = dict(raw_row)
        has_lineage = bool(
            str(row.get("ensemble_member_key") or "").strip()
            and str(row.get("params_signature") or "").strip()
            and isinstance(row.get("ensemble_member_params_by_key"), dict)
            and row.get("ensemble_member_params_by_key")
        )
        if not has_lineage:
            if len(members) != 1:
                raise RuntimeError(
                    "Synthetic candidate fixture 若使用 multi-member Params，必須明確提供 agreeing-voter lineage"
                )
            member = dict(members[0])
            member_key = str(member.get("member_key") or member.get("member_index") or member.get("seed") or "1")
            row = annotate_ensemble_candidate(
                row,
                member=member,
                params_obj=member["params_obj"],
                member_key=member_key,
            )
            row["ensemble_vote_count"] = 1
            row["ensemble_min_agree"] = 1
            row["ensemble_member_count"] = 1
            row["ensemble_member_keys"] = [member_key]
            row["ensemble_member_params_by_key"] = {member_key: member["params_obj"]}
            row["param_lineage_source"] = "current_selected_artifact"
        row.setdefault("signal_date", row.get("trade_date"))
        normalized_rows.append(serialize_trading_candidate_row(row))

    from core.portfolio_ensemble import build_ensemble_candidate_display_metrics

    return {
        "schema_version": TRADING_CANDIDATE_SNAPSHOT_SCHEMA_VERSION,
        "runtime_domain": "trading",
        "strategy_id": runtime["profile"].strategy_id,
        "param_selector": runtime["profile"].param_selector,
        "latest_data_date": runtime["latest_data_date"],
        "param_latest_data_date": runtime["param_latest_data_date"],
        "param_member_count": runtime["member_count"],
        "param_min_agree": runtime["param_min_agree"],
        "candidate_display_metrics": build_ensemble_candidate_display_metrics(
            total_member_count=runtime["member_count"]
        ),
        "selected_params_sha256": runtime["selected_params_sha256"],
        "market_data_consumer_state_sha256": runtime["market_data_consumer_state_sha256"],
        "market_data_source_view_fingerprint": runtime["market_data_source_view_fingerprint"],
        "param_binding_sha256": runtime["param_binding_sha256"],
        "scanned_tickers": list(runtime.get("current_universe_tickers") or []),
        "candidate_rows": normalized_rows,
        "stale_candidate_rows_skipped": [],
    }



def validate_trading_account_state_contract_case(base_params):
    case_id = "TRADING_ACCOUNT_STATE"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_account')

    project_root = Path(__file__).resolve().parents[2]
    gitignore = (project_root / ".gitignore").read_text(encoding="utf-8")
    check("trading_market_data_is_gitignored", True, "/data/trading/" in gitignore)
    check("trading_operational_state_is_gitignored", True, "/state/trading/" in gitignore)
    check("trading_ticker_identity_uses_single_canonical_normalizer", "2330", normalize_trading_ticker(" 2330 "))
    try:
        normalize_trading_ticker("23 30")
    except ValueError:
        embedded_space_rejected = True
    else:
        embedded_space_rejected = False
    check("trading_ticker_identity_rejects_embedded_whitespace_everywhere", True, embedded_space_rejected)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        state_path = resolve_trading_account_state_path(root)
        check("account_state_path_is_under_trading_state_root", str((root / "state" / "trading" / "account.json").resolve()), str(state_path.resolve()))
        check("account_service_path_reuses_core_state_path_owner", str(resolve_core_trading_account_state_path(root)), str(state_path))
        check("order_state_path_has_single_core_owner", str((root / "state" / "trading" / "orders.json").resolve()), str(resolve_core_trading_order_state_path(root).resolve()))
        check("fill_transaction_path_has_single_core_owner", str((root / "state" / "trading" / "fill_transaction.json").resolve()), str(resolve_core_trading_fill_transaction_path(root).resolve()))

        state = initialize_trading_account_state(root, cash=1_000_000)
        initial_cash_milli = money_to_milli(1_000_000)
        check("initialize_revision_zero", 0, state["revision"])
        check("initialize_cash_exact_milli", initial_cash_milli, state["cash_milli"])
        check("initialize_event_chain_starts_at_revision_zero", [0], [event["revision"] for event in state["events"]])

        state = set_trading_cash_balance(root, cash=1_100_000, expected_revision=state["revision"], note="synthetic reconciliation")
        check("cash_reconciliation_advances_one_revision", 1, state["revision"])
        check("cash_reconciliation_updates_exact_cash", money_to_milli(1_100_000), state["cash_milli"])

        try:
            set_trading_cash_balance(root, cash=1_200_000, expected_revision=0)
        except TradingAccountRevisionConflict:
            stale_rejected = True
        else:
            stale_rejected = False
        check("stale_revision_is_rejected", True, stale_rejected)

        cash_before_adoption = state["cash_milli"]
        state = adopt_existing_trading_position(
            root,
            ticker="2330",
            qty=1000,
            cost_basis_total=500_000,
            entry_date="2026-08-01",
            expected_revision=state["revision"],
            note="existing broker position",
        )
        adopted = state["positions"]["2330"]
        check("manual_adoption_does_not_change_cash", cash_before_adoption, state["cash_milli"])
        check("manual_adoption_source_is_explicit", "manual_adopted", adopted["source"])
        check("manual_adoption_does_not_forge_strategy_state", None, adopted["strategy_management"]["position_state"])
        check("manual_adoption_management_is_unmanaged", "unmanaged", adopted["strategy_management"]["status"])

        try:
            adopt_existing_trading_position(
                root,
                ticker="2330",
                qty=100,
                cost_basis_total=50_000,
                expected_revision=state["revision"],
            )
        except ValueError:
            duplicate_rejected = True
        else:
            duplicate_rejected = False
        check("duplicate_open_ticker_is_rejected", True, duplicate_rejected)

        cash_before_correction = state["cash_milli"]
        state = correct_existing_trading_position(
            root,
            ticker="2330",
            qty=1200,
            cost_basis_total=540_000,
            entry_date="2026-08-02",
            expected_revision=state["revision"],
            note="synthetic broker correction",
        )
        corrected = state["positions"]["2330"]
        check("manual_correction_does_not_change_cash", cash_before_correction, state["cash_milli"])
        check("manual_correction_updates_broker_qty", 1200, corrected["broker"]["qty"])
        check("manual_correction_updates_broker_cost_basis", money_to_milli(540_000), corrected["broker"]["remaining_cost_basis_milli"])
        check("manual_correction_does_not_create_strategy_state", None, corrected["strategy_management"]["position_state"])

        state = adopt_existing_trading_position(
            root,
            ticker="2454",
            qty=200,
            cost_basis_total=200_000,
            entry_date="2026-08-03",
            expected_revision=state["revision"],
        )
        cash_before_remove = state["cash_milli"]
        state = remove_existing_trading_position(
            root,
            ticker="2454",
            expected_revision=state["revision"],
            note="synthetic erroneous manual row",
        )
        check("manual_remove_does_not_change_cash", cash_before_remove, state["cash_milli"])
        check("manual_remove_deletes_only_selected_position", False, "2454" in state["positions"])

        cash_before_buy = state["cash_milli"]
        expected_buy = build_buy_ledger_from_price(100, 1000, base_params)
        from core.file_integrity import canonical_json_sha256 as _canonical_json_sha256
        from core.params_io import params_to_json_dict as _params_to_json_dict
        _strategy_frozen = _params_to_json_dict(base_params)
        _strategy_lineage = {
            "lineage_id": "SYNTHETIC-STRATEGY-2317",
            "frozen_params": _strategy_frozen,
            "frozen_params_sha256": _canonical_json_sha256(_strategy_frozen),
            "information_date": "2026-09-04",
        }
        state = apply_confirmed_strategy_buy_fill(
            state,
            ticker="2317", qty=1000, buy_price=100, params=base_params,
            trade_date="2026-09-04", timestamp="2026-09-04T09:01:00+08:00",
            mutation_id="synthetic-account-buy", init_sl=90, init_trail=90,
            target_price=120, limit_price=105, entry_order_id="SYNTHETIC-ENTRY-2317",
            strategy_lineage=_strategy_lineage,
        )
        atomic_write_json(resolve_trading_account_state_path(root), state)
        strategy_record = state["positions"]["2317"]
        check("strategy_buy_uses_exact_accounting_cash", cash_before_buy - expected_buy["net_buy_total_milli"], state["cash_milli"])
        check("strategy_buy_broker_cost_matches_canonical_position", strategy_record["broker"]["remaining_cost_basis_milli"], strategy_record["strategy_management"]["position_state"]["remaining_cost_basis_milli"])
        check("strategy_buy_management_is_active", "active", strategy_record["strategy_management"]["status"])

        from core.price_utils import (
            calc_frozen_target_price as _calc_frozen_target_price_account,
            calc_initial_stop_from_reference as _calc_initial_stop_account,
        )
        from services.trading.strategy_param_runtime import build_trading_manual_management_lineage
        _manual_seed = {
            "entry_type": "manual_direct_backfill",
            "entry_atr": 5.0,
            "init_sl": 85.0,
            "init_trail": 82.0,
            "target_price": 110.0,
            "target_reference_price": 95.0,
            "limit_price": None,
            "security_profile": {},
            "trade_date": "2026-09-06",
        }
        _manual_lineage = build_trading_manual_management_lineage(
            params=base_params,
            execution_plan_seed=_manual_seed,
            information_date="2026-09-10",
            origin="manual_direct_backfill",
            target_reference_close=95.0,
        )
        state = apply_confirmed_manual_managed_buy_fill(
            state, ticker="2603", qty=100, buy_price=100.0, params=base_params,
            trade_date="2026-09-06", timestamp="2026-09-10T18:00:00+08:00",
            mutation_id="synthetic-manual-managed-buy", entry_atr=5.0,
            target_reference_price=95.0, security_profile={},
            management_lineage=_manual_lineage, management_start_date="2026-09-10",
        )
        atomic_write_json(resolve_trading_account_state_path(root), state)
        manual_managed = state["positions"]["2603"]
        _expected_manual_stop = _calc_initial_stop_account(100.0, 5.0, base_params, ticker="2603", security_profile={})
        _expected_reference_stop = _calc_initial_stop_account(95.0, 5.0, base_params, ticker="2603", security_profile={})
        _expected_manual_target = _calc_frozen_target_price_account(95.0, _expected_reference_stop, ticker="2603", security_profile={})
        check("manual_managed_source_is_explicit", "manual_managed", manual_managed["source"])
        check("manual_managed_freezes_separate_management_lineage", _manual_lineage["lineage_id"], manual_managed["management_lineage"]["lineage_id"])
        check("manual_managed_historical_backfill_starts_management_on_current_information_date", "2026-09-10", manual_managed["strategy_management"]["management_start_date"])
        check("manual_managed_stop_uses_actual_fill_plus_prior_atr", float(_expected_manual_stop), float(manual_managed["strategy_management"]["position_state"]["initial_stop"]))
        check("manual_managed_target_uses_prior_close_reference", float(_expected_manual_target), float(manual_managed["strategy_management"]["position_state"]["tp_half"]))

        pre_same_day = deepcopy(state)
        try:
            apply_confirmed_sell_fill(
                state, ticker="2317", qty=500, exec_price=110, params=base_params,
                trade_date="2026-09-04", timestamp="2026-09-04T10:00:00+08:00",
                mutation_id="synthetic-account-same-day-sell",
            )
        except ValueError:
            same_day_rejected = True
        else:
            same_day_rejected = False
        check("same_day_buy_sell_is_rejected", True, same_day_rejected)
        check("rejected_sell_does_not_mutate_persisted_revision", pre_same_day["revision"], load_trading_account_state(root)["revision"])

        try:
            apply_confirmed_sell_fill(
                state, ticker="2317", qty=2000, exec_price=110, params=base_params,
                trade_date="2026-09-05", timestamp="2026-09-05T10:00:00+08:00",
                mutation_id="synthetic-account-oversell",
            )
        except ValueError:
            oversell_rejected = True
        else:
            oversell_rejected = False
        check("oversell_is_rejected", True, oversell_rejected)
        check("oversell_rejection_keeps_revision", state["revision"], load_trading_account_state(root)["revision"])

        broker_before = deepcopy(state["positions"]["2317"]["broker"])
        cash_before_sell = state["cash_milli"]
        expected_sell = build_sell_ledger_from_price(110, 500, base_params, ticker="2317", trade_date="2026-09-05")
        allocated = allocate_cost_basis_milli(broker_before["remaining_cost_basis_milli"], broker_before["qty"], 500)
        state = apply_confirmed_sell_fill(
            state, ticker="2317", qty=500, exec_price=110, params=base_params,
            trade_date="2026-09-05", timestamp="2026-09-05T10:01:00+08:00",
            mutation_id="synthetic-account-strategy-sell",
        )
        atomic_write_json(resolve_trading_account_state_path(root), state)
        broker_after = state["positions"]["2317"]["broker"]
        strategy_after = state["positions"]["2317"]["strategy_management"]["position_state"]
        check("sell_cash_uses_canonical_net_proceeds", cash_before_sell + expected_sell["net_sell_total_milli"], state["cash_milli"])
        check("sell_cost_basis_uses_canonical_allocation", broker_before["remaining_cost_basis_milli"] - allocated, broker_after["remaining_cost_basis_milli"])
        check("strategy_and_broker_qty_remain_equal_after_sell", broker_after["qty"], strategy_after["qty"])
        check("strategy_and_broker_cost_remain_equal_after_sell", broker_after["remaining_cost_basis_milli"], strategy_after["remaining_cost_basis_milli"])

        manual_before = deepcopy(state["positions"]["2330"]["broker"])
        cash_before_manual_sell = state["cash_milli"]
        manual_sell = build_sell_ledger_from_price(550, 200, base_params, ticker="2330", trade_date="2026-09-05")
        manual_allocated = allocate_cost_basis_milli(manual_before["remaining_cost_basis_milli"], manual_before["qty"], 200)
        state = apply_confirmed_sell_fill(
            state, ticker="2330", qty=200, exec_price=550, params=base_params,
            trade_date="2026-09-05", timestamp="2026-09-05T10:02:00+08:00",
            mutation_id="synthetic-account-manual-sell",
        )
        atomic_write_json(resolve_trading_account_state_path(root), state)
        manual_after = state["positions"]["2330"]["broker"]
        check("manual_position_sell_uses_canonical_net_proceeds", cash_before_manual_sell + manual_sell["net_sell_total_milli"], state["cash_milli"])
        check("manual_position_partial_cost_basis_is_allocated_canonically", manual_before["remaining_cost_basis_milli"] - manual_allocated, manual_after["remaining_cost_basis_milli"])
        check("manual_position_remains_unmanaged_after_broker_sell", "unmanaged", state["positions"]["2330"]["strategy_management"]["status"])
        revision_before_inventory_correction = int(state["revision"])
        canonical_before_inventory_correction = rebuild_trading_account_economics(
            state, accounting_params=build_standalone_trading_accounting_params()
        )
        realized_before_inventory_correction = int(
            canonical_before_inventory_correction["positions"]["2330"]["broker"].get("realized_pnl_milli") or 0
        )
        state = correct_existing_trading_position(
            root,
            ticker="2330",
            qty=800,
            cost_basis_total=400_000,
            entry_date="2026-08-02",
            expected_revision=state["revision"],
        )
        check("manual_position_with_sell_history_can_reconcile_current_inventory", 800, state["positions"]["2330"]["broker"]["qty"])
        check("inventory_reconciliation_advances_one_revision", revision_before_inventory_correction + 1, state["revision"])
        check("inventory_reconciliation_preserves_realized_pnl_history", realized_before_inventory_correction, int(state["positions"]["2330"]["broker"].get("realized_pnl_milli") or 0))

        validate_trading_account_state(state)
        expected_revisions = list(range(state["revision"] + 1))
        check("event_revisions_are_contiguous", expected_revisions, [event["revision"] for event in state["events"]])
        check("event_hash_chain_ends_at_current_revision", state["revision"], state["events"][-1]["revision"])

        tampered = deepcopy(state)
        tampered["events"][1]["details"]["cash_milli"] += 1
        try:
            validate_trading_account_state(tampered)
        except ValueError:
            tamper_rejected = True
        else:
            tamper_rejected = False
        check("event_history_tampering_is_rejected", True, tamper_rejected)

        read_model = get_trading_account_read_model(root)
        check("read_model_revision_matches_state", state["revision"], read_model["revision"])
        check("read_model_position_count_matches_open_positions", len(state["positions"]), read_model["position_count"])
        check("persisted_state_is_single_account_file", True, state_path.is_file())
        check("separate_positions_truth_file_is_not_created", False, (state_path.parent / "positions.json").exists())

    # AI: Canonical strategy SELL obligations live on account position
    # management, not independently in the chart, protection planner, or
    # Indicator planner.
    with tempfile.TemporaryDirectory() as temp_dir:
        from core.params_io import params_to_json_dict as _sell_params_to_json_dict
        from core.file_integrity import canonical_json_sha256 as _sell_json_sha256
        from core.trading_account_state import (
            MANAGEMENT_SELL_SIGNAL_STOP,
            apply_trading_strategy_management_sell_signals,
            build_trading_account_read_model as _build_account_read_model,
        )

        root = Path(temp_dir)
        sell_state = initialize_trading_account_state(root, cash=1_000_000)
        _frozen = _sell_params_to_json_dict(base_params)
        _lineage = {
            "lineage_id": "SYNTHETIC-SELL-SSOT-5443",
            "frozen_params": _frozen,
            "frozen_params_sha256": _sell_json_sha256(_frozen),
            "information_date": "2026-09-09",
        }
        sell_state = apply_confirmed_strategy_buy_fill(
            sell_state,
            ticker="5443", qty=5000, buy_price=112.0, params=base_params,
            trade_date="2026-09-09", timestamp="2026-09-09T13:31:00+08:00",
            mutation_id="synthetic-sell-ssot-buy", init_sl=102.0, init_trail=102.0,
            target_price=127.0, limit_price=112.0, entry_order_id="SYNTHETIC-SELL-ENTRY",
            strategy_lineage=_lineage,
        )
        cash_before_signal = int(sell_state["cash_milli"])
        qty_before_signal = int(sell_state["positions"]["5443"]["broker"]["qty"])
        sell_state = apply_trading_strategy_management_sell_signals(
            sell_state,
            signals={
                "5443": {
                    "sell_signal": MANAGEMENT_SELL_SIGNAL_STOP,
                    "sell_signal_date": "2026-09-14",
                    "sell_signal_trigger_price_milli": 102_000,
                }
            },
            timestamp="2026-09-14T13:31:00+08:00",
            mutation_id="synthetic-sell-ssot-stop",
        )
        validate_trading_account_state(sell_state)
        sell_management = sell_state["positions"]["5443"]["strategy_management"]
        check("account_position_management_persists_stop_sell_obligation", "STOP EXIT", sell_management.get("sell_signal"))
        check("account_position_management_persists_stop_sell_signal_date", "2026-09-14", sell_management.get("sell_signal_date"))
        check("account_position_management_persists_exact_stop_trigger_price", 102_000, sell_management.get("sell_signal_trigger_price_milli"))
        check("strategy_sell_obligation_does_not_infer_broker_qty_change", qty_before_signal, int(sell_state["positions"]["5443"]["broker"]["qty"]))
        check("strategy_sell_obligation_does_not_infer_cash_change", cash_before_signal, int(sell_state["cash_milli"]))
        sell_read = _build_account_read_model(sell_state)["positions"][0]
        check("account_read_model_exposes_canonical_stop_sell_signal", "STOP EXIT", sell_read.get("sell_signal"))
        check("account_read_model_exposes_canonical_stop_trigger_price", 102.0, sell_read.get("sell_signal_trigger_price"))
        rebuilt_sell_state = rebuild_trading_account_economics(
            sell_state,
            accounting_params=build_standalone_trading_accounting_params(),
        )
        check(
            "economic_rebuild_preserves_strategy_sell_obligation",
            "STOP EXIT",
            rebuilt_sell_state["positions"]["5443"]["strategy_management"].get("sell_signal"),
        )

    # AI: User-facing broker ledger uses actual 0.001425 (no strategy discount).
    with tempfile.TemporaryDirectory() as temp_dir:
        from services.trading.account_dashboard import build_trading_account_dashboard_read_model

        root = Path(temp_dir)
        state = initialize_trading_account_state(root, cash=1_000_000)
        account_params = build_standalone_trading_accounting_params()
        expected_buy = build_buy_ledger_from_price(100, 1000, account_params)
        state = record_manual_trading_buy(
            root, ticker="2330", qty=1000, price=100, trade_date="2026-09-01", expected_revision=state["revision"]
        )
        broker = state["positions"]["2330"]["broker"]
        check("manual_trade_buy_uses_un-discounted_broker_fee", money_to_milli(142), expected_buy["buy_fee_milli"])
        check("trading_buy_cash_ledger_equals_existing_net_ledger", expected_buy["net_buy_total_milli"], expected_buy["cash_buy_total_milli"])
        check("trading_buy_has_no_research_rebate_receivable", 0, expected_buy["buy_fee_rebate_receivable_milli"])
        check("manual_trade_buy_deducts_holding_cost_from_cash", money_to_milli(1_000_000) - expected_buy["net_buy_total_milli"], state["cash_milli"])
        check("manual_trade_buy_tracks_gross_consideration", expected_buy["gross_buy_milli"], broker["remaining_gross_buy_milli"])
        check("manual_trade_buy_tracks_fee_separately", expected_buy["buy_fee_milli"], broker["remaining_buy_fee_milli"])

        state = record_manual_trading_buy(
            root, ticker="2330", qty=500, price=110, trade_date="2026-09-02", expected_revision=state["revision"]
        )
        try:
            record_manual_trading_sell(
                root, ticker="2330", qty=100, price=120, trade_date="2026-09-02", expected_revision=state["revision"]
            )
        except ValueError:
            same_day_manual_rejected = True
        else:
            same_day_manual_rejected = False
        check("manual_trade_same_day_buy_sell_is_rejected", True, same_day_manual_rejected)

        expected_sell = build_sell_ledger_from_price(120, 500, account_params, ticker="2330", trade_date="2026-09-03")
        state = record_manual_trading_sell(
            root, ticker="2330", qty=500, price=120, trade_date="2026-09-03", expected_revision=state["revision"]
        )
        sell_details = state["events"][-1]["details"]
        check("manual_trade_sell_records_gross_consideration", expected_sell["gross_sell_milli"], sell_details["gross_sell_milli"])
        check("manual_trade_sell_records_fee", expected_sell["sell_fee_milli"], sell_details["sell_fee_milli"])
        check("manual_trade_sell_records_tax", expected_sell["tax_milli"], sell_details["tax_milli"])
        check("trading_sell_cash_ledger_equals_existing_net_ledger", expected_sell["net_sell_total_milli"], expected_sell["cash_sell_total_milli"])
        check("trading_sell_has_no_research_rebate_receivable", 0, expected_sell["sell_fee_rebate_receivable_milli"])
        check("manual_trade_sell_pnl_formula", int(sell_details["gross_sell_milli"]) - int(sell_details["sell_fee_milli"]) - int(sell_details["tax_milli"]) - int(sell_details["allocated_cost_milli"]), int(sell_details["realized_pnl_milli"]))
        try:
            record_manual_trading_buy(
                root, ticker="2330", qty=100, price=119, trade_date="2026-09-03", expected_revision=state["revision"]
            )
        except ValueError:
            same_day_rebuy_rejected = True
        else:
            same_day_rebuy_rejected = False
        check("manual_trade_same_day_sell_then_buy_is_rejected", True, same_day_rebuy_rejected)

        account_model = get_trading_account_read_model(root)
        holding = account_model["positions"][0]
        check("broker_inventory_average_price_excludes_buy_fee", True, abs(float(holding["average_cost"]) - 103.3333333333) < 1e-6)
        check("broker_inventory_holding_cost_includes_buy_fee", holding["remaining_cost_basis"], holding["holding_cost"])
        dashboard = build_trading_account_dashboard_read_model(root)
        check("account_dashboard_exposes_two_buy_detail_rows", 2, len(dashboard["buy_details"]))
        check("account_dashboard_exposes_sell_detail_row", 1, len(dashboard["sell_details"]))
        check("account_dashboard_sell_detail_exposes_offset_cost", True, dashboard["sell_details"][0]["offset_holding_cost"] > 0)
        check("account_dashboard_sell_detail_exposes_offset_gross", True, dashboard["sell_details"][0]["offset_gross_amount"] > 0)
        check("account_dashboard_sell_detail_exposes_offset_buy_fee", True, dashboard["sell_details"][0]["offset_buy_fee"] > 0)

        # Account MTM freshness is intentionally independent from the latest
        # fully-safe Scanner date.  If adjusted prices have a verified 9/15 row
        # while the execution consumer is still finalized at 9/14, the account
        # dashboard marks holdings at 9/15 without advancing Scanner lineage.
        mtm_dataset_state = {
            "datasets": {
                "TaiwanStockPriceAdj": {
                    "validation_contract_version": 3,
                    "schema_status": "READY",
                    "coverage_status": "READY",
                    "latest_data_date": "2026-09-15",
                    "last_ready_target_date": "2026-09-15",
                    "last_exact_ready_target_date": "2026-09-15",
                }
            }
        }
        with (
            patch(
                "services.trading.account_dashboard.load_trading_v2_consumer_state",
                return_value={"market_date": "2026-09-14"},
            ),
            patch(
                "services.trading.account_dashboard.load_market_data_dataset_state",
                return_value=mtm_dataset_state,
            ),
            patch(
                "services.trading.account_dashboard._current_close_by_ticker",
                return_value=({"2330": 121.0}, {"2330": "2026-09-15"}, {}),
            ),
        ):
            mtm_dashboard = build_trading_account_dashboard_read_model(root)
        check("account_dashboard_mtm_date_can_advance_ahead_of_valid_scan_date", "2026-09-15", mtm_dashboard["market_date"])
        check("account_dashboard_preserves_separate_valid_scan_date", "2026-09-14", mtm_dashboard["scan_market_date"])
        check("account_dashboard_exposes_actual_price_date_per_position", "2026-09-15", mtm_dashboard["positions"][0]["current_price_date"])
        check("account_dashboard_exact_target_price_date_is_truthful", True, mtm_dashboard["valuation_prices_exact_target"])

        with (
            patch(
                "services.trading.account_dashboard.load_trading_v2_consumer_state",
                return_value={"market_date": "2026-09-14"},
            ),
            patch(
                "services.trading.account_dashboard.load_market_data_dataset_state",
                return_value=mtm_dataset_state,
            ),
            patch(
                "services.trading.account_dashboard._current_close_by_ticker",
                return_value=({"2330": 120.0}, {"2330": "2026-09-14"}, {}),
            ),
        ):
            stale_mtm_dashboard = build_trading_account_dashboard_read_model(root)
        check("account_dashboard_keeps_valuation_boundary_separate_from_actual_price_date", "2026-09-15", stale_mtm_dashboard["market_date"])
        check("account_dashboard_reports_stale_actual_price_date", "2026-09-14", stale_mtm_dashboard["valuation_price_date_min"])
        check("account_dashboard_marks_non_exact_target_valuation", False, stale_mtm_dashboard["valuation_prices_exact_target"])
        check("account_dashboard_warns_when_price_row_is_older_than_valuation_boundary", True, any("市價資料日 2026-09-14" in str(item) for item in stale_mtm_dashboard["warnings"]))

        # Regression: provider snapshot rows may be strings while same-day overlay
        # rows are pandas Timestamps. A lexical string cutoff would incorrectly
        # reject ``2026-09-30 00:00:00`` against ``2026-09-30`` and mark to 9/29.
        from services.trading.account_dashboard import _current_close_by_ticker

        class _MixedDatePriceView:
            def read_dataset_frame_many_data_ids(self, _dataset, *, data_ids, columns=None, end_date=None):
                assert str(end_date) == "2026-09-30"
                rows = []
                for ticker, old_close, new_close in (("5443", 109.5, 111.0), ("7795", 488.0, 490.0)):
                    if ticker not in set(str(item) for item in data_ids):
                        continue
                    rows.extend((
                        {"date": "2026-09-29", "stock_id": ticker, "close": old_close},
                        {"date": pd.Timestamp("2026-09-30"), "stock_id": ticker, "close": new_close},
                    ))
                frame = pd.DataFrame(rows)
                if columns:
                    frame = frame.loc[:, list(columns)]
                return frame

        with patch(
            "services.trading.account_dashboard.TradingMarketDataV2View.open",
            return_value=_MixedDatePriceView(),
        ):
            mixed_prices, mixed_price_dates, mixed_errors = _current_close_by_ticker(
                root, ["5443", "7795"], "2026-09-30"
            )
        check("account_mtm_mixed_date_dtype_uses_same_day_overlay_close_5443", 111.0, mixed_prices.get("5443"))
        check("account_mtm_mixed_date_dtype_uses_same_day_overlay_close_7795", 490.0, mixed_prices.get("7795"))
        check("account_mtm_mixed_date_dtype_reports_true_same_day_price_dates", {"5443": "2026-09-30", "7795": "2026-09-30"}, mixed_price_dates)
        check("account_mtm_mixed_date_dtype_has_no_false_cutoff_errors", {}, mixed_errors)

    # Historical edit/delete must rebuild account truth rather than reverse-mutating
    # only the latest position.  The Workbench may omit expected_revision so the
    # service resolves current truth after acquiring the shared mutation lock.
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        state = initialize_trading_account_state(root, cash=1_000_000)
        state = record_manual_trading_buy(
            root, ticker="2820", qty=22000, price=18.15, trade_date="2026-09-11", expected_revision=state["revision"]
        )
        buy_revision = int(state["revision"])
        state = record_manual_trading_sell(
            root, ticker="2820", qty=22000, price=17.55, trade_date="2026-09-14", expected_revision=state["revision"]
        )
        sell_revision = int(state["revision"])
        state = delete_trading_transaction(root, transaction_revision=sell_revision, expected_revision=None)
        check("historical_full_sell_delete_reopens_inventory", 22000, state["positions"]["2820"]["broker"]["qty"])

        root2 = Path(temp_dir) / "second"
        state2 = initialize_trading_account_state(root2, cash=1_000_000)
        state2 = record_manual_trading_buy(
            root2, ticker="2820", qty=22000, price=18.15, trade_date="2026-09-11", expected_revision=state2["revision"]
        )
        buy_revision2 = int(state2["revision"])
        state2 = record_manual_trading_sell(
            root2, ticker="2820", qty=22000, price=17.55, trade_date="2026-09-14", expected_revision=state2["revision"]
        )
        try:
            delete_trading_transaction(root2, transaction_revision=buy_revision2, expected_revision=None)
        except ValueError as exc:
            dependent_buy_delete_rejected = "賣出股數超過當時庫存" in str(exc)
        else:
            dependent_buy_delete_rejected = False
        check("historical_buy_delete_rejects_oversell_instead_of_inventing_inventory", True, dependent_buy_delete_rejected)
        persisted2 = load_trading_account_state(root2)
        check("historical_buy_delete_rejection_preserves_original_inventory", 0, int((persisted2["positions"].get("2820") or {}).get("broker", {}).get("qty") or 0))
        check("historical_buy_delete_does_not_append_phantom_inventory_event", 0, len([
            event for event in persisted2.get("events", [])
            if str(event.get("mutation_type") or "") == "historical_inventory_reconciliation"
        ]))

        root_partial = Path(temp_dir) / "partial-history"
        partial = initialize_trading_account_state(root_partial, cash=1_000_000)
        partial = record_manual_trading_buy(root_partial, ticker="2330", qty=100, price=10, trade_date="2026-09-01", expected_revision=None)
        partial = record_manual_trading_buy(root_partial, ticker="2330", qty=200, price=10, trade_date="2026-09-02", expected_revision=None)
        deleted_buy_revision = int(partial["revision"])
        partial = record_manual_trading_sell(root_partial, ticker="2330", qty=200, price=12, trade_date="2026-09-03", expected_revision=None)
        try:
            delete_trading_transaction(root_partial, transaction_revision=deleted_buy_revision, expected_revision=None)
        except ValueError as exc:
            partial_delete_rejected = "賣出股數超過當時庫存" in str(exc)
        else:
            partial_delete_rejected = False
        check("partial_historical_buy_delete_rejects_missing_inventory", True, partial_delete_rejected)

        root_cash = Path(temp_dir) / "cash-delete"
        cash_state = initialize_trading_account_state(root_cash, cash=1_000_000)
        cash_before_buy = int(cash_state["cash_milli"])
        cash_state = record_manual_trading_buy(
            root_cash, ticker="7795", qty=1000, price=489, trade_date="2026-09-11", expected_revision=None
        )
        cash_buy_revision = int(cash_state["revision"])
        check("buy_delete_regression_buy_reduces_cash", True, int(cash_state["cash_milli"]) < cash_before_buy)
        cash_state = delete_trading_transaction(
            root_cash, transaction_revision=cash_buy_revision, expected_revision=None
        )
        check("buy_delete_regression_restores_cash_exactly", cash_before_buy, int(cash_state["cash_milli"]))
        check("buy_delete_regression_removes_open_position", False, "7795" in cash_state["positions"])

        root3 = Path(temp_dir) / "third"
        state3 = initialize_trading_account_state(root3, cash=1_000_000)
        state3 = set_trading_cash_balance(root3, cash=900_000, expected_revision=state3["revision"])
        state3 = record_manual_trading_buy(
            root3, ticker="2330", qty=10, price=100, trade_date="2026-09-03", expected_revision=None
        )
        check("latest_revision_inside_lock_allows_user_intent_buy", 2, state3["revision"])

        # Scanner-origin BUY must persist immutable strategy params directly on the
        # position so next-day management never depends on a broker ENTRY order.
        from core.params_io import params_to_json_dict
        from core.portfolio_param_runtime import build_portfolio_params_signature
        from services.trading.strategy_param_runtime import (
            build_trading_candidate_strategy_lineage,
            resolve_trading_position_strategy_binding,
        )
        lineage_root = Path(temp_dir) / "strategy-lineage"
        lineage_state = initialize_trading_account_state(lineage_root, cash=1_000_000)
        params_payload = params_to_json_dict(base_params)
        candidate = {
            "ticker": "2317",
            "trade_date": "2026-09-03",
            "signal_date": "2026-09-03",
            "kind": "buy",
            "proj_qty": 120,
            "proj_cost": 12_345.0,
            "ensemble_member_key": "1",
            "params_signature": build_portfolio_params_signature(base_params),
            "ensemble_member_params_by_key": {"1": params_payload},
            "execution_plan_seed": {
                "init_sl": 90, "init_trail": 92, "target_price": 120,
                "limit_price": 100, "entry_atr": 5, "entry_type": "normal",
                "trade_date": "2026-09-03",
            },
        }
        lineage = build_trading_candidate_strategy_lineage(candidate)
        check(
            "scanner_strategy_lineage_persists_prefill_lifecycle_evidence",
            ["2026-09-03", "2026-09-03", 120, 12_345.0],
            [lineage.get("candidate_trade_date"), lineage.get("signal_date"), lineage.get("planned_qty"), lineage.get("planned_cost")],
        )
        lineage_state = record_strategy_trading_buy(
            lineage_root, ticker="2317", qty=100, price=100, trade_date="2026-09-04",
            expected_revision=None, params=base_params,
            execution_plan_seed=candidate["execution_plan_seed"], strategy_lineage=lineage,
        )
        lineage_record = lineage_state["positions"]["2317"]
        check("scanner_strategy_buy_does_not_require_entry_broker_order", None, lineage_record["broker"].get("entry_order_id"))
        check("scanner_strategy_buy_persists_position_strategy_lineage", lineage["lineage_id"], (lineage_record.get("strategy_lineage") or {}).get("lineage_id"))
        binding = resolve_trading_position_strategy_binding(lineage_record, orders={"orders": {}})
        check("position_strategy_lineage_resolves_without_orders_json", "position_strategy_lineage", binding["source"])
        lineage_read = get_trading_account_read_model(lineage_root)
        check("account_read_model_prefers_position_lineage_key", f"POSITION:{lineage['lineage_id']}", lineage_read["positions"][0]["strategy_lineage_key"])
        rebuilt_lineage = rebuild_trading_account_economics(
            lineage_state, accounting_params=build_standalone_trading_accounting_params()
        )
        check("account_replay_preserves_position_strategy_lineage", lineage["lineage_id"], (rebuilt_lineage["positions"]["2317"].get("strategy_lineage") or {}).get("lineage_id"))
        lineage_state = record_manual_trading_sell(
            lineage_root, ticker="2317", qty=100, price=120, trade_date="2026-09-05", expected_revision=None
        )
        from services.trading.account_dashboard import _actual_outcome_metrics, build_trading_account_dashboard_read_model
        lineage_dashboard = build_trading_account_dashboard_read_model(lineage_root)
        lineage_closed = lineage_dashboard["closed_trades"][0]
        lineage_perf = lineage_dashboard["performance"][1]
        check("closed_trade_strategy_lifecycle_preserves_raw_source", "strategy_fill", lineage_closed["source"])
        check("performance_strategy_lifecycle_is_account_wide_without_source_dimension", False, "source" in lineage_perf)
        check_true("closed_trade_keeps_strategy_r_multiple_as_lineage_diagnostic", lineage_closed["r_mult"] is not None)
        check("performance_actual_closed_win_rate_uses_net_pnl_outcome", 100.0, lineage_perf["win_rate_pct"])
        check("performance_all_wins_has_no_observed_loss_r_unit", None, lineage_perf["expected_value_r"])
        check("performance_all_wins_has_no_fake_risk_reward_sentinel", None, lineage_perf["risk_reward_ratio"])
        empirical = _actual_outcome_metrics([{"pnl": 300.0}, {"pnl": -100.0}])
        check("performance_empirical_risk_unit_is_average_actual_loss", 100.0, empirical["actual_risk_unit"])
        check("performance_empirical_payoff_is_average_win_over_average_loss", 3.0, empirical["risk_reward_ratio"])
        check("performance_empirical_ev_r_is_mean_pnl_over_average_actual_loss", 1.0, empirical["expected_value_r"])
        check("performance_empirical_win_rate_counts_actual_positive_outcomes", 50.0, empirical["win_rate_pct"])
        loss_only = _actual_outcome_metrics([{"pnl": -80.0}, {"pnl": -120.0}])
        check("performance_all_losses_empirical_ev_is_minus_one_r", -1.0, loss_only["expected_value_r"])
        check("performance_all_losses_has_no_win_loss_payoff_ratio", None, loss_only["risk_reward_ratio"])

    # Account performance uses closed lifecycle economics and preserves open
    # stock count/cost even when a current market price is temporarily missing.
    with tempfile.TemporaryDirectory() as temp_dir:
        from services.trading.account_dashboard import build_trading_account_dashboard_read_model

        root = Path(temp_dir)
        perf_state = initialize_trading_account_state(root, cash=1_000_000)
        perf_state = adopt_existing_trading_position(
            root, ticker="2330", qty=100, cost_basis_total=10_000,
            entry_date="2026-09-01", expected_revision=None,
        )
        perf_state = correct_existing_trading_position(
            root, ticker="2330", qty=100, cost_basis_total=20_000,
            entry_date="2026-09-01", expected_revision=None,
        )
        dashboard_open = build_trading_account_dashboard_read_model(root)
        open_perf = dashboard_open["performance"][0]
        check("open_inventory_preserves_manual_raw_source", "manual_adopted", dashboard_open["positions"][0]["source"])
        check("performance_manual_inventory_is_account_wide_without_source_dimension", False, "source" in open_perf)
        check("performance_missing_market_price_keeps_open_stock_count", 1, open_perf["stock_count"])
        check("performance_missing_market_price_keeps_open_cost", 20_000.0, open_perf["cost"])
        check("performance_open_inventory_has_no_fake_trade_win_rate", None, open_perf["win_rate_pct"])
        perf_state = record_manual_trading_sell(
            root, ticker="2330", qty=100, price=300, trade_date="2026-09-02", expected_revision=None
        )
        dashboard_closed = build_trading_account_dashboard_read_model(root)
        closed_perf = dashboard_closed["performance"][1]
        check("performance_closed_cost_consumes_broker_truth_correction", 20_000.0, closed_perf["cost"])
        check("performance_closed_row_uses_realized_pnl", dashboard_closed["closed_trades"][0]["pnl"], closed_perf["pnl"])

    # AI: Pause a real commit after its revision checks; another caller must
    # not accept the same revision and overwrite that pending commit.
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from services.trading.state_lock import TradingStateBusyError

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        initialize_trading_account_state(root, cash=100)
        writing, release = Event(), Event()

        # Coverage instrumentation can make the first worker substantially slower
        # than a normal suite run.  Do not start the competing mutation unless the
        # first worker has actually entered the patched commit window; otherwise
        # the test itself can create an unrelated stale-revision race.
        concurrency_timeout_seconds = 30

        def paused_write(path, payload):
            writing.set()
            if not release.wait(timeout=concurrency_timeout_seconds):
                raise RuntimeError("synthetic commit was not released")
            atomic_write_json(path, payload)

        with patch("services.trading.account_state.atomic_write_json", side_effect=paused_write):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(set_trading_cash_balance, root, cash=90, expected_revision=0)
                entered_commit_window = writing.wait(timeout=concurrency_timeout_seconds)
                try:
                    check("concurrent_cash_test_reaches_commit_window", True, entered_commit_window)
                    contention_rejected = False
                    rejection_type = None
                    if entered_commit_window:
                        try:
                            set_trading_cash_balance(root, cash=80, expected_revision=0)
                        except (TradingStateBusyError, TradingAccountRevisionConflict) as exc:
                            # The correctness invariant is no lost update.  In-process
                            # contention should normally fail at the lock boundary; on
                            # platforms where the first commit wins the race, an atomic
                            # stale-revision rejection is equally safe and must not crash
                            # the whole synthetic coverage suite.
                            contention_rejected = True
                            rejection_type = type(exc).__name__
                    check("concurrent_cash_change_rejects_before_lost_update", True, contention_rejected)
                    check(
                        "concurrent_cash_change_uses_safe_rejection_type",
                        True,
                        rejection_type in {"TradingStateBusyError", "TradingAccountRevisionConflict"},
                    )
                finally:
                    release.set()
                committed = pending.result(timeout=concurrency_timeout_seconds)
        actual = load_trading_account_state(root)
        check("concurrent_cash_change_keeps_one_committed_revision", 1, actual["revision"])
        check("concurrent_cash_change_preserves_first_commit", money_to_milli(90), actual["cash_milli"])
        check("concurrent_cash_change_preserves_event_chain", [0, 1], [row["revision"] for row in actual["events"]])
        next_state = set_trading_cash_balance(root, cash=80, expected_revision=committed["revision"])
        check("completed_commit_releases_lock_for_next_revision", 2, next_state["revision"])

    # AI: Trading account/orders/fill recovery are one in-process mutation domain.
    # The mutex must not depend on project-root path identity: Windows path aliases
    # or an accidentally different root object must never allow a second writer to
    # enter while another Trading commit is paused.
    with tempfile.TemporaryDirectory() as temp_dir_a, tempfile.TemporaryDirectory() as temp_dir_b:
        root_a, root_b = Path(temp_dir_a), Path(temp_dir_b)
        initialize_trading_account_state(root_a, cash=100)
        initialize_trading_account_state(root_b, cash=200)
        root_a_state_path = resolve_trading_account_state_path(root_a).resolve()
        writing, release = Event(), Event()
        original_atomic_write_json = atomic_write_json

        def pause_root_a_only(path, payload):
            if Path(path).resolve() == root_a_state_path:
                writing.set()
                if not release.wait(timeout=concurrency_timeout_seconds):
                    raise RuntimeError("synthetic cross-root commit was not released")
            original_atomic_write_json(path, payload)

        with patch("services.trading.account_state.atomic_write_json", side_effect=pause_root_a_only):
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(set_trading_cash_balance, root_a, cash=90, expected_revision=0)
                entered_commit_window = writing.wait(timeout=concurrency_timeout_seconds)
                try:
                    check("process_wide_cash_test_reaches_commit_window", True, entered_commit_window)
                    cross_root_rejected = False
                    if entered_commit_window:
                        try:
                            set_trading_cash_balance(root_b, cash=180, expected_revision=0)
                        except TradingStateBusyError:
                            cross_root_rejected = True
                    check("process_wide_mutex_rejects_second_project_root", True, cross_root_rejected)
                finally:
                    release.set()
                pending.result(timeout=concurrency_timeout_seconds)
        check("process_wide_mutex_preserves_first_project_commit", money_to_milli(90), load_trading_account_state(root_a)["cash_milli"])
        check("process_wide_mutex_leaves_second_project_unchanged", money_to_milli(200), load_trading_account_state(root_b)["cash_milli"])

    # Existing broker truth can be promoted into the same frozen-Params managed
    # position contract without changing cash or inventory economics.
    from core.entry_plans import build_position_from_entry_fill as _build_managed_position
    from core.file_integrity import canonical_json_sha256 as _canonical_json_sha256
    from core.params_io import params_to_json_dict as _params_json
    from core.trading_account_state import (
        activate_manual_trading_position_management as _activate_manual_management,
        adopt_manual_trading_position as _adopt_manual_position,
        build_empty_trading_account_state as _empty_account,
    )
    _activation_state = _empty_account(
        timestamp="2026-09-17T08:00:00+08:00", mutation_id="activation-init", cash=1_000_000
    )
    _activation_position = _build_managed_position(
        buy_price=100.0, qty=1000, params=base_params, entry_atr=5.0,
        ticker="2330", trade_date="2026-09-17",
    )
    _activation_cost = int(_activation_position["net_buy_total_milli"])
    _activation_state = _adopt_manual_position(
        _activation_state,
        ticker="2330", qty=1000,
        cost_basis_total=float(_activation_cost) / 1000.0,
        entry_date="2026-08-01",
        timestamp="2026-09-17T08:01:00+08:00", mutation_id="activation-adopt",
    )
    _frozen = _params_json(base_params)
    _activation_lineage = {
        "lineage_id": "MANUAL-ACTIVATION-LINEAGE",
        "frozen_params": _frozen,
        "frozen_params_sha256": _canonical_json_sha256(_frozen),
    }
    _activation_position["remaining_cost_basis_milli"] = int(
        _activation_state["positions"]["2330"]["broker"]["remaining_cost_basis_milli"]
    )
    _activation_position["net_buy_total_milli"] = int(
        _activation_state["positions"]["2330"]["broker"]["initial_cost_basis_milli"]
    )
    _activation_cash = _activation_state["cash_milli"]
    _activation_broker = deepcopy(_activation_state["positions"]["2330"]["broker"])
    _activation_state = _activate_manual_management(
        _activation_state,
        ticker="2330",
        management_lineage=_activation_lineage,
        position_state=_activation_position,
        management_start_date="2026-09-17",
        timestamp="2026-09-17T08:02:00+08:00",
        mutation_id="activation-manage",
    )
    _activation_record = _activation_state["positions"]["2330"]
    check(
        "manual_adopted_management_activation_preserves_cash_and_broker_truth",
        [_activation_cash, _activation_broker],
        [_activation_state["cash_milli"], _activation_record["broker"]],
    )
    check(
        "manual_adopted_management_activation_becomes_frozen_params_managed_position",
        ["manual_managed", "active", "2026-09-17", "MANUAL-ACTIVATION-LINEAGE"],
        [
            _activation_record.get("source"),
            (_activation_record.get("strategy_management") or {}).get("status"),
            (_activation_record.get("strategy_management") or {}).get("management_start_date"),
            (_activation_record.get("management_lineage") or {}).get("lineage_id"),
        ],
    )
    _activation_rebuilt = rebuild_trading_account_economics(_activation_state)
    check(
        "manual_adopted_management_activation_survives_economic_replay_without_cash_change",
        ["manual_managed", _activation_cash],
        [_activation_rebuilt["positions"]["2330"].get("source"), _activation_rebuilt.get("cash_milli")],
    )
    _normalized_initial = deepcopy(_activation_position)
    _activation_state = _activate_manual_management(
        _activation_state,
        ticker="2330",
        management_lineage=_activation_lineage,
        position_state=deepcopy(_activation_position),
        initial_position_state=_normalized_initial,
        management_start_date="2026-08-01",
        last_rollforward_date="2026-09-17",
        timestamp="2026-09-17T08:03:00+08:00",
        mutation_id="activation-normalize",
    )
    _normalized_record = _activation_state["positions"]["2330"]
    check(
        "manual_managed_legacy_takeover_can_normalize_to_original_entry_without_broker_or_cash_change",
        [_activation_cash, _activation_broker, "2026-08-01", "2026-09-17"],
        [
            _activation_state["cash_milli"],
            _normalized_record["broker"],
            (_normalized_record.get("strategy_management") or {}).get("management_start_date"),
            (_normalized_record.get("strategy_management") or {}).get("last_rollforward_date"),
        ],
    )

    # A frozen Research tax/fee schedule must never enter the actual brokerage
    # ledger. A real fee discount refund is entered only through cash reconcile.
    from core.strategy_params import V16StrategyParams as _StrategyParams
    _frozen_strategy = _StrategyParams(tax_rate=0.017, min_fee=0.0, buy_fee=0.000399, sell_fee=0.000399)
    _broker_overlay = overlay_trading_accounting_params(_frozen_strategy)
    check("trading_broker_overlay_ignores_frozen_research_stock_tax", 0.003, _broker_overlay.tax_rate)
    check("trading_broker_overlay_ignores_frozen_research_min_fee", 20.0, _broker_overlay.min_fee)
    check("trading_broker_overlay_ignores_frozen_research_fee_discount", 0.001425, _broker_overlay.buy_fee)
    check("trading_stock_tax_on_actual_sell_is_three_thousandths", money_to_milli(300), build_sell_ledger_from_price(100, 1000, _broker_overlay, ticker="2330")["tax_milli"])
    check("trading_etf_tax_on_actual_sell_is_one_thousandth", money_to_milli(100), build_sell_ledger_from_price(100, 1000, _broker_overlay, ticker="0050")["tax_milli"])
    with tempfile.TemporaryDirectory() as _broker_root:
        _cash_state = initialize_trading_account_state(_broker_root, cash=200_000)
        _cash_state = record_manual_trading_buy(
            _broker_root, ticker="2330", qty=1000, price=100,
            trade_date="2026-09-01", expected_revision=_cash_state["revision"],
        )
        _raw_cash_after_fill = money_to_milli(200_000 - 100_000 - 142)
        check("trading_buy_cash_is_raw_fee_without_automatic_sixfold_refund", _raw_cash_after_fill, _cash_state["cash_milli"])
        _manual_refund_milli = money_to_milli(57)
        _cash_state = set_trading_cash_balance(
            _broker_root, cash=200_000 - 100_000 - 142 + 57,
            expected_revision=_cash_state["revision"], note="synthetic broker cashback received",
        )
        check("trading_manual_rebate_updates_cash_only_when_user_enters_balance", _raw_cash_after_fill + _manual_refund_milli, _cash_state["cash_milli"])
        check("trading_manual_rebate_is_an_explicit_cash_event_not_trade_repricing", "set_cash_balance", _cash_state["events"][-1]["mutation_type"])
        check("trading_manual_rebate_replays_same_cash_delta", _cash_state["cash_milli"], rebuild_trading_account_economics(_cash_state, accounting_params=build_standalone_trading_accounting_params())["cash_milli"])

    summary["checks"] = len(results)
    return results, summary



def validate_trading_daily_workflow_contract_case(base_params):
    case_id = "TRADING_DAILY_WORKFLOW"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_daily')

    from core.params_io import params_to_json_dict
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from core.trading_policy import get_trading_strategy_profile, resolve_trading_selected_strategy_param_path
    import services.trading.daily_workflow as daily_workflow

    profile = get_trading_strategy_profile()
    project_root = Path(__file__).resolve().parents[2]

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        paths = resolve_runtime_domain_paths(root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile)
        data_dir = Path(paths.data_dir)
        data_dir.mkdir(parents=True)
        pd.DataFrame({
            "Date": ["2026-09-03", "2026-09-04"],
            "Open": [100, 101],
            "High": [102, 103],
            "Low": [99, 100],
            "Close": [101, 102],
            "Volume": [1000, 1100],
        }).to_csv(data_dir / "2330.csv", index=False)

        selected_path = Path(resolve_trading_selected_strategy_param_path(root))
        selected_path.parent.mkdir(parents=True, exist_ok=True)

        def _write_param_payload(latest_date: str, member_count: int = 1):
            members = [
                {"member_index": idx + 1, "seed": idx + 1, "params": params_to_json_dict(base_params)}
                for idx in range(member_count)
            ]
            payload = _build_synthetic_trading_pit_param_payload(
                members=members,
                selector=profile.param_selector,
                meta={
                    "selected_model_mode": "trade",
                    "walk_forward_policy": {"latest_data_date": latest_date},
                },
            )
            selected_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        _write_param_payload("2026-09-04", 1)
        _publish_synthetic_trading_input_lineage(root, market_date="2026-09-04")
        snapshot = daily_workflow.build_trading_daily_workflow_snapshot(root)
        check("workflow_snapshot_reads_latest_trading_data", "2026-09-04", snapshot.get("latest_data_date"))
        check("workflow_snapshot_reads_param_latest_date", "2026-09-04", snapshot.get("param_latest_data_date"))
        check("workflow_snapshot_supports_single_member_identity", 1, snapshot.get("param_member_count"))
        check("workflow_snapshot_single_member_min_agree_is_one", 1, snapshot.get("param_min_agree"))
        check("workflow_snapshot_ready_when_data_and_params_match", True, snapshot.get("params_ready_for_scan"))
        check("workflow_snapshot_requires_canonical_v2_consumer_state", True, snapshot.get("market_data_ready"))
        check("workflow_snapshot_exposes_total_market_count_for_overview", 1, (snapshot.get("current_execution_pool_stats") or {}).get("listed_count"))
        check("workflow_snapshot_exposes_quick_filter_count_for_overview", 1, snapshot.get("current_execution_pool_ticker_count"))
        check("workflow_snapshot_exposes_market_data_source_view_identity", 64, len(str(snapshot.get("market_data_source_view_fingerprint") or "")))
        check("workflow_scanner_output_is_trading_scoped", "outputs/trading/scanner", snapshot.get("scanner_output_dir"))

        fake_scan = {
            "count_scanned": 1,
            "elapsed_time": 0.01,
            "count_history_qualified": 1,
            "count_skipped_insufficient": 0,
            "count_sanitized_candidates": 0,
            "max_workers": 1,
            "pool_start_method": "spawn",
            "scanned_tickers": ["2330"],
            "candidate_rows": [{
                "ticker": "2330",
                "kind": "buy",
                "sort_value": 1.5,
                "expected_value": 0.3,
                "proj_cost": 100000,
                "text": "synthetic candidate",
                "trade_date": "2026-09-04",
                "signal_date": "2026-09-04",
                "execution_plan_seed": {
                    "ticker": "2330",
                    "limit_price": 102.0,
                    "init_sl": 98.0,
                    "init_trail": 99.0,
                    "target_price": 106.0,
                    "entry_atr": 2.0,
                    "trade_date": "2026-09-04",
                    "shadow_position_state": {
                        "qty": 1000,
                        "pending_exit_action": None,
                        "pending_exit_trigger_price": float("nan"),
                    },
                },
            }],
            "scanner_issue_log_path": None,
        }
        with patch.object(daily_workflow, "run_daily_scanner", return_value=fake_scan) as scanner_mock:
            scan_result = daily_workflow.run_trading_candidate_scan(project_root=root)
        scanner_args = scanner_mock.call_args
        check("trading_scanner_uses_v2_runtime_data_dir", str((root / "data" / "trading" / "market_data_v2").resolve()), str(Path(scanner_args.args[0]).resolve()))
        check("trading_scanner_injects_v2_prepared_frames", ["2330"], sorted((scanner_args.kwargs.get("prepared_frames") or {}).keys()))
        check("trading_scanner_injects_trading_output_dir", str((root / "outputs" / "trading" / "scanner").resolve()), str(Path(scanner_args.kwargs["output_dir"]).resolve()))
        check("trading_scanner_requests_execution_context_for_allocator", True, scanner_args.kwargs.get("include_execution_context"))
        check("trading_scanner_receives_canonical_current_universe_membership", ["2330"], scanner_args.kwargs.get("ticker_membership"))
        check("trading_scanner_reports_exact_scanned_membership", ["2330"], scan_result.get("scanned_tickers"))
        check("trading_scanner_returns_candidate_rows", 1, len(scan_result.get("candidate_rows") or []))
        candidate_snapshot_payload = json.loads(
            (root / "outputs" / "trading" / "scanner" / "candidate_snapshot.json").read_text(encoding="utf-8")
        )
        persisted_candidate = dict((candidate_snapshot_payload.get("candidate_rows") or [{}])[0])
        check("trading_scanner_persists_candidate_snapshot", True, (root / "outputs" / "trading" / "scanner" / "candidate_snapshot.json").is_file())
        from services.trading.strategy_param_runtime import resolve_trading_candidate_frozen_params
        runtime_candidate_fields = {"params_obj", "_ensemble_context", "_origin_context", "ensemble_member_origin_contexts_by_key"}
        for persisted_scope, persisted_row in (
            ("snapshot", persisted_candidate),
            ("lineage", persisted_candidate["signal_lineage"]["origin_candidate"]),
        ):
            check(f"trading_{persisted_scope}_excludes_runtime_origin_objects", True,
                  runtime_candidate_fields.isdisjoint(persisted_row))
            restored_params, restored_member = resolve_trading_candidate_frozen_params(persisted_row)
            check(f"trading_{persisted_scope}_reconstructs_original_params", params_to_json_dict(base_params),
                  params_to_json_dict(restored_params))
            check(f"trading_{persisted_scope}_preserves_original_params_signature", persisted_row["params_signature"],
                  restored_member["params_signature"])
        persisted_shadow = dict(
            ((persisted_candidate.get("execution_plan_seed") or {}).get("shadow_position_state") or {})
        )
        check(
            "trading_scanner_serializes_idle_shadow_pending_exit_trigger_as_json_null",
            None,
            persisted_shadow.get("pending_exit_trigger_price"),
        )
        check("trading_scanner_carries_matching_data_date", "2026-09-04", scan_result.get("latest_data_date"))
        check("trading_scanner_carries_market_data_consumer_state_identity", 64, len(str(scan_result.get("market_data_consumer_state_sha256") or "")))
        check("trading_scanner_carries_param_binding_identity", 64, len(str(scan_result.get("param_binding_sha256") or "")))

        _write_param_payload("2026-09-03", 1)
        stale_snapshot = daily_workflow.build_trading_daily_workflow_snapshot(root)
        check("older_trading_params_are_reusable_but_not_implicitly_current", True, stale_snapshot.get("params_reusable"))
        check("older_trading_params_require_explicit_current_binding", False, stale_snapshot.get("params_ready_for_scan"))
        try:
            daily_workflow.run_trading_candidate_scan(project_root=root)
        except RuntimeError:
            stale_rejected = True
        else:
            stale_rejected = False
        check("older_trading_params_are_rejected_before_explicit_reuse_binding", True, stale_rejected)

        reuse_result = daily_workflow.reuse_trading_strategy_params(project_root=root)
        check("explicit_reuse_preserves_original_param_training_date", "2026-09-03", reuse_result.get("param_training_data_date"))
        check("explicit_reuse_binds_current_trading_data_date", "2026-09-04", reuse_result.get("latest_data_date"))
        check("explicit_reuse_records_usage_mode", "reuse_existing", reuse_result.get("param_usage_mode"))
        rebound_snapshot = daily_workflow.build_trading_daily_workflow_snapshot(root)
        # AI: Keep the real post-reuse read model for the headless Workbench
        # rendering check below, before the fixture switches to an ensemble.
        reused_workflow_snapshot = dict(rebound_snapshot)
        check("explicit_reuse_makes_params_ready_for_scan", True, rebound_snapshot.get("params_ready_for_scan"))
        with patch.object(daily_workflow, "run_daily_scanner", return_value=fake_scan):
            reused_scan = daily_workflow.run_trading_candidate_scan(project_root=root)
        check("explicit_reuse_allows_scanner_without_retraining", "2026-09-04", reused_scan.get("latest_data_date"))

        _write_param_payload("2026-09-04", 2)
        from services.trading.strategy_param_state import publish_trading_strategy_param_binding
        publish_trading_strategy_param_binding(root)
        ensemble_snapshot = daily_workflow.build_trading_daily_workflow_snapshot(root)
        check("multi_member_selector_is_supported_by_trading_runtime", 2, ensemble_snapshot.get("param_member_count"))
        check("multi_member_selector_uses_canonical_auto_min_agree", 2, ensemble_snapshot.get("param_min_agree"))
        check("multi_member_selector_is_ready_for_scan", True, ensemble_snapshot.get("params_ready_for_scan"))
        ensemble_scan_a = dict(fake_scan)
        ensemble_scan_b = dict(fake_scan)
        with patch.object(daily_workflow, "run_daily_scanner", side_effect=[ensemble_scan_a, ensemble_scan_b]) as ensemble_scanner_mock:
            ensemble_scan = daily_workflow.run_trading_candidate_scan(project_root=root)
        check("multi_member_scanner_executes_each_finalist_member", 2, ensemble_scanner_mock.call_count)
        check("multi_member_scanner_applies_canonical_agreement", 1, len(ensemble_scan.get("candidate_rows") or []))
        ensemble_row = dict((ensemble_scan.get("candidate_rows") or [{}])[0])
        # AI: This signal was born under the one-member policy above. Changing
        # current Params must not rewrite its frozen vote/threshold identity.
        check("existing_signal_keeps_frozen_vote_count", 1, ensemble_row.get("ensemble_vote_count"))
        check("existing_signal_keeps_frozen_min_agree", 1, ensemble_row.get("ensemble_min_agree"))
        # Test the two-member birth contract in a genuinely independent state,
        # not by deleting the original binding or weakening freeze semantics.
        with tempfile.TemporaryDirectory() as fresh_dir:
            fresh_root = Path(fresh_dir)
            fresh_paths = resolve_runtime_domain_paths(fresh_root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile)
            fresh_data_dir = Path(fresh_paths.data_dir)
            fresh_data_dir.mkdir(parents=True)
            (fresh_data_dir / "2330.csv").write_bytes((data_dir / "2330.csv").read_bytes())
            fresh_selected = Path(resolve_trading_selected_strategy_param_path(fresh_root))
            fresh_selected.parent.mkdir(parents=True, exist_ok=True)
            fresh_selected.write_bytes(selected_path.read_bytes())
            _publish_synthetic_trading_input_lineage(fresh_root, market_date="2026-09-04")
            with patch.object(daily_workflow, "run_daily_scanner", side_effect=[deepcopy(fake_scan), deepcopy(fake_scan)]) as fresh_scanner:
                fresh_scan = daily_workflow.run_trading_candidate_scan(project_root=fresh_root)
            check("new_multi_member_signal_evaluates_each_member", 2, fresh_scanner.call_count)
            ensemble_row = dict((fresh_scan.get("candidate_rows") or [{}])[0])
        check("multi_member_candidate_records_vote_count", 2, ensemble_row.get("ensemble_vote_count"))
        check("multi_member_candidate_records_min_agree", 2, ensemble_row.get("ensemble_min_agree"))
        check("multi_member_candidate_keeps_representative_params_identity", True, bool(ensemble_row.get("params_signature")) and bool(ensemble_row.get("ensemble_member_key")))

    # AI: Trading actions are independent explicit decisions. Removed legacy
    # Data -> lifecycle -> Params -> Scanner batch is not an execution fallback.
    param_calls = []
    with patch.object(
        daily_workflow, "run_trading_strategy_param_training",
        side_effect=lambda **_kwargs: param_calls.append("train") or {"status": "READY"},
    ), patch.object(
        daily_workflow, "run_trading_candidate_scan",
        side_effect=lambda **_kwargs: param_calls.append("scanner") or {"status": "READY", "candidate_rows": []},
    ), patch(
        "services.trading.market_data_update.run_trading_market_data_update",
        side_effect=AssertionError("Trading action invoked Market Data update"),
    ):
        trained = daily_workflow.run_trading_param_step(
            project_root=project_root, mode=daily_workflow.TRADING_PARAM_MODE_TRAIN,
        )
        check("trading_param_step_has_no_implicit_scanner_or_market_data_update", ["train"], param_calls)
        scanned = daily_workflow.run_trading_candidate_scan(project_root=project_root)
    check("trading_scanner_is_explicit_action_after_params", ["train", "scanner"], param_calls)
    check("trading_param_and_scanner_steps_keep_own_status", ("READY", "READY"), (trained["status"], scanned["status"]))

    reuse_calls = []
    with patch.object(
        daily_workflow, "reuse_trading_strategy_params",
        side_effect=lambda **_kwargs: reuse_calls.append("reuse") or {"status": "READY"},
    ), patch.object(
        daily_workflow, "run_trading_strategy_param_training",
        side_effect=AssertionError("reuse unexpectedly retrained Params"),
    ):
        reused = daily_workflow.run_trading_param_step(
            project_root=project_root, mode=daily_workflow.TRADING_PARAM_MODE_REUSE,
        )
    check("trading_explicit_params_reuse_does_not_retrain", ["reuse"], reuse_calls)
    check("trading_explicit_params_reuse_returns_ready", "READY", reused["status"])

    # AI: Historical replay cannot suppress broker-truth reentry until first-
    # observation/frozen admission actually accepts that replay.
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as temp_dir:
        reentry_root = Path(temp_dir)
        reentry_runtime = {
            "root": reentry_root,
            "profile": SimpleNamespace(strategy_id="full_rule_based_no_dl", param_selector="base_finalists_agree"),
            "latest_data_date": "2026-10-09",
            "param_latest_data_date": "2026-10-09",
            "param_member_count": 4,
            "param_min_agree": 3,
            "member_count": 4,
            "current_universe_tickers": ["2330"],
            "selected_path": reentry_root / "selected.json",
            "selected_params_sha256": "selected_sha",
            "market_data_consumer_state_sha256": "market_sha",
            "market_data_source_view_fingerprint": "view_sha",
            "param_binding_sha256": "binding_sha",
        }
        provisional = {"ticker": "2330", "signal_date": "2026-08-01", "sort_value": 1.0}
        reentry = {
            "ticker": "2330", "signal_date": "2026-10-05",
            "entry_source": "breakout_reentry", "sort_value": 0.0,
            "ensemble_vote_count": 3, "ensemble_min_agree": 3,
            "ensemble_member_count": 4,
        }
        calls = []
        accepted_regular = []

        def _freeze(*_args, candidate_rows, **_kwargs):
            calls.append(("freeze", len(candidate_rows)))
            return list(accepted_regular)

        def _reentry(*_args, information_date, excluded_tickers):
            calls.append(("reentry", sorted(excluded_tickers)))
            return [] if "2330" in excluded_tickers else [dict(reentry)]

        with patch.object(daily_workflow, "load_trading_scanner_runtime", return_value=reentry_runtime), \
             patch.object(daily_workflow, "resolve_runtime_output_dir", return_value=reentry_root), \
             patch.object(daily_workflow, "open_trading_v2_consumer_view", return_value=object()), \
             patch.object(daily_workflow, "build_trading_v2_ohlcv_frames", return_value={}), \
             patch.object(daily_workflow, "_run_trading_scanner_param_runtime", return_value={"candidate_rows": [dict(provisional)], "scanned_tickers": ["2330"]}), \
             patch.object(daily_workflow, "freeze_trading_candidate_lineages", side_effect=_freeze), \
             patch.object(daily_workflow, "build_trading_live_reentry_candidate_rows", side_effect=_reentry), \
             patch.object(daily_workflow, "resolve_trading_candidate_snapshot_path", return_value=reentry_root / "candidate.json"), \
             patch.object(daily_workflow, "atomic_write_json"), \
             patch.object(daily_workflow, "compute_file_sha256", return_value="snapshot_sha"), \
             patch.object(daily_workflow, "partition_trading_candidate_rows_for_information_date", side_effect=lambda rows, **_kw: (rows, [])):
            fallback_scan = daily_workflow.run_trading_candidate_scan(project_root=reentry_root)
            check("trading_reentry_is_evaluated_after_frozen_admission", [("freeze", 1), ("reentry", [])], calls)
            check("trading_reentry_survives_rejected_provisional_historical_replay", ["breakout_reentry"], [r.get("entry_source") for r in fallback_scan["candidate_rows"]])
            check("trading_reentry_count_matches_actual_accepted_live_rows", 1, fallback_scan["live_reentry_candidate_count"])
            accepted_regular = [dict(provisional)]
            calls.clear()
            admitted_scan = daily_workflow.run_trading_candidate_scan(project_root=reentry_root)
            check("admitted_regular_lineage_suppresses_duplicate_broker_reentry", [("freeze", 1), ("reentry", ["2330"])], calls)
            check("admitted_regular_lineage_does_not_create_second_candidate", 1, len(admitted_scan["candidate_rows"]))
            check("admitted_regular_lineage_has_zero_live_reentry", 0, admitted_scan["live_reentry_candidate_count"])

    # AI: Quality-median tie provenance must not depend on parallel member order.
    from itertools import permutations
    from core.portfolio_ensemble import aggregate_ensemble_candidate_rows
    tied_member_rows = [
        {
            "ticker": "2330", "signal_date": "2026-10-08",
            "ensemble_member_key": f"m{i}", "sort_value": 1.0,
            "use_breakout_quality_ranking": True,
            "breakout_quality_ranking_policy": "score",
            "breakout_quality_ranking_options": {},
            "breakout_quality_rank": {
                "score": 0.5, "available": True, "score_date": "2026-10-08",
                "score_source": "canonical_runtime", "filter_id": f"filter_{i}",
            },
        }
        for i in range(1, 4)
    ]
    rank_rows = [aggregate_ensemble_candidate_rows(order, min_agree=3)[0] for order in permutations(tied_member_rows)]
    check("quality_median_tie_provenance_is_permutation_invariant", {"filter_2"}, {row["breakout_quality_rank"]["filter_id"] for row in rank_rows})
    check("quality_median_tie_member_map_is_permutation_invariant", 1, len({tuple(row["ensemble_member_quality_rank_by_key"].keys()) for row in rank_rows}))
    check("quality_median_tie_keeps_canonical_score", {0.5}, {row["breakout_quality_score"] for row in rank_rows})


    panel_source = read_trading_account_panel_source(project_root)
    workflow_ui = panel_source.split('workflow_box = ttk.LabelFrame(content, text="每日 Trading 流程"', 1)[1].split('header = ttk.LabelFrame(content, text="Trading 帳戶"', 1)[0]
    check("workbench_daily_workflow_removes_data_and_batch_actions", True, '"1 更新資料"' not in workflow_ui and '"每日流程 1→2→3"' not in workflow_ui and '"data"' not in workflow_ui and '"all"' not in workflow_ui)
    check("workbench_daily_workflow_uses_compact_one_row_layout", True, 'padding=(8, 4)' in workflow_ui and 'pady=(0, 4)' in workflow_ui and 'workflow_bar.pack(fill="x")' in workflow_ui and 'promotion_row' not in workflow_ui and 'param_mode_row' not in workflow_ui)
    check("workbench_daily_workflow_strategy_selection_reuses_promotion", True, 'text="1 策略選擇"' in workflow_ui and 'command=self._open_strategy_promotion_dialog' in workflow_ui)
    check(
        "workbench_daily_workflow_release_status_only_in_dashboard", True,
        '_promotion_status_var' not in workflow_ui
        and '_render_strategy_params_overview' in panel_source
        and 'load_trading_release_state(WORKBENCH_PROJECT_ROOT)' in panel_source.split('def _render_strategy_params_overview', 1)[1].split('def refresh_operations_status', 1)[0]
        and 'self._render_strategy_params_overview(snapshot)' in panel_source
        and 'self._render_strategy_params_overview(self._operations_snapshot, release_state=state)' in panel_source,
    )
    check("workbench_removes_manual_position_rollforward_button", True, '持股日終推進' not in panel_source)
    check("workbench_exposes_separate_param_button", True, 'text="2 訓練／套用 Params"' in workflow_ui and 'self._start_workflow_action("params")' in workflow_ui and "套用新進場" not in workflow_ui)
    check("workbench_exposes_param_reuse_choice", True, '"沿用既有 Params"' in panel_source and '"重新訓練 Params"' in panel_source)
    check("workbench_daily_flow_has_no_hidden_provider_update_progress", True, "MarketDataDailyConsoleProgress" not in panel_source and "run_trading_market_data_update" not in panel_source)
    check("workbench_exposes_scanner_button", True, 'text="3 Scanner 候選"' in workflow_ui and 'self._start_workflow_action("scanner")' in workflow_ui)
    check("workbench_daily_workflow_only_tracks_param_and_scanner_actions", True, 'self._workflow_action_buttons["params"] = params_button' in workflow_ui and 'self._workflow_action_buttons["scanner"] = scanner_button' in workflow_ui)
    check("workbench_long_workflow_uses_background_thread", True, "threading.Thread(" in panel_source)
    check("workbench_exposes_scanner_pool_without_broker_oms_in_primary_layout", True, "侯選區" in panel_source and "advanced_notebook.grid(" not in panel_source)
    check("workbench_overview_uses_data_center_style_kpi_cards", True, "_overview_vars" in panel_source and all(label in panel_source for label in ("總股數", "符合快篩數", "Scanner 候選數", "可操作檔位", "可操作資金", "策略 / Params")) and "同步狀態" not in panel_source.split('operations_box = ttk.LabelFrame(self, text="Trading 儀表板"', 1)[1].split('workflow_box = ttk.LabelFrame(content, text="每日 Trading 流程"', 1)[0])
    check(
        "workbench_fixed_notes_move_to_fixed_bottom_status_bar",
        True,
        all(token in panel_source for token in (
            "self._footer_bar.grid(row=2",
            "操作提示｜",
            "_bind_footer_hint(workflow_box, WORKFLOW_HINT)",
            "_bind_footer_hint(candidate_box, SCANNER_HINT)",
            "_bind_footer_hint(pending_box, PENDING_ENTRY_HINT)",
            "_bind_footer_hint(trade_box, BUY_ENTRY_HINT)",
            'text="掛單輸入"',
            'text="直接補登買入"',
            'self._pending_draft_preview_var = tk.StringVar(value="")',
            "輸入手動股票或從 Scanner Pool 選取",
            "買入限價、預留成本、停損、停利由系統自動計算",
            "不經掛單區",
        ))
        and "掛單輸入（買入限價自動計算" not in panel_source
        and "直接補登買入（不經掛單區）" not in panel_source,
    )
    # AI: Exercise the actual Workbench render path without creating Tk widgets.
    # This must display the original training date after an explicit REUSE,
    # rather than the newer Trading market-data date. Do not depend on local
    # variable names or a fixed dashboard text layout.
    from types import SimpleNamespace
    from services.trading.operations_status import derive_trading_operations_status_from_preloaded
    from services.workbench_ui.trading_account_panel import TradingAccountPanel

    overview_snapshot = derive_trading_operations_status_from_preloaded(
        workflow=reused_workflow_snapshot,
        account=None,
        orders=None,
        candidate=None,
        proposed=None,
        protection=None,
        indicator_exit=None,
        position_rollforward=None,
    )
    overview_cards = []
    panel_stub = SimpleNamespace(
        _set_overview_card=lambda *args, **kwargs: overview_cards.append((args, kwargs))
    )
    with patch("services.workbench_ui.trading_account_panel_dashboard.get_trading_policy_snapshot", return_value={}):
        TradingAccountPanel._render_strategy_params_overview(
            panel_stub, overview_snapshot, release_state={"active": None, "pending": None}
        )
    params_cards = [args for args, _ in overview_cards if args and args[0] == "strategy_params"]
    params_detail = str(params_cards[-1][2]) if params_cards else ""
    original_train_date = str(reuse_result.get("param_training_data_date") or "")
    current_market_date = str(reuse_result.get("latest_data_date") or "")
    check(
        "workbench_reuse_mode_shows_original_param_training_date",
        True,
        bool(params_cards)
        and bool(original_train_date)
        and original_train_date != current_market_date
        and overview_snapshot.get("param_training_data_date") == original_train_date
        and overview_snapshot.get("param_usage_mode") == "reuse_existing"
        and original_train_date in params_detail
        and current_market_date not in params_detail
        and "沿用既有" in params_detail,
    )
    check("workbench_page_does_not_render_artifact_paths", False, any(token in panel_source for token in ("_path_var", "snapshot.get('text_path')", "snapshot.get('json_path')", "scanner_output_dir")))
    audit_body = panel_source.split("def _run_operational_audit", 1)[1].split("def _refresh_all_trading_state", 1)[0]
    check("workbench_operational_audit_dialog_does_not_render_report_path", False, "markdown_path" in audit_body or "report_path" in audit_body)

    from .check_result_utils import run_unittest_capability_cases
    from .test_trading_candidate_persistence import TradingCandidatePersistenceTests
    persistence_checks, persistence_details = run_unittest_capability_cases(
        case_id, "trading_daily", (TradingCandidatePersistenceTests,),
    )
    results.extend(persistence_checks)
    summary["candidate_persistence_regression"] = persistence_details
    summary["checks"] = len(results)
    return results, summary


def validate_trading_actionable_universe_scanner_membership_contract_case(base_params):
    case_id = "TRADING_ACTIONABLE_UNIVERSE_SCANNER_MEMBERSHIP"
    results, summary, check, check_true = bind_synthetic_case(case_id, "trading_scanner_membership")

    from core.params_io import params_to_json_dict
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from core.trading_policy import get_trading_strategy_profile, resolve_trading_selected_strategy_param_path
    from core.file_integrity import load_json_strict
    from services.scanner import scan_runner
    import services.trading.daily_workflow as daily_workflow
    from services.trading.scanner_state import load_trading_candidate_snapshot

    profile = get_trading_strategy_profile()

    with tempfile.TemporaryDirectory(prefix="trading_scanner_membership_") as temp_dir:
        root = Path(temp_dir)
        paths = resolve_runtime_domain_paths(root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile)
        data_dir = Path(paths.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        current_rows = {
            "Date": ["2026-09-03", "2026-09-04"],
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [1000, 1100],
        }
        stale_rows = {
            "Date": ["2026-09-02", "2026-09-03"],
            "Open": [50.0, 51.0],
            "High": [52.0, 53.0],
            "Low": [49.0, 50.0],
            "Close": [51.0, 52.0],
            "Volume": [800, 850],
        }
        pd.DataFrame(current_rows).to_csv(data_dir / "2330.csv", index=False)
        pd.DataFrame(current_rows).to_csv(data_dir / "2317.csv", index=False)
        pd.DataFrame(stale_rows).to_csv(data_dir / "2454.csv", index=False)

        selected_path = Path(resolve_trading_selected_strategy_param_path(root))
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        payload = _build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(base_params)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-04"}},
        )
        selected_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        _publish_synthetic_trading_input_lineage(
            root,
            market_date="2026-09-04",
            current_universe_tickers=["2330", "2317"],
            required_position_tickers=["2454"],
        )

        all_inputs, _issues, all_count, all_tickers = scan_runner._prepare_scan_inputs(
            str(data_dir), base_params, output_dir=root / "outputs" / "all"
        )
        check("generic_scanner_default_keeps_full_dataset_membership", ["2317", "2330", "2454"], all_tickers)
        check("generic_scanner_default_scans_all_csv_files", 3, all_count)
        check("generic_scanner_default_paths_include_retained_historical_ticker", True, any(t == "2454" for t, _p in all_inputs))

        filtered_inputs, _issues, filtered_count, filtered_tickers = scan_runner._prepare_scan_inputs(
            str(data_dir),
            base_params,
            output_dir=root / "outputs" / "filtered",
            ticker_membership=["2330", "2317"],
        )
        check("membership_filter_scans_only_requested_tickers", ["2317", "2330"], filtered_tickers)
        check("membership_filter_excludes_retained_historical_ticker", False, any(t == "2454" for t, _p in filtered_inputs))
        check("membership_filter_count_matches_actionable_universe", 2, filtered_count)
        try:
            scan_runner._prepare_scan_inputs(
                str(data_dir),
                base_params,
                output_dir=root / "outputs" / "missing",
                ticker_membership=["2330", "9999"],
            )
        except FileNotFoundError as exc:
            missing_fail_closed = "9999" in str(exc)
        else:
            missing_fail_closed = False
        check("membership_filter_missing_csv_fails_closed", True, missing_fail_closed)

        generic_state = {
            "count_scanned": 2, "elapsed_time": 0.01, "count_history_qualified": 0,
            "count_skipped_insufficient": 0, "count_sanitized_candidates": 0,
            "max_workers": 1, "pool_start_method": "spawn", "rows": [],
            "scanned_tickers": ["2317", "2330"], "scanner_issue_log_path": None,
        }
        with patch.object(scan_runner, "_run_parallel_scan", return_value=generic_state) as parallel_mock, \
             patch.object(scan_runner, "print_scanner_summary", return_value=None):
            generic_result = scan_runner.run_daily_scanner(
                str(data_dir), base_params, ticker_membership=["2330", "2317"]
            )
        check("run_daily_scanner_forwards_optional_membership_to_scan_engine", ["2330", "2317"], parallel_mock.call_args.kwargs.get("ticker_membership"))
        check("run_daily_scanner_returns_actual_scanned_membership", ["2317", "2330"], generic_result.get("scanned_tickers"))

        fake_scan = {
            "count_scanned": 2,
            "elapsed_time": 0.01,
            "count_history_qualified": 1,
            "count_skipped_insufficient": 0,
            "count_sanitized_candidates": 0,
            "max_workers": 1,
            "pool_start_method": "spawn",
            "scanned_tickers": ["2317", "2330"],
            "candidate_rows": [{
                "ticker": "2330",
                "kind": "buy",
                "sort_value": 1.0,
                "expected_value": 0.2,
                "proj_cost": 100000,
                "text": "membership candidate",
                "trade_date": "2026-09-04",
                "signal_date": "2026-09-04",
                "execution_plan_seed": {
                    "ticker": "2330", "limit_price": 102.0, "init_sl": 98.0, "init_trail": 99.0,
                    "target_price": 106.0, "entry_atr": 2.0, "trade_date": "2026-09-04",
                },
            }],
            "scanner_issue_log_path": None,
        }
        with patch.object(daily_workflow, "run_daily_scanner", return_value=fake_scan) as scanner_mock:
            scan_result = daily_workflow.run_trading_candidate_scan(project_root=root)
        scanner_kwargs = scanner_mock.call_args.kwargs
        check("trading_candidate_scan_passes_snapshot_current_universe_only", ["2317", "2330"], scanner_kwargs.get("ticker_membership"))
        check("trading_candidate_scan_does_not_pass_required_holding_to_new_buy_scanner", False, "2454" in list(scanner_kwargs.get("ticker_membership") or []))
        check("trading_candidate_scan_persists_scanned_membership", ["2317", "2330"], scan_result.get("scanned_tickers"))
        check("retained_holding_csv_is_not_deleted_by_scanner_membership", True, (data_dir / "2454.csv").is_file())

        candidate_snapshot = load_trading_candidate_snapshot(root, require_current=True)
        check("candidate_snapshot_v4_binds_exact_scanned_membership", ["2317", "2330"], candidate_snapshot.get("scanned_tickers"))
        check("candidate_snapshot_candidate_is_inside_scanned_membership", "2330", candidate_snapshot["candidate_rows"][0]["ticker"])

        legacy_snapshot_path = root / "state" / "trading" / "market_data_snapshot.json"
        legacy_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_snapshot_path.write_text('{"obsolete": true}', encoding="utf-8")
        legacy_drift_snapshot = load_trading_candidate_snapshot(root, require_current=True)
        check("candidate_snapshot_ignores_retired_legacy_snapshot_file", ["2317", "2330"], legacy_drift_snapshot.get("scanned_tickers"))

        from services.trading.market_data_consumer import TRADING_V2_CONSUMER_STATE_RELATIVE_PATH
        consumer_state_path = root / TRADING_V2_CONSUMER_STATE_RELATIVE_PATH
        original_consumer_state = consumer_state_path.read_bytes()
        _mutate_synthetic_trading_v2_consumer_membership(root, ticker="9999")
        try:
            load_trading_candidate_snapshot(root, require_current=True)
        except RuntimeError as exc:
            market_membership_drift_rejected = "consumer state" in str(exc) or "market-data membership" in str(exc) or "dataset content" in str(exc)
        else:
            market_membership_drift_rejected = False
        check("candidate_snapshot_rejects_v2_consumer_state_drift", True, market_membership_drift_rejected)
        consumer_state_path.write_bytes(original_consumer_state)

        candidate_path = root / "outputs" / "trading" / "scanner" / "candidate_snapshot.json"
        tampered = load_json_strict(candidate_path)
        tampered["scanned_tickers"] = ["2330", "2454"]
        atomic_write_json(candidate_path, tampered)
        try:
            load_trading_candidate_snapshot(root, require_current=True)
        except (ValueError, RuntimeError) as exc:
            stale_membership_rejected = "membership" in str(exc) or "scanned" in str(exc)
        else:
            stale_membership_rejected = False
        check("candidate_snapshot_rejects_noncanonical_scanned_membership", True, stale_membership_rejected)

        bad_payload = _build_synthetic_candidate_snapshot_payload(root, candidate_rows=[{
            "ticker": "2454",
            "kind": "buy",
            "trade_date": "2026-09-04",
            "execution_plan_seed": {
                "ticker": "2454", "limit_price": 52.0, "init_sl": 48.0, "init_trail": 49.0,
                "target_price": 56.0, "entry_atr": 1.0, "trade_date": "2026-09-04",
            },
        }])
        try:
            from services.trading.scanner_state import _validate_trading_candidate_snapshot_payload
            _validate_trading_candidate_snapshot_payload(bad_payload)
        except ValueError as exc:
            outside_candidate_rejected = "membership" in str(exc)
        else:
            outside_candidate_rejected = False
        check("candidate_snapshot_rejects_candidate_outside_actionable_membership", True, outside_candidate_rejected)

    summary["checks"] = len(results)
    return results, summary


def validate_trading_proposed_order_plan_contract_case(base_params):
    case_id = "TRADING_PROPOSED_ORDERS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_orders')
    from .synthetic_trading_premarket_cases import run_trading_premarket_integration_checks
    run_trading_premarket_integration_checks(check, check_true)

    from core.exact_accounting import build_sell_ledger_from_price
    from core.file_integrity import compute_file_sha256
    from core.params_io import params_to_json_dict
    from core.price_utils import adjust_long_sell_fill_price
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from core.trading_policy import get_trading_strategy_profile, resolve_trading_selected_strategy_param_path
    from services.trading.daily_workflow import resolve_trading_candidate_snapshot_path
    from services.trading.order_planning import _build_allocator_candidate, build_trading_proposed_order_plan

    profile = get_trading_strategy_profile()
    project_root = Path(__file__).resolve().parents[2]

    _scanner_sized_candidate = _build_allocator_candidate(
        {
            "ticker": "2454",
            "kind": "buy",
            "proj_qty": 777,
            "signal_date": "2026-09-04",
            "execution_plan_seed": {
                "ticker": "2454",
                "trade_date": "2026-09-04",
                "limit_price": 200.0,
                "init_sl": 190.0,
                "init_trail": 192.0,
                "target_price": 210.0,
                "entry_atr": 4.0,
                "sizing_capital": 1_000_000.0,
            },
        },
        sizing_equity=3_000_000.0,
        params=base_params,
    )
    check(
        "proposed_allocator_preserves_scanner_reference_qty_before_resource_capping",
        777,
        None if _scanner_sized_candidate is None else _scanner_sized_candidate.get("qty"),
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        paths = resolve_runtime_domain_paths(root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile)
        data_dir = Path(paths.data_dir)
        data_dir.mkdir(parents=True)
        for ticker, close in (("2330", 100.0), ("2454", 200.0), ("2603", 50.0)):
            pd.DataFrame({
                "Date": ["2026-09-03", "2026-09-04"],
                "Open": [close, close],
                "High": [close + 1, close + 1],
                "Low": [close - 1, close - 1],
                "Close": [close, close],
                "Volume": [1000, 1000],
            }).to_csv(data_dir / f"{ticker}.csv", index=False)

        selected_path = Path(resolve_trading_selected_strategy_param_path(root))
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_payload = _build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(base_params)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-04"}},
        )
        selected_path.write_text(json.dumps(selected_payload, ensure_ascii=False), encoding="utf-8")

        state = initialize_trading_account_state(root, cash=800_000)
        state = adopt_existing_trading_position(
            root,
            ticker="2330",
            qty=1000,
            cost_basis_total=100_000,
            entry_date="2026-01-01",
            expected_revision=state["revision"],
        )
        _publish_synthetic_trading_input_lineage(root, market_date="2026-09-04", required_position_tickers=["2330"])
        starting_revision = int(state["revision"])
        starting_cash_milli = int(state["cash_milli"])

        candidate_snapshot_path = resolve_trading_candidate_snapshot_path(root)
        candidate_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_rows = [
            {
                "ticker": "2330",
                "trade_date": "2026-09-04",
                "kind": "extended_tbd",
                "sort_value": 3.0,
                "expected_value": 0.5,
                "execution_plan_seed": {"ticker": "2330", "limit_price": 101.0, "init_sl": 95.0, "init_trail": 96.0, "target_price": 107.0, "entry_atr": 2.0, "trade_date": "2026-09-04"},
            },
            {
                "ticker": "2454",
                "trade_date": "2026-09-04",
                "signal_date": "2026-09-02",
                "kind": "buy",
                "sort_value": 2.0,
                "expected_value": 0.4,
                "execution_plan_seed": {"ticker": "2454", "limit_price": 200.0, "init_sl": 190.0, "init_trail": 192.0, "target_price": 210.0, "entry_atr": 4.0, "trade_date": "2026-09-04"},
            },
            {
                "ticker": "2603",
                "trade_date": "2026-09-04",
                "kind": "buy",
                "sort_value": 1.0,
                "expected_value": 0.3,
                "execution_plan_seed": {"ticker": "2603", "limit_price": 50.0, "init_sl": 47.0, "init_trail": 48.0, "target_price": 53.0, "entry_atr": 1.0, "trade_date": "2026-09-04"},
            },
        ]
        candidate_snapshot_path.write_text(
            json.dumps(_build_synthetic_candidate_snapshot_payload(root, candidate_rows=candidate_rows), ensure_ascii=False),
            encoding="utf-8",
        )

        plan = build_trading_proposed_order_plan(project_root=root)
        check("proposed_plan_does_not_mutate_account_revision", starting_revision, load_trading_account_state(root)["revision"])
        check("proposed_plan_does_not_mutate_account_cash", starting_cash_milli, load_trading_account_state(root)["cash_milli"])
        check("held_ticker_is_not_proposed_again", ["2330"], plan.get("held_tickers_skipped"))
        check("extended_tbd_is_resolved_against_actual_holdings", False, any(row.get("ticker") == "2330" for row in plan.get("orders") or []))
        check("proposed_orders_are_not_confirmed", False, plan.get("confirmed"))
        check("proposed_orders_do_not_claim_account_mutation", False, plan.get("account_mutated"))
        check("reserved_total_equals_order_sum", int(plan["reserved_total_milli"]), sum(int(row["reserved_cost_milli"]) for row in plan["orders"]))
        check("reservation_never_exceeds_cash", True, int(plan["reserved_total_milli"]) <= starting_cash_milli)
        check("reserved_cash_is_locked_across_proposed_orders", starting_cash_milli - int(plan["reserved_total_milli"]), int(plan["cash_after_reservation_milli"]))
        expected_liquidation = build_sell_ledger_from_price(adjust_long_sell_fill_price(100.0, ticker="2330"), 1000, base_params, ticker="2330", trade_date="2026-09-04")["net_sell_total_milli"]
        check("sizing_equity_uses_mark_to_market_net_liquidation", starting_cash_milli + expected_liquidation, int(round(float(plan["sizing_equity"]) * 1000)))
        check("proposed_plan_writes_machine_readable_output", True, (root / "outputs" / "trading" / "proposed_orders" / "proposed_orders.json").is_file())
        check("proposed_plan_writes_human_readable_output", True, (root / "outputs" / "trading" / "proposed_orders" / "proposed_orders.txt").is_file())
        check("proposed_plan_carries_account_revision", starting_revision, plan.get("account_revision"))
        check("proposed_plan_carries_candidate_snapshot_identity", compute_file_sha256(candidate_snapshot_path), plan.get("candidate_snapshot_sha256"))
        proposed_2454 = next((row for row in plan.get("orders") or [] if row.get("ticker") == "2454"), None)
        check("proposed_order_preserves_original_candidate_signal_date", "2026-09-02", None if proposed_2454 is None else proposed_2454.get("signal_date"))

        selected_path.write_text(selected_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        try:
            build_trading_proposed_order_plan(project_root=root)
        except RuntimeError:
            stale_snapshot_rejected = True
        else:
            stale_snapshot_rejected = False
        check("candidate_snapshot_is_rejected_after_param_artifact_changes", True, stale_snapshot_rejected)

    panel_source = read_trading_account_panel_source(project_root)
    check("workbench_exposes_proposed_order_button", True, '"5 建議掛單"' in panel_source)
    check(
        "workbench_proposed_orders_use_background_thread",
        True,
        'if action == "orders"' in panel_source
        and "lambda: self._run_workflow_command(action, param_mode)" in panel_source
        and "self._submit_trading_command(" in panel_source
        and "BackgroundTaskRunner" in panel_source
        and "self._command_thread = runner.submit(" in panel_source,
    )
    check("workbench_does_not_confirm_fill_from_proposal_action", False, "confirm_trading_strategy_buy_fill" in panel_source)

    summary["checks"] = len(results)
    return results, summary



def validate_trading_pending_order_state_contract_case(base_params):
    case_id = "TRADING_PENDING_ORDERS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_pending')

    from core.file_integrity import compute_file_sha256
    from core.params_io import params_to_json_dict
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from core.trading_order_state import validate_trading_order_state
    from core.trading_policy import get_trading_strategy_profile, resolve_trading_selected_strategy_param_path
    from services.trading.daily_workflow import resolve_trading_candidate_snapshot_path
    from services.trading.order_planning import build_trading_proposed_order_plan
    from services.trading.entry_order_submission import confirm_trading_order_submission
    from services.trading.order_state import (
        TradingOrderRevisionConflict,
        confirm_trading_order_cancellation,
        get_trading_order_read_model,
        load_trading_order_state,
        resolve_trading_order_state_path,
    )

    profile = get_trading_strategy_profile()
    project_root = Path(__file__).resolve().parents[2]

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        paths = resolve_runtime_domain_paths(root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile)
        data_dir = Path(paths.data_dir)
        data_dir.mkdir(parents=True)
        for ticker, close in (("2454", 200.0), ("2603", 50.0)):
            pd.DataFrame({
                "Date": ["2026-09-03", "2026-09-04"],
                "Open": [close, close],
                "High": [close + 1, close + 1],
                "Low": [close - 1, close - 1],
                "Close": [close, close],
                "Volume": [1000, 1000],
            }).to_csv(data_dir / f"{ticker}.csv", index=False)

        selected_path = Path(resolve_trading_selected_strategy_param_path(root))
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(json.dumps(_build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(base_params)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-04"}},
        ), ensure_ascii=False), encoding="utf-8")

        account = initialize_trading_account_state(root, cash=800_000)
        _publish_synthetic_trading_input_lineage(root, market_date="2026-09-04")
        account_revision = int(account["revision"])
        account_cash_milli = int(account["cash_milli"])

        snapshot_path = resolve_trading_candidate_snapshot_path(root)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        candidate_rows = [
            {
                "ticker": "2454",
                "trade_date": "2026-09-04",
                "kind": "buy",
                "sort_value": 2.0,
                "expected_value": 0.4,
                "execution_plan_seed": {
                    "ticker": "2454", "limit_price": 200.0, "init_sl": 190.0, "init_trail": 192.0,
                    "target_price": 210.0, "entry_atr": 4.0, "trade_date": "2026-09-04",
                    "security_profile": {"family": "stock"},
                },
            },
            {
                "ticker": "2603",
                "trade_date": "2026-09-04",
                "kind": "buy",
                "sort_value": 1.0,
                "expected_value": 0.3,
                "execution_plan_seed": {
                    "ticker": "2603", "limit_price": 50.0, "init_sl": 47.0, "init_trail": 48.0,
                    "target_price": 53.0, "entry_atr": 1.0, "trade_date": "2026-09-04",
                    "security_profile": {"family": "stock"},
                },
            },
        ]
        snapshot_path.write_text(
            json.dumps(_build_synthetic_candidate_snapshot_payload(root, candidate_rows=candidate_rows), ensure_ascii=False),
            encoding="utf-8",
        )

        plan = build_trading_proposed_order_plan(project_root=root)
        order_path = resolve_trading_order_state_path(root)
        check("proposal_only_does_not_create_order_state", False, order_path.exists())
        check("order_state_path_is_operational_trading_state", str((root / "state" / "trading" / "orders.json").resolve()), str(order_path.resolve()))
        check("proposed_schema_preserves_entry_type_for_future_fill", True, all(bool(row.get("entry_type")) for row in plan["orders"]))
        check("proposed_schema_preserves_security_profile_for_future_fill", True, all(isinstance(row.get("security_profile"), dict) for row in plan["orders"]))

        first = plan["orders"][0]
        blocked_submission_status = {
            "entry_submission_allowed": False,
            "entry_submission_blockers": ["synthetic canonical Operations block"],
        }
        with patch(
            "services.trading.entry_order_submission.build_trading_operations_status",
            return_value=blocked_submission_status,
        ):
            try:
                confirm_trading_order_submission(
                    root,
                    rank=int(first["rank"]),
                    ticker=first["ticker"],
                    expected_revision=None,
                )
            except RuntimeError as exc:
                submission_guarded = "synthetic canonical Operations block" in str(exc)
            else:
                submission_guarded = False
        check("entry_submission_rechecks_canonical_operations_safety_before_ordered_mutation", True, submission_guarded)
        check("blocked_entry_submission_does_not_create_order_state", False, order_path.exists())

        ordered = confirm_trading_order_submission(
            root,
            rank=int(first["rank"]),
            ticker=first["ticker"],
            expected_revision=None,
            broker_order_id="SYN-001",
            note="synthetic broker submission",
        )
        validate_trading_order_state(ordered)
        ordered_record = next(iter(ordered["orders"].values()))
        check("first_confirmed_submission_creates_revision_one", 1, ordered["revision"])
        check("confirmed_submission_status_is_ordered", "ORDERED", ordered_record["status"])
        check("confirmed_submission_records_proposed_to_ordered_transition", ["PROPOSED", "ORDERED"], [ordered["events"][-1]["details"]["from_status"], ordered["events"][-1]["details"]["to_status"]])
        check("broker_order_id_is_preserved", "SYN-001", ordered_record["broker_order_id"])
        check("order_freezes_plan_fingerprint", plan["plan_fingerprint"], ordered_record["plan_fingerprint"])
        check("order_freezes_account_revision", account_revision, ordered_record["account_revision"])
        check("order_freezes_param_sha", plan["selected_params_sha256"], ordered_record["selected_params_sha256"])
        check("order_freezes_candidate_sha", plan["candidate_snapshot_sha256"], ordered_record["candidate_snapshot_sha256"])
        check("order_submission_does_not_mutate_account_revision", account_revision, load_trading_account_state(root)["revision"])
        check("order_submission_does_not_mutate_account_cash", account_cash_milli, load_trading_account_state(root)["cash_milli"])

        try:
            confirm_trading_order_submission(
                root,
                rank=int(first["rank"]),
                ticker=first["ticker"],
                expected_revision=ordered["revision"],
            )
        except ValueError:
            duplicate_rejected = True
        else:
            duplicate_rejected = False
        check("same_proposal_cannot_be_marked_ordered_twice", True, duplicate_rejected)
        check("duplicate_rejection_does_not_advance_order_revision", ordered["revision"], load_trading_order_state(root)["revision"])

        # Primary Trading is not a broker OMS.  A legacy/compatibility ORDERED
        # record is evidence only: it must not freeze cash reconciliation or a
        # fresh allocation.  Actual account BUY/SELL fills, not hidden order
        # lifecycle state, own the session lock.
        reconciled_while_active = set_trading_cash_balance(
            root, cash=700_000, expected_revision=account_revision
        )
        check(
            "legacy_active_order_does_not_block_account_reconciliation",
            account_revision + 1,
            reconciled_while_active["revision"],
        )
        check(
            "legacy_active_order_reconciliation_updates_cash",
            money_to_milli(700_000),
            reconciled_while_active["cash_milli"],
        )

        replanned_while_active = build_trading_proposed_order_plan(project_root=root)
        check(
            "legacy_active_order_does_not_block_fresh_allocation",
            reconciled_while_active["revision"],
            replanned_while_active["account_revision"],
        )

        order_id = ordered_record["order_id"]
        try:
            confirm_trading_order_cancellation(root, order_id=order_id, expected_revision=0)
        except TradingOrderRevisionConflict:
            stale_order_revision_rejected = True
        else:
            stale_order_revision_rejected = False
        check("stale_order_revision_is_rejected", True, stale_order_revision_rejected)

        cancelled = confirm_trading_order_cancellation(
            root,
            order_id=order_id,
            expected_revision=ordered["revision"],
            note="synthetic broker cancelled",
        )
        cancelled_record = cancelled["orders"][order_id]
        check("cancel_transition_advances_one_revision", ordered["revision"] + 1, cancelled["revision"])
        check("cancelled_order_status", "CANCELLED", cancelled_record["status"])
        check("cancelled_order_has_timestamp", True, bool(cancelled_record["cancelled_at"]))
        check(
            "cancellation_does_not_mutate_account",
            [reconciled_while_active["revision"], reconciled_while_active["cash_milli"]],
            [load_trading_account_state(root)["revision"], load_trading_account_state(root)["cash_milli"]],
        )

        replanned_after_cancel = build_trading_proposed_order_plan(project_root=root)
        check(
            "legacy_cancelled_order_does_not_create_same_day_allocation_lock",
            reconciled_while_active["revision"],
            replanned_after_cancel["account_revision"],
        )

        reconciled_after_cancel = set_trading_cash_balance(
            root, cash=650_000, expected_revision=reconciled_while_active["revision"]
        )
        check(
            "account_mutation_remains_available_after_legacy_order_cancel",
            reconciled_while_active["revision"] + 1,
            reconciled_after_cancel["revision"],
        )

        try:
            confirm_trading_order_cancellation(root, order_id=order_id, expected_revision=cancelled["revision"])
        except ValueError:
            double_cancel_rejected = True
        else:
            double_cancel_rejected = False
        check("cancelled_order_cannot_be_cancelled_twice", True, double_cancel_rejected)

        tampered = load_trading_order_state(root)
        tampered["events"][-1]["details"]["ticker"] = "TAMPER"
        order_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
        try:
            load_trading_order_state(root)
        except ValueError:
            tamper_rejected = True
        else:
            tamper_rejected = False
        check("order_event_hash_tamper_is_rejected", True, tamper_rejected)

    panel_source = read_trading_account_panel_source(project_root)
    order_service_source = (project_root / "services" / "trading" / "order_state.py").read_text(encoding="utf-8")
    entry_submission_source = (project_root / "services" / "trading" / "entry_order_submission.py").read_text(encoding="utf-8")
    check("workbench_requires_explicit_order_submission_confirmation", True, 'text="確認選取已送單"' in panel_source and "confirm_trading_order_submission(" in panel_source)
    check("workbench_exposes_explicit_broker_cancellation_confirmation", True, 'text="確認選取剩餘委託已取消"' in panel_source and "confirm_trading_order_cancellation(" in panel_source)
    check("submission_cancel_service_does_not_own_fill_reconciliation", False, "confirm_trading_buy_order_fill(" in order_service_source or "apply_confirmed_strategy_buy_fill(" in order_service_source)
    check("generic_order_state_no_longer_owns_entry_submission_orchestration", False, "def confirm_trading_order_submission(" in order_service_source)
    check("entry_submission_consumes_operations_canonical_guard", True, "assert_trading_proposed_submission_allowed" in entry_submission_source and "build_trading_operations_status" in entry_submission_source)

    summary["checks"] = len(results)
    return results, summary


def validate_trading_confirmed_fill_reconciliation_contract_case(base_params):
    case_id = "TRADING_CONFIRMED_FILLS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_fill')

    from core.file_integrity import atomic_write_json, canonical_json_sha256, compute_file_sha256
    from core.params_io import params_to_json_dict
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from core.trading_order_state import TRADING_ACTIVE_ORDER_STATUSES
    from core.trading_policy import get_trading_strategy_profile, resolve_trading_selected_strategy_param_path
    from services.trading.daily_workflow import resolve_trading_candidate_snapshot_path
    from services.trading.fill_reconciliation import (
        TradingFillRevisionConflict,
        confirm_trading_buy_order_fill,
        recover_trading_fill_transaction,
        resolve_trading_fill_transaction_path,
    )
    from services.trading.order_planning import build_trading_proposed_order_plan
    from services.trading.entry_order_submission import confirm_trading_order_submission
    from services.trading.order_state import (
        confirm_trading_order_cancellation,
        load_trading_order_state,
    )

    profile = get_trading_strategy_profile()
    project_root = Path(__file__).resolve().parents[2]

    def prepare(root: Path):
        paths = resolve_runtime_domain_paths(root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile)
        data_dir = Path(paths.data_dir)
        data_dir.mkdir(parents=True)
        pd.DataFrame({
            "Date": ["2026-09-03", "2026-09-04"],
            "Open": [200.0, 200.0], "High": [201.0, 201.0], "Low": [199.0, 199.0],
            "Close": [200.0, 200.0], "Volume": [1000, 1000],
        }).to_csv(data_dir / "2454.csv", index=False)
        selected_path = Path(resolve_trading_selected_strategy_param_path(root))
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(json.dumps(_build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(base_params)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-04"}},
        ), ensure_ascii=False), encoding="utf-8")
        account = initialize_trading_account_state(root, cash=800_000)
        _publish_synthetic_trading_input_lineage(root, market_date="2026-09-04")
        snapshot_path = resolve_trading_candidate_snapshot_path(root)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(
            json.dumps(_build_synthetic_candidate_snapshot_payload(root, candidate_rows=[{
                "ticker": "2454", "trade_date": "2026-09-04", "kind": "buy", "sort_value": 2.0, "expected_value": 0.4,
                "execution_plan_seed": {
                    "ticker": "2454", "limit_price": 200.0, "init_sl": 190.0, "init_trail": 192.0,
                    "target_price": 210.0, "entry_atr": 4.0, "trade_date": "2026-09-04",
                    "security_profile": {"family": "stock"},
                },
            }]), ensure_ascii=False),
            encoding="utf-8",
        )
        plan = build_trading_proposed_order_plan(project_root=root)
        proposal = plan["orders"][0]
        ordered = confirm_trading_order_submission(
            root,
            rank=int(proposal["rank"]),
            ticker=proposal["ticker"],
            expected_revision=None,
            broker_order_id="FILL-SYN-001",
        )
        order_id = next(iter(ordered["orders"]))
        return selected_path, account, plan, proposal, ordered, order_id

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        selected_path, account, plan, proposal, ordered, order_id = prepare(root)
        ordered_record = ordered["orders"][order_id]
        check("ordered_freezes_param_payload", params_to_json_dict(base_params), ordered_record.get("frozen_params"))
        check("ordered_freezes_param_payload_hash", canonical_json_sha256(params_to_json_dict(base_params)), ordered_record.get("frozen_params_sha256"))

        changed = deepcopy(base_params)
        changed.high_len = int(getattr(changed, "high_len")) + 5
        selected_path.write_text(json.dumps(_build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(changed)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-04"}},
        ), ensure_ascii=False), encoding="utf-8")

        order_qty = int(ordered_record["qty"])
        first_qty = max(1, order_qty // 2)
        initial_cash = int(account["cash_milli"])
        account_params = overlay_trading_accounting_params(base_params)
        first_ledger = build_buy_ledger_from_price(199.0, first_qty, account_params)
        tx_path = resolve_trading_fill_transaction_path(root)
        from core.file_integrity import atomic_write_json as real_atomic_write_json
        write_counter = {"count": 0}

        def crash_after_account_write(path, payload):
            write_counter["count"] += 1
            if write_counter["count"] == 3:
                raise RuntimeError("synthetic crash between account/order commit")
            return real_atomic_write_json(path, payload)

        with patch("services.trading.fill_reconciliation.atomic_write_json", side_effect=crash_after_account_write):
            try:
                confirm_trading_buy_order_fill(
                    root,
                    order_id=order_id,
                    fill_qty=first_qty,
                    fill_price=Decimal("199.0"),
                    trade_date="2026-09-05",
                    expected_order_revision=int(ordered["revision"]),
                    expected_account_revision=int(account["revision"]),
                )
            except RuntimeError as exc:
                interrupted = "synthetic crash" in str(exc)
            else:
                interrupted = False
        check("two_state_fill_commit_interruption_is_observable", True, interrupted)
        check("fill_transaction_journal_persists_after_interruption", True, tx_path.is_file())
        check("fill_transaction_recovery_completes_prepared_targets", True, recover_trading_fill_transaction(root))
        check("fill_transaction_journal_removed_after_recovery", False, tx_path.exists())

        partial_account = load_trading_account_state(root)
        partial_orders = load_trading_order_state(root)
        partial_record = partial_orders["orders"][order_id]
        check("first_fill_transitions_to_partial", "PARTIAL", partial_record["status"])
        check("partial_fill_updates_filled_qty", first_qty, partial_record["filled_qty"])
        check("partial_fill_keeps_remaining_qty_active", order_qty - first_qty, partial_record["remaining_qty"])
        check("partial_status_remains_active_order", True, partial_record["status"] in TRADING_ACTIVE_ORDER_STATUSES)
        check("partial_fill_debits_exact_cash", initial_cash - int(first_ledger["net_buy_total_milli"]), partial_account["cash_milli"])
        check("partial_fill_creates_actual_position", first_qty, partial_account["positions"]["2454"]["broker"]["qty"])
        check("partial_fill_binds_position_to_order", order_id, partial_account["positions"]["2454"]["broker"].get("entry_order_id"))
        check("fill_uses_frozen_params_after_current_artifact_changes", int(getattr(base_params, "high_len")), int(partial_record["frozen_params"]["high_len"]))

        before_order_rev = int(partial_orders["revision"])
        before_account_rev = int(partial_account["revision"])
        try:
            confirm_trading_buy_order_fill(
                root,
                order_id=order_id,
                fill_qty=1,
                fill_price=201.0,
                trade_date="2026-09-05",
                expected_order_revision=before_order_rev,
                expected_account_revision=before_account_rev,
            )
        except ValueError:
            above_limit_rejected = True
        else:
            above_limit_rejected = False
        check("broker_fill_above_buy_limit_is_rejected", True, above_limit_rejected)
        check("rejected_fill_does_not_advance_revisions", [before_account_rev, before_order_rev], [load_trading_account_state(root)["revision"], load_trading_order_state(root)["revision"]])

        try:
            confirm_trading_buy_order_fill(
                root,
                order_id=order_id,
                fill_qty=1,
                fill_price=198.5,
                trade_date="2026-09-06",
                expected_order_revision=before_order_rev,
                expected_account_revision=before_account_rev,
            )
        except ValueError:
            cross_day_partial_rejected = True
        else:
            cross_day_partial_rejected = False
        check("partial_fills_for_one_order_cannot_cross_trade_dates", True, cross_day_partial_rejected)

        remaining = int(partial_record["remaining_qty"])
        second_ledger = build_buy_ledger_from_price(198.0, remaining, account_params)
        final = confirm_trading_buy_order_fill(
            root,
            order_id=order_id,
            fill_qty=remaining,
            fill_price=198.0,
            trade_date="2026-09-05",
            expected_order_revision=before_order_rev,
            expected_account_revision=before_account_rev,
        )
        check("final_fill_transitions_to_filled", "FILLED", final["status"])
        check("filled_order_has_zero_remaining_qty", 0, final["remaining_qty"])
        check("all_partial_fills_accumulate_position_qty", order_qty, final["account"]["positions"]["2454"]["broker"]["qty"])
        check("all_partial_fills_debit_sum_of_exact_ledgers", initial_cash - int(first_ledger["net_buy_total_milli"]) - int(second_ledger["net_buy_total_milli"]), final["account"]["cash_milli"])
        check("filled_order_is_no_longer_active", False, final["orders"]["orders"][order_id]["status"] in TRADING_ACTIVE_ORDER_STATUSES)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        _selected_path, account, _plan, _proposal, ordered, order_id = prepare(root)
        record = ordered["orders"][order_id]
        order_qty = int(record["qty"])
        first_qty = max(1, order_qty // 3)
        partial = confirm_trading_buy_order_fill(
            root,
            order_id=order_id,
            fill_qty=first_qty,
            fill_price=199.0,
            trade_date="2026-09-05",
            expected_order_revision=int(ordered["revision"]),
            expected_account_revision=int(account["revision"]),
        )
        partial_cash = int(partial["account"]["cash_milli"])
        cancelled = confirm_trading_order_cancellation(
            root,
            order_id=order_id,
            expected_revision=int(partial["order_revision"]),
            note="cancel remaining synthetic qty",
        )
        cancelled_record = cancelled["orders"][order_id]
        check("partial_order_can_cancel_unfilled_remainder", "CANCELLED", cancelled_record["status"])
        check("partial_cancel_preserves_filled_qty", first_qty, cancelled_record["filled_qty"])
        check("partial_cancel_preserves_position_and_cash", [first_qty, partial_cash], [load_trading_account_state(root)["positions"]["2454"]["broker"]["qty"], load_trading_account_state(root)["cash_milli"]])

    panel_source = read_trading_account_panel_source(project_root)
    check("workbench_requires_explicit_broker_fill_confirmation", True, 'text="確認選取成交"' in panel_source and "confirm_trading_buy_order_fill" in panel_source and "confirm_trading_protection_sell_order_fill" in panel_source)
    check(
        "workbench_fill_inputs_are_actual_qty_price_and_date",
        True,
        all(token in panel_source for token in ("本次成交股數", "本次成交價", 'text="成交日"', "DatePickerField(")),
    )
    check("workbench_does_not_auto_infer_fill_from_market_bar", False, any(_source_references_identifier(panel_source, token) for token in ("t_high", "t_low", "execute_pre_market_entry_plan")))

    summary["checks"] = len(results)
    return results, summary

def validate_trading_protection_plan_contract_case(base_params):
    case_id = "TRADING_PROTECTION_PLAN"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_protection')

    from core.file_integrity import atomic_write_json, canonical_json_sha256
    from core.params_io import params_to_json_dict
    from core.price_utils import calc_half_take_profit_sell_qty
    from core.trading_order_state import (
        append_ordered_trading_proposal,
        build_empty_trading_order_state,
    )
    from services.trading.fill_reconciliation import confirm_trading_buy_order_fill
    from services.trading.order_state import (
        load_trading_order_state,
        resolve_trading_order_state_path,
    )
    from services.trading.protection_planning import (
        PROTECTION_BROKER_STATUS,
        PROTECTION_PLAN_STATUS,
        PROTECTION_SAME_BAR_PRIORITY,
        build_trading_protection_plan,
        get_trading_protection_plan_read_model,
        resolve_trading_protection_plan_json_path,
        resolve_trading_protection_plan_text_path,
        validate_trading_protection_plan,
    )

    project_root = Path(__file__).resolve().parents[2]
    frozen_params = params_to_json_dict(base_params)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        account = adopt_existing_trading_position(
            root,
            ticker="2330",
            qty=100,
            cost_basis_total=50_000,
            entry_date="2026-08-01",
            expected_revision=account["revision"],
        )
        account_revision_before_fill = int(account["revision"])

        qty = 100
        limit_price = 100.0
        reserved = build_buy_ledger_from_price(limit_price, qty, base_params)["net_buy_total_milli"]
        order_state = build_empty_trading_order_state(
            timestamp="2026-09-04T09:00:00+08:00",
            mutation_id="synthetic-init-order-state",
        )
        plan_seed = {
            "plan_fingerprint": "synthetic-protection-plan",
            "information_date": "2026-09-03",
            "account_revision": account_revision_before_fill,
            "selected_params_sha256": canonical_json_sha256(frozen_params),
            "candidate_snapshot_sha256": "synthetic-candidate-sha",
            "strategy_id": "full_rule_based_no_dl",
            "param_selector": "base_finalist_best",
        }
        proposal = {
            "rank": 1,
            "ticker": "2454",
            "kind": "buy",
            "entry_type": "normal",
            "qty": qty,
            "limit_price": limit_price,
            "reserved_cost_milli": int(reserved),
            "init_sl": 90.0,
            "init_trail": 90.0,
            "target_price": 110.0,
            "entry_atr": 5.0,
            "security_profile": {},
        }
        order_state = append_ordered_trading_proposal(
            order_state,
            order_id="synthetic-entry-order",
            proposal=proposal,
            plan=plan_seed,
            timestamp="2026-09-04T09:01:00+08:00",
            mutation_id="synthetic-submit-order",
            frozen_params=frozen_params,
        )
        atomic_write_json(resolve_trading_order_state_path(root), order_state)

        first_fill_qty = 40
        partial = confirm_trading_buy_order_fill(
            root,
            order_id="synthetic-entry-order",
            fill_qty=first_fill_qty,
            fill_price=99.0,
            trade_date="2026-09-04",
            expected_order_revision=int(order_state["revision"]),
            expected_account_revision=account_revision_before_fill,
        )
        account_after_partial = partial["account"]
        orders_after_partial = partial["orders"]
        canonical_position = account_after_partial["positions"]["2454"]["strategy_management"]["position_state"]
        account_revision = int(account_after_partial["revision"])
        order_revision = int(orders_after_partial["revision"])

        protection = build_trading_protection_plan(root)
        validate_trading_protection_plan(protection)
        row = protection["positions"][0]
        stop_leg = next(leg for leg in row["legs"] if leg["action"] == "STOP_FULL")
        tp_leg = next(leg for leg in row["legs"] if leg["action"] == "TP_HALF")
        expected_tp_qty = calc_half_take_profit_sell_qty(first_fill_qty, base_params.tp_percent)

        check("protection_plan_status_is_proposed_only", PROTECTION_PLAN_STATUS, protection["status"])
        check("protection_plan_never_claims_broker_submission", PROTECTION_BROKER_STATUS, protection["broker_status"])
        check("protection_plan_does_not_mutate_account_revision", account_revision, load_trading_account_state(root)["revision"])
        check("protection_plan_does_not_mutate_order_revision", order_revision, load_trading_order_state(root)["revision"])
        check("manual_adopted_position_is_not_auto_managed", ["2330"], protection["manual_positions_skipped"])
        check("partial_fill_protects_only_confirmed_held_qty", first_fill_qty, row["position_qty"])
        check("stop_leg_covers_full_current_position", first_fill_qty, stop_leg["qty"])
        check("stop_leg_uses_canonical_effective_position_stop", int(canonical_position["sl_milli"]), int(stop_leg["trigger_price_milli"]))
        check("stop_leg_uses_stop_market_gap_semantics", "STOP_MARKET", stop_leg["order_type"])
        check("tp_leg_qty_uses_canonical_half_take_profit_rule", expected_tp_qty, tp_leg["qty"])
        check("tp_leg_uses_canonical_position_target", int(canonical_position["tp_half_milli"]), int(tp_leg["limit_price_milli"]))
        check("same_bar_stop_has_priority_over_tp", PROTECTION_SAME_BAR_PRIORITY, row["same_bar_priority"])
        check("protection_plan_uses_no_post_fill_market_data", False, protection["market_data_used"])
        check("protection_plan_uses_no_discretionary_input", False, protection["discretionary_input_used"])
        check("protection_json_is_output_not_operational_state", str((root / "outputs" / "trading" / "protection_orders" / "protection_plan.json").resolve()), str(resolve_trading_protection_plan_json_path(root).resolve()))
        check("protection_human_summary_is_persisted", True, resolve_trading_protection_plan_text_path(root).is_file())
        first_read = get_trading_protection_plan_read_model(root)
        check("newly_built_protection_plan_is_fresh", True, first_read["fresh"])

        remaining = int(partial["remaining_qty"])
        final = confirm_trading_buy_order_fill(
            root,
            order_id="synthetic-entry-order",
            fill_qty=remaining,
            fill_price=98.0,
            trade_date="2026-09-04",
            expected_order_revision=int(partial["order_revision"]),
            expected_account_revision=int(partial["account_revision"]),
        )
        stale_read = get_trading_protection_plan_read_model(root)
        check("additional_partial_fill_invalidates_old_protection_source_binding", False, stale_read["fresh"])
        rebuilt = build_trading_protection_plan(root)
        rebuilt_row = rebuilt["positions"][0]
        rebuilt_position = final["account"]["positions"]["2454"]["strategy_management"]["position_state"]
        check("final_fill_rebuilds_stop_for_full_confirmed_position", qty, rebuilt_row["position_qty"])
        check("rebuilt_stop_follows_weighted_average_fill_position_state", int(rebuilt_position["sl_milli"]), int(rebuilt_row["effective_stop_milli"]))
        check("rebuilt_target_follows_weighted_average_fill_position_state", int(rebuilt_position["tp_half_milli"]), int(rebuilt_row["target_price_milli"]))
        check("source_change_produces_new_protection_fingerprint", True, rebuilt["plan_fingerprint"] != protection["plan_fingerprint"])
        check("rebuilt_plan_returns_to_fresh", True, get_trading_protection_plan_read_model(root)["fresh"])

    # Primary non-OMS path: Scanner position lineage alone must be sufficient for
    # Stop/TP decision planning; orders.json is optional compatibility state.
    with tempfile.TemporaryDirectory() as temp_dir:
        from core.params_io import params_to_json_dict
        from core.portfolio_param_runtime import build_portfolio_params_signature
        from services.trading.strategy_param_runtime import build_trading_candidate_strategy_lineage

        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        params_payload = params_to_json_dict(base_params)
        candidate = {
            "ticker": "2317", "ensemble_member_key": "1",
            "params_signature": build_portfolio_params_signature(base_params),
            "ensemble_member_params_by_key": {"1": params_payload},
            "execution_plan_seed": {
                "init_sl": 90, "init_trail": 92, "target_price": 120,
                "limit_price": 100, "entry_atr": 5, "entry_type": "normal",
            },
        }
        lineage = build_trading_candidate_strategy_lineage(candidate)
        account = record_strategy_trading_buy(
            root, ticker="2317", qty=100, price=100, trade_date="2026-09-04",
            expected_revision=None, params=base_params,
            execution_plan_seed=candidate["execution_plan_seed"], strategy_lineage=lineage,
        )
        check("direct_position_lineage_does_not_create_orders_state", False, resolve_trading_order_state_path(root).exists())
        direct_plan = build_trading_protection_plan(root)
        direct_row = direct_plan["positions"][0]
        check("direct_position_lineage_builds_protection_without_entry_order", f"POSITION:{lineage['lineage_id']}", direct_row["entry_order_id"])
        check("direct_position_lineage_has_no_legacy_entry_order_binding", None, direct_row.get("legacy_entry_order_id"))
        check("direct_position_lineage_protection_plan_is_fresh", True, get_trading_protection_plan_read_model(root)["fresh"])

    panel_source = read_trading_account_panel_source(project_root)
    service_source = (project_root / "services" / "trading" / "protection_planning.py").read_text(encoding="utf-8")
    check("workbench_exposes_post_fill_protection_plan", True, "成交後 Stop / TP 保護單計畫" in panel_source and "build_trading_protection_plan(" in panel_source)
    check("workbench_explicitly_marks_protection_as_not_submitted", True, "尚未送券商" in panel_source)
    check("protection_planner_does_not_own_broker_submission", False, "confirm_trading_order_submission(" in service_source or "append_ordered_trading_proposal(" in service_source)
    check("protection_planner_does_not_use_market_bar_fill_inference", False, any(_source_references_identifier(service_source, token) for token in ("t_high", "t_low", "execute_pre_market_entry_plan")))

    summary["checks"] = len(results)
    return results, summary



def validate_trading_protection_order_submission_contract_case(base_params):
    case_id = "TRADING_PROTECTION_ORDER_SUBMISSION"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_protection_orders')

    from core.exact_accounting import build_buy_ledger_from_price
    from core.file_integrity import atomic_write_json, canonical_json_sha256
    from core.params_io import params_to_json_dict
    from core.trading_order_state import (
        TRADING_ORDER_PURPOSE_PROTECTION_STOP,
        TRADING_ORDER_PURPOSE_PROTECTION_TP,
        TRADING_ORDER_SIDE_SELL,
        active_trading_entry_orders,
        active_trading_protection_orders,
        append_ordered_trading_proposal,
        build_empty_trading_order_state,
        record_trading_buy_order_fill,
        validate_trading_order_state,
    )
    from services.trading.fill_reconciliation import confirm_trading_buy_order_fill
    from services.trading.operations_status import derive_trading_operations_status
    from services.trading.order_state import (
        confirm_trading_order_cancellation,
        get_trading_order_read_model,
        load_trading_order_state,
        resolve_trading_order_state_path,
    )
    from services.trading.protection_order_submission import (
        confirm_trading_protection_leg_submission,
        confirm_trading_protection_oco_submission,
    )
    from services.trading.protection_planning import build_trading_protection_plan, get_trading_protection_plan_read_model

    project_root = Path(__file__).resolve().parents[2]
    frozen_params = params_to_json_dict(base_params)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        qty = 100
        reserved = build_buy_ledger_from_price(100.0, qty, base_params)["net_buy_total_milli"]
        state = build_empty_trading_order_state(timestamp="2026-09-04T09:00:00+08:00", mutation_id="r11-init")
        plan_seed = {
            "plan_fingerprint": "r11-entry-plan",
            "information_date": "2026-09-03",
            "account_revision": int(account["revision"]),
            "selected_params_sha256": canonical_json_sha256(frozen_params),
            "candidate_snapshot_sha256": "r11-candidate",
            "strategy_id": "full_rule_based_no_dl",
            "param_selector": "base_finalist_best",
        }
        proposal = {
            "rank": 1, "ticker": "2454", "kind": "buy", "entry_type": "normal", "qty": qty,
            "limit_price": 100.0, "reserved_cost_milli": int(reserved), "init_sl": 90.0,
            "init_trail": 90.0, "target_price": 110.0, "entry_atr": 5.0, "security_profile": {},
        }
        state = append_ordered_trading_proposal(
            state, order_id="r11-entry", proposal=proposal, plan=plan_seed,
            timestamp="2026-09-04T09:01:00+08:00", mutation_id="r11-submit", frozen_params=frozen_params,
        )
        atomic_write_json(resolve_trading_order_state_path(root), state)
        filled = confirm_trading_buy_order_fill(
            root, order_id="r11-entry", fill_qty=qty, fill_price=99.0, trade_date="2026-09-04",
            expected_order_revision=int(state["revision"]), expected_account_revision=int(account["revision"]),
        )
        account_revision = int(filled["account_revision"])
        protection = build_trading_protection_plan(root)
        check("protection_plan_starts_fresh", True, get_trading_protection_plan_read_model(root)["fresh"])

        stop_only = confirm_trading_protection_leg_submission(
            root, ticker="2454", action="STOP_FULL", expected_order_revision=int(filled["order_revision"]),
            broker_order_id="R11-STOP-1",
        )
        stop_record = next(row for row in stop_only["orders"].values() if row.get("side") == TRADING_ORDER_SIDE_SELL)
        check("single_stop_submission_is_sell_ordered", ["SELL", "PROTECTION_STOP", "ORDERED"], [stop_record["side"], stop_record["purpose"], stop_record["status"]])
        check("single_stop_uses_canonical_stop_market", "STOP_MARKET", stop_record["order_type"])
        check("single_stop_covers_full_held_qty", qty, stop_record["qty"])
        check("protection_submission_does_not_mutate_account", account_revision, load_trading_account_state(root)["revision"])
        check("broker_order_id_is_preserved_for_protection_sell", "R11-STOP-1", stop_record["broker_order_id"])
        check("protection_plan_remains_fresh_after_sell_submission", True, get_trading_protection_plan_read_model(root)["fresh"])

        before_reject_revision = int(stop_only["revision"])
        try:
            confirm_trading_protection_leg_submission(
                root, ticker="2454", action="TP_HALF", expected_order_revision=before_reject_revision,
                broker_order_id="R11-TP-OVERCOMMIT",
            )
        except RuntimeError as exc:
            tp_overcommit_rejected = "超過實際持股" in str(exc)
        else:
            tp_overcommit_rejected = False
        check("non_oco_stop_plus_tp_cannot_overcommit_position_qty", True, tp_overcommit_rejected)
        check("rejected_overcommit_does_not_advance_order_revision", before_reject_revision, load_trading_order_state(root)["revision"])

        stop_order_id = str(stop_record["order_id"])
        cancelled = confirm_trading_order_cancellation(root, order_id=stop_order_id, expected_revision=before_reject_revision)
        try:
            confirm_trading_protection_oco_submission(
                root, ticker="2454", expected_order_revision=int(cancelled["revision"]), broker_oco_group_id="",
            )
        except ValueError:
            oco_requires_explicit_group = True
        else:
            oco_requires_explicit_group = False
        check("oco_is_never_assumed_without_explicit_broker_group", True, oco_requires_explicit_group)

        oco = confirm_trading_protection_oco_submission(
            root, ticker="2454", expected_order_revision=int(cancelled["revision"]), broker_oco_group_id="R11-OCO-1",
            stop_broker_order_id="R11-STOP-2", tp_broker_order_id="R11-TP-2",
        )
        active_sell = active_trading_protection_orders(oco)
        purposes = {str(row.get("purpose")) for row in active_sell}
        check("explicit_oco_creates_stop_and_tp_sell_orders", {TRADING_ORDER_PURPOSE_PROTECTION_STOP, TRADING_ORDER_PURPOSE_PROTECTION_TP}, purposes)
        check("oco_group_submission_is_single_revision_mutation", int(cancelled["revision"]) + 1, int(oco["revision"]))
        check("all_oco_legs_preserve_user_confirmed_group", {"R11-OCO-1"}, {row.get("broker_oco_group_id") for row in active_sell})
        check("all_oco_legs_require_explicit_native_oco_confirmation", {True}, {bool(row.get("broker_native_oco_confirmed")) for row in active_sell})
        check("oco_effective_exposure_is_max_leg_not_sum", qty, max(int(row["qty"]) for row in active_sell))
        check("protection_sell_does_not_become_entry_buy_pending", 0, len(active_trading_entry_orders(oco)))
        check("two_oco_protection_legs_are_active", 2, len(active_sell))
        check("oco_submission_still_does_not_mutate_account", account_revision, load_trading_account_state(root)["revision"])

        current_account_model = {"initialized": True, **get_trading_account_read_model(root)}
        current_order_model = get_trading_order_read_model(root)
        current_protection_model = get_trading_protection_plan_read_model(root, recover_pending_fill=False)
        next_day_status = derive_trading_operations_status(
            workflow={"latest_data_date": "2026-09-05", "params_ready_for_scan": True},
            account=current_account_model,
            orders=current_order_model,
            candidate={"exists": True, "valid": True, "fresh": True, "candidate_count": 0, "information_date": "2026-09-04"},
            proposed={"exists": False, "valid": False, "fresh": False, "order_count": 0},
            protection=current_protection_model,
            indicator_exit={"exists": True, "fresh": True, "exit_count": 0, "exits": []},
            position_rollforward={"due_tickers": []},
        )
        check("long_lived_protection_sell_does_not_block_next_day_premarket_allocation", True, next_day_status["workflow_action_availability"]["orders"])

        entry_only_rows = [row for row in current_order_model["orders"] if row.get("side") == "BUY"]
        same_day_status = derive_trading_operations_status(
            workflow={"latest_data_date": "2026-09-03", "params_ready_for_scan": True},
            account={"initialized": True, "revision": 0, "cash": 1_000_000.0, "positions": [], "latest_buy_trade_date": "2026-09-03"},
            orders={"revision": current_order_model.get("revision"), "orders": entry_only_rows},
            candidate={"exists": True, "valid": True, "fresh": True, "candidate_count": 0, "information_date": "2026-09-03"},
            proposed={"exists": False, "valid": False, "fresh": False, "order_count": 0},
            protection={"exists": False, "fresh": False, "positions": [], "stale_active_protection_order_ids": [], "stale_active_protection_tickers": []},
            indicator_exit={"exists": False, "fresh": False, "exit_count": 0, "exits": []},
            position_rollforward={"due_tickers": []},
        )
        check("historical_entry_buy_still_locks_same_information_date_allocation", False, same_day_status["workflow_action_availability"]["orders"])

        read_model = get_trading_order_read_model(root)
        sell_rows = [row for row in read_model["orders"] if row.get("side") == "SELL"]
        check("order_read_model_exposes_protection_sell_side_and_purpose", True, all(row.get("purpose") in {TRADING_ORDER_PURPOSE_PROTECTION_STOP, TRADING_ORDER_PURPOSE_PROTECTION_TP} for row in sell_rows))
        check("read_model_counts_active_protection_separately", 2, read_model["active_protection_order_count"])
        check("read_model_has_no_active_entry_buy_after_entry_filled", 0, read_model["active_entry_order_count"])

        one_sell_id = next(row["order_id"] for row in active_sell)
        try:
            record_trading_buy_order_fill(
                oco, order_id=one_sell_id, fill_id="illegal-sell-as-buy", fill_qty=1, fill_price=90.0,
                trade_date="2026-09-04", net_buy_total_milli=1, timestamp="2026-09-04T10:00:00+08:00", mutation_id="illegal",
            )
        except ValueError:
            sell_fill_rejected_by_buy_path = True
        else:
            sell_fill_rejected_by_buy_path = False
        check("protection_sell_cannot_use_buy_fill_reconciliation", True, sell_fill_rejected_by_buy_path)

        tampered = json.loads(json.dumps(oco))
        tamper_row = next(row for row in tampered["orders"].values() if row.get("side") == "SELL" and row.get("broker_native_oco_confirmed"))
        tamper_row["broker_oco_group_id"] = None
        try:
            validate_trading_order_state(tampered)
        except ValueError:
            oco_binding_tamper_rejected = True
        else:
            oco_binding_tamper_rejected = False
        check("oco_confirmed_group_binding_tamper_is_rejected", True, oco_binding_tamper_rejected)

    panel_source = read_trading_account_panel_source(project_root)
    service_source = (project_root / "services" / "trading" / "protection_order_submission.py").read_text(encoding="utf-8")
    check("workbench_requires_explicit_stop_or_tp_submission_confirmation", True, "確認 Stop 已送單" in panel_source and "確認 TP 已送單" in panel_source)
    check("workbench_requires_explicit_broker_oco_group_confirmation", True, "確認 Stop+TP 已以券商 OCO 送單" in panel_source and "券商 OCO/互斥群組 ID" in panel_source)
    check("protection_submission_service_does_not_infer_market_fill_or_sell_execution", False, any(token in service_source for token in ("t_high", "t_low", "apply_confirmed_sell_fill", "confirm_trading_sell_fill")))

    summary["checks"] = len(results)
    return results, summary


def validate_trading_protection_sell_fill_reconciliation_contract_case(base_params):
    case_id = "TRADING_PROTECTION_SELL_FILL"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_protection_sell_fill')

    from core.file_integrity import atomic_write_json, canonical_json_sha256
    from core.params_io import params_to_json_dict
    from core.trading_order_state import (
        TRADING_ORDER_PURPOSE_PROTECTION_STOP,
        TRADING_ORDER_PURPOSE_PROTECTION_TP,
        build_empty_trading_order_state,
        append_ordered_trading_proposal,
        validate_trading_order_state,
    )
    from services.trading.fill_reconciliation import (
        confirm_trading_buy_order_fill,
        confirm_trading_protection_sell_order_fill,
    )
    from services.trading.order_state import confirm_trading_order_cancellation, load_trading_order_state, resolve_trading_order_state_path
    from services.trading.protection_planning import build_trading_protection_plan
    from services.trading.protection_order_submission import (
        confirm_trading_protection_leg_submission,
        confirm_trading_protection_oco_submission,
    )

    frozen_params = params_to_json_dict(base_params)
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        qty = 100
        reserved = build_buy_ledger_from_price(100.0, qty, base_params)["net_buy_total_milli"]
        state = build_empty_trading_order_state(timestamp="2026-09-04T09:00:00+08:00", mutation_id="r12-init")
        plan = {
            "plan_fingerprint": "r12-entry-plan", "information_date": "2026-09-03",
            "account_revision": int(account["revision"]), "selected_params_sha256": canonical_json_sha256(frozen_params),
            "candidate_snapshot_sha256": "r12-candidate", "strategy_id": "full_rule_based_no_dl", "param_selector": "base_finalist_best",
        }
        proposal = {
            "rank": 1, "ticker": "2454", "kind": "buy", "entry_type": "normal", "qty": qty,
            "limit_price": 100.0, "reserved_cost_milli": int(reserved), "init_sl": 90.0, "init_trail": 90.0,
            "target_price": 110.0, "entry_atr": 5.0, "security_profile": {},
        }
        state = append_ordered_trading_proposal(
            state, order_id="r12-entry", proposal=proposal, plan=plan,
            timestamp="2026-09-04T09:01:00+08:00", mutation_id="r12-submit", frozen_params=frozen_params,
        )
        atomic_write_json(resolve_trading_order_state_path(root), state)
        bought = confirm_trading_buy_order_fill(
            root, order_id="r12-entry", fill_qty=qty, fill_price=99.0, trade_date="2026-09-04",
            expected_order_revision=int(state["revision"]), expected_account_revision=int(account["revision"]),
        )
        build_trading_protection_plan(root)
        oco = confirm_trading_protection_oco_submission(
            root, ticker="2454", expected_order_revision=int(bought["order_revision"]), broker_oco_group_id="R12-OCO",
            stop_broker_order_id="R12-STOP", tp_broker_order_id="R12-TP",
        )
        tp = next(row for row in oco["orders"].values() if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_TP)
        stop = next(row for row in oco["orders"].values() if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_STOP)
        cash_before = int(load_trading_account_state(root)["cash_milli"])
        first_qty = 20
        first = confirm_trading_protection_sell_order_fill(
            root, order_id=tp["order_id"], fill_qty=first_qty, fill_price=111.0, trade_date="2026-09-05",
            expected_order_revision=int(oco["revision"]), expected_account_revision=int(bought["account_revision"]),
        )
        first_record = first["orders"]["orders"][tp["order_id"]]
        peer = first["orders"]["orders"][stop["order_id"]]
        account_params = overlay_trading_accounting_params(base_params)
        expected_first_ledger = build_sell_ledger_from_price(111.0, first_qty, account_params, ticker="2454", security_profile={}, trade_date="2026-09-05")
        check("partial_tp_fill_sets_partial", "PARTIAL", first_record["status"])
        check("partial_tp_fill_reduces_remaining_qty", int(tp["qty"]) - first_qty, first_record["remaining_qty"])
        check("partial_tp_fill_reduces_real_held_qty", qty - first_qty, first["account"]["positions"]["2454"]["broker"]["qty"])
        check("partial_tp_does_not_mark_sold_half_complete", False, first["account"]["positions"]["2454"]["strategy_management"]["position_state"]["sold_half"])
        check("sell_fill_cash_credit_uses_canonical_exact_ledger", cash_before + int(expected_first_ledger["net_sell_total_milli"]), first["account"]["cash_milli"])
        check("native_oco_peer_remains_broker_truth_until_explicit_reconciliation", "ORDERED", peer["status"])
        check("native_oco_fill_reports_peer_that_requires_broker_reconciliation", [stop["order_id"]], first["oco_peer_reconciliation_order_ids"])
        check("sell_fill_advances_account_once", int(bought["account_revision"]) + 1, first["account_revision"])
        check("sell_fill_advances_orders_once", int(oco["revision"]) + 1, first["order_revision"])

        final_qty = int(first_record["remaining_qty"])
        second = confirm_trading_protection_sell_order_fill(
            root, order_id=tp["order_id"], fill_qty=final_qty, fill_price=112.0, trade_date="2026-09-06",
            expected_order_revision=int(first["order_revision"]), expected_account_revision=int(first["account_revision"]),
        )
        final_record = second["orders"]["orders"][tp["order_id"]]
        check("protection_sell_partial_fills_may_span_days", {"2026-09-05", "2026-09-06"}, {row["trade_date"] for row in final_record["fills"]})
        check("final_tp_fill_sets_filled", "FILLED", final_record["status"])
        check("final_tp_fill_zero_remaining", 0, final_record["remaining_qty"])
        check("completed_tp_marks_canonical_sold_half", True, second["account"]["positions"]["2454"]["strategy_management"]["position_state"]["sold_half"])
        check("completed_tp_leaves_half_position", qty - int(tp["qty"]), second["account"]["positions"]["2454"]["broker"]["qty"])
        check("native_oco_peer_still_not_inferred_cancelled_after_final_fill", "ORDERED", second["orders"]["orders"][stop["order_id"]]["status"])
        reconciled_peer = confirm_trading_order_cancellation(
            root, order_id=stop["order_id"], expected_revision=int(second["order_revision"]),
            note="synthetic explicit broker OCO peer cancellation reconciliation",
        )
        check("explicit_broker_peer_cancellation_is_separate_order_mutation", "CANCELLED", reconciled_peer["orders"][stop["order_id"]]["status"])
        validate_trading_order_state(reconciled_peer)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        qty = 100
        reserved = build_buy_ledger_from_price(100.0, qty, base_params)["net_buy_total_milli"]
        state = build_empty_trading_order_state(timestamp="2026-09-04T09:00:00+08:00", mutation_id="r12s-init")
        plan = {"plan_fingerprint":"r12s-plan","information_date":"2026-09-03","account_revision":0,"selected_params_sha256":canonical_json_sha256(frozen_params),"candidate_snapshot_sha256":"c","strategy_id":"s","param_selector":"p"}
        proposal = {"rank":1,"ticker":"2330","kind":"buy","entry_type":"normal","qty":qty,"limit_price":100.0,"reserved_cost_milli":int(reserved),"init_sl":90.0,"init_trail":90.0,"target_price":110.0,"entry_atr":5.0,"security_profile":{}}
        state = append_ordered_trading_proposal(state,order_id="r12s-entry",proposal=proposal,plan=plan,timestamp="2026-09-04T09:01:00+08:00",mutation_id="s",frozen_params=frozen_params)
        atomic_write_json(resolve_trading_order_state_path(root),state)
        bought = confirm_trading_buy_order_fill(root,order_id="r12s-entry",fill_qty=qty,fill_price=99.0,trade_date="2026-09-04",expected_order_revision=state["revision"],expected_account_revision=account["revision"])
        build_trading_protection_plan(root)
        stop_state = confirm_trading_protection_leg_submission(root,ticker="2330",action="STOP_FULL",expected_order_revision=bought["order_revision"],broker_order_id="R12S-STOP")
        stop = next(row for row in stop_state["orders"].values() if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_STOP)
        stopped = confirm_trading_protection_sell_order_fill(root,order_id=stop["order_id"],fill_qty=qty,fill_price=85.0,trade_date="2026-09-05",expected_order_revision=stop_state["revision"],expected_account_revision=bought["account_revision"])
        check("stop_market_actual_fill_may_gap_below_trigger", "FILLED", stopped["status"])
        check("full_stop_fill_closes_position", False, "2330" in stopped["account"]["positions"])

    service_source = (Path(__file__).resolve().parents[2] / "services" / "trading" / "fill_reconciliation.py").read_text(encoding="utf-8")
    panel_source = read_trading_account_panel_source(Path(__file__).resolve().parents[2])
    check("sell_fill_service_does_not_infer_market_high_low", False, any(token in service_source for token in ("t_high", "t_low", "shadow_fill")))
    check("workbench_routes_sell_fill_to_sell_reconciliation", True, "confirm_trading_protection_sell_order_fill" in panel_source)
    summary["checks"] = len(results)
    return results, summary



def validate_trading_position_rollforward_contract_case(base_params):
    case_id = "TRADING_POSITION_ROLLFORWARD"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_rollforward')

    from core.data_utils import get_required_min_rows, sanitize_ohlcv_dataframe
    from core.file_integrity import compute_file_sha256
    from core.params_io import params_to_json_dict
    from core.position_management import complete_position_entry_session
    from services.trading.lifecycle_context import resolve_trading_lifecycle_context
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from core.signal_utils import generate_signals, unpack_precomputed_signals
    from core.trading_capabilities import build_trading_capability_snapshot
    from core.trading_policy import get_trading_strategy_profile, resolve_trading_selected_strategy_param_path
    from services.trading.daily_workflow import resolve_trading_candidate_snapshot_path
    from services.trading.fill_reconciliation import confirm_trading_buy_order_fill
    from services.trading.order_planning import build_trading_proposed_order_plan
    from services.trading.entry_order_submission import confirm_trading_order_submission
    from services.trading.order_state import load_trading_order_state
    from services.trading.position_rollforward import (
        build_trading_position_rollforward_snapshot,
        run_trading_position_rollforward,
    )
    from services.trading.protection_order_submission import confirm_trading_protection_leg_submission
    from services.trading.protection_planning import (
        PROTECTION_STOP_ACTION,
        build_trading_protection_plan,
        get_trading_protection_plan_read_model,
    )

    profile = get_trading_strategy_profile()
    project_root = Path(__file__).resolve().parents[2]

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        paths = resolve_runtime_domain_paths(root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile)
        data_dir = Path(paths.data_dir)
        data_dir.mkdir(parents=True)

        needed = max(320, get_required_min_rows(base_params) + 20)
        dates = pd.bdate_range(end="2026-09-03", periods=needed)
        close = [200.0 + (idx % 7) * 0.1 for idx in range(needed)]
        frame = pd.DataFrame({
            "Date": dates.strftime("%Y-%m-%d"),
            "Open": close,
            "High": [value + 2.0 for value in close],
            "Low": [value - 2.0 for value in close],
            "Close": close,
            "Volume": [1_000_000] * needed,
        })
        frame.loc[needed - 1, ["Open", "High", "Low", "Close"]] = [199.0, 260.0, 198.0, 250.0]
        csv_path = data_dir / "2454.csv"
        frame.to_csv(csv_path, index=False)

        selected_path = Path(resolve_trading_selected_strategy_param_path(root))
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(json.dumps(_build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(base_params)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-03"}},
        ), ensure_ascii=False), encoding="utf-8")

        account = initialize_trading_account_state(root, cash=800_000)
        _publish_synthetic_trading_input_lineage(root, market_date="2026-09-03")
        snapshot_path = resolve_trading_candidate_snapshot_path(root)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(
            json.dumps(_build_synthetic_candidate_snapshot_payload(root, candidate_rows=[{
                "ticker": "2454", "trade_date": "2026-09-03", "kind": "buy", "sort_value": 2.0, "expected_value": 0.4,
                "execution_plan_seed": {
                    "ticker": "2454", "limit_price": 200.0, "init_sl": 190.0, "init_trail": 192.0,
                    "target_price": 230.0, "entry_atr": 4.0, "trade_date": "2026-09-03",
                    "security_profile": {"family": "stock"},
                },
            }]), ensure_ascii=False),
            encoding="utf-8",
        )

        plan = build_trading_proposed_order_plan(project_root=root)
        proposal = plan["orders"][0]
        ordered = confirm_trading_order_submission(
            root,
            rank=int(proposal["rank"]),
            ticker=proposal["ticker"],
            expected_revision=None,
            broker_order_id="ROLL-SYN-BUY",
        )
        entry_order_id = next(iter(ordered["orders"]))
        entry_order = ordered["orders"][entry_order_id]
        fill_result = confirm_trading_buy_order_fill(
            root,
            order_id=entry_order_id,
            fill_qty=int(entry_order["qty"]),
            fill_price=199.0,
            trade_date="2026-09-04",
            expected_order_revision=int(ordered["revision"]),
            expected_account_revision=int(account["revision"]),
        )
        account_before = load_trading_account_state(root)
        cash_before = int(account_before["cash_milli"])
        qty_before = int(account_before["positions"]["2454"]["broker"]["qty"])
        position_before = deepcopy(account_before["positions"]["2454"]["strategy_management"]["position_state"])

        completed_next_day = pd.concat([frame, pd.DataFrame([{
            "Date": "2026-09-04", "Open": 199.0, "High": 260.0, "Low": 198.0, "Close": 250.0, "Volume": 1_000_000,
        }])], ignore_index=True)
        completed_next_day.to_csv(csv_path, index=False)

        changed = deepcopy(base_params)
        changed.atr_times_trail = float(base_params.atr_times_trail) + 5.0
        selected_path.write_text(json.dumps(_build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(changed)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-04"}},
        ), ensure_ascii=False), encoding="utf-8")
        _publish_synthetic_trading_input_lineage(
            root,
            market_date="2026-09-04",
            current_universe_tickers=["2454"],
            required_position_tickers=["2454"],
        )

        build_trading_protection_plan(root)
        order_state = load_trading_order_state(root)
        order_state = confirm_trading_protection_leg_submission(
            root,
            ticker="2454",
            action=PROTECTION_STOP_ACTION,
            expected_order_revision=int(order_state["revision"]),
            broker_order_id="ROLL-SYN-STOP",
        )
        protection_before = get_trading_protection_plan_read_model(root)
        check("pre_rollforward_active_stop_matches_current_position_plan", [], protection_before.get("stale_active_protection_order_ids"))

        clean_df, _stats = sanitize_ohlcv_dataframe(pd.read_csv(csv_path), "2454", min_rows=get_required_min_rows(base_params))
        atr_values, _buy, _sell, _limits = unpack_precomputed_signals(generate_signals(clean_df, base_params, ticker="2454"))
        expected_position = deepcopy(position_before)
        final_idx = len(clean_df) - 1
        complete_position_entry_session(expected_position,
            t_high=float(clean_df["High"].iloc[final_idx]),
            t_low=float(clean_df["Low"].iloc[final_idx]), params=base_params)
        pinned_context = resolve_trading_lifecycle_context(root)

        with patch("services.trading.position_rollforward.resolve_trading_lifecycle_context", return_value=pinned_context):
            due = build_trading_position_rollforward_snapshot(root)
            check("confirmed_position_is_due_through_latest_completed_bar", ["2454"], due["due_tickers"])
            rolled = run_trading_position_rollforward(root)
            revision_after_first = int(rolled["account_revision"])
            second = run_trading_position_rollforward(root)

        account_after = load_trading_account_state(root)
        management_after = account_after["positions"]["2454"]["strategy_management"]
        position_after = management_after["position_state"]
        check("rollforward_uses_source_entry_order_frozen_params_not_current_selected_params", int(expected_position["sl_milli"]), int(position_after["sl_milli"]))
        check("rollforward_advances_highest_high_from_completed_bar", int(expected_position["highest_high_since_entry_milli"]), int(position_after["highest_high_since_entry_milli"]))
        check("rollforward_records_processed_completed_date", "2026-09-04", management_after.get("last_rollforward_date"))
        check("rollforward_does_not_change_broker_qty", qty_before, int(account_after["positions"]["2454"]["broker"]["qty"]))
        check("rollforward_does_not_change_cash", cash_before, int(account_after["cash_milli"]))
        check("rollforward_is_idempotent_after_completed_date_consumed", "UP_TO_DATE", second["status"])
        check("idempotent_second_run_does_not_advance_revision", revision_after_first, int(second["account_revision"]))

        protection_after = get_trading_protection_plan_read_model(root)
        check("entry_high_water_only_does_not_reprice_or_stale_active_stop", [], protection_after.get("stale_active_protection_tickers"))
        check("active_protection_order_is_not_silently_cancelled_or_rewritten", 1, len([row for row in load_trading_order_state(root)["orders"].values() if row.get("status") == "ORDERED" and row.get("side") == "SELL"]))

        future = pd.concat([completed_next_day, pd.DataFrame([{
            "Date": "2026-09-07", "Open": 251.0, "High": 270.0, "Low": 250.0, "Close": 265.0, "Volume": 1_000_000,
        }])], ignore_index=True)
        future.to_csv(csv_path, index=False)
        selected_path.write_text(json.dumps(_build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(changed)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-07"}},
        ), ensure_ascii=False), encoding="utf-8")
        _publish_synthetic_trading_input_lineage(
            root,
            market_date="2026-09-07",
            current_universe_tickers=["2454"],
            required_position_tickers=["2454"],
        )
        with patch("services.trading.position_rollforward.resolve_trading_lifecycle_context", return_value=pinned_context):
            future_cutoff = build_trading_position_rollforward_snapshot(root)
        check("rollforward_v2_reader_excludes_uncompleted_future_daily_bar_at_cutoff", [], future_cutoff["due_tickers"])
        # AI: Entry high is recorded, not immediately repriced. A later completed
        # session with a genuinely new high must still stale the old broker stop.
        run_trading_position_rollforward(root)
        final_account = load_trading_account_state(root)
        final_stop = final_account["positions"]["2454"]["strategy_management"]["position_state"]["sl_milli"]
        check_true("later_new_high_advances_next_session_stop", int(final_stop) > int(position_after["sl_milli"]))
        later_protection = get_trading_protection_plan_read_model(root)
        check("old_active_stop_is_flagged_stale_after_later_trailing_change", ["2454"], later_protection.get("stale_active_protection_tickers"))


    capability = build_trading_capability_snapshot()
    check("daily_position_rollforward_capability_is_implemented", True, bool(capability["capabilities"]["daily_position_rollforward"]["implemented"]))
    check("indicator_sell_execution_capability_is_implemented", True, bool(capability["capabilities"]["indicator_sell_execution"]["implemented"]))

    service_source = (project_root / "services" / "trading" / "position_rollforward.py").read_text(encoding="utf-8")
    panel_source = read_trading_account_panel_source(project_root)
    daily_source = (project_root / "services" / "trading" / "daily_workflow.py").read_text(encoding="utf-8")
    snapshot_body = service_source.split("def build_trading_position_rollforward_snapshot", 1)[1].split("def run_trading_position_rollforward", 1)[0]
    check("read_only_rollforward_snapshot_does_not_run_fill_recovery", False, "recover_trading_fill_transaction(" in snapshot_body)
    check(
        "rollforward_service_does_not_execute_or_infer_broker_sell",
        False,
        any(token in service_source for token in ("confirm_trading_sell_fill(", "confirm_trading_protection_sell_order_fill(")),
    )
    check(
        "rollforward_service_detects_strategy_stop_touch_into_account_sell_obligation",
        True,
        "replay_confirmed_position_management(" in service_source
        and "project_full_exit_obligation(" in service_source
        and '"derived_exit_obligation": obligation' in service_source,
    )
    run_body = service_source.split("def run_trading_position_rollforward", 1)[1]
    check(
        "rollforward_batches_due_position_market_io_before_per_ticker_replay",
        True,
        "load_trading_position_market_frames(" in run_body
        and "params_by_ticker={ticker: item[\"params\"] for ticker, item in prepared.items()}" in run_body,
    )
    check(
        "rollforward_preserves_per_ticker_market_io_fallback",
        True,
        "batch_load_error" in run_body and "load_trading_position_market_frame(" in run_body,
    )
    check(
        "workbench_removes_explicit_position_rollforward_action",
        True,
        '("2 持股日終推進", "rollforward")' not in panel_source
        and 'if action == "rollforward"' not in panel_source
        and 'run_trading_lifecycle_sync' in panel_source,
    )
    check(
        "trading_daily_batch_update_is_retired_without_affecting_direct_steps",
        True,
        "def run_trading_daily_workflow(" not in daily_source
        and "run_trading_market_data_update" not in daily_source
        and "def run_trading_candidate_scan(" in daily_source
        and "def run_trading_param_step(" in daily_source,
    )

    summary["checks"] = len(results)
    return results, summary

def validate_trading_indicator_sell_execution_contract_case(base_params):
    case_id = "TRADING_INDICATOR_SELL_EXECUTION"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_indicator_sell')

    from core.trading_capabilities import build_trading_capability_snapshot
    from core.trading_order_state import (
        TRADING_INDICATOR_ORDER_TYPE_MARKET, TRADING_ORDER_PURPOSE_INDICATOR_EXIT,
        TRADING_ORDER_STATUS_CANCELLED, active_trading_indicator_exit_orders,
        append_ordered_trading_indicator_exit, build_empty_trading_order_state, cancel_ordered_trading_order,
    )

    state = build_empty_trading_order_state(timestamp="2026-09-05T08:00:00+08:00", mutation_id="init")
    exit_row = {
        "ticker":"2454", "qty":1000, "position_qty":1000, "entry_order_id":"ENTRY-1", "entry_trade_date":"2026-09-04",
        "priority":1, "signal_key":"sig-1", "signal_information_date":"2026-09-04", "position_plan_fingerprint":"pos-fp",
        "position_state_sha256":"pos-sha", "frozen_params_sha256":"params-sha", "market_data_sha256":"market-sha",
    }
    plan={"plan_fingerprint":"plan-fp", "account_revision":1}
    ordered = append_ordered_trading_indicator_exit(state, order_id="IND-1", exit_plan=exit_row, plan=plan, timestamp="2026-09-05T08:01:00+08:00", mutation_id="submit", broker_order_id="BROKER-1")
    row=ordered["orders"]["IND-1"]
    check("indicator_order_purpose_is_distinct",TRADING_ORDER_PURPOSE_INDICATOR_EXIT,row["purpose"] )
    check("indicator_order_is_market",TRADING_INDICATOR_ORDER_TYPE_MARKET,row["order_type"] )
    check("indicator_order_is_full_position",row["position_qty_at_submission"],row["qty"] )
    check("indicator_order_has_no_trigger",None,row["trigger_price_milli"] )
    check("indicator_order_has_no_limit",None,row["limit_price_milli"] )
    check("active_indicator_order_is_explicit",1,len(active_trading_indicator_exit_orders(ordered)) )
    cancelled=cancel_ordered_trading_order(ordered,order_id="IND-1",timestamp="2026-09-05T08:02:00+08:00",mutation_id="cancel")
    check("cancelled_indicator_can_leave_active_set",0,len(active_trading_indicator_exit_orders(cancelled)) )
    retry=append_ordered_trading_indicator_exit(cancelled,order_id="IND-2",exit_plan=exit_row,plan=plan,timestamp="2026-09-05T08:03:00+08:00",mutation_id="retry")
    check("cancelled_signal_retry_advances_attempt",2,retry["orders"]["IND-2"]["signal_attempt"] )
    capability=build_trading_capability_snapshot()
    check("all_required_live_capabilities_are_implemented",True,bool(capability.get("all_required_live_capabilities_ready")) )
    check("no_implementation_live_blocker_remains",[],list(capability.get("live_blocking_capabilities") or []) )
    project_root=Path(__file__).resolve().parents[2]
    planning=(project_root/"services/trading/indicator_exit_planning.py").read_text(encoding="utf-8")
    submit=(project_root/"services/trading/indicator_exit_order_submission.py").read_text(encoding="utf-8")
    fill=(project_root/"services/trading/fill_reconciliation.py").read_text(encoding="utf-8")
    protection=(project_root/"services/trading/protection_order_submission.py").read_text(encoding="utf-8")
    panel=read_trading_account_panel_source(project_root)
    check("planning_does_not_infer_broker_fill",False,"confirm_trading_indicator_sell_order_fill(" in planning )
    check(
        "indicator_planning_consumes_account_management_sell_ssot_instead_of_regenerating_signal",
        True,
        'binding.get("sell_signal")' in planning
        and 'binding.get("sell_signal_date")' in planning
        and "generate_signals(" not in planning
        and "load_trading_position_market_frame(" not in planning,
    )
    check("submission_requires_protection_cancellation",True,"active Stop/TP protection SELL" in submit )
    check("fill_reconciliation_uses_canonical_ind_sell_event",True,'event = "IND_SELL"' in fill )
    check("protection_submission_blocks_active_indicator_sell",True,"active Indicator MARKET SELL" in protection )
    check("workbench_exposes_indicator_market_sell_confirmation",True,"Indicator SELL 計畫" in panel and "確認選取 MARKET SELL 已送單" in panel and "confirm_trading_indicator_sell_order_fill" in panel )

    summary["checks"] = len(results)
    return results, summary

def validate_trading_operations_status_contract_case(base_params):
    case_id = "TRADING_OPERATIONS_STATUS"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_operations')

    from services.trading.operations_status import (
        NEXT_BUILD_PROPOSED,
        NEXT_DAY_LOCKED,
        NEXT_INITIALIZE_ACCOUNT,
        NEXT_NO_ENTRY,
        NEXT_RECOVER_FILL,
        NEXT_RECONCILE_ENTRY,
        NEXT_REFRESH_PROTECTION,
        NEXT_REPLACE_PROTECTION,
        NEXT_ROLLFORWARD_POSITIONS,
        NEXT_SYNC_LIFECYCLE,
        NEXT_RUN_SCANNER,
        NEXT_SET_CASH,
        NEXT_SUBMIT_PROPOSED,
        NEXT_SUBMIT_PROTECTION_STOP,
        NEXT_CANCEL_PROTECTION_FOR_INDICATOR,
        NEXT_SUBMIT_INDICATOR_EXIT,
        NEXT_RECONCILE_INDICATOR_EXIT,
        NEXT_UPDATE_PARAMS,
        OPERATIONS_STATUS_BLOCKED,
        OPERATIONS_STATUS_LOCKED_TODAY,
        derive_trading_operations_status,
    )

    workflow = {
        "latest_data_date": "2026-09-04",
        "params_ready_for_scan": True,
        "param_selector": "base_finalist_best",
        "current_execution_pool_ticker_count": 120,
        "current_execution_pool_stats": {"listed_count": 300, "qualified_count": 120},
    }
    account = {"initialized": True, "revision": 7, "cash": 500_000.0, "positions": []}
    orders = {"revision": 4, "orders": []}
    candidate = {
        "exists": True, "valid": True, "fresh": True, "candidate_count": 3,
        "candidate_tickers": ["1101", "2317", "2330"],
        "scanned_ticker_count": 120, "information_date": "2026-09-04",
    }
    proposed = {"exists": False, "valid": False, "fresh": False, "order_count": 0}
    protection = {"exists": False, "fresh": False, "positions": []}
    indicator_clear = {"exists": True, "fresh": True, "exit_count": 0, "exits": [], "active_indicator_exit_order_count": 0, "active_indicator_exit_tickers": []}

    def derive(**overrides):
        inputs = {
            "workflow": deepcopy(workflow),
            "account": deepcopy(account),
            "orders": deepcopy(orders),
            "candidate": deepcopy(candidate),
            "proposed": deepcopy(proposed),
            "protection": deepcopy(protection),
            "indicator_exit": deepcopy(indicator_clear),
            "pending_entries": {"locked_count": 0, "reserved_total_milli": 0},
            "fill_transaction_pending": False,
            "component_errors": {},
        }
        inputs.update(overrides)
        return derive_trading_operations_status(**inputs)

    overview_counts = derive()
    check("operations_status_exposes_total_market_count", 300, overview_counts["listed_ticker_count"])
    check("operations_status_exposes_quick_filter_count", 120, overview_counts["quick_filter_qualified_count"])
    check("operations_status_exposes_scanner_candidate_count", 3, overview_counts["scanner_candidate_ticker_count"])
    check("operations_status_exposes_scanner_buyable_count", 3, overview_counts["scanner_buyable_ticker_count"])
    check("operations_status_exposes_portfolio_free_slots", 10, overview_counts["portfolio_free_slot_count"])
    check("operations_status_exposes_open_position_count", 0, overview_counts["portfolio_open_position_count"])
    check("operations_status_exposes_cash_after_pending_reservations", 500_000.0, overview_counts["available_cash_after_pending"])
    pending_slot_counts = derive(
        pending_entries={"locked_count": 8, "reserved_total_milli": money_to_milli(80_000)}
    )
    check("operations_status_free_slots_include_active_pending_reservations", 2, pending_slot_counts["portfolio_free_slot_count"])
    check("operations_status_buyable_is_bounded_by_pending_reserved_slots", 2, pending_slot_counts["scanner_buyable_ticker_count"])
    check("operations_status_exposes_pending_resource_reservation",
          [8, money_to_milli(80_000)],
          [pending_slot_counts["pending_locked_slot_count"], pending_slot_counts["pending_reserved_total_milli"]])
    check("operations_status_available_cash_subtracts_pending_reservation_once",
          [money_to_milli(420_000), 420_000.0],
          [pending_slot_counts["available_cash_after_pending_milli"], pending_slot_counts["available_cash_after_pending"]])
    held_candidate_account = {
        "initialized": True, "revision": 8, "cash": 400_000.0,
        "positions": [{"ticker": "2317", "source": "strategy_fill", "qty": 100, "entry_order_id": "ENTRY-2317", "management_status": "active"}],
    }
    held_candidate_counts = derive(account=held_candidate_account)
    check("operations_status_open_position_count_uses_canonical_account_positions", 1, held_candidate_counts["portfolio_open_position_count"])
    check("operations_status_buyable_excludes_held_candidate", 2, held_candidate_counts["scanner_unheld_candidate_ticker_count"])
    check("operations_status_buyable_uses_unheld_candidates", 2, held_candidate_counts["scanner_buyable_ticker_count"])
    near_full_account = {
        "initialized": True, "revision": 9, "cash": 400_000.0,
        "positions": [
            {"ticker": f"9{i:03d}", "source": "manual_adopted", "qty": 100}
            for i in range(9)
        ],
    }
    near_full_counts = derive(account=near_full_account)
    check("operations_status_buyable_respects_max_position_free_slots", 1, near_full_counts["portfolio_free_slot_count"])
    check("operations_status_buyable_is_bounded_by_free_slots", 1, near_full_counts["scanner_buyable_ticker_count"])
    stale_candidate_counts = derive(candidate={**deepcopy(candidate), "fresh": False})
    check("operations_status_buyable_requires_fresh_candidate_snapshot", None, stale_candidate_counts["scanner_buyable_ticker_count"])

    recovery = derive(fill_transaction_pending=True)
    check("pending_fill_transaction_is_top_priority_blocker", NEXT_RECOVER_FILL, recovery["next_action_code"])
    check("pending_fill_transaction_status_is_blocked", OPERATIONS_STATUS_BLOCKED, recovery["overall_status"])
    check("pending_fill_transaction_disables_all_workflow_actions", {"rollforward": False, "params": False, "scanner": False, "orders": False}, recovery["workflow_action_availability"])
    check("retired_data_all_workflow_actions_absent_from_status", True, not {"data", "all"}.intersection(recovery["workflow_action_availability"]))

    uninitialized = derive(account={"initialized": False, "revision": None, "cash": None, "positions": []})
    check("uninitialized_account_next_action", NEXT_INITIALIZE_ACCOUNT, uninitialized["next_action_code"])

    no_cash = derive(account={"initialized": True, "revision": 0, "cash": None, "positions": []})
    check("initialized_account_without_cash_next_action", NEXT_SET_CASH, no_cash["next_action_code"])
    check("allocation_disabled_without_cash", False, no_cash["workflow_action_availability"]["orders"])

    strategy_account = {
        "initialized": True,
        "revision": 8,
        "cash": 400_000.0,
        "positions": [{"ticker": "2317", "source": "strategy_fill", "qty": 100, "entry_order_id": "ENTRY-2317", "management_status": "active"}],
    }
    rollforward_due = derive(account=strategy_account, position_rollforward={"due_tickers": ["2317"]})
    check("due_strategy_position_requires_automatic_lifecycle_sync_before_allocation", NEXT_SYNC_LIFECYCLE, rollforward_due["next_action_code"])
    check("due_strategy_position_does_not_expose_manual_rollforward_action", False, rollforward_due["workflow_action_availability"]["rollforward"])
    check("due_strategy_position_blocks_new_allocation_until_advanced", False, rollforward_due["workflow_action_availability"]["orders"])

    missing_stop = derive(account=strategy_account)
    check("strategy_position_without_stop_is_reported", ["2317"], missing_stop["missing_stop_tickers"])
    check("legacy_missing_stop_does_not_override_primary_trading_next_action", NEXT_BUILD_PROPOSED, missing_stop["next_action_code"])

    fresh_protection = {"exists": True, "fresh": True, "positions": [{"ticker": "2317"}]}
    missing_stop_fresh_plan = derive(account=strategy_account, protection=fresh_protection)
    check("legacy_fresh_protection_without_broker_stop_does_not_require_submission", NEXT_BUILD_PROPOSED, missing_stop_fresh_plan["next_action_code"])
    check("legacy_missing_stop_does_not_block_account_aware_allocation", True, missing_stop_fresh_plan["workflow_action_availability"]["orders"])

    active_stop_orders = {
        "revision": 5,
        "orders": [{
            "order_id": "stop1", "ticker": "2317", "side": "SELL", "purpose": "PROTECTION_STOP",
            "entry_order_id": "ENTRY-2317", "status": "ORDERED", "information_date": "2026-09-04",
        }],
    }
    protected = derive(account=strategy_account, orders=active_stop_orders, protection=fresh_protection)
    check("active_stop_clears_missing_stop_gap", [], protected["missing_stop_tickers"])
    check("long_lived_protection_sell_does_not_block_new_allocation", True, protected["workflow_action_availability"]["orders"])

    old_lineage_stop_history = {
        "revision": 6,
        "orders": [{
            "order_id": "old-stop", "ticker": "2317", "side": "SELL", "purpose": "PROTECTION_STOP",
            "entry_order_id": "ENTRY-OLD", "status": "CANCELLED", "filled_qty": 20, "remaining_qty": 80,
            "information_date": "2026-08-20",
        }],
    }
    old_lineage = derive(account=strategy_account, orders=old_lineage_stop_history)
    check("historical_stop_fill_from_old_entry_lineage_never_forces_new_position_exit", [], old_lineage["forced_stop_exit_tickers"])
    check("new_entry_lineage_without_stop_still_reports_missing_protection", ["2317"], old_lineage["missing_stop_tickers"])

    stale_protection = derive(
        account=strategy_account,
        orders=active_stop_orders,
        protection={**fresh_protection, "stale_active_protection_order_ids": ["stop1"], "stale_active_protection_tickers": ["2317"]},
    )
    check("stale_legacy_protection_does_not_override_primary_trading_next_action", NEXT_BUILD_PROPOSED, stale_protection["next_action_code"])
    check("stale_legacy_protection_does_not_block_new_allocation", True, stale_protection["workflow_action_availability"]["orders"])

    indicator_due = {"exists": True, "fresh": True, "exit_count": 1, "exits": [{"ticker": "2317", "entry_order_id": "ENTRY-2317", "signal_key": "sig-1"}], "active_indicator_exit_order_count": 0, "active_indicator_exit_tickers": []}
    due_with_stop = derive(account=strategy_account, orders=active_stop_orders, protection=fresh_protection, indicator_exit=indicator_due)
    check("indicator_due_is_strategy_decision_even_with_legacy_protection", NEXT_SUBMIT_INDICATOR_EXIT, due_with_stop["next_action_code"])
    due_without_stop = derive(account=strategy_account, protection=fresh_protection, indicator_exit=indicator_due)
    check("indicator_due_without_protection_requires_market_submission", NEXT_SUBMIT_INDICATOR_EXIT, due_without_stop["next_action_code"])
    check("indicator_due_blocks_step4_allocation", False, due_without_stop["workflow_action_availability"]["orders"])
    active_indicator_orders = {"revision": 6, "orders": [{"order_id":"ind1","ticker":"2317","side":"SELL","purpose":"INDICATOR_EXIT","entry_order_id":"ENTRY-2317","status":"ORDERED","information_date":"2026-09-04"}]}
    active_indicator = derive(account=strategy_account, orders=active_indicator_orders, protection=fresh_protection, indicator_exit=indicator_due)
    check("active_legacy_indicator_order_does_not_replace_strategy_sell_decision", NEXT_SUBMIT_INDICATOR_EXIT, active_indicator["next_action_code"])

    active_entry_orders = {
        "revision": 6,
        "orders": [{
            "order_id": "buy1", "ticker": "2330", "side": "BUY", "purpose": "ENTRY_BUY",
            "status": "PARTIAL", "information_date": "2026-09-04",
        }],
    }
    active_entry = derive(orders=active_entry_orders)
    check("active_legacy_entry_buy_does_not_override_primary_trading_next_action", NEXT_BUILD_PROPOSED, active_entry["next_action_code"])
    check("active_legacy_entry_buy_does_not_block_new_allocation", True, active_entry["workflow_action_availability"]["orders"])
    active_entry_with_due = derive(orders=active_entry_orders, account=strategy_account, position_rollforward={"due_tickers": ["2317"]})
    check("position_sync_precedes_hidden_legacy_entry_reconciliation", NEXT_SYNC_LIFECYCLE, active_entry_with_due["next_action_code"])
    check("active_legacy_entry_does_not_expose_manual_rollforward", False, active_entry_with_due["workflow_action_availability"]["rollforward"])

    stale_params = derive(workflow={"latest_data_date": "2026-09-04", "params_ready_for_scan": False})
    check("stale_params_require_update_params", NEXT_UPDATE_PARAMS, stale_params["next_action_code"])
    check("scanner_disabled_until_params_ready", False, stale_params["workflow_action_availability"]["scanner"])

    workflow_error = derive(component_errors={"workflow": "RuntimeError: broken workflow read model"})
    check("workflow_read_error_blocks_operations_status", OPERATIONS_STATUS_BLOCKED, workflow_error["overall_status"])
    check("workflow_read_error_disables_all_workflow_actions", False, any(workflow_error["workflow_action_availability"].values()))
    rollforward_error = derive(component_errors={"position_rollforward": "RuntimeError: broken rollforward snapshot"})
    check("rollforward_read_error_blocks_operations_status", OPERATIONS_STATUS_BLOCKED, rollforward_error["overall_status"])
    check("rollforward_read_error_blocks_allocation", False, rollforward_error["workflow_action_availability"]["orders"])

    stale_candidate = derive(candidate={"exists": True, "valid": True, "fresh": False, "candidate_count": 3})
    check("stale_candidate_requires_scanner", NEXT_RUN_SCANNER, stale_candidate["next_action_code"])

    same_day_account = {**account, "latest_buy_trade_date": "2026-09-04"}
    locked = derive(account=same_day_account)
    check("same_information_day_entry_history_locks_reallocation", NEXT_DAY_LOCKED, locked["next_action_code"])
    check("same_day_lock_has_explicit_status", OPERATIONS_STATUS_LOCKED_TODAY, locked["overall_status"])
    check("same_day_lock_disables_step4_only", False, locked["workflow_action_availability"]["orders"])
    check("same_day_lock_keeps_scanner_available", True, locked["workflow_action_availability"]["scanner"])

    sell_fill_account = {**account, "latest_sell_trade_date": "2026-09-05"}
    sell_locked = derive(account=sell_fill_account)
    check("sell_fill_after_latest_completed_date_locks_same_session_reallocation", NEXT_DAY_LOCKED, sell_locked["next_action_code"])
    check("sell_session_lock_disables_step4", False, sell_locked["workflow_action_availability"]["orders"])
    check("sell_session_lock_is_explicit", True, sell_locked["same_session_sell_locked"])

    account_error = derive(component_errors={"account": "synthetic unreadable account"})
    check("account_read_error_blocks_step4_allocation", False, account_error["workflow_action_availability"]["orders"])

    orphan_sell_orders = {
        "revision": 9,
        "orders": [{
            "order_id": "orphan-sell", "ticker": "2317", "side": "SELL", "purpose": "INDICATOR_EXIT",
            "entry_order_id": "ENTRY-OLD", "status": "ORDERED", "information_date": "2026-09-04",
        }],
    }
    orphan_sell = derive(account=strategy_account, orders=orphan_sell_orders, protection=fresh_protection)
    check("old_lineage_active_sell_is_reported_as_orphan_not_current_indicator", 0, orphan_sell["active_indicator_exit_order_count"])
    check("orphan_legacy_sell_does_not_block_step4_allocation", True, orphan_sell["workflow_action_availability"]["orders"])
    check("orphan_legacy_sell_does_not_override_primary_trading_next_action", NEXT_BUILD_PROPOSED, orphan_sell["next_action_code"])

    build_proposed = derive()
    check("fresh_candidate_without_fresh_proposal_requires_step4", NEXT_BUILD_PROPOSED, build_proposed["next_action_code"])

    fresh_proposed = {"exists": True, "valid": True, "fresh": True, "order_count": 2, "information_date": "2026-09-04"}
    submit = derive(proposed=fresh_proposed)
    check("fresh_proposal_with_orders_requires_explicit_submission", NEXT_SUBMIT_PROPOSED, submit["next_action_code"])
    check("fresh_proposal_does_not_create_active_broker_order", 0, submit["active_entry_order_count"])

    no_orders = derive(proposed={"exists": True, "valid": True, "fresh": True, "order_count": 0, "information_date": "2026-09-04"})
    check("fresh_zero_order_plan_marks_no_entry_today", NEXT_NO_ENTRY, no_orders["next_action_code"])

    manual_account = {
        "initialized": True,
        "revision": 9,
        "cash": 500_000.0,
        "positions": [{"ticker": "0050", "source": "manual_adopted", "qty": 1000, "management_status": "unmanaged"}],
    }
    manual_only = derive(account=manual_account)
    check("manual_adopted_is_not_treated_as_strategy_stop_gap", [], manual_only["missing_stop_tickers"])
    check("manual_adopted_is_reported_separately", ["0050"], manual_only["manual_tickers"])

    source = (Path(__file__).resolve().parents[2] / "services" / "trading" / "operations_status.py").read_text(encoding="utf-8")
    panel_source = read_trading_account_panel_source(Path(__file__).resolve().parents[2])
    check("operations_status_is_read_only_composition", False, any(token in source for token in ("atomic_write_json(", "confirm_trading_", "run_trading_market_data_update(")))
    check("operations_status_disables_hidden_protection_recovery", True, "get_trading_protection_plan_read_model(root, recover_pending_fill=False)" in source)
    check("operations_status_disables_hidden_indicator_recovery", True, "get_trading_indicator_exit_plan_read_model(root, recover_pending_fill=False)" in source)
    rollforward_source = (Path(__file__).resolve().parents[2] / "services" / "trading" / "position_rollforward.py").read_text(encoding="utf-8")
    rollforward_snapshot_body = rollforward_source.split("def build_trading_position_rollforward_snapshot", 1)[1].split("def run_trading_position_rollforward", 1)[0]
    check("operations_rollforward_snapshot_has_no_hidden_fill_recovery", False, "recover_trading_fill_transaction(" in rollforward_snapshot_body)
    check("workbench_has_operations_overview", True, "Trading 儀表板" in panel_source)
    check("workbench_consumes_operations_status_owner", True, "build_trading_operations_status" in panel_source)
    check("workbench_exposes_full_state_refresh", True, "全狀態刷新" in panel_source)

    summary["checks"] = len(results)
    return results, summary


def validate_trading_workbench_account_panel_contract_case(base_params):
    case_id = "TRADING_WORKBENCH_ACCOUNT_PANEL"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_workbench')

    from services.workbench_ui.trading_account_panel import (
        TradingAccountPanel,
        build_trading_account_panel_snapshot,
        build_trading_status_segments,
        parse_trading_money_text,
        parse_trading_qty_text,
        holding_order_date_by_lineage,
    )
    from services.workbench_ui.workbench import (
        PANEL_SPECS,
        StockToolsWorkbench,
        build_workbench_spec,
        resolve_workbench_combobox_popup_rows,
        resolve_workbench_combobox_popdown_geometry,
    )
    from types import SimpleNamespace
    from services.workbench_ui.trading_source_labels import trading_source_display_label

    # Historical regression: first-use GUI callbacks can compile successfully yet
    # fail at runtime when a newly referenced module global was never imported.
    # Scan every Workbench UI module for unresolved global references so startup /
    # lazy-navigation callbacks cannot hide this class of NameError.
    import builtins as _builtins
    import symtable as _symtable

    workbench_ui_root = Path(__file__).resolve().parents[2] / "services" / "workbench_ui"
    unresolved_workbench_globals = {}
    allowed_runtime_globals = set(dir(_builtins)) | {
        "__file__", "__name__", "__package__", "__spec__", "__loader__",
        "__cached__", "__builtins__",
        # AI: CPython 3.14 may expose this compiler-managed annotation bookkeeping
        # name through symtable; it is not a source-level runtime dependency.
        "__conditional_annotations__",
    }
    for module_path in sorted(workbench_ui_root.glob("*.py")):
        module_source = module_path.read_text(encoding="utf-8")
        table = _symtable.symtable(module_source, str(module_path), "exec")
        module_defs = {
            symbol.get_name()
            for symbol in table.get_symbols()
            if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
        }
        missing = set()

        def _collect_unresolved_globals(symbol_table):
            for symbol in symbol_table.get_symbols():
                name = symbol.get_name()
                if (
                    symbol.is_global()
                    and symbol.is_referenced()
                    and name not in module_defs
                    and name not in allowed_runtime_globals
                ):
                    missing.add(name)
            for child in symbol_table.get_children():
                _collect_unresolved_globals(child)

        _collect_unresolved_globals(table)
        if missing:
            unresolved_workbench_globals[module_path.name] = sorted(missing)
    check(
        "workbench_ui_modules_have_no_unresolved_global_names",
        {},
        unresolved_workbench_globals,
    )

    workbench_spec = build_workbench_spec()
    panel_specs = {row["panel_id"]: row for row in workbench_spec.get("panels", [])}
    panel_labels = [row.get("tab_label") for row in workbench_spec.get("panels", [])]
    check("workbench_defaults_to_trading_center", "trading_account", workbench_spec.get("default_panel_id"))
    check("workbench_backtest_tabs_order_portfolio_then_single", ["投組回測檢視", "單股回測檢視"], panel_labels[:2])
    check("actual_trading_panel_is_registered", True, "trading_account" in panel_specs)
    trading_panel = panel_specs.get("trading_account", {})
    accounting_panel = panel_specs.get("accounting_center", {})
    check("accounting_center_panel_is_registered", True, "accounting_center" in panel_specs)
    check("accounting_center_panel_label", "帳務中心", accounting_panel.get("tab_label"))
    check("accounting_center_uses_dedicated_factory", "services.workbench_ui.accounting_center_panel:AccountingCenterPanel", next((row.get("panel_factory_path") for row in PANEL_SPECS if row.get("panel_id") == "accounting_center"), None))
    run_bound_checks(
        check,
        (
            ('trading_center_panel_label', '交易中心', trading_panel.get('tab_label'),),
            ('actual_trading_panel_uses_account_state_backend', 'services.trading.account_state.get_trading_account_read_model', trading_panel.get('backend_runner'),),
            ('actual_trading_panel_uses_dedicated_factory', 'services.workbench_ui.trading_account_panel:TradingAccountPanel', next((row.get('panel_factory_path') for row in PANEL_SPECS if row.get('panel_id') == 'trading_account'), None),),
            ('money_parser_accepts_grouping_and_decimal', '1234567.89', str(parse_trading_money_text('1,234,567.89', 'cash')),),
            ('qty_parser_accepts_grouping', 1000, parse_trading_qty_text('1,000'),),
        ),
    )
    try:
        parse_trading_qty_text("1.5")
    except ValueError:
        fractional_qty_rejected = True
    else:
        fractional_qty_rejected = False
    check("fractional_share_qty_is_rejected", True, fractional_qty_rejected)

    from services.trading.actual_fill_validation import validate_trading_actual_fill
    from services.trading.account_trade_entry import (
        correct_trading_account_transaction,
        preview_trading_account_buy,
        record_trading_account_buy,
    )

    class _SyntheticFillMarketView:
        def __init__(self, rows):
            self._rows = list(rows)

        def read_dataset_frame(self, dataset, **kwargs):
            check("actual_fill_validation_uses_raw_taiwan_stock_price_evidence", "TaiwanStockPrice", dataset)
            ticker = str(kwargs.get("data_id") or "")
            start = str(kwargs.get("start_date") or "")
            rows = [
                dict(row) for row in self._rows
                if str(row.get("stock_id") or "") == ticker and str(row.get("date") or "") == start
            ]
            return pd.DataFrame(rows, columns=["date", "stock_id", "max", "min", "Trading_Volume"])

    saturday_view = _SyntheticFillMarketView([{
        "date": "2026-09-12", "stock_id": "2330", "min": 990.0, "max": 1010.0, "Trading_Volume": 123456,
    }])
    saturday_evidence = validate_trading_actual_fill(
        Path("."), ticker="2330", price=1000.0, trade_date="2026-09-12",
        market_view=saturday_view, today="2026-09-17",
    )
    check("actual_fill_validation_allows_saturday_when_exact_market_row_exists", "2026-09-12", saturday_evidence.get("trade_date"))

    validation_rejections = {}
    cases = {
        "future": dict(view=saturday_view, price=1000.0, trade_date="2026-09-18", today="2026-09-17"),
        "missing": dict(view=_SyntheticFillMarketView([]), price=1000.0, trade_date="2026-09-11", today="2026-09-17"),
        "zero_volume": dict(view=_SyntheticFillMarketView([{
            "date": "2026-09-11", "stock_id": "2330", "min": 990.0, "max": 1010.0, "Trading_Volume": 0,
        }]), price=1000.0, trade_date="2026-09-11", today="2026-09-17"),
        "off_tick": dict(view=saturday_view, price=1000.3, trade_date="2026-09-12", today="2026-09-17"),
        "outside_range": dict(view=saturday_view, price=1020.0, trade_date="2026-09-12", today="2026-09-17"),
    }
    for key, case in cases.items():
        try:
            validate_trading_actual_fill(
                Path("."), ticker="2330", price=case["price"], trade_date=case["trade_date"],
                market_view=case["view"], today=case["today"],
            )
        except ValueError:
            validation_rejections[key] = True
        else:
            validation_rejections[key] = False
    check("actual_fill_validation_rejects_future_missing_zero_volume_off_tick_and_out_of_range",
          {"future": True, "missing": True, "zero_volume": True, "off_tick": True, "outside_range": True},
          validation_rejections)

    candidate = {
        "ticker": "2330",
        "trade_date": "2026-09-11",
        "limit_price": 1000.0,
        "proj_qty": 1000,
        "execution_plan_seed": {"ticker": "2330", "trade_date": "2026-09-11", "limit_price": 1000.0},
    }
    synthetic_evidence = {
        "ticker": "2330", "trade_date": "2026-09-11", "market_low": 990.0, "market_high": 1010.0,
        "trading_volume": 123456, "evidence_dataset": "TaiwanStockPrice",
    }
    with patch("services.trading.account_trade_entry.load_trading_candidate_snapshot_for_account", return_value={"candidate_rows": [candidate]}), \
         patch("services.trading.account_trade_entry.load_trading_scanner_runtime", return_value={"latest_data_date": "2026-09-17"}), \
         patch("services.trading.account_trade_entry.validate_trading_actual_fill", return_value=synthetic_evidence):
        preview = preview_trading_account_buy(
            Path("."), ticker="2330", qty=100, price=999.0, trade_date="2026-09-11", candidate=candidate,
        )
        check("scanner_backfill_on_or_before_information_date_is_warning_not_block", True, bool(preview.get("warnings")))
        try:
            preview_trading_account_buy(
                Path("."), ticker="2330", qty=100, price=1001.0, trade_date="2026-09-12", candidate=candidate,
            )
        except ValueError:
            strategy_limit_rejected = True
        else:
            strategy_limit_rejected = False
        check("scanner_strategy_fill_above_premarket_limit_is_rejected", True, strategy_limit_rejected)

    from services.trading.account_trade_entry import _build_direct_manual_managed_entry_context
    from core.data_utils import get_required_min_rows as _get_required_min_rows
    _required_rows = int(_get_required_min_rows(base_params))
    _direct_dates = pd.date_range(end="2026-09-11", periods=_required_rows + 1, freq="D")
    _direct_frame = pd.DataFrame({
        "Open": [100.0] * len(_direct_dates), "High": [101.0] * len(_direct_dates),
        "Low": [99.0] * len(_direct_dates), "Close": [100.0] * len(_direct_dates),
        "Volume": [1000] * len(_direct_dates),
    }, index=_direct_dates)
    _signal_input_max_date = {"value": None}
    def _capture_direct_signal_input(frame, params, ticker=None):
        _signal_input_max_date["value"] = pd.Timestamp(frame.index[-1]).strftime("%Y-%m-%d")
        return object()
    with patch("services.trading.account_trade_entry.load_trading_scanner_runtime", return_value={"params": base_params, "latest_data_date": "2026-09-12"}), \
         patch("services.trading.account_trade_entry.open_trading_v2_consumer_view", return_value=object()), \
         patch("services.trading.account_trade_entry.load_trading_v2_sanitized_ohlcv_frame", return_value=_direct_frame), \
         patch("services.trading.account_trade_entry.generate_signals", side_effect=_capture_direct_signal_input), \
         patch("services.trading.account_trade_entry.unpack_precomputed_signals", return_value=([5.0] * _required_rows, None, None, None)):
        _direct_context = _build_direct_manual_managed_entry_context(Path("."), ticker="2330", trade_date="2026-09-11")
    check("manual_direct_backfill_indicator_geometry_uses_pre_entry_bars_only", "2026-09-10", _signal_input_max_date["value"])
    check("manual_direct_backfill_reference_date_is_previous_actual_data_row", "2026-09-10", _direct_context["reference_market_date"])
    check("manual_direct_backfill_management_starts_on_fill_date", "2026-09-11", _direct_context["management_start_date"])

    from services.trading.account_trade_entry import build_manual_adopted_management_context as _build_manual_adopted_context
    _adopt_dates = pd.date_range(end="2026-09-12", periods=_required_rows + 3, freq="D")
    _adopt_frame = pd.DataFrame({
        "Open": [100.0] * len(_adopt_dates), "High": [101.0] * len(_adopt_dates),
        "Low": [99.0] * len(_adopt_dates), "Close": [100.0] * len(_adopt_dates),
        "Volume": [1000] * len(_adopt_dates),
    }, index=_adopt_dates)
    _adopt_broker = {
        "qty": 1000, "initial_qty": 1000,
        "initial_cost_basis_milli": 100_000_000, "remaining_cost_basis_milli": 100_000_000,
        "realized_pnl_milli": 0, "entry_date": "2026-09-11",
    }
    from .trading_premarket_fixtures import SyntheticTradingEvidenceView
    with patch("services.trading.account_trade_entry.load_trading_scanner_runtime", return_value={"params": base_params, "latest_data_date": "2026-09-12"}), \
         patch("services.trading.account_trade_entry.open_trading_v2_consumer_view", return_value=SyntheticTradingEvidenceView({"2330": _adopt_frame})), \
         patch("services.trading.account_trade_entry.load_trading_v2_sanitized_ohlcv_frame", return_value=_adopt_frame), \
         patch("services.trading.account_trade_entry.generate_signals", return_value=object()), \
         patch("services.trading.account_trade_entry.unpack_precomputed_signals", return_value=([5.0] * len(_adopt_frame), None, None, None)):
        _adopt_context = _build_manual_adopted_context(Path("."), ticker="2330", broker=_adopt_broker)
    check(
        "manual_legacy_inventory_normalizes_to_original_entry_date_and_current_rollforward",
        ["2026-09-11", "2026-09-12", "2026-09-10", "manual_managed"],
        [
            _adopt_context["management_start_date"],
            _adopt_context["last_rollforward_date"],
            _adopt_context["reference_market_date"],
            (_adopt_context.get("management_lineage") or {}).get("origin"),
        ],
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        from services.trading.strategy_param_runtime import build_trading_manual_management_lineage
        _manual_seed = {
            "entry_type": "manual_direct_backfill", "entry_atr": 5.0,
            "init_sl": 980.0, "init_trail": 975.0, "target_price": 1020.0,
            "target_reference_price": 995.0, "limit_price": None,
            "security_profile": {}, "trade_date": "2026-09-11",
        }
        _manual_lineage = build_trading_manual_management_lineage(
            params=base_params, execution_plan_seed=_manual_seed,
            information_date="2026-09-12", origin="manual_direct_backfill",
            target_reference_close=995.0,
        )
        _manual_context = {
            "params": base_params, "information_date": "2026-09-12",
            "management_start_date": "2026-09-11",
            "execution_plan_seed": _manual_seed, "management_lineage": _manual_lineage,
            "reference_market_date": "2026-09-10", "reference_close": 995.0, "reference_atr": 5.0,
        }
        with patch("services.trading.account_trade_entry.load_trading_scanner_runtime", return_value={"latest_data_date": "2026-09-12"}), \
             patch("services.trading.account_trade_entry.validate_trading_actual_fill", return_value=synthetic_evidence), \
             patch("services.trading.account_trade_entry._build_direct_manual_managed_entry_context", return_value=_manual_context):
            result = record_trading_account_buy(
                root, ticker="2330", qty=100, price=999.0, trade_date="2026-09-11", candidate=None,
            )
        check("manual_buy_entry_runs_market_evidence_preflight_before_account_mutation", "manual_managed_buy", result.get("route"))
        check("manual_buy_entry_creates_managed_manual_position", "manual_managed", result["account"]["positions"]["2330"]["source"])
        _managed_lineage_id = result["account"]["positions"]["2330"]["management_lineage"]["lineage_id"]
        from services.trading.single_stock_inspection import (
            _account_cycle_as_of as _inspection_account_cycle_as_of,
            build_trading_single_stock_inspection as _build_single_stock_inspection,
        )
        _managed_inspection = _build_single_stock_inspection(root, "2330")
        _pre_management = _inspection_account_cycle_as_of(_managed_inspection, "2026-09-11")
        _managed_day = _inspection_account_cycle_as_of(_managed_inspection, "2026-09-12")
        check("manual_historical_backfill_is_managed_from_fill_date", "持股", (_pre_management or {}).get("display_state"))
        check_true("manual_historical_backfill_exposes_stop_from_fill_date", (_pre_management or {}).get("stop_price") is not None)
        check_true("manual_historical_backfill_keeps_managed_stop_on_later_dates", (_managed_day or {}).get("stop_price") is not None)
        buy_revision = int(result["account"]["revision"] )
        before_correction = load_trading_account_state(root)
        with patch("services.trading.account_trade_entry.load_trading_scanner_runtime", return_value={"latest_data_date": "2026-09-12"}), \
             patch("services.trading.account_trade_entry.validate_trading_actual_fill", side_effect=ValueError("synthetic invalid fill")):
            try:
                correct_trading_account_transaction(
                    root, transaction_revision=buy_revision, qty=100, price=1200.0, trade_date="2026-09-11",
                )
            except ValueError:
                corrected_buy_invalid_market_rejected = True
            else:
                corrected_buy_invalid_market_rejected = False
        check("accounting_center_buy_edit_cannot_bypass_market_fill_validation", True, corrected_buy_invalid_market_rejected)
        check("rejected_buy_edit_does_not_mutate_account_revision", before_correction["revision"], load_trading_account_state(root)["revision"])
        with patch("services.trading.account_trade_entry.load_trading_scanner_runtime", return_value={"latest_data_date": "2026-09-12"}), \
             patch("services.trading.account_trade_entry.validate_trading_actual_fill", return_value=synthetic_evidence):
            corrected_managed = correct_trading_account_transaction(
                root, transaction_revision=buy_revision, qty=80, price=998.0, trade_date="2026-09-11",
            )
        corrected_position = corrected_managed["positions"]["2330"]
        check("manual_managed_buy_edit_preserves_managed_source", "manual_managed", corrected_position.get("source"))
        check("manual_managed_buy_edit_preserves_frozen_management_lineage", _managed_lineage_id, (corrected_position.get("management_lineage") or {}).get("lineage_id"))

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        empty_snapshot = build_trading_account_panel_snapshot(root)
        check("workbench_snapshot_handles_uninitialized_account", False, empty_snapshot["initialized"])
        check("workbench_snapshot_uses_project_relative_state_path", "state/trading/account.json", empty_snapshot["state_path"])

        state = initialize_trading_account_state(root, cash=900_000)
        state = adopt_existing_trading_position(
            root,
            ticker="2330",
            qty=1000,
            cost_basis_total=500_000,
            entry_date="2026-08-01",
            expected_revision=state["revision"],
        )
        snapshot = build_trading_account_panel_snapshot(root)
        check("workbench_snapshot_reads_current_revision", state["revision"], snapshot["revision"])
        check("workbench_snapshot_reads_cash", 900_000.0, snapshot["cash"])
        check("workbench_snapshot_reads_manual_position", "2330", snapshot["positions"][0]["ticker"])
        from core.trading_policy import get_trading_policy_snapshot
        expected_policy = get_trading_policy_snapshot()
        check("workbench_snapshot_uses_current_trading_strategy_config", expected_policy["strategy_id"], snapshot["policy"]["strategy_id"])
        check("workbench_snapshot_uses_current_param_selector_config", expected_policy["param_selector"], snapshot["policy"]["param_selector"])

    from services.workbench_ui.trading_account_panel import build_trading_account_panel_initial_bundle
    with tempfile.TemporaryDirectory() as temp_dir:
        initial_bundle = build_trading_account_panel_initial_bundle(Path(temp_dir))
    expected_initial_keys = {"reconcile", "lifecycle_sync", "account", "dashboard", "candidate_read", "candidate_payload", "protection", "indicator", "workflow", "pending", "operations"}
    check("workbench_trading_initial_bundle_has_all_canonical_read_models", expected_initial_keys, set(initial_bundle))
    check_true("workbench_trading_initial_bundle_reads_empty_state_without_exception", all(bool(value[0]) for value in initial_bundle.values()))

    from services.trading.pending_entry_state import (
        cancel_trading_pending_entry, create_trading_pending_entry,
        delete_trading_pending_entry, load_trading_pending_entry_state,
        project_trading_pending_entry_state, update_trading_pending_entry,
    )
    from services.trading.pending_entry_service import (
        fill_trading_pending_entry, get_trading_pending_entry_read_model, preview_trading_pending_entry_fill,
    )
    from services.trading.single_stock_inspection import (
        _build_trading_prefill_lifecycle_timeline,
        _effective_pending_entries,
        _shadow_plan_from_pending_entry, _shadow_state_from_plan,
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        _pending_root = Path(temp_dir)
        _d4_seed = {"qty": 1000, "limit_price": 100.0, "trade_date": "2026-09-15"}
        _d4_lineage = build_trading_manual_management_lineage(
            params=base_params, execution_plan_seed=_d4_seed,
            information_date="2026-09-15", origin="manual_pending_entry",
            planned_qty=1000, planned_cost=100_000.0,
        )
        _pending = create_trading_pending_entry(_pending_root, entry={
            "origin": "manual_selected", "ticker": "2330", "information_date": "2026-09-15",
            "execution_plan_seed": _d4_seed,
            "planned_qty": 1000, "reserved_cost_milli": money_to_milli(100_000),
            "management_lineage": _d4_lineage,
        })
        _same_day_active = project_trading_pending_entry_state(
            load_trading_pending_entry_state(_pending_root), current_information_date="2026-09-15"
        )
        check("pending_entry_active_reserves_capital_and_slot", [1, 1, money_to_milli(100_000)], [_same_day_active["active_count"], _same_day_active["locked_count"], _same_day_active["reserved_total_milli"]])
        from services.trading.pending_entry_state import validate_trading_pending_entry_state as _validate_pending_state
        _tampered_pending = deepcopy(load_trading_pending_entry_state(_pending_root))
        _tampered_pending["entries"][_pending["pending_entry_id"]]["management_lineage"]["frozen_params"]["atr_times_init"] = 999.0
        try:
            _validate_pending_state(_tampered_pending)
        except ValueError:
            _pending_lineage_tamper_rejected = True
        else:
            _pending_lineage_tamper_rejected = False
        check("pending_entry_state_rejects_tampered_frozen_params_lineage", True, _pending_lineage_tamper_rejected)
        cancel_trading_pending_entry(_pending_root, pending_entry_id=_pending["pending_entry_id"], note="synthetic no fill")
        _same_day_cancelled = project_trading_pending_entry_state(
            load_trading_pending_entry_state(_pending_root), current_information_date="2026-09-15"
        )
        _next_day_cancelled = project_trading_pending_entry_state(
            load_trading_pending_entry_state(_pending_root), current_information_date="2026-09-16"
        )
        check("pending_no_fill_releases_reservation_immediately", [0, 0, 0], [_same_day_cancelled["active_count"], _same_day_cancelled["locked_count"], _same_day_cancelled["reserved_total_milli"]])
        check("pending_no_fill_stays_released_on_next_information_date", [0, 0], [_next_day_cancelled["locked_count"], _next_day_cancelled["reserved_total_milli"]])

        _delete_seed = {"qty": 500, "limit_price": 80.0, "trade_date": "2026-09-15"}
        _delete_lineage = build_trading_manual_management_lineage(
            params=base_params, execution_plan_seed=_delete_seed,
            information_date="2026-09-15", origin="manual_pending_entry",
            planned_qty=500, planned_cost=40_000.0,
        )
        _delete_pending = create_trading_pending_entry(_pending_root, entry={
            "origin": "manual_selected", "ticker": "2317", "information_date": "2026-09-15",
            "planned_trade_date": "2026-09-16", "execution_plan_seed": _delete_seed,
            "planned_qty": 500, "reserved_cost_milli": money_to_milli(40_000),
            "management_lineage": _delete_lineage,
        })
        delete_trading_pending_entry(
            _pending_root, pending_entry_id=_delete_pending["pending_entry_id"], note="synthetic user delete"
        )
        _same_day_deleted = project_trading_pending_entry_state(
            load_trading_pending_entry_state(_pending_root), current_information_date="2026-09-15"
        )
        check(
            "pending_user_delete_releases_capital_and_slot_immediately",
            [0, 0],
            [_same_day_deleted["locked_count"], _same_day_deleted["reserved_total_milli"]],
        )
        _deleted_entry_row = load_trading_pending_entry_state(_pending_root)["entries"][_delete_pending["pending_entry_id"]]
        _deleted_shadow = _shadow_plan_from_pending_entry(_deleted_entry_row, last_date="2026-09-30")
        check(
            "pending_user_delete_stops_shadow_plan_on_planned_trade_date",
            "2026-09-16",
            None if _deleted_shadow is None else _deleted_shadow.get("end_date"),
        )
        _delete_recreated = create_trading_pending_entry(_pending_root, entry={
            "origin": "manual_selected", "ticker": "2317", "information_date": "2026-09-15",
            "planned_trade_date": "2026-09-16", "execution_plan_seed": _delete_seed,
            "planned_qty": 500, "reserved_cost_milli": money_to_milli(40_000),
            "management_lineage": _delete_lineage,
        })
        check("pending_user_delete_allows_same_ticker_recreate", "ACTIVE", _delete_recreated.get("status"))
        _replacement = deepcopy(_delete_recreated)
        _replacement["planned_qty"] = 300
        _replacement["reserved_cost_milli"] = money_to_milli(30_000)
        _replacement["execution_plan_seed"] = dict(_replacement.get("execution_plan_seed") or {})
        _replacement["execution_plan_seed"]["qty"] = 300
        _replacement["execution_plan_seed"]["reserved_cost_milli"] = money_to_milli(30_000)
        _replacement["execution_plan_seed"]["reserved_cost"] = 30_000.0
        _updated_pending = update_trading_pending_entry(
            _pending_root, pending_entry_id=_delete_recreated["pending_entry_id"], replacement=_replacement,
        )
        _updated_projection = project_trading_pending_entry_state(
            load_trading_pending_entry_state(_pending_root), current_information_date="2026-09-15"
        )
        check("pending_update_preserves_same_identity_without_double_reservation",
              [_delete_recreated["pending_entry_id"], 1, money_to_milli(30_000)],
              [_updated_pending["pending_entry_id"], _updated_projection["locked_count"], _updated_projection["reserved_total_milli"]])

        # Dedicated service-level regression: an existing ACTIVE pending entry
        # must not block its own edit preview or consume its own reservation twice.
        with tempfile.TemporaryDirectory() as _edit_temp_dir:
            _edit_root = Path(_edit_temp_dir)
            _edit_account = initialize_trading_account_state(_edit_root, cash=200_000)
            _edit_seed = {
                "qty": 100, "limit_price": 100.0, "reserved_cost": 10_000.0,
                "reserved_cost_milli": money_to_milli(10_000), "trade_date": "2026-09-15",
                "init_sl": 90.0, "init_trail": 92.0, "target_price": 120.0, "entry_atr": 5.0,
            }
            _edit_lineage = build_trading_manual_management_lineage(
                params=base_params, execution_plan_seed=_edit_seed, information_date="2026-09-15",
                origin="manual_pending_entry", planned_qty=100, planned_cost=10_000.0,
            )
            _edit_pending = create_trading_pending_entry(_edit_root, entry={
                "origin": "manual_selected", "ticker": "2002", "information_date": "2026-09-15",
                "planned_trade_date": "2026-09-15", "execution_plan_seed": _edit_seed,
                "planned_qty": 100, "reserved_cost_milli": money_to_milli(10_000),
                "management_lineage": _edit_lineage,
            })
            from services.trading.pending_entry_service import _account_resources as _edit_account_resources, _assert_can_add_ticker as _edit_assert_can_add_ticker
            _resources_without_self = _edit_account_resources(
                _edit_root, information_date="2026-09-15",
                exclude_pending_entry_id=_edit_pending["pending_entry_id"],
            )
            try:
                _edit_assert_can_add_ticker(_resources_without_self, ticker="2002")
            except ValueError:
                _edit_self_allowed = False
            else:
                _edit_self_allowed = True
            check("pending_edit_resource_check_excludes_its_own_reservation", True, _edit_self_allowed)
            check("pending_edit_resource_check_releases_own_cash_and_slot_for_preview", [0, 200_000, 10], [
                int(_resources_without_self.get("reserved_total_milli") or 0),
                int(round(float(_resources_without_self.get("available_cash") or 0))),
                int(_resources_without_self.get("free_slots") or 0),
            ])

        from services.trading.entry_candidate_projection import project_trading_entry_candidate_payload
        _candidate_fixture = {"candidate_rows": [{"ticker": "2330"}, {"ticker": "2317"}, {"ticker": "2454"}]}
        _projected_candidates = project_trading_entry_candidate_payload(
            _candidate_fixture,
            account_snapshot={"positions": {"2330": {"ticker": "2330"}}},
            pending_snapshot=_updated_projection,
        )
        check("scanner_projection_removes_held_and_active_pending_tickers", ["2454"], [row["ticker"] for row in _projected_candidates["candidate_rows"]])
        delete_trading_pending_entry(
            _pending_root, pending_entry_id=_updated_pending["pending_entry_id"], note="synthetic close after update"
        )
        _released_candidates = project_trading_entry_candidate_payload(
            _candidate_fixture,
            account_snapshot={"positions": {"2330": {"ticker": "2330"}}},
            pending_snapshot=project_trading_pending_entry_state(
                load_trading_pending_entry_state(_pending_root), current_information_date="2026-09-15"
            ),
        )
        check("scanner_projection_restores_closed_pending_ticker_when_candidate_is_still_valid", ["2317", "2454"], [row["ticker"] for row in _released_candidates["candidate_rows"]])

        # The canonical account-aware Scanner read path must apply the same pending
        # projection, otherwise Trading Center could remove a row while Operations
        # status still reports it as actionable.
        from services.trading import scanner_state as _scanner_state
        _scanner_payload = {
            "latest_data_date": "2026-09-15",
            "candidate_rows": [{"ticker": "2330"}, {"ticker": "2317"}, {"ticker": "2454"}],
        }
        _active_pending_state = {
            "revision": 0,
            "updated_at": None,
            "entries": {
                "p1": {
                    "pending_entry_id": "p1", "ticker": "2317", "status": "ACTIVE",
                    "information_date": "2026-09-15", "created_at": "2026-09-15T00:00:00Z",
                }
            },
        }
        with patch.object(_scanner_state, "load_trading_candidate_snapshot", return_value=_scanner_payload), \
             patch.object(_scanner_state, "_resolve_trading_held_tickers", return_value={"2330"}), \
             patch.object(_scanner_state, "load_trading_pending_entry_state", return_value=_active_pending_state):
            _canonical_actionable = _scanner_state.load_trading_candidate_snapshot_for_account(
                _pending_root, require_current=False
            )
        check(
            "scanner_account_read_path_removes_active_pending_candidate_consistently",
            [["2454"], ["2317"]],
            [
                [row["ticker"] for row in _canonical_actionable["candidate_rows"]],
                _canonical_actionable.get("active_pending_candidate_tickers_skipped"),
            ],
        )
        _closed_pending_state = deepcopy(_active_pending_state)
        _closed_pending_state["entries"]["p1"]["status"] = "CANCELLED"
        with patch.object(_scanner_state, "load_trading_candidate_snapshot", return_value=_scanner_payload), \
             patch.object(_scanner_state, "_resolve_trading_held_tickers", return_value={"2330"}), \
             patch.object(_scanner_state, "load_trading_pending_entry_state", return_value=_closed_pending_state):
            _canonical_released = _scanner_state.load_trading_candidate_snapshot_for_account(
                _pending_root, require_current=False
            )
        check(
            "scanner_account_read_path_restores_candidate_after_pending_close",
            ["2317", "2454"],
            [row["ticker"] for row in _canonical_released["candidate_rows"]],
        )
        _legacy_cancelled_projection = project_trading_pending_entry_state(
            {
                "schema_version": 1,
                "runtime_domain": "trading",
                "revision": -1,
                "updated_at": None,
                "entries": {
                    "legacy": {
                        "pending_entry_id": "legacy",
                        "ticker": "2454",
                        "information_date": "2026-09-15",
                        "status": "CANCELLED_NO_FILL",
                        "reserved_cost_milli": money_to_milli(50_000),
                    }
                },
                "events": [],
            },
            current_information_date="2026-09-15",
        )
        check(
            "pending_legacy_combined_delete_no_fill_without_explicit_d4_flag_releases_resources",
            [0, 0],
            [_legacy_cancelled_projection["locked_count"], _legacy_cancelled_projection["reserved_total_milli"]],
        )

    with tempfile.TemporaryDirectory() as temp_dir:
        _usage_root = Path(temp_dir)
        initialize_trading_account_state(_usage_root, cash=1_122_800)
        for _held_ticker in ("1101", "1102"):
            _account_now = load_trading_account_state(_usage_root, required=True)
            adopt_existing_trading_position(
                _usage_root, ticker=_held_ticker, qty=100, cost_basis_total=10_000,
                expected_revision=int(_account_now["revision"]), entry_date="2026-09-01",
            )
        for _pending_ticker, _reserved_cost in (("2303", 20_000), ("2317", 20_000), ("2454", 26_190)):
            _usage_seed = {"qty": 100, "limit_price": 100.0, "trade_date": "2026-09-15"}
            _usage_lineage = build_trading_manual_management_lineage(
                params=base_params, execution_plan_seed=_usage_seed,
                information_date="2026-09-15", origin="manual_pending_entry",
                planned_qty=100, planned_cost=float(_reserved_cost),
            )
            create_trading_pending_entry(_usage_root, entry={
                "origin": "manual_selected", "ticker": _pending_ticker, "information_date": "2026-09-15",
                "planned_trade_date": "2026-09-16", "execution_plan_seed": _usage_seed,
                "planned_qty": 100, "reserved_cost_milli": money_to_milli(_reserved_cost),
                "management_lineage": _usage_lineage,
            })
        _usage_model = get_trading_pending_entry_read_model(_usage_root)
        _resource_usage = dict(_usage_model.get("resource_usage") or {})
        check(
            "pending_resource_usage_denominators_are_current_slot_and_cash_quotas",
            [3, 8, money_to_milli(66_190), money_to_milli(1_122_800)],
            [
                _resource_usage.get("locked_slots"), _resource_usage.get("slot_quota"),
                _resource_usage.get("reserved_total_milli"), _resource_usage.get("cash_limit_milli"),
            ],
        )

    from core.capital_policy import resolve_scanner_live_capital
    from core.entry_plans import build_normal_candidate_plan
    from services.trading import pending_entry_service as _pending_service
    _scanner_live_capital = resolve_scanner_live_capital(base_params)
    _canonical_scanner_plan = build_normal_candidate_plan(
        100.0, 2.0, _scanner_live_capital, base_params, ticker="2330", trade_date="2026-09-15"
    )
    from core.entry_plans import build_cash_capped_entry_plan as _build_cash_capped_entry_plan
    _canonical_scanner_plan = _build_cash_capped_entry_plan(
        _canonical_scanner_plan, float(_scanner_live_capital), base_params
    )
    _drifted_seed = deepcopy(_canonical_scanner_plan)
    _drifted_seed["sizing_capital"] = max(1.0, float(_scanner_live_capital) / 10.0)
    _drifted_seed["qty"] = max(1, int(_canonical_scanner_plan["qty"]) // 4)
    _scanner_candidate = {
        "ticker": "2330", "trade_date": "2026-09-15", "signal_date": "2026-09-12",
        "proj_qty": int(_canonical_scanner_plan["qty"]), "execution_plan_seed": _drifted_seed,
    }
    _scanner_resources = {
        "available_cash": float(_scanner_live_capital),
        "available_cash_milli": money_to_milli(_scanner_live_capital),
        "cash_limit_milli": money_to_milli(_scanner_live_capital),
        "held_tickers": set(), "locked_tickers": set(), "held_count": 0, "locked_count": 0,
        "slot_quota": 10, "occupied": 0, "free_slots": 10, "max_positions": 10, "reserved_total_milli": 0,
        "stale_active_entries": [],
    }
    with patch.object(_pending_service, "resolve_current_trading_scanner_candidate", return_value=_scanner_candidate), \
         patch.object(_pending_service, "load_trading_scanner_runtime", return_value={"latest_data_date": "2026-09-16"}), \
         patch.object(_pending_service, "_account_resources", return_value=_scanner_resources), \
         patch.object(_pending_service, "resolve_trading_candidate_frozen_params", return_value=(base_params, None)), \
         patch.object(_pending_service, "validate_pending_order_limit_price", return_value=100.0), \
         patch.object(_pending_service, "resolve_preferred_pending_order_date", return_value="2026-09-16"), \
         patch.object(_pending_service, "build_trading_candidate_strategy_lineage", return_value={"lineage_id": "synthetic"}):
        _scanner_pending_preview = _pending_service._prepare_scanner_pending_entry(
            Path("."), candidate_reference={"ticker": "2330"}
        )
    check(
        "scanner_pending_preview_overrides_extended_backtest_capital_with_scanner_live_capital",
        [
            int(_canonical_scanner_plan["qty"]),
            int(_canonical_scanner_plan["reserved_cost_milli"]),
            _canonical_scanner_plan.get("limit_price"),
            _canonical_scanner_plan.get("init_sl"),
            _canonical_scanner_plan.get("target_price"),
            _canonical_scanner_plan.get("init_trail"),
            float(_scanner_live_capital),
        ],
        [
            int(_scanner_pending_preview["planned_qty"]),
            int(_scanner_pending_preview["reserved_cost_milli"]),
            _scanner_pending_preview.get("limit_price"),
            _scanner_pending_preview.get("init_sl"),
            _scanner_pending_preview.get("target_price"),
            _scanner_pending_preview.get("init_trail"),
            float(_scanner_pending_preview["execution_plan_seed"]["sizing_capital"]),
        ],
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        _pending_fill_root = Path(temp_dir)
        initialize_trading_account_state(_pending_fill_root, cash=1_000_000)
        _pending_seed = {
            "entry_type": "manual", "qty": 100, "limit_price": 100.0,
            "init_sl": 90.0, "init_trail": 92.0, "target_price": 120.0,
            "entry_atr": 5.0, "reserved_cost": 10_000.0,
            "reserved_cost_milli": money_to_milli(10_000), "security_profile": {},
            "trade_date": "2026-09-13",
        }
        _pending_lineage = build_trading_manual_management_lineage(
            params=base_params, execution_plan_seed=_pending_seed,
            information_date="2026-09-15", origin="manual_pending_entry",
            planned_qty=100, planned_cost=10_000.0,
        )
        _pending_entry = create_trading_pending_entry(_pending_fill_root, entry={
            "origin": "manual_selected", "ticker": "2330", "information_date": "2026-09-15",
            "planned_trade_date": "2026-09-13", "execution_plan_seed": _pending_seed, "planned_qty": 100,
            "reserved_cost_milli": money_to_milli(10_000), "reserved_cost": 10_000.0,
            "limit_price": 100.0, "init_sl": 90.0, "init_trail": 92.0,
            "target_price": 120.0, "entry_atr": 5.0, "management_lineage": _pending_lineage,
        })
        _manual_plan = _shadow_plan_from_pending_entry(_pending_entry, last_date="2026-09-15")
        _manual_signal = _shadow_state_from_plan(_manual_plan, lifecycle_state="SIGNAL")
        check("manual_pending_single_stock_signal_is_relabeled_as_order", "掛單", _manual_signal.get("display_state"))
        _manual_shadow_chart = {
            "date_labels": ["2026-09-13", "2026-09-14", "2026-09-15", "2026-09-16"],
            "open": [99.0, 99.0, 99.0, 100.0], "high": [101.0, 101.0, 101.0, 102.0],
            "low": [98.0, 98.0, 98.0, 99.0], "close": [100.0, 100.0, 100.0, 101.0],
            "volume": [1000.0, 1000.0, 1000.0, 1200.0],
            "strategy_lifecycle_inputs": {"atr": [5.0, 5.0, 5.0, 5.0], "sell_signal": [False, False, False, False]},
        }
        _manual_shadow_timeline = build_synthetic_trading_prefill_timeline(
            {
                "ticker": "2330", "candidate": {}, "entry_orders": [], "account_events": [],
                "pending_entries": [_pending_entry], "current_position": None,
            },
            _manual_shadow_chart,
            params=base_params,
        )
        _manual_order_row = _manual_shadow_timeline.get(0) or {}
        _manual_first_shadow_row = _manual_shadow_timeline.get(1) or {}
        _manual_information_row = _manual_shadow_timeline.get(2) or {}
        _manual_later_shadow_row = _manual_shadow_timeline.get(3) or {}
        check(
            "manual_pending_order_bar_is_signal_then_next_completed_bar_starts_canonical_shadow",
            ["SIGNAL", "掛單", 100.0, 90.0, 120.0, None, "SHADOW", "SHADOW", "SHADOW", "SHADOW"],
            [
                _manual_order_row.get("state"), _manual_order_row.get("display_state"),
                _manual_order_row.get("limit_price"), _manual_order_row.get("stop_price"),
                _manual_order_row.get("tp_price"), _manual_order_row.get("entry_price"),
                _manual_first_shadow_row.get("state"), _manual_first_shadow_row.get("display_state"),
                _manual_information_row.get("state"), _manual_information_row.get("display_state"),
            ],
        )
        from .trading_premarket_fixtures import (
            project_synthetic_trading_chart_payload as _project_manual_pending_timing_chart,
        )
        _manual_pending_projection_chart = deepcopy(_manual_shadow_chart)
        _manual_pending_projection_chart.update({
            "x": [0, 1, 2, 3],
            "marker_groups": {},
            "signal_annotations": [],
            "strategy_prefill_lifecycle_by_index": {},
        })
        for _line_key in (
            "stop_line", "tp_line", "limit_line", "entry_line",
            "shadow_stop_line", "shadow_tp_line", "shadow_limit_line", "shadow_entry_line",
        ):
            _manual_pending_projection_chart[_line_key] = [float("nan")] * 4
        _manual_pending_projected_timing = _project_manual_pending_timing_chart(
            _manual_pending_projection_chart,
            {
                "ticker": "2330", "candidate": {}, "entry_orders": [], "account_events": [],
                "pending_entries": [_pending_entry], "current_position": None,
                "decision_errors": [],
                "protection": {"fresh": False, "positions": []},
                "indicator_exit": {"fresh": False, "exits": []},
            },
            params=base_params,
        )
        check(
            "manual_pending_order_bar_draws_no_transaction_lines_but_next_completed_bar_draws_shadow_lines",
            [True, True],
            [
                all(
                    pd.isna(_manual_pending_projected_timing[key][0])
                    for key in (
                        "stop_line", "tp_line", "limit_line", "entry_line",
                        "shadow_stop_line", "shadow_tp_line", "shadow_limit_line", "shadow_entry_line",
                    )
                ),
                all(
                    not pd.isna(_manual_pending_projected_timing[key][1])
                    for key in ("shadow_stop_line", "shadow_tp_line", "shadow_limit_line")
                ),
            ],
        )
        try:
            preview_trading_pending_entry_fill(
                _pending_fill_root, pending_entry_id=_pending_entry["pending_entry_id"],
                qty=80, price=99.0, trade_date="2026-09-13",
            )
        except ValueError as exc:
            _same_day_fill_rejected = "嚴格晚於掛單日" in str(exc)
        else:
            _same_day_fill_rejected = False
        check("pending_fill_service_rejects_fill_on_same_day_as_order", True, _same_day_fill_rejected)
        from services.trading.lifecycle_context import TradingLifecycleContext
        _fixture_context = TradingLifecycleContext("2026-09-15", "fixture-market-identity", {}, object())
        _fixture_prefill = pd.DataFrame(
            {"Open": [99.0], "High": [101.0], "Low": [98.0], "Close": [100.0], "Volume": [1000.0]},
            index=pd.to_datetime(["2026-09-12"]),
        )
        _fixture_context = TradingLifecycleContext("2026-09-15", "fixture-market-identity", {},
            SyntheticTradingEvidenceView({"2330": _fixture_prefill.reindex(pd.to_datetime(["2026-09-12", "2026-09-14", "2026-09-15"])).ffill()}))
        with patch("services.trading.pending_entry_service.load_trading_v2_consumer_state", return_value={"market_date": "2026-09-15"}), \
             patch("services.trading.pending_entry_service.resolve_trading_lifecycle_context", return_value=_fixture_context), \
             patch("services.trading.pending_entry_service.load_trading_v2_sanitized_ohlcv_frame", return_value=_fixture_prefill), \
             patch("services.trading.pending_entry_service.validate_trading_actual_fill", return_value=synthetic_evidence):
            _pending_preview = preview_trading_pending_entry_fill(
                _pending_fill_root, pending_entry_id=_pending_entry["pending_entry_id"],
                qty=80, price=99.0, trade_date="2026-09-14",
            )
            check("manual_pending_historical_fill_after_order_but_before_information_date_warns_not_blocks", True, bool(_pending_preview.get("warnings")))
            _pending_fill_result = fill_trading_pending_entry(
                _pending_fill_root, pending_entry_id=_pending_entry["pending_entry_id"],
                qty=80, price=99.0, trade_date="2026-09-14",
            )
        _pending_fill_position = _pending_fill_result["account"]["positions"]["2330"]
        check("manual_pending_fill_transfers_to_managed_manual_position", "manual_managed", _pending_fill_position.get("source"))
        check("manual_pending_fill_closes_pending_entry_as_filled", "FILLED", _pending_fill_result["pending_entry"].get("status"))
        check("manual_pending_historical_fill_uses_fill_date_as_management_start", "2026-09-14", (_pending_fill_position.get("strategy_management") or {}).get("management_start_date"))
        from services.trading.position_rollforward import build_trading_position_rollforward_snapshot as _build_rollforward_snapshot
        _rollforward_account = _pending_fill_result["account"]
        _pre_management_frame = pd.DataFrame(
            {"Open": [98.0], "High": [100.0], "Low": [97.0], "Close": [99.0], "Volume": [1000]},
            index=pd.to_datetime(["2026-09-14"]),
        )
        _management_frame = pd.DataFrame(
            {"Open": [98.0, 99.0], "High": [100.0, 101.0], "Low": [97.0, 98.0], "Close": [99.0, 100.0], "Volume": [1000, 1200]},
            index=pd.to_datetime(["2026-09-14", "2026-09-15"]),
        )
        with patch("services.trading.position_rollforward.resolve_trading_strategy_position_sources", return_value=(_rollforward_account, {"orders": {}}, object())), \
             patch("services.trading.position_rollforward.resolve_trading_lifecycle_context", return_value=_fixture_context), \
             patch("services.trading.position_rollforward.build_trading_stop_exit_progress", return_value={"triggered": False}), \
             patch("services.trading.position_rollforward.load_trading_position_market_frame", return_value=_pre_management_frame):
            _before_management_snapshot = _build_rollforward_snapshot(_pending_fill_root)
        check("manual_pending_managed_rollforward_includes_fill_date_bar", True, _before_management_snapshot["positions"][0]["due"])
        with patch("services.trading.position_rollforward.resolve_trading_strategy_position_sources", return_value=(_rollforward_account, {"orders": {}}, object())), \
             patch("services.trading.position_rollforward.resolve_trading_lifecycle_context", return_value=_fixture_context), \
             patch("services.trading.position_rollforward.build_trading_stop_exit_progress", return_value={"triggered": False}), \
             patch("services.trading.position_rollforward.load_trading_position_market_frame", return_value=_management_frame):
            _at_management_snapshot = _build_rollforward_snapshot(_pending_fill_root)
        check("manual_pending_managed_rollforward_advances_through_latest_available_bar", "2026-09-15", _at_management_snapshot["positions"][0]["target_rollforward_date"])

        _pending_account = load_trading_account_state(_pending_fill_root, required=True)
        _filled_entry = deepcopy(_pending_fill_result["pending_entry"])
        _legacy_duplicate = deepcopy(_filled_entry)
        _legacy_duplicate["pending_entry_id"] = "LEGACY-DUPLICATE-PENDING"
        _effective_pending = _effective_pending_entries({
            "pending_entries": [_filled_entry, _legacy_duplicate],
            "account_events": effective_trading_account_events(_pending_account),
        })
        check(
            "single_stock_filled_pending_deduplicates_one_order_annotation_per_effective_account_buy",
            1,
            len(_effective_pending),
        )
        from .trading_premarket_fixtures import project_synthetic_trading_chart_payload as _project_pending_manual_chart
        _pending_manual_chart = {
            "date_labels": ["2026-09-13", "2026-09-14", "2026-09-15"],
            "open": [99.0, 99.0, 100.0], "high": [101.0, 101.0, 102.0],
            "low": [98.0, 98.0, 99.0], "close": [100.0, 100.0, 101.0],
            "volume": [1000.0, 1000.0, 1200.0],
            "strategy_lifecycle_inputs": {"atr": [5.0, 5.0, 5.0], "sell_signal": [False, False, False]},
            "strategy_prefill_lifecycle_by_index": {},
            "marker_groups": {}, "signal_annotations": [],
        }
        _pending_manual_inspection = {
            "ticker": "2330", "candidate": {}, "entry_orders": [],
            "pending_entries": [_filled_entry, _legacy_duplicate],
            "account_events": effective_trading_account_events(_pending_account),
            "current_position": deepcopy(_pending_account["positions"]["2330"]),
            "decision_errors": [],
            "protection": {"fresh": False, "positions": []},
            "indicator_exit": {"fresh": False, "exits": []},
        }
        _pending_manual_projected = _project_pending_manual_chart(
            _pending_manual_chart, _pending_manual_inspection, params=base_params
        )
        _pending_manual_annotations = [
            row for row in _pending_manual_projected.get("signal_annotations", [])
            if str(row.get("title") or "") == "掛單"
        ]
        check(
            "single_stock_manual_pending_fill_transitions_shadow_to_position_with_lines_and_one_order_marker",
            ["SIGNAL", "POSITION", True, True, 1],
            [
                (_pending_manual_projected.get("trading_lifecycle_by_index", {}).get(0) or {}).get("state"),
                (_pending_manual_projected.get("trading_lifecycle_by_index", {}).get(1) or {}).get("state"),
                not pd.isna(_pending_manual_projected.get("stop_line", [float("nan")]*3)[1]),
                not pd.isna(_pending_manual_projected.get("tp_line", [float("nan")]*3)[1]),
                len(_pending_manual_annotations),
            ],
        )

    import services.trading.operations_status as operations_status_module
    preloaded_operations = {
        "fill_transaction_pending": False,
        "workflow": {
            "runtime_domain": "trading",
            "latest_data_date": None,
            "market_data_ready": False,
            "trading_data_ready": False,
            "trading_data_blockers": [],
            "params_ready_for_scan": False,
            "params_reusable": False,
        },
        "candidate": operations_status_module._empty_candidate(),
        "account": operations_status_module._empty_account(),
        "position_rollforward": operations_status_module._empty_position_rollforward(),
        "orders": operations_status_module._empty_orders(),
        "proposed": operations_status_module._empty_proposed(),
        "protection": operations_status_module._empty_protection(),
        "indicator_exit": operations_status_module._empty_indicator_exit(),
    }
    with tempfile.TemporaryDirectory() as temp_dir, patch(
        "services.trading.operations_status.build_trading_daily_workflow_snapshot",
        side_effect=AssertionError("preloaded workflow must be reused"),
    ), patch(
        "services.trading.operations_status.get_trading_candidate_snapshot_read_model",
        side_effect=AssertionError("preloaded candidate must be reused"),
    ), patch(
        "services.trading.operations_status.build_trading_position_rollforward_snapshot",
        side_effect=AssertionError("preloaded rollforward must be reused"),
    ):
        reused_operations = operations_status_module.derive_trading_operations_status_from_preloaded(
            workflow=preloaded_operations["workflow"],
            account=preloaded_operations["account"],
            orders=preloaded_operations["orders"],
            candidate=preloaded_operations["candidate"],
            proposed=preloaded_operations["proposed"],
            protection=preloaded_operations["protection"],
            indicator_exit=preloaded_operations["indicator_exit"],
            position_rollforward=preloaded_operations["position_rollforward"],
            fill_transaction_pending=False,
        )
    check_true("workbench_trading_operations_status_accepts_preloaded_refresh_generation", isinstance(reused_operations, dict) and "overall_status" in reused_operations)

    sample_segments = build_trading_status_segments("READY | Data 2026-09-11 | 現金 1,500,000 | 持股 0 | 一般說明")
    sample_tones = {text: tone for text, tone in sample_segments if text.strip()}
    check("workbench_status_highlights_ready_token_only", "success", sample_tones.get("READY"))
    check("workbench_status_highlights_date_value", "info", sample_tones.get("2026-09-11"))
    check("workbench_status_highlights_money_value", "info", sample_tones.get("1,500,000"))
    check("workbench_status_keeps_explanatory_text_neutral", True, any(tone == "text" and "一般說明" in text for text, tone in sample_segments))
    warning_segments = build_trading_status_segments("NOT READY | STALE/EMPTY | FAIL：synthetic")
    warning_tones = {text: tone for text, tone in warning_segments if text.strip()}
    check("workbench_status_distinguishes_warning_and_error_tokens", ["warning", "warning", "error"], [warning_tones.get("NOT READY"), warning_tones.get("STALE/EMPTY"), warning_tones.get("FAIL")])
    boundary_segments = build_trading_status_segments("canonical ON offline OFF 完成", default_tone="muted")
    check(
        "workbench_status_ascii_tokens_require_word_boundaries",
        True,
        [text for text, tone in boundary_segments if tone == "info"] == ["ON", "OFF"]
        and any("canonical" in text and tone == "muted" for text, tone in boundary_segments)
        and any("offline" in text and tone == "muted" for text, tone in boundary_segments),
    )

    from core.portfolio_ensemble import build_ensemble_candidate_display_metrics
    ensemble_metrics = build_ensemble_candidate_display_metrics(total_member_count=8)
    check("scanner_pool_ensemble_dynamic_metric_labels", ["共識"], [row.get("label") for row in ensemble_metrics])
    check("scanner_pool_consensus_uses_total_member_denominator", 8, ensemble_metrics[0].get("denominator"))
    check("scanner_pool_single_member_has_no_ensemble_dynamic_columns", [], build_ensemble_candidate_display_metrics(total_member_count=1))

    from services.trading.scanner_state import (
        TRADING_CANDIDATE_SNAPSHOT_SCHEMA_VERSION,
        _validate_trading_candidate_snapshot_payload,
        filter_trading_candidate_rows_for_held_positions,
    )
    visible_candidate_rows, held_candidate_rows = filter_trading_candidate_rows_for_held_positions(
        [{"ticker": "2330"}, {"ticker": "2317"}], held_tickers={"2330"}
    )
    check("scanner_pool_account_projection_excludes_current_holdings", ["2317"], [row.get("ticker") for row in visible_candidate_rows])
    check("scanner_pool_account_projection_reports_hidden_holdings", ["2330"], held_candidate_rows)
    legacy_candidate_payload = {
        "schema_version": TRADING_CANDIDATE_SNAPSHOT_SCHEMA_VERSION - 1,
        "runtime_domain": "trading",
        "strategy_id": "synthetic",
        "param_selector": "synthetic",
        "latest_data_date": "2026-09-11",
        "selected_params_sha256": "synthetic",
        "param_member_count": 8,
        "param_min_agree": 5,
    }
    try:
        _validate_trading_candidate_snapshot_payload(legacy_candidate_payload)
    except ValueError as exc:
        legacy_schema_rejected = "schema_version" in str(exc)
    else:
        legacy_schema_rejected = False
    check("scanner_pool_dynamic_columns_reject_pre_descriptor_snapshot_schema", True, legacy_schema_rejected)

    descriptor_missing_payload = dict(legacy_candidate_payload)
    descriptor_missing_payload["schema_version"] = TRADING_CANDIDATE_SNAPSHOT_SCHEMA_VERSION
    try:
        _validate_trading_candidate_snapshot_payload(descriptor_missing_payload)
    except ValueError as exc:
        missing_descriptor_rejected = "candidate_display_metrics" in str(exc)
    else:
        missing_descriptor_rejected = False
    check("scanner_pool_current_snapshot_requires_dynamic_column_descriptor", True, missing_descriptor_rejected)

    panel_source = read_trading_account_panel_source(Path(__file__).resolve().parents[2])
    check("workbench_trading_page_is_vertically_scrollable", True, "self._page_canvas = tk.Canvas" in panel_source and "self._page_scrollbar = ttk.Scrollbar" in panel_source)
    check("workbench_proposed_table_exposes_agreement", True, '"agree": "同意/成員"' in panel_source)
    check("workbench_proposed_target_heading_uses_unified_take_profit_label", True, '"target": "停利線"' in panel_source)
    check("workbench_proposed_hint_explains_shadow_completion_vs_broker_tp", True, "inherited shadow completion barrier" in panel_source and "tp_percent=0 時不會建立 TP 券商單" in panel_source)
    check("workbench_refresh_reloads_persisted_proposed_plan", True, "def refresh_proposed_order_plan" in panel_source and "load_current_trading_proposed_order_plan" in panel_source)
    check("workbench_refresh_reloads_account_aware_scanner_snapshot", True, "def refresh_candidate_snapshot_rows" in panel_source and "load_trading_candidate_snapshot_for_account" in panel_source)
    check("workbench_trading_initial_state_reads_off_tk_thread", True, 'name="workbench-trading-initial-state"' in panel_source and "build_trading_account_panel_initial_bundle" in panel_source and "_initial_state_results.put" in panel_source)
    check("workbench_trading_consumer_reconcile_runs_inside_background_bundle", True, 'bundle["reconcile"] = _capture_initial_panel_value' in panel_source and 'reconcile_trading_v2_consumer_state_from_local_evidence(root)' in panel_source)
    check(
        "workbench_trading_initial_bundle_promotes_legacy_manual_holdings_before_managed_read_models",
        True,
        "reconcile_trading_manual_position_management(root)" in panel_source
        and panel_source.index("reconcile_trading_manual_position_management(root)") < panel_source.index('bundle["account"]'),
    )
    operations_refresh_body = panel_source.split("def refresh_operations_status", 1)[1].split("def ", 1)[0]
    check("workbench_trading_status_render_never_reconciles_on_tk_thread", False, "reconcile_trading_v2_consumer_state_from_local_evidence" in operations_refresh_body)
    check("workbench_trading_background_worker_never_calls_tk_after", True, "self.after(0, self._finish_initial_state_load" not in panel_source and "def _drain_initial_state_results" in panel_source)
    check("workbench_trading_constructor_defers_state_reads_until_visible_after_paint", True, "on_workbench_visibility_changed" in panel_source and "WORKBENCH_PANEL_ACTIVATION_DELAY_MS" in panel_source and "self.refresh_account()\n        self.refresh_candidate_snapshot_rows()" not in panel_source.split("def __init__", 1)[1].split("def on_workbench_visibility_changed", 1)[0])
    check("workbench_trading_initial_read_does_not_wait_on_cross_center_startup_lock", False, "run_workbench_startup_io_serialized" in panel_source.split("def _initial_state_load_worker", 1)[1].split("def _schedule_initial_state_poll", 1)[0])
    check("workbench_trading_stock_names_warm_async_without_gating_initial_bundle", True, '"stock_names": lambda: load_workbench_stock_name_map(root)' not in panel_source and 'name="workbench-trading-stock-names"' in panel_source and 'def _refresh_rendered_stock_names' in panel_source)
    check("workbench_trading_hidden_initial_bundle_defers_render", True, "self._deferred_initial_bundle = dict(bundle)" in panel_source and "if not self._workbench_active:" in panel_source.split("def _finish_initial_state_load", 1)[1].split("def _iter_action_buttons", 1)[0])
    check("workbench_trading_first_render_is_split_across_tk_turns", True, "def _run_initial_apply_step" in panel_source and "self.after(1, self._run_initial_apply_step)" in panel_source)
    check("workbench_trading_initial_worker_surfaces_background_exception", True, "error = exc" in panel_source.split("def _initial_state_load_worker", 1)[1].split("def _schedule_initial_state_poll", 1)[0] and "Trading 初始狀態載入失敗" in panel_source)
    check("workbench_trading_initial_bundle_reuses_single_operations_snapshot", True, 'bundle["operations"]' in panel_source and "self._suspend_operations_refresh = True" in panel_source)
    check("workbench_trading_initial_bundle_parallelizes_independent_reads", True, "ThreadPoolExecutor" in panel_source and "TRADING_WORKBENCH_INITIAL_READ_WORKERS" in panel_source and 'thread_name_prefix="workbench-trading-read"' in panel_source)
    check("workbench_trading_initial_bundle_reuses_preloaded_operations_components", True, "derive_trading_operations_status_from_preloaded" in panel_source and '"position_rollforward": _preloaded_value("position_rollforward", "position_rollforward")' in panel_source and '"candidate": _preloaded_value("candidate_read", "candidate")' in panel_source)
    check("workbench_trading_center_exposes_scanner_pending_and_direct_backfill", True, all(text in panel_source for text in ("侯選區", "掛單區", 'text="掛單輸入"', "確認掛單", "確認成交", 'text="直接補登買入"', "BUY_ENTRY_HINT", "PENDING_ENTRY_HINT")))
    check("workbench_pending_area_is_between_scanner_and_position_decisions", True, all(token in panel_source for token in ('candidate_box.grid(row=3', 'pending_box.grid(row=4', 'table_box.grid(row=5')))
    check("workbench_pending_area_supports_single_stock_inspection", True, "def _open_selected_pending_in_inspector" in panel_source and "def _on_pending_tree_click" in panel_source)

    # AI: Error diagnostics consume the service's exact result. Opening them is
    # not a pending selection, sizing request, state write or synchronization retry.
    from services.workbench_ui.trading_account_panel import _pending_sync_failure_at_cell
    _diagnostic_error = "RuntimeError: synthetic frozen lineage shadow exit"
    _diagnostic_rows = {"failed": {"ticker": "2330", "sync_error": _diagnostic_error},
                        "healthy": {"ticker": "1101", "sync_error": None}}
    _diagnostic_row_id = ["failed"]
    _diagnostic_region = ["cell"]
    _diagnostic_column = ["status"]
    _diagnostic_tree = SimpleNamespace(
        identify_region=lambda *_: _diagnostic_region[0],
        identify_row=lambda *_: _diagnostic_row_id[0],
        identify_column=lambda *_: "#1",
        column=lambda *_: _diagnostic_column[0],
    )
    _diagnostic_event = SimpleNamespace(x=1, y=1)
    _diagnostic_panel = SimpleNamespace(_pending_tree=_diagnostic_tree, _pending_rows=_diagnostic_rows)
    _diagnostic_before = deepcopy(_diagnostic_rows)
    check("pending_error_hit_uses_logical_column_not_display_number", _diagnostic_rows["failed"],
          _pending_sync_failure_at_cell(_diagnostic_tree, _diagnostic_rows, _diagnostic_event))
    with patch("services.workbench_ui.trading_account_panel_pending.messagebox.showerror") as _diagnostic_dialog:
        check("pending_error_click_does_not_run_order_edit", "break",
              TradingAccountPanel._on_pending_tree_click(_diagnostic_panel, _diagnostic_event))
        check("pending_error_dialog_is_explicit_not_automatic", 1, _diagnostic_dialog.call_count)
        check("pending_error_dialog_preserves_original_reason", True,
              _diagnostic_error in _diagnostic_dialog.call_args.args[1])
    check("pending_error_double_click_does_not_open_another_selected_stock", "break",
          TradingAccountPanel._open_selected_pending_in_inspector(_diagnostic_panel, _diagnostic_event))
    check("pending_error_diagnostics_are_read_only", _diagnostic_before, _diagnostic_rows)
    _diagnostic_column[0] = "ticker"
    check("pending_error_other_cells_keep_existing_behavior", None,
          _pending_sync_failure_at_cell(_diagnostic_tree, _diagnostic_rows, _diagnostic_event))
    _diagnostic_column[0] = "status"
    _diagnostic_row_id[0] = "healthy"
    check("pending_healthy_status_is_not_an_error_dialog", None,
          _pending_sync_failure_at_cell(_diagnostic_tree, _diagnostic_rows, _diagnostic_event))
    _diagnostic_row_id[0] = "failed"
    _diagnostic_region[0] = "heading"
    check("pending_error_hit_does_not_intercept_sorting", None,
          _pending_sync_failure_at_cell(_diagnostic_tree, _diagnostic_rows, _diagnostic_event))
    check("pending_keyboard_inspector_action_has_no_error_hit", None,
          _pending_sync_failure_at_cell(_diagnostic_tree, _diagnostic_rows, None))
    check("workbench_pending_scanner_and_manual_share_one_order_form", True, all(token in panel_source for token in ("_pending_order_ticker_var", "_pending_order_qty_var", "_pending_order_limit_var", "_pending_fill_price_var", "_pending_order_date_var", "preview_scanner_trading_pending_entry", "preview_manual_trading_pending_entry")))
    check("workbench_pending_manual_ticker_auto_previews_after_input", True, all(token in panel_source for token in ('bind("<KeyRelease>", self._schedule_manual_pending_ticker_preview)', "_auto_preview_manual_pending_ticker", "after(350")))
    check("workbench_pending_values_auto_preview_without_recalculate_button", True, 'trace_add("write", self._schedule_pending_value_preview)' in panel_source and 'text="重新試算"' not in panel_source)
    check(
        "workbench_pending_scanner_selection_autofills_shared_order_form_before_preview",
        True,
        all(token in panel_source for token in (
            'self._pending_draft_origin = "scanner"',
            'self._pending_order_qty_var.set("" if candidate_qty is None else str(int(candidate_qty)))',
            'self._pending_order_limit_var.set("" if candidate_price is None else str(candidate_price))',
            'self._pending_order_date_var.set(str(candidate_date or ""))',
            'Scanner 資料已帶入；正在驗證目前帳戶資源、掛單日期與自動買入限價',
            'self._preview_pending_draft(use_current_overrides=False, silent=True)',
        )),
    )
    check(
        "workbench_pending_preview_failure_keeps_selection_and_uses_actionable_status",
        True,
        "Selection stays visible even when account-level preview fails." in panel_source
        and "_pending_preview_error_message" in panel_source
        and "試算未更新" not in panel_source,
    )
    check(
        "workbench_pending_preview_failure_still_resolves_date_price_constraints",
        True,
        "def _pending_constraint_worker" in panel_source
        and "fallback_constraints = self._pending_constraint_worker(request)" in panel_source
        and "self._apply_pending_order_form_constraints(" in panel_source
        and "self._clear_pending_constraint_options()" in panel_source,
    )
    check(
        "workbench_pending_async_preview_invalidates_old_requests_on_selection_or_field_change",
        True,
        "def _invalidate_pending_preview" in panel_source
        and "self._pending_preview_token += 1" in panel_source
        and "if int(token) != int(self._pending_preview_token):" in panel_source,
    )
    check("workbench_pending_submit_revalidates_editable_qty_price_and_date_before_persist", True, all(token in panel_source for token in ("_build_pending_draft_request(use_current_overrides=True)", "create_scanner_trading_pending_entry(", "create_manual_trading_pending_entry(", "planned_trade_date=planned_date")))
    check("workbench_pending_primary_ui_has_single_close_action_and_only_active_entries_lock", True, 'text="刪除掛單"' in panel_source and 'text="無成交結案"' not in panel_source and "delete_pending_entry(" in panel_source)
    check("workbench_pending_existing_row_uses_same_form_for_atomic_update", True, all(token in panel_source for token in ("_set_pending_edit_mode(entry_id, row=dict(row))", 'text="更新掛單" if editing else "確認掛單"', "update_trading_pending_entry_intent(")))
    check(
        "workbench_pending_edit_identity_stays_bound_to_current_active_row",
        True,
        all(token in panel_source for token in (
            "self._pending_edit_snapshot",
            'existing_entry = dict(self._pending_rows.get(edit_id) or self._pending_edit_snapshot or {})',
            'raise RuntimeError("目前選取的掛單已不存在或已更新；請重新選取掛單。")',
            'self._pending_order_ticker_entry.configure(state="disabled" if editing else "normal")',
        )),
    )
    check(
        "workbench_pending_refresh_keeps_visual_selection_and_edit_identity_atomic",
        True,
        all(token in panel_source for token in (
            'if edit_id and edit_id in self._pending_rows:',
            'self._pending_tree.selection_set(edit_id)',
            'self._pending_edit_snapshot = dict(self._pending_rows[edit_id])',
            'else:\n            clear_treeview_selection(self._pending_tree)',
            '原選取掛單已不存在或已結案；目前已回到新增掛單模式。',
        ))
        and 'restore_id = edit_id or selected' not in panel_source,
    )
    check(
        "workbench_pending_row_click_uses_edit_identity_for_toggle_not_stale_visual_selection",
        True,
        all(token in panel_source for token in (
            'if str(self._pending_edit_entry_id or "") == entry_id:',
            'self._pending_tree.selection_set(entry_id)',
            'self._pending_tree.focus(entry_id)',
            'self._on_pending_selected()',
            'return "break"',
        )),
    )
    check(
        "workbench_manual_ticker_matching_active_pending_auto_binds_existing_edit_instead_of_self_duplicate",
        True,
        all(token in panel_source for token in (
            'def _bind_existing_pending_for_ticker',
            'if len(matches) != 1:',
            'self._set_pending_edit_mode(entry_id, row=row)',
            'self._pending_order_qty_var.set(current_qty or str(int(row.get("planned_qty") or 0)))',
            'if self._bind_existing_pending_for_ticker(ticker, preserve_overrides=True):',
        )),
    )
    check(
        "workbench_every_pending_preview_prebinds_unique_active_ticker_before_resource_check",
        True,
        all(token in panel_source for token in (
            'self._bind_existing_pending_for_ticker(',
            'ticker, preserve_overrides=bool(use_current_overrides)',
            'request = self._build_pending_draft_request(use_current_overrides=use_current_overrides)',
        )),
    )
    check(
        "workbench_pending_resource_status_moves_to_overview_capacity_and_funds",
        True,
        all(token in panel_source for token in (
            'snapshot.get("portfolio_free_slot_count")',
            'snapshot.get("portfolio_open_position_count")',
            'snapshot.get("pending_locked_slot_count")',
            'snapshot.get("pending_reserved_total_milli")',
            'snapshot.get("available_cash_after_pending")',
            'f"掛單: {int(locked_slots):,} | "',
            'f"持有: {int(held_count):,} | 上限: {int(max_positions):,}"',
            'fund_detail = f"掛單: {amount_text(reserved_cash)} | 現金餘額: {amount_text(cash)}"',
        ))
        and '目前 ACTIVE 掛單' not in panel_source
        and '_pending_status_var' not in panel_source
        and '資源鎖定 {locked_slots}/{slot_quota}' not in panel_source
        and 'resource_usage' not in panel_source,
    )
    check(
        "workbench_pending_status_summary_does_not_duplicate_per_row_sync_status",
        True,
        'f"掛單 {len(active_rows)}｜最新 {latest_count}｜待同步 {pending_count}｜同步失敗 {failed_count}｜"' not in panel_source
        and 'latest_count = sum(' not in panel_source
        and 'pending_count = sum(' not in panel_source
        and 'failed_count = sum(' not in panel_source,
    )
    pending_ui_source = panel_source.split('pending_box = ttk.LabelFrame(content, text="掛單區"', 1)[1].split('trade_box = ttk.LabelFrame(content, text="直接補登買入"', 1)[0]
    check(
        "workbench_pending_table_uses_requested_schema_without_trailing",
        True,
        'pending_columns = ("open", "source", "ticker", "stock_name", "date", "qty", "reserved", "limit", "stop", "target", "status")' in panel_source
        and all(token in panel_source for token in (
            '"source": "來源"', '"ticker": "股票"', '"date": "掛單日"', '"qty": "規劃股數"',
            '"reserved": "預留成本"', '"limit": "買入限價"', '"stop": "停損"', '"target": "停利"', '"status": "狀態"',
        ))
        and '"trailing": "Trailing"' not in pending_ui_source,
    )
    check(
        "workbench_pending_and_holding_source_labels_share_one_user_facing_vocabulary",
        ["策略", "自選", "自選", "自選"],
        [
            trading_source_display_label(origin="scanner_strategy"),
            trading_source_display_label(origin="manual_selected"),
            trading_source_display_label(source="manual_managed"),
            trading_source_display_label(source="manual_adopted"),
        ],
    )
    check(
        "workbench_pending_auto_status_line_uses_reserved_limit_stop_target_order",
        True,
        "f\"預留成本 {float(row.get('reserved_cost') or 0):,.0f}｜\"" in panel_source
        and "f\"買入限價 {row.get('limit_price')}｜停損 {row.get('init_sl')}｜停利 {row.get('target_price')}\"" in panel_source
        and "Trailing {row.get('init_trail')}" not in panel_source.split('def _apply_pending_draft_preview', 1)[1].split('def _invalidate_pending_preview', 1)[0],
    )
    check(
        "workbench_pending_input_uses_requested_compact_schema_without_buy_limit_control",
        True,
        all(token in pending_ui_source for token in (
            '("來源", 10)',
            '("股票", 10)',
            '("掛單日", 12)',
            '("規劃股數", 10)',
            '("成交日", 12)',
            '("成交價", 12)',
            'self._pending_fill_price_combo = ttk.Combobox',
            'textvariable=self._pending_fill_price_var',
            'state="disabled"',
            'self._pending_fill_date_field = DatePickerField',
        ))
        and 'self._pending_order_limit_entry = ttk.Entry' not in pending_ui_source
        and '("數量", 10)' not in pending_ui_source
        and '("買入限價", 12)' not in pending_ui_source,
    )
    check(
        "workbench_pending_input_order_is_source_ticker_name_order_date_planned_qty_fill_date_fill_price",
        True,
        pending_ui_source.find('("來源", 10)')
        < pending_ui_source.find('("股票", 10)')
        < pending_ui_source.find('("名稱", 14)')
        < pending_ui_source.find('("掛單日", 12)')
        < pending_ui_source.find('("規劃股數", 10)')
        < pending_ui_source.find('("成交日", 12)')
        < pending_ui_source.find('("成交價", 12)')
        and 'self._pending_order_stock_name_var' in pending_ui_source
        and 'self._pending_order_date_field.grid(row=1, column=3' in pending_ui_source
        and 'self._pending_order_qty_entry.grid(row=1, column=4' in pending_ui_source
        and 'self._pending_fill_date_field.grid(row=1, column=5' in pending_ui_source
        and 'self._pending_fill_price_combo.grid(row=1, column=6' in pending_ui_source,
    )
    check(
        "workbench_pending_buy_limit_is_auto_calculated_not_user_override",
        True,
        'limit_price = None' in panel_source
        and 'limit_price=payload.get("limit_price")' in panel_source
        and 'self._pending_order_limit_var.trace_add' not in panel_source,
    )
    check(
        "workbench_pending_fill_price_and_date_only_activate_for_selected_active_pending",
        True,
        all(token in panel_source for token in (
            'self._pending_fill_date_field = DatePickerField',
            'self._pending_fill_price_combo.configure(',
            'state="readonly" if editing and price_options else "disabled"',
            'self._pending_fill_date_field.set_allowed_dates(allowed_dates if editing else ())',
            'editing = self._pending_edit_entry_id is not None',
        )),
    )
    check("workbench_pending_fill_uses_separate_fill_price_and_fill_date_before_transfer", True, all(token in panel_source for token in ('parse_trading_qty_text(self._pending_order_qty_var.get(), "實際成交股數")', 'parse_trading_money_text(self._pending_fill_price_var.get(), "實際成交價"', 'trade_date = self._pending_fill_date_var.get().strip()', "preview_trading_pending_entry_fill(", "fill_trading_pending_entry(")))
    check(
        "workbench_pending_selected_fill_date_locks_order_side_actions",
        True,
        all(token in panel_source for token in (
            'def _pending_fill_mode_active',
            'self._pending_order_qty_entry.configure(state="disabled" if fill_mode else "normal")',
            'self._pending_order_date_field.entry.configure(state="disabled" if fill_mode else "normal")',
            'state="normal" if editing and not fill_mode else "disabled"',
            'not fill_mode\n                and selected_kind == ORDER_FORM_DATE_KIND_PENDING',
            '已選擇成交日；請先清除成交日，才能修改或更新掛單。',
            '已選擇成交日；請先清除成交日，才能刪除掛單。',
        )),
    )

    class _PendingControlProbe:
        def __init__(self):
            self.options = {}

        def configure(self, **kwargs):
            self.options.update(kwargs)

    class _PendingDateProbe:
        def __init__(self):
            self.entry = _PendingControlProbe()
            self.allowed_dates = None

        def set_allowed_dates(self, values):
            self.allowed_dates = tuple(values or ())

    class _PendingVarProbe:
        def __init__(self, value=""):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    _fill_lock_panel = object.__new__(TradingAccountPanel)
    _fill_lock_panel._pending_edit_entry_id = "pending-1"
    _fill_lock_panel._pending_fill_date_var = _PendingVarProbe("2026-09-17")
    _fill_lock_panel._pending_order_limit_var = _PendingVarProbe("100")
    _fill_lock_panel._pending_order_form_constraints = {
        "allowed_dates": ("2026-09-16", "2026-09-17"),
        "selected_date_kind": "pending_order",
    }
    _fill_lock_panel._pending_order_ticker_entry = _PendingControlProbe()
    _fill_lock_panel._pending_order_qty_entry = _PendingControlProbe()
    _fill_lock_panel._pending_order_date_field = _PendingDateProbe()
    _fill_lock_panel._pending_submit_button = _PendingControlProbe()
    _fill_lock_panel._pending_fill_button = _PendingControlProbe()
    _fill_lock_panel._pending_delete_button = _PendingControlProbe()
    TradingAccountPanel._configure_pending_mode_buttons(_fill_lock_panel)
    check(
        "workbench_pending_fill_mode_disables_order_date_qty_update_delete",
        ("disabled", "disabled", (), "disabled", "disabled"),
        (
            _fill_lock_panel._pending_order_qty_entry.options.get("state"),
            _fill_lock_panel._pending_order_date_field.entry.options.get("state"),
            _fill_lock_panel._pending_order_date_field.allowed_dates,
            _fill_lock_panel._pending_submit_button.options.get("state"),
            _fill_lock_panel._pending_delete_button.options.get("state"),
        ),
    )
    _fill_lock_panel._pending_fill_date_var.set("")
    TradingAccountPanel._configure_pending_mode_buttons(_fill_lock_panel)
    check(
        "workbench_pending_clearing_fill_date_restores_order_controls",
        ("normal", "normal", ("2026-09-16", "2026-09-17"), "normal", "normal"),
        (
            _fill_lock_panel._pending_order_qty_entry.options.get("state"),
            _fill_lock_panel._pending_order_date_field.entry.options.get("state"),
            _fill_lock_panel._pending_order_date_field.allowed_dates,
            _fill_lock_panel._pending_submit_button.options.get("state"),
            _fill_lock_panel._pending_delete_button.options.get("state"),
        ),
    )
    check(
        "workbench_selected_pending_exposes_fill_controls_without_intermediate_fill_mode",
        True,
        'text="確認成交"' in panel_source
        and '確認成交 → 持股' not in panel_source
        and 'text="輸入成交"' not in panel_source
        and 'text="返回改掛單"' not in panel_source
        and '_pending_form_mode' not in panel_source
        and 'self._pending_fill_date_var' in panel_source
        and 'self._pending_fill_price_var' in panel_source,
    )
    check(
        "workbench_pending_form_has_no_redundant_cancel_selection_button",
        True,
        'text="取消選取"' not in pending_ui_source
        and '_pending_cancel_edit_button' not in pending_ui_source,
    )
    check(
        "workbench_pending_fill_calendar_is_separate_and_strictly_after_order_date",
        True,
        'build_trading_actual_fill_form_constraints(' in panel_source
        and 'self._pending_fill_date_field.set_allowed_dates(allowed_dates if editing else ())' in panel_source
        and 'earliest_exclusive_date=row.get("planned_trade_date")' in panel_source
        and '成交日必須晚於掛單日' in panel_source,
    )
    check(
        "workbench_holding_area_uses_requested_source_first_schema_without_trailing_or_suggested_action",
        True,
        'text="持股區"' in panel_source
        and 'columns = ("open", "source", "ticker", "stock_name", "order_date", "entry_date", "qty", "avg_cost", "current", "stop", "target", "sell_signal", "status")' in panel_source
        and '"source": "來源"' in panel_source
        and '"order_date": "掛單日"' in panel_source
        and '"entry_date": "成交日"' in panel_source
        and '"stop": "停損"' in panel_source
        and '"target": "停利"' in panel_source
        and '"sell_signal": "賣出訊號"' in panel_source
        and '"status": "狀態"' in panel_source
        and 'source_text = trading_source_display_label(source=row.get("source"))' in panel_source
        and '"trailing": "Trailing"' not in panel_source.split('table_box = ttk.LabelFrame(content, text="持股區"', 1)[1].split('candidate_box = ttk.LabelFrame', 1)[0]
        and '"action": "建議動作"' not in panel_source,
    )
    _holding_reload_body = panel_source.split("def _reload_positions", 1)[1].split("def _on_position_tree_click", 1)[0]
    check(
        "workbench_holding_sell_signal_reads_account_management_ssot_not_planner_snapshots",
        True,
        'sell_signal = "賣出訊號" if row.get("sell_signal") else "-"' in _holding_reload_body
        and "_indicator_snapshot" not in _holding_reload_body
        and "_protection_snapshot" not in _holding_reload_body,
    )
    check(
        "workbench_pending_and_holding_tables_are_sortable_with_source_ascending_default",
        True,
        panel_source.count('default_column="source"') >= 2
        and panel_source.count('default_ascending=True') >= 2
        and 'def _sort_table_by_column' in panel_source
        and 'def _apply_current_table_sort' in panel_source
        and 'suffix = " ▲"' in panel_source
        and '"source": "text"' in panel_source
        and '"date": "date"' in panel_source
        and '"order_date": "date"' in panel_source
        and '"entry_date": "date"' in panel_source
        and '"qty": "numeric"' in panel_source,
    )

    class _SyntheticSortableTree:
        def __init__(self):
            self.children = ["manual", "scanner"]
            self.headings = {}

        def get_children(self, _parent=""):
            return tuple(self.children)

        def move(self, iid, _parent, index):
            self.children.remove(str(iid))
            self.children.insert(int(index), str(iid))

        def heading(self, column, **kwargs):
            self.headings.setdefault(str(column), {}).update(kwargs)

    _sort_tree = _SyntheticSortableTree()
    _sort_panel = object.__new__(TradingAccountPanel)
    _sort_panel._table_sort_titles = {_sort_tree: {"source": "來源", "ticker": "股票"}}
    _sort_panel._table_sort_kinds = {_sort_tree: {"source": "text", "ticker": "text"}}
    _sort_panel._table_sort_state = {_sort_tree: ("source", True)}
    _sort_panel._table_sort_values = {
        _sort_tree: {
            "manual": {"source": "手選", "ticker": "2330"},
            "scanner": {"source": "scanner", "ticker": "2317"},
        }
    }
    TradingAccountPanel._apply_current_table_sort(_sort_panel, _sort_tree)
    check("workbench_source_sort_defaults_to_ascending", ["scanner", "manual"], list(_sort_tree.children))
    TradingAccountPanel._sort_table_by_column(_sort_panel, _sort_tree, "source")
    check("workbench_reclicking_same_sort_column_toggles_descending", ["manual", "scanner"], list(_sort_tree.children))
    TradingAccountPanel._sort_table_by_column(_sort_panel, _sort_tree, "ticker")
    check("workbench_clicking_another_column_restarts_ascending", ["scanner", "manual"], list(_sort_tree.children))
    check("workbench_holding_area_exposes_existing_entry_date_as_fill_date", True, 'row.get("entry_date") or "-"' in panel_source and '"entry_date": "成交日"' in panel_source)
    check(
        "workbench_holding_area_exposes_pending_order_date_before_fill_date_with_dash_fallback",
        True,
        '"order_date": "掛單日"' in panel_source
        and panel_source.index('"order_date": "掛單日"') < panel_source.index('"entry_date": "成交日"')
        and '(row.get("order_date") or "-") if "order_date" in row' in panel_source,
    )
    _order_date_map = holding_order_date_by_lineage([
        {
            "status": "FILLED",
            "planned_trade_date": "2026-09-15",
            "fill": {"trade_date": "2026-09-16"},
            "management_lineage": {"lineage_id": "L-FILLED"},
        },
        {
            "status": "FILLED",
            "planned_trade_date": "2026-09-17",
            "fill": {"trade_date": "2026-09-18"},
            "management_lineage": {"lineage_id": "L-FILLED"},
        },
        {
            "status": "ACTIVE",
            "planned_trade_date": "2026-09-16",
            "management_lineage": {"lineage_id": "L-ACTIVE"},
        },
        {
            "status": "FILLED",
            "planned_trade_date": None,
            "management_lineage": {"lineage_id": "L-NO-DATE"},
        },
    ])
    check(
        "workbench_holding_order_date_matches_filled_pending_lineage_and_fill_date",
        {
            ("L-FILLED", "2026-09-16"): "2026-09-15",
            ("L-FILLED", "2026-09-18"): "2026-09-17",
        },
        _order_date_map,
    )
    check(
        "workbench_direct_backfill_fill_date_and_price_use_canonical_constraints",
        True,
        all(token in panel_source for token in (
            "build_trading_actual_fill_form_constraints",
            "self._trade_date_field.set_allowed_dates(allowed)",
            "self._trade_price_combo.configure(values=prices)",
            "preferred_fill_date",
        )),
    )
    check("workbench_buy_entry_previews_market_evidence_before_confirmation", True, "preview_trading_account_buy(" in panel_source and "market_evidence" in panel_source)
    check(
        "workbench_daily_workflow_auto_syncs_lifecycle_without_manual_rollforward_button",
        True,
        '("2 持股日終推進", "rollforward")' not in panel_source
        and 'self._workflow_action_buttons["params"] = params_button' in panel_source
        and 'self._workflow_action_buttons["scanner"] = scanner_button' in panel_source
        and 'run_trading_lifecycle_sync' in panel_source
        and 'bundle["lifecycle_sync"]' in panel_source,
    )
    check(
        "workbench_pending_and_holding_share_latest_pending_failed_sync_status_vocabulary",
        True,
        all(token in panel_source for token in (
            'SYNC_STATUS_LATEST', 'SYNC_STATUS_PENDING', 'SYNC_STATUS_FAILED',
            'status = str(row.get("sync_status")',
            'sync_status = position_status_by_ticker.get(ticker, SYNC_STATUS_LATEST)',
        )),
    )
    lifecycle_sync_source = (Path(__file__).resolve().parents[2] / "services" / "trading" / "lifecycle_sync.py").read_text(encoding="utf-8")
    check(
        "trading_lifecycle_sync_advances_pending_and_positions_with_frozen_lineage",
        True,
        all(token in lifecycle_sync_source for token in (
            'lineage = dict(entry.get("management_lineage") or {})',
            'frozen_params = lineage.get("frozen_params")',
            'build_prefill_lifecycle_from_frame(',
            'replacement["evaluated_through_date"] = latest_finalized_date',
            'run_trading_position_rollforward(root, lifecycle_context=lifecycle_context)',
        )),
    )
    # AI: Behavioral regression for actual execution, not source-token presence.
    from services.trading import lifecycle_sync as _sync
    from services.trading.actual_fill_validation import (
        validate_trading_fill_quantity as _fill_qty,
        validate_pending_fill_terms as _fill_terms,
    )
    from services.trading.pending_entry_links import resolve_pending_entry_for_buy_event as _pending_link
    from core.entry_plans import build_normal_candidate_plan as _audit_plan
    from core.exact_accounting import build_buy_ledger as _audit_buy, price_to_milli as _audit_milli, milli_to_money as _audit_money
    from contextlib import ExitStack as _AuditStack
    from concurrent.futures import ThreadPoolExecutor as _AuditExecutor
    from services.trading.state_lock import TradingStateBusyError as _Busy

    for _invalid_qty in (True, 1.5, float("nan"), float("inf"), 0, -1):
        try:
            _fill_qty(_invalid_qty)
        except ValueError:
            _rejected = True
        else:
            _rejected = False
        check(f"audit_non_integer_or_nonfinite_fill_qty_rejected_{_invalid_qty}", True, _rejected)
    _terms = {"planned_qty": 100, "limit_price": 100, "planned_trade_date": "2026-09-10"}
    for _tag, _date, _price in (("same_day", "2026-09-10", 99), ("above_limit", "2026-09-11", 101)):
        try:
            _fill_terms(_terms, qty=100, price=_price, trade_date=_date)
        except ValueError:
            _rejected = True
        else:
            _rejected = False
        check("audit_pending_correction_keeps_original_order_terms_" + _tag, True, _rejected)

    _audit_params = deepcopy(base_params)
    _audit_params.min_entry_notional = 0  # Isolated small-quantity fixture, never live config.
    _audit_seed = _audit_plan(100., 5., 1_000_000., _audit_params, ticker="2330", trade_date="2026-09-10")
    _audit_seed.update(qty=100, max_qty=100, entry_type="manual")
    _audit_cost = _audit_buy(_audit_milli(100), 100, _audit_params)["cash_buy_total_milli"]
    _audit_seed.update(reserved_cost_milli=_audit_cost, reserved_cost=_audit_money(_audit_cost))
    _audit_lineage = build_trading_manual_management_lineage(
        params=_audit_params, execution_plan_seed=_audit_seed, information_date="2026-09-10",
        origin="manual_pending_entry", planned_qty=100, planned_cost=_audit_seed["reserved_cost"],
    )
    _audit_entry = {
        "origin": "manual_selected", "ticker": "2330", "information_date": "2026-09-10",
        "planned_trade_date": "2026-09-10", "signal_date": None, "planned_qty": 100,
        "limit_price": 100., "init_sl": _audit_seed["init_sl"], "init_trail": _audit_seed["init_trail"],
        "target_price": _audit_seed["target_price"], "entry_atr": 5.,
        "execution_plan_seed": _audit_seed, "management_lineage": _audit_lineage,
        "reserved_cost_milli": _audit_cost, "reserved_cost": _audit_seed["reserved_cost"],
    }
    _audit_frame = pd.DataFrame({
        "Open": [100.,100.,102.,103.], "High": [101.,104.,104.5,105.],
        "Low": [99.,99.,101.,102.], "Close": [100.,103.,103.,104.], "Volume": [1000]*4,
    }, index=pd.to_datetime(["2026-09-10", "2026-09-11", "2026-09-14", "2026-09-15"]))

    def _run_audit_sync(dates):
        with tempfile.TemporaryDirectory() as td, _AuditStack() as stack:
            root = Path(td)
            initialize_trading_account_state(root, cash=1_000_000)
            entry = create_trading_pending_entry(root, entry=_audit_entry)
            from .trading_premarket_fixtures import SyntheticTradingEvidenceView
            stack.enter_context(patch.object(_sync, "open_trading_v2_consumer_view", return_value=SyntheticTradingEvidenceView({"2330": _audit_frame})))
            stack.enter_context(patch.object(_sync, "load_trading_v2_sanitized_ohlcv_frame", side_effect=lambda _view, **kw: _audit_frame.loc[:kw["through_date"]].copy()))
            stack.enter_context(patch.object(_sync, "generate_signals", side_effect=lambda frame, *_a, **_kw: frame))
            stack.enter_context(patch.object(_sync, "unpack_precomputed_signals", side_effect=lambda frame: ([5.]*len(frame), [False]*len(frame), [False]*len(frame), [100.]*len(frame))))
            for _day in dates:
                entry = load_trading_pending_entry_state(root, required=True)["entries"][entry["pending_entry_id"]]
                _sync._sync_one_pending(root, entry=entry, active_entries=[entry], account=load_trading_account_state(root, required=True), latest_finalized_date=_day)
            state = load_trading_pending_entry_state(root, required=True)
            entry = state["entries"][entry["pending_entry_id"]]
            before = deepcopy(state)
            repeat = _sync._sync_one_pending(root, entry=entry, active_entries=[entry], account=load_trading_account_state(root, required=True), latest_finalized_date=dates[-1])
            check("audit_sync_same_day_repeat_does_not_write_" + str(len(dates)), [False, before], [repeat["changed"], load_trading_pending_entry_state(root, required=True)])
            check("audit_sync_keeps_frozen_lineage_" + str(len(dates)), _audit_lineage, entry["management_lineage"])
            json.dumps(state, allow_nan=False)
            check("audit_shadow_state_persists_strict_json_" + str(len(dates)), True, True)
            return {key:entry[key] for key in ("planned_qty", "limit_price", "init_sl", "init_trail", "target_price", "evaluated_through_date")}

    _daily_sync = _run_audit_sync(["2026-09-11", "2026-09-14", "2026-09-15"])
    _jump_sync = _run_audit_sync(["2026-09-15"])
    check("audit_sync_daily_and_catchup_geometry_equal", _jump_sync, _daily_sync)
    _mutated_entry = deepcopy(_audit_entry)
    _mutated_entry["init_sl"] = 500
    _mutated_entry["execution_plan_seed"] = {**_audit_seed, "init_sl":500}
    check("audit_sync_replay_uses_frozen_not_latest_geometry", _audit_seed["init_sl"], _sync.build_pending_prefill_plan(_mutated_entry)["stop_price"])
    _backfill_entry = {**_audit_entry, "information_date":"2026-09-17"}
    check("audit_manual_sync_uses_order_day_not_current_info_day", "2026-09-10", _sync.build_pending_prefill_plan(_backfill_entry)["signal_date"])

    with tempfile.TemporaryDirectory() as td, _AuditStack() as stack:
        root = Path(td)
        stack.enter_context(patch.object(_sync, "load_trading_v2_consumer_state", return_value={"market_date":"2026-09-17"}))
        stack.enter_context(patch.object(_sync, "resolve_trading_lifecycle_context", return_value=TradingLifecycleContext("2026-09-17", "fixture-failure-context", {}, object())))
        stack.enter_context(patch.object(_sync, "load_trading_pending_entry_state", return_value=None))
        stack.enter_context(patch.object(_sync, "load_trading_account_state", return_value={"positions":{"2330":{}}}))
        stack.enter_context(patch.object(_sync, "run_trading_position_rollforward", return_value={"status":"NO_CHANGE", "manual_management_reconcile":{"errors":{"2330":"market evidence missing"}}}))
        stack.enter_context(patch.object(_sync, "build_trading_position_rollforward_snapshot", return_value={"due_tickers":[]}))
        _bad_sync = _sync.run_trading_lifecycle_sync(root)
        check("audit_reconcile_failure_not_reported_latest", "同步失敗", _bad_sync["position_status_by_ticker"]["2330"])
        check("audit_reconcile_failure_propagates_to_overall_status", "同步失敗", _bad_sync["status"])

    _original_buy = {"revision":2, "mutation_type":"manual_managed_buy_fill", "timestamp":"2026-09-11T18:00:00+08:00", "details":{
        "ticker":"2330", "trade_date":"2026-09-11", "qty":100, "entry_fill_price_milli":99_000,
        "management_lineage":{"lineage_id":"audit-original"},
    }}
    _replacement_buy = {"revision":4, "mutation_type":"manual_managed_buy_fill", "details":{
        "ticker":"2330", "trade_date":"2026-09-12", "qty":90, "entry_fill_price_milli":98_000, "replaces_event_revision":2,
    }}
    _linked_pending = {"pending_entry_id":"audit-order", "ticker":"2330", "status":"FILLED", "planned_trade_date":"2026-09-10",
        "management_lineage":{"lineage_id":"audit-original"}, "fill":{"trade_date":"2026-09-11", "qty":100, "price":99}}
    _link = _pending_link(_replacement_buy, [_linked_pending], account_events=[_original_buy, _replacement_buy])
    check("audit_correction_keeps_link_to_original_order", "audit-order", _link["pending_entry_id"] if _link else None)

    # AI: Exact external broker facts must not be rounded into validity.
    from decimal import Decimal as _AuditDecimal
    from services.trading.actual_fill_validation import _positive_price_milli as _exact_fill_price
    for _price in ("99.0001", "99.00001", "NaN", "Infinity", "0", "-1"):
        try:
            _exact_fill_price(_AuditDecimal(_price), field_name="fill price")
        except ValueError:
            _rejected = True
        else:
            _rejected = False
        check("audit_external_fill_price_preserves_exactness_" + _price, True, _rejected)

    from services.trading.single_stock_inspection import _shadow_plan_from_pending_entry as _audit_shadow_plan
    _historical_entry = {**_mutated_entry, "status":"ACTIVE"}
    check("audit_chart_never_replays_latest_stop_into_order_history", _audit_seed["init_sl"],
          _audit_shadow_plan(_historical_entry, last_date="2026-09-15")["stop_price"])

    # AI: A terminated pre-fill shadow must be visible to the synchronizer even
    # though the terminal chart row deliberately preserves pre-exit geometry.
    _terminal_frame = _audit_frame.copy()
    _terminal_frame.loc[pd.Timestamp("2026-09-14"), ["Open","High","Low","Close"]] = [20.,25.,19.,22.]
    with tempfile.TemporaryDirectory() as td, _AuditStack() as stack:
        root = Path(td)
        from .trading_premarket_fixtures import SyntheticTradingEvidenceView
        stack.enter_context(patch.object(_sync, "open_trading_v2_consumer_view", return_value=SyntheticTradingEvidenceView({"2330": _terminal_frame})))
        stack.enter_context(patch.object(_sync, "load_trading_v2_sanitized_ohlcv_frame", return_value=_terminal_frame))
        stack.enter_context(patch.object(_sync, "generate_signals", side_effect=lambda frame, *_a, **_k: frame))
        stack.enter_context(patch.object(_sync, "unpack_precomputed_signals", side_effect=lambda frame: ([5.]*len(frame), [False]*len(frame), [False]*len(frame), [100.]*len(frame))))
        _terminal_row, _terminal_date = _sync._latest_shadow_state(root, entry=_audit_entry, latest_finalized_date="2026-09-15", params=_audit_params)
        check("audit_core_prefill_termination_is_explicit", True, bool(_terminal_row.get("prefill_terminated")))
        check("audit_core_prefill_termination_date_is_not_latest_bar", "2026-09-14", _terminal_date)
        try:
            _sync._sync_one_pending(root, entry=_audit_entry, active_entries=[_audit_entry], account={"cash_milli":1_000_000_000}, latest_finalized_date="2026-09-15")
        except RuntimeError as exc:
            _terminal_rejected = "shadow exit" in str(exc)
        else:
            _terminal_rejected = False
        check("audit_sync_does_not_mark_terminated_shadow_as_latest", True, _terminal_rejected)

    # AI: Read-plan-write and recovery are protected by the shared mutation lock.
    from threading import Event as _AuditEvent
    _entered, _release = _AuditEvent(), _AuditEvent()
    def _held_recovery(_root):
        _entered.set()
        if not _release.wait(3):
            raise RuntimeError("synthetic sync lock was not released")
    with tempfile.TemporaryDirectory() as td, _AuditStack() as stack, _AuditExecutor(max_workers=1) as executor:
        root = Path(td)
        stack.enter_context(patch.object(_sync, "recover_trading_pending_entry_transaction", side_effect=_held_recovery))
        stack.enter_context(patch.object(_sync, "load_trading_v2_consumer_state", return_value=None))
        future = executor.submit(_sync.run_trading_lifecycle_sync, root)
        try:
            check("audit_sync_enters_recovery_inside_lock", True, _entered.wait(3))
            try:
                _sync.run_trading_lifecycle_sync(root)
            except _Busy:
                _second_rejected = True
            else:
                _second_rejected = False
            check("audit_parallel_sync_cannot_enter_same_allocation_window", True, _second_rejected)
        finally:
            _release.set()
        check("audit_sync_releases_lock_after_no_data", "NO_DATA", future.result(timeout=3)["position_result"]["status"])

    from services.trading import daily_workflow as _audit_workflow
    check(
        "audit_legacy_daily_runner_is_not_callable_or_a_sync_bypass",
        True,
        not hasattr(_audit_workflow, "run_trading_daily_workflow"),
    )

    _sync_projection_state = {
        "revision": 1,
        "updated_at": None,
        "entries": {
            "PENDING-SYNC": {
                "pending_entry_id": "PENDING-SYNC",
                "status": "ACTIVE",
                "ticker": "2330",
                "information_date": "2026-09-15",
                "evaluated_through_date": "2026-09-18",
                "created_at": "2026-09-15T00:00:00+08:00",
                "reserved_cost_milli": 1000,
            }
        },
    }
    _synced_projection = project_trading_pending_entry_state(
        _sync_projection_state,
        current_information_date="2026-09-18",
    )
    check("pending_sync_freshness_uses_evaluated_through_date_not_original_information_date", 0, _synced_projection["stale_active_count"])
    check("workbench_trading_primary_tables_use_left_stock_inspector_links_without_redundant_footer_buttons", True, all(token in panel_source for token in ('"open": "↗"', '"▣", source_text, ticker', "def _on_position_tree_click", "def _open_ticker_in_inspector", "on_open_stock=self._open_candidate_ticker_in_inspector")) and 'text="檢視選取股票"' not in panel_source and 'text="在單股回測檢視"' not in panel_source)
    check("workbench_trading_fixed_annotations_are_contextual_footer_hints", True, "雙擊股票可直接切到單股回測檢視" not in panel_source and "_trade_note_var" not in panel_source and "_bind_footer_hint(candidate_box, SCANNER_HINT)" in panel_source and "_bind_footer_hint(pending_box, PENDING_ENTRY_HINT)" in panel_source and "_bind_footer_hint(trade_box, BUY_ENTRY_HINT)" in panel_source)
    _direct_buy_section = panel_source.split('trade_box = ttk.LabelFrame(content, text="直接補登買入"', 1)[1].split('performance_box = ttk.LabelFrame', 1)[0]
    check("workbench_trading_center_has_no_primary_sell_entry", False, 'text="登錄賣出"' in _direct_buy_section)
    check(
        "workbench_direct_buy_orders_date_before_price_and_displays_canonical_source",
        True,
        'trade_labels = ("來源", "股票", "名稱", "數量", "成交日", "成交價")' in _direct_buy_section
        and 'textvariable=self._trade_source_var' in _direct_buy_section
        and ').grid(row=1, column=0' in _direct_buy_section
        and 'self._trade_ticker_entry.grid(row=1, column=1' in _direct_buy_section
        and 'textvariable=self._trade_stock_name_var' in _direct_buy_section
        and '.grid(row=1, column=2' in _direct_buy_section
        and 'textvariable=self._trade_qty_var, width=12' in _direct_buy_section
        and '.grid(row=1, column=3' in _direct_buy_section
        and 'self._trade_date_field.grid(row=1, column=4' in _direct_buy_section
        and 'self._trade_price_combo.grid(row=1, column=5' in _direct_buy_section
        and 'text="登錄買入"' in _direct_buy_section
        and 'resolve_trading_direct_buy_source(' in panel_source
        and 'trading_source_display_label(source=(source_resolution or {}).get("source"))' in panel_source
        and 'source_text = trading_source_display_label(source=preview.get("source"))' in panel_source,
    )
    check("workbench_trading_center_keeps_position_decisions_without_duplicate_account_dashboard", True, "text=\"持股區\"" in panel_source and "for accounting_section in (header, cash_box, form, performance_box)" in panel_source and "accounting_section.grid_remove()" in panel_source and 'dashboard_box = ttk.LabelFrame' not in panel_source)
    accounting_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "accounting_center_panel.py").read_text(encoding="utf-8")
    workbench_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "workbench.py").read_text(encoding="utf-8")
    check("workbench_accounting_center_exposes_clean_inventory_trade_detail_titles_and_performance", True, all(text in accounting_source for text in ('text="庫存股"', 'text="買入明細"', 'text="賣出明細"', 'text="沖抵明細"', 'text="績效統計"', "持有成本", "買入手續費", "交易稅", "沖抵買入價金", "沖抵買入手續費")))
    check("workbench_accounting_center_owns_direct_inventory_sell_entry_without_broker_order_mapping", True, all(text in accounting_source for text in ('text="賣出成交登錄"', 'text="登錄賣出"', "record_trading_account_inventory_sell", "先在券商完成賣出")) and "對應券商 SELL 單" not in accounting_source)
    sell_entry_source = accounting_source.split('sell_entry = ttk.LabelFrame(inventory, text="賣出成交登錄"', 1)[1].split('buy_box = ttk.LabelFrame', 1)[0]
    check(
        "workbench_accounting_inventory_sell_form_autofills_and_uses_canonical_date_tick_constraints",
        True,
        sell_entry_source.index('text="成交日"') < sell_entry_source.index('text="成交價"') < sell_entry_source.index('text="數量"')
        and 'self._sell_date_field = DatePickerField(' in sell_entry_source
        and 'self._sell_price_combo = ttk.Combobox(' in sell_entry_source
        and 'state="disabled"' in sell_entry_source
        and 'self._sell_qty_var.set(str(int(row.get("qty") or 0)))' in accounting_source
        and 'build_trading_actual_fill_form_constraints(' in accounting_source
        and 'earliest_exclusive_date=earliest_exclusive_date or None' in accounting_source
        and 'latest_finalized_date=latest or None' in accounting_source
        and 'self._sell_price_combo.configure(' in accounting_source
        and 'state="readonly" if prices else "disabled"' in accounting_source
        and '成交價不在所選成交日的合法市場價格 ticks 內' in accounting_source,
    )
    check("workbench_accounting_center_supports_transaction_edit_delete_without_primary_existing_inventory_entry", True, all(text in accounting_source for text in ("修改選取買入", "刪除選取買入", "修改選取賣出", "刪除選取賣出", "correct_trading_account_transaction", "delete_trading_transaction")) and "inv_actions.grid_remove()" in accounting_source)
    check(
        "workbench_accounting_buy_edit_uses_same_fill_date_and_price_constraints",
        True,
        all(token in accounting_source for token in (
            "build_trading_actual_fill_form_constraints",
            "price_widget = ttk.Combobox",
            "date_field = DatePickerField",
            "date_field.set_allowed_dates",
            "成交價不在所選成交日的合法市場價格 ticks 內",
        )),
    )
    date_picker_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "date_picker.py").read_text(encoding="utf-8")
    check("workbench_date_inputs_open_calendar_from_date_field", True, "DatePickerField" in panel_source and "DatePickerField" in accounting_source and 'self.entry.bind("<Button-1>", self._on_entry_click' in date_picker_source and 'text="日曆"' not in date_picker_source)
    check(
        "workbench_date_picker_supports_high_contrast_state_palette",
        True,
        all(token in date_picker_source for token in (
            "def set_allowed_dates",
            'state="normal" if selectable else "disabled"',
            "if selected and selectable:",
            "CALENDAR_SELECTABLE_FG = WORKBENCH_SUCCESS",
            "CALENDAR_SELECTED_BG = WORKBENCH_WARNING",
            "CALENDAR_DISABLED_FG = \"#596574\"",
            "CALENDAR_TODAY_BG = \"#10283a\"",
            "highlightthickness=border_width",
        )),
    )
    pending_service_source = (Path(__file__).resolve().parents[2] / "services" / "trading" / "pending_entry_service.py").read_text(encoding="utf-8")
    constraint_source = (Path(__file__).resolve().parents[2] / "services" / "trading" / "order_form_constraints.py").read_text(encoding="utf-8")
    check(
        "pending_order_submit_revalidates_calendar_date_and_legal_tick_without_fill_ohlc_band",
        True,
        all(token in pending_service_source for token in ("validate_pending_order_trade_date", "validate_pending_order_limit_price"))
        and 'A buy limit can legitimately sit outside that day\'s realized Low/High.' in constraint_source
        and '不符合台股合法跳動單位' in constraint_source,
    )
    check(
        "pending_fill_submit_hard_rejects_fill_date_not_after_order_date",
        True,
        "validate_pending_fill_terms(entry" in pending_service_source,
    )

    from services.trading.order_form_constraints import (
        ORDER_FORM_DATE_KIND_FILL as _ORDER_FORM_DATE_KIND_FILL,
        ORDER_FORM_DATE_KIND_PENDING as _ORDER_FORM_DATE_KIND_PENDING,
        build_trading_actual_fill_form_constraints as _build_actual_fill_constraints,
        build_trading_pending_order_form_constraints as _build_order_form_constraints,
        list_trading_pending_order_dates as _list_pending_order_dates,
        validate_pending_order_limit_price as _validate_pending_order_limit_price,
        validate_pending_order_trade_date as _validate_pending_order_trade_date,
    )

    class _SyntheticOrderFormMarketView:
        def read_dataset_frame(self, dataset, columns=None, data_id=None, start_date=None, end_date=None):
            if dataset == "TaiwanStockTradingDate":
                frame = pd.DataFrame({"date": [
                    "2026-09-10", "2026-09-11", "2026-09-12", "2026-09-14", "2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18"
                ]})
            elif dataset == "TaiwanStockPrice":
                frame = pd.DataFrame([
                    {"date": "2026-09-11", "stock_id": "2330", "close": 96.0, "min": 95.0, "max": 97.0, "Trading_Volume": 1000},
                    {"date": "2026-09-12", "stock_id": "2330", "close": 98.0, "min": 97.0, "max": 99.0, "Trading_Volume": 1000},
                    {"date": "2026-09-14", "stock_id": "2330", "close": 98.0, "min": 97.0, "max": 99.0, "Trading_Volume": 0},
                    {"date": "2026-09-15", "stock_id": "2330", "close": 99.0, "min": 97.0, "max": 100.0, "Trading_Volume": 1000},
                    {"date": "2026-09-16", "stock_id": "2330", "close": 101.0, "min": 99.0, "max": 102.0, "Trading_Volume": 1000},
                    {"date": "2026-09-17", "stock_id": "2330", "close": 100.0, "min": 98.0, "max": 101.0, "Trading_Volume": 1000},
                    {"date": "2026-09-18", "stock_id": "2330", "close": 103.0, "min": 101.0, "max": 104.0, "Trading_Volume": 1000},
                    {"date": "2026-09-17", "stock_id": "2836", "close": 12.50, "min": 12.25, "max": 12.60, "Trading_Volume": 1000},
                ])
            else:
                raise AssertionError(dataset)
            if data_id is not None and "stock_id" in frame.columns:
                frame = frame.loc[frame["stock_id"] == str(data_id)]
            if start_date is not None and "date" in frame.columns:
                frame = frame.loc[frame["date"] >= str(start_date)]
            if end_date is not None and "date" in frame.columns:
                frame = frame.loc[frame["date"] <= str(end_date)]
            return frame.reindex(columns=list(columns)) if columns is not None else frame.copy()

    with tempfile.TemporaryDirectory(prefix="order_form_evidence_") as _order_fixture_dir:
        _order_fixture_root = Path(_order_fixture_dir)
        from .trading_premarket_fixtures import publish_trading_premarket_fixture
        publish_trading_premarket_fixture(_order_fixture_root, tickers=["2330", "2836"], effective_from="2026-09-10")
        _order_view = _SyntheticOrderFormMarketView()
        _pending_dates = _list_pending_order_dates(
            _order_fixture_root, ticker="2330", latest_finalized_date="2026-09-17", market_view=_order_view
        )
        check(
            "pending_order_calendar_uses_premarket_evidence_including_zero_volume_but_excludes_future",
            ["2026-09-11", "2026-09-12", "2026-09-14", "2026-09-15", "2026-09-16", "2026-09-17"],
            list(_pending_dates),
        )
        _order_constraints = _build_order_form_constraints(
            _order_fixture_root, ticker="2330", information_date="2026-09-17", latest_finalized_date="2026-09-17",
            selected_date="2026-09-12", include_fill_dates=False, market_view=_order_view,
        )
        check("pending_order_calendar_prefers_latest_finalized_eligible_date", "2026-09-17", _order_constraints["preferred_order_date"])
        check("pending_order_calendar_selected_historical_saturday_is_order_context", _ORDER_FORM_DATE_KIND_PENDING, _order_constraints["selected_date_kind"])
        check("pending_order_does_not_build_fill_price_options_from_order_date_ohlc", [], list(_order_constraints["price_options"]))
        check("pending_order_does_not_expose_fill_price_band", [None, None], [_order_constraints["price_min"], _order_constraints["price_max"]])
        _fill_constraints = _build_order_form_constraints(
            _order_fixture_root, ticker="2330", information_date="2026-09-17", latest_finalized_date="2026-09-17",
            selected_date="2026-09-15", include_fill_dates=True, pending_order_date="2026-09-12",
            pending_limit_price=99.0, market_view=_order_view,
        )
        check("pending_fill_calendar_requires_date_strictly_after_order_date", True, all(value > "2026-09-12" for value in _fill_constraints["fill_dates"]))
        check("pending_fill_calendar_excludes_zero_volume_date", False, "2026-09-14" in set(_fill_constraints["fill_dates"]))
        check("pending_fill_calendar_caps_at_latest_finalized_date", False, "2026-09-18" in set(_fill_constraints["fill_dates"]))
        check("pending_fill_calendar_selected_later_market_date_is_fill_context", _ORDER_FORM_DATE_KIND_FILL, _fill_constraints["selected_date_kind"])
        check(
            "pending_fill_price_options_intersect_selected_day_ohlc_ticks_with_original_limit",
            True,
            bool(_fill_constraints["price_options"])
            and max(float(value) for value in _fill_constraints["price_options"]) <= 99.0
            and min(float(value) for value in _fill_constraints["price_options"]) >= 97.0,
        )
        _direct_fill_constraints = _build_actual_fill_constraints(
            _order_fixture_root, ticker="2330", selected_date="2026-09-17", latest_finalized_date="2026-09-17",
            market_view=_order_view,
        )
        check("direct_fill_calendar_never_exceeds_latest_finalized_date", False, "2026-09-18" in set(_direct_fill_constraints["allowed_dates"]))
        check("direct_fill_price_options_follow_selected_date_market_range", [98.0, 101.0], [float(_direct_fill_constraints["price_options"][0]), float(_direct_fill_constraints["price_options"][-1])])
        _inventory_sell_constraints = _build_actual_fill_constraints(
            _order_fixture_root, ticker="2330", latest_finalized_date="2026-09-18",
            earliest_exclusive_date="2026-09-16", market_view=_order_view,
        )
        check(
            "inventory_sell_fill_calendar_is_strictly_after_inventory_entry_date",
            ["2026-09-17", "2026-09-18"],
            list(_inventory_sell_constraints["allowed_dates"]),
        )
        check(
            "inventory_sell_fill_calendar_prefers_latest_legal_date",
            "2026-09-18",
            _inventory_sell_constraints["preferred_fill_date"],
        )
        check(
            "inventory_sell_preferred_date_price_options_follow_that_day_market_range",
            [101.0, 104.0],
            [
                float(_inventory_sell_constraints["price_options"][0]),
                float(_inventory_sell_constraints["price_options"][-1]),
            ],
        )

        _invalid_order_date_rejected = False
        try:
            _validate_pending_order_trade_date(
                _order_fixture_root, ticker="2330", latest_finalized_date="2026-09-17",
                planned_trade_date="2026-09-18", market_view=_order_view,
            )
        except ValueError:
            _invalid_order_date_rejected = True
        check("pending_order_service_rejects_date_after_latest_finalized", True, _invalid_order_date_rejected)
        _zero_volume_order_date_rejected = False
        try:
            _validate_pending_order_trade_date(
                _order_fixture_root, ticker="2330", latest_finalized_date="2026-09-17",
                planned_trade_date="2026-09-14", market_view=_order_view,
            )
        except ValueError:
            _zero_volume_order_date_rejected = True
        check("pending_order_service_does_not_use_later_zero_volume_to_reject_order", False, _zero_volume_order_date_rejected)
        _off_tick_rejected = False
        try:
            _validate_pending_order_limit_price(
                _order_fixture_root, ticker="2330", planned_trade_date="2026-09-12", latest_finalized_date="2026-09-17",
                limit_price=98.03, market_view=_order_view,
            )
        except ValueError:
            _off_tick_rejected = True
        check("pending_order_service_rejects_off_tick_price_even_if_ui_is_bypassed", True, _off_tick_rejected)
        _outside_fill_band_limit_accepted = False
        try:
            _accepted_limit = _validate_pending_order_limit_price(
                _order_fixture_root, ticker="2330", planned_trade_date="2026-09-12", latest_finalized_date="2026-09-17",
                limit_price=99.5, market_view=_order_view,
            )
            _outside_fill_band_limit_accepted = abs(float(_accepted_limit) - 99.5) < 1e-9
        except ValueError:
            _outside_fill_band_limit_accepted = False
        check(
            "pending_order_service_accepts_legal_tick_buy_limit_outside_selected_day_realized_high",
            True,
            _outside_fill_band_limit_accepted,
        )
        _reported_scanner_limit_accepted = False
        try:
            _accepted_scanner_limit = _validate_pending_order_limit_price(
                _order_fixture_root, ticker="2836", planned_trade_date="2026-09-17", latest_finalized_date="2026-09-17",
                limit_price=13.05, market_view=_order_view,
            )
            _reported_scanner_limit_accepted = abs(float(_accepted_scanner_limit) - 13.05) < 1e-9
        except ValueError:
            _reported_scanner_limit_accepted = False
        check(
            "pending_order_regression_scanner_buy_limit_13_05_is_not_fill_checked_against_12_25_12_60",
            True,
            _reported_scanner_limit_accepted,
        )

    paged_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "paged_table.py").read_text(encoding="utf-8")
    selection_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "selection_behavior.py").read_text(encoding="utf-8")
    data_ops_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "data_ops_panel.py").read_text(encoding="utf-8")
    check("workbench_tables_share_sort_toggle_page_and_stock_open_contract", True, all(text in paged_source for text in ("page_size", "上一頁", "下一頁", "_header_click", "_row_click", "_open_stock")) and "ttk.Scrollbar" not in paged_source)
    check(
        "workbench_row_selection_toggle_has_single_shared_semantic_owner",
        True,
        "def toggled_row_selection" in selection_source
        and "toggled_row_selection(self._selected_id, row_id)" in paged_source
        and "handle_treeview_toggle_click" in panel_source,
    )
    check(
        "workbench_selection_driven_forms_support_second_click_deselect",
        True,
        all(token in panel_source for token in (
            "handle_treeview_toggle_click(",
            "on_clear=self._clear_position_form",
            "已取消掛單選取；目前為新增掛單模式。",
            "bind_treeview_toggle_selection(self._order_tree)",
            "bind_treeview_toggle_selection(self._protection_tree)",
            "bind_treeview_toggle_selection(self._indicator_tree)",
        ))
        and "bind_treeview_toggle_selection(" in data_ops_source,
    )
    check(
        "workbench_shared_pending_form_selection_sources_are_mutually_exclusive",
        True,
        "clear_treeview_selection(self._pending_tree)" in panel_source
        and "self._candidate_tree.clear_selection(notify=False)" in panel_source,
    )
    from services.workbench_ui.selection_behavior import toggled_row_selection as _toggled_row_selection
    check("workbench_selection_toggle_second_click_clears", None, _toggled_row_selection("row-1", "row-1"))
    check("workbench_selection_toggle_different_click_selects_new_row", "row-2", _toggled_row_selection("row-1", "row-2"))
    check("workbench_paged_table_supports_runtime_dynamic_columns", True, "def set_columns(" in paged_source)
    check("workbench_scanner_dynamic_columns_are_descriptor_driven_not_selector_named", True, "candidate_display_metrics" in panel_source and "_candidate_metric_formatter" in panel_source and "if selector ==" not in panel_source)
    scanner_columns_block = panel_source.split("def _candidate_static_columns_after_dynamic", 1)[1].split("@staticmethod", 1)[0]
    check("workbench_scanner_pool_shows_market_price_before_buy_limit", True, 'TableColumn("market_price", "市價"' in scanner_columns_block and scanner_columns_block.index('TableColumn("market_price", "市價"') < scanner_columns_block.index('TableColumn("limit_price", "買入限價"'))
    check("workbench_scanner_pool_places_signal_date_and_freshness_before_market_price", True, all(token in scanner_columns_block for token in ('TableColumn("signal_date", "買訊日"', 'TableColumn("signal_age_days", "新鮮度"', 'TableColumn("market_price", "市價"')) and scanner_columns_block.index('TableColumn("signal_date", "買訊日"') < scanner_columns_block.index('TableColumn("signal_age_days", "新鮮度"') < scanner_columns_block.index('TableColumn("market_price", "市價"'))
    from services.workbench_ui.trading_account_panel import _candidate_signal_age_days, _candidate_signal_date_text
    check("workbench_scanner_pool_signal_freshness_same_day_is_zero", 0, _candidate_signal_age_days("2026-09-15", "2026-09-15"))
    check("workbench_scanner_pool_signal_freshness_uses_calendar_day_distance", 3, _candidate_signal_age_days("2026-09-12", "2026-09-15"))
    check("workbench_scanner_pool_signal_freshness_rejects_future_signal_date", None, _candidate_signal_age_days("2026-09-16", "2026-09-15"))
    check("workbench_scanner_pool_signal_date_formats_canonically", "2026-09-12", _candidate_signal_date_text("2026-09-12 00:00:00"))
    from services.scanner.stock_processor import build_extended_scanner_row_from_plan, build_history_qualified_row_from_stats
    synthetic_stats = {
        "is_candidate": True, "expected_value": 0.25, "win_rate": 50.0, "trade_count": 12,
        "asset_growth": 8.0, "close_last": 100.0, "hasOpenPositionAtEnd": False,
        "current_position": 0, "is_setup_today": True, "buy_limit": 101.0, "entry_atr": 2.0,
        "stop_loss": 95.0, "extended_candidate_today": None, "extended_candidate_tbd_today": None,
    }
    fresh_row = build_history_qualified_row_from_stats(
        ticker="2330", stats=synthetic_stats, params=base_params, sanitize_stats={}, trade_date="2026-09-15"
    )
    check("scanner_new_signal_row_persists_same_day_signal_date", "2026-09-15", fresh_row.get("signal_date"))
    extended_plan = {
        "limit_price": 101.0, "init_sl": 95.0, "init_trail": 96.0, "target_price": 110.0,
        "entry_atr": 2.0, "orig_limit": 101.0, "orig_atr": 2.0, "max_qty": 1000,
        "signal_date": "2026-09-12", "entry_source": "extended",
    }
    extended_row = build_extended_scanner_row_from_plan(
        ticker="2330", stats=synthetic_stats, params=base_params, trade_date="2026-09-15",
        candidate_plan=extended_plan, orderable_today=True, label_prefix="延續", kind_if_orderable="extended",
    )
    check("scanner_extended_row_preserves_original_signal_date", "2026-09-12", extended_row.get("signal_date"))
    check("workbench_scanner_pool_market_price_uses_candidate_prev_close", True, '"market_price": row.get("prev_close")' in panel_source)
    check("workbench_scanner_pool_hides_median_sort_evidence_column", False, any(row.get("key") == "ensemble_median_sort_value" for row in ensemble_metrics))
    check("workbench_accounting_tables_page_at_twelve_without_inner_scrollbars", True, accounting_source.count("page_size=12") >= 5 and accounting_source.count("ttk.Scrollbar(") == 1 and 'self._page_scrollbar = ttk.Scrollbar' in accounting_source)
    check("workbench_trading_scanner_pages_at_twelve_without_inner_scrollbar", True, "page_size=12" in panel_source and panel_source.count("ttk.Scrollbar(") == 1 and "self._page_scrollbar = ttk.Scrollbar" in panel_source)
    check("workbench_buy_success_stays_in_trading_center_with_refreshed_holdings", True, "持股區已同步重新整理" in panel_source and '_open_accounting_center' not in panel_source.split("def _record_simple_trade", 1)[1].split("def _position_form_values", 1)[0])
    buy_entry_body = panel_source.split("def _record_simple_trade", 1)[1].split("def _position_form_values", 1)[0]
    check("workbench_buy_success_refreshes_trading_center_before_navigation", True, 'refresh_state=True' in buy_entry_body and 'refresh_state=False' not in buy_entry_body)
    state_sync_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "state_sync.py").read_text(encoding="utf-8")
    check("workbench_root_exposes_semantic_state_change_bus", True, '_notify_workbench_state_changed = self.notify_workbench_state_changed' in workbench_source and 'def notify_workbench_state_changed' in workbench_source and 'panel_depends_on_state_domains' in workbench_source)
    check("workbench_accounting_mutations_publish_account_domains_through_shared_bus", True, "def _refresh_after_account_mutation" in accounting_source and accounting_source.count("self._refresh_after_account_mutation()") >= 7 and '_notify_workbench_state_changed' in accounting_source and 'ACCOUNT_MUTATION_DOMAINS' in accounting_source)
    check("workbench_state_sync_contract_declares_pending_account_scanner_domains", True, all(token in state_sync_source for token in ("STATE_PENDING_ENTRIES", "STATE_RESOURCE_RESERVATION", "STATE_SCANNER_ELIGIBILITY", "PENDING_FILL_MUTATION_DOMAINS")))
    check("workbench_primary_ui_does_not_mount_broker_oms_notebook", False, "advanced_notebook.grid(" in panel_source or "advanced_notebook.pack(" in panel_source)
    check("workbench_performance_colour_is_cell_scoped", True, "performance=True" in accounting_source and "column.performance" in paged_source and 'tag_configure("gain"' not in accounting_source)
    check("workbench_account_dashboard_uses_requested_five_cards_and_fixed_bottom_refresh", True, 'text="帳戶儀表板"' in accounting_source and all(label in accounting_source for label in ('("revision", "revision")', '("市價日", "market_date")', '("股票淨值", "liquidation")', '("現金餘額", "cash")', '("帳戶淨值", "equity")')) and '("持股市值", "market")' not in accounting_source and '("可清算淨值", "liquidation")' not in accounting_source and 'footer_line = ttk.Frame' in accounting_source and 'text="全狀態刷新"' in accounting_source and 'pack(side="right"' in accounting_source)
    check("workbench_account_inventory_shows_actual_price_date_and_warns_on_carry_forward", True, 'TableColumn("current_price_date", "市價日"' in accounting_source and 'valuation_prices_exact_target' in accounting_source and '市價含前期資料' in accounting_source)
    check("workbench_data_center_market_generation_changes_publish_market_data_domain", True, 'STATE_MARKET_DATA' in data_ops_source and '_canonical_market_state_identity' in data_ops_source and '_notify_market_data_generation_changed' in data_ops_source and 'source_panel_id="market_data_ops"' in data_ops_source)
    check("workbench_data_center_first_snapshot_is_baseline_not_unconditional_reload", True, 'self._market_state_identity_observed\n            and new_identity != self._market_state_identity' in data_ops_source)
    check("workbench_data_center_mutating_actions_capture_pre_generation_identity", True, 'if action in {"reconcile", "due", "full"}:' in data_ops_source and 'load_market_data_ops_generation_identity' in data_ops_source and '_workbench_pre_market_state_identity' in data_ops_source)
    check("workbench_data_center_generation_identity_excludes_probe_display_state", True, 'snapshot.get("trading_consumer_state_fingerprint")' in data_ops_source and 'snapshot.get("dataset_state_fingerprint")' in data_ops_source and 'snapshot.get("update_target_date")' not in data_ops_source.split('def _canonical_market_state_identity', 1)[1].split('def _notify_market_data_generation_changed', 1)[0])
    check("workbench_account_dashboard_amount_cards_use_tw_gain_loss_flat_colors", True, 'elif float(value) > 0.0:' in accounting_source and 'color = WORKBENCH_ERROR' in accounting_source and 'color = WORKBENCH_SUCCESS' in accounting_source and 'color = WORKBENCH_TEXT' in accounting_source)
    check("workbench_account_performance_labels_empirical_r_semantics", True, '"實績 EV(R)"' in accounting_source and '"實績賺賠比"' in accounting_source)
    account_dashboard_source = (Path(__file__).resolve().parents[2] / "services" / "trading" / "account_dashboard.py").read_text(encoding="utf-8")
    _performance_ui_source = accounting_source.split('perf = ttk.LabelFrame(content, text="績效統計"', 1)[1].split('# Fixed bottom status line', 1)[0]
    check(
        "workbench_performance_is_account_wide_unsortable_net_value_schema",
        True,
        all(text in _performance_ui_source for text in ("股票檔數", 'TableColumn("value", "淨值"', 'TableColumn("cost", "成本"', 'TableColumn("pnl", "損益"', "sortable=False"))
        and 'TableColumn("source", "來源"' not in _performance_ui_source
        and all(label in account_dashboard_source for label in ('"庫存股"', '"平倉股"', '"加總"'))
        and 'for source in (TRADING_SOURCE_FAMILY_STRATEGY, TRADING_SOURCE_FAMILY_CUSTOM):' not in account_dashboard_source,
    )
    check(
        "workbench_accounting_transaction_tables_put_canonical_source_first_and_performance_does_not",
        True,
        accounting_source.count('columns=(\n                TableColumn("source", "來源"') >= 4
        and accounting_source.count('trading_source_display_label(source=v)') >= 4
        and 'TableColumn("source", "來源"' not in _performance_ui_source,
    )
    check("workbench_page_mousewheel_binds_static_dynamic_and_full_accounting_panel", True, "def _bind_page_mousewheel" in accounting_source and "self._bind_page_mousewheel(self)" in accounting_source and "on_mousewheel=self._on_mousewheel" in accounting_source and "self._bind_mousewheel(cell)" in paged_source and "self._bind_pointer_callbacks(cell)" in paged_source)
    from services.workbench_ui.stock_names import build_workbench_stock_name_map
    inspector_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "single_stock_inspector.py").read_text(encoding="utf-8")
    portfolio_inspector_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "portfolio_backtest_inspector.py").read_text(encoding="utf-8")
    _stock_name_map = build_workbench_stock_name_map(pd.DataFrame([
        {"date": "2026-01-01", "stock_id": "2330", "stock_name": "舊名稱"},
        {"date": "2026-09-01", "stock_id": "2330", "stock_name": "台積電"},
        {"date": "2026-09-01", "stock_id": "0050", "stock_name": "元大台灣50"},
    ]))
    check("workbench_stock_name_ssot_uses_latest_finmind_taiwan_stock_info_name", {"0050": "元大台灣50", "2330": "台積電"}, _stock_name_map)
    check("workbench_stock_name_ssot_has_no_legacy_mops_isin_fetcher", True, "MOPS" not in inspector_source and "ISIN" not in inspector_source and "reduced_stock_company_names_cache" not in inspector_source)
    check("workbench_all_primary_stock_tables_put_name_next_to_ticker", True, all(token in panel_source for token in ('"ticker", "stock_name"', 'TableColumn("stock_name", "名稱"')) and accounting_source.count('TableColumn("ticker", "股票", 8),\n                TableColumn("stock_name", "名稱", 12),') >= 4 and 'scanner_columns = ("rank", "ticker", "stock_name"' in inspector_source)
    check("workbench_buy_sell_and_backtest_inputs_show_official_name_beside_ticker", True, all(token in panel_source for token in ("_pending_order_stock_name_var", "_trade_stock_name_var")) and "_sell_stock_name_var" in accounting_source and "_ticker_name_var" in inspector_source)
    check("workbench_stock_dropdowns_include_official_name_and_source", True, "format_workbench_stock_label(WORKBENCH_PROJECT_ROOT, ticker, source_label=source_label)" in inspector_source and "format_workbench_stock_label(WORKBENCH_PROJECT_ROOT, ticker, source_label=TRADING_SOURCE_STRATEGY_LABEL)" in portfolio_inspector_source)

    from services.workbench_ui.accounting_center_panel import AccountingCenterPanel
    accounting_scroll_calls = []
    accounting_scroll_panel = SimpleNamespace(_canvas=SimpleNamespace(yview_scroll=lambda units, mode: accounting_scroll_calls.append((units, mode))))
    accounting_scroll_result = AccountingCenterPanel._on_mousewheel(
        accounting_scroll_panel,
        SimpleNamespace(num="??", delta=-120),
    )
    check("workbench_accounting_mousewheel_accepts_native_windows_placeholder_num", [(1, "units")], accounting_scroll_calls)
    check("workbench_accounting_mousewheel_consumes_handled_event", "break", accounting_scroll_result)
    class _AliveRefreshThread:
        @staticmethod
        def is_alive():
            return True
    accounting_refresh_panel = SimpleNamespace(
        _refresh_runner=SimpleNamespace(busy=True),
        _refresh_pending=False,
        _refresh_status_var=SimpleNamespace(set=lambda _value: None),
        _ensure_stock_name_warm=lambda: None,
    )
    AccountingCenterPanel.refresh(accounting_refresh_panel)
    check("workbench_accounting_refresh_marks_followup_pending_when_worker_is_alive", True, accounting_refresh_panel._refresh_pending)
    check("workbench_accounting_refresh_coalesces_mutation_followup_instead_of_dropping_it", True, "self._refresh_pending = True" in accounting_source and "if self._refresh_pending:" in accounting_source and "self.after_idle(self.refresh)" in accounting_source)

    from services.workbench_ui.state_sync import ACCOUNT_MUTATION_DOMAINS, PENDING_MUTATION_DOMAINS
    mutation_refresh_events = []
    AccountingCenterPanel._refresh_after_account_mutation(SimpleNamespace(
        refresh=lambda: mutation_refresh_events.append("accounting"),
        _notify_workbench_state_changed=lambda: mutation_refresh_events.append("fanout") or True,
    ))
    check("workbench_account_mutation_refreshes_source_then_fans_out_semantic_event", ["accounting", "fanout"], mutation_refresh_events)

    root_notify_events = []
    StockToolsWorkbench.notify_workbench_state_changed(SimpleNamespace(
        _panel_instances={
            "trading_account": SimpleNamespace(refresh_for_state_domains=lambda domains: root_notify_events.append(("trading", frozenset(domains)))),
            "accounting_center": SimpleNamespace(refresh_for_state_domains=lambda domains: root_notify_events.append(("accounting", frozenset(domains)))),
            "single_stock_backtest_inspector": SimpleNamespace(refresh_for_state_domains=lambda domains: root_notify_events.append(("inspector", frozenset(domains)))),
        }
    ), ACCOUNT_MUTATION_DOMAINS, source_panel_id="accounting_center")
    check("workbench_semantic_state_bus_refreshes_all_other_dependent_mounted_views", ["trading", "inspector"], [row[0] for row in root_notify_events])
    check("workbench_semantic_state_bus_carries_account_domains", True, all(row[1] == ACCOUNT_MUTATION_DOMAINS for row in root_notify_events))

    busy_external_refresh_panel = SimpleNamespace(
        _initial_state_thread=SimpleNamespace(is_alive=lambda: True),
        _command_thread=None,
        _external_state_refresh_pending_domains=set(),
    )
    busy_refresh_started = TradingAccountPanel.refresh_for_state_domains(busy_external_refresh_panel, PENDING_MUTATION_DOMAINS)
    check("workbench_external_state_refresh_coalesces_domains_while_trading_center_busy", [False, PENDING_MUTATION_DOMAINS], [busy_refresh_started, frozenset(busy_external_refresh_panel._external_state_refresh_pending_domains)])

    external_refresh_calls = []
    idle_external_refresh_panel = SimpleNamespace(
        _initial_state_thread=None,
        _command_thread=None,
        _external_state_refresh_pending_domains=set(PENDING_MUTATION_DOMAINS),
        _submit_trading_command=lambda label, worker, refresh_state: external_refresh_calls.append((label, refresh_state)) or True,
    )
    idle_refresh_started = TradingAccountPanel.refresh_for_state_domains(idle_external_refresh_panel, PENDING_MUTATION_DOMAINS)
    check("workbench_external_state_refresh_reloads_one_canonical_trading_bundle", [True, 0, [("同步狀態變更", True)]], [idle_refresh_started, len(idle_external_refresh_panel._external_state_refresh_pending_domains), external_refresh_calls])
    check("workbench_account_mutations_resolve_latest_revision_inside_lock", True, "expected_account_revision=None" in panel_source and "expected_revision=None" in accounting_source)
    check("workbench_centers_use_fixed_contextual_footer_status_bars", True, "self._footer_bar.grid(row=2" in accounting_source and "操作提示｜" in accounting_source and "_bind_footer_hint(sell_entry" in accounting_source and "先在券商完成賣出，再登錄實際股數" in accounting_source and "self._footer_bar.grid(row=2" in panel_source and "操作提示｜" in panel_source)
    check(
        "workbench_trading_and_account_dashboards_are_fixed_above_scroll_canvas",
        True,
        'operations_box = ttk.LabelFrame(self, text="Trading 儀表板"' in panel_source
        and 'operations_box.grid(row=0, column=0, columnspan=2' in panel_source
        and 'self._page_canvas.grid(row=1, column=0' in panel_source
        and 'dashboard = ttk.LabelFrame(self, text="帳戶儀表板"' in accounting_source
        and 'dashboard.grid(row=0, column=0, columnspan=2' in accounting_source
        and 'self._canvas.grid(row=1, column=0' in accounting_source,
    )
    check("workbench_primary_ui_has_single_fixed_bottom_right_refresh_per_center", True, panel_source.count('text="全狀態刷新"') == 1 and 'footer_line = ttk.Frame' in panel_source and 'text="全狀態刷新", command=self._refresh_all_trading_state' in panel_source and 'pack(side="right"' in panel_source and accounting_source.count('text="全狀態刷新"') == 1 and 'footer_line = ttk.Frame' in accounting_source and 'text="全狀態刷新", command=self.refresh' in accounting_source)
    overview_schema = panel_source.split('operations_box = ttk.LabelFrame(self, text="Trading 儀表板"', 1)[1].split('workflow_box = ttk.LabelFrame(content, text="每日 Trading 流程"', 1)[0]
    workflow_schema = panel_source.split('workflow_box = ttk.LabelFrame(content, text="每日 Trading 流程"', 1)[1].split('header = ttk.LabelFrame(content, text="Trading 帳戶"', 1)[0]
    check("workbench_overview_removes_account_card_and_consolidates_strategy_params", True, '帳戶"' not in overview_schema and '策略 / Params' in overview_schema and 'member' not in overview_schema.lower() and 'agree' not in overview_schema.lower())
    check("workbench_overview_exposes_requested_funnel_and_resource_cards", True, all(label in overview_schema for label in ("總股數", "符合快篩數", "Scanner 候選數", "可操作檔位", "可操作資金")) and "同步狀態" not in overview_schema and "剩餘資源" not in overview_schema)
    check("workbench_overview_count_cards_show_date_only_with_freshness_color", True, 'latest_data_date,' in panel_source and 'scanner_date,' in panel_source and 'detail_tone=latest_date_tone' in panel_source and 'detail_tone=candidate_date_tone' in panel_source and '_overview_detail_labels' in panel_source)
    check("workbench_overview_limits_dynamic_status_to_one_single_line_row", True, '_operations_next_label.grid(' in overview_schema and '_operations_detail_label' not in overview_schema and '_operations_detail_var' not in panel_source and overview_schema.count('max_lines=1') == 1 and '_live_audit_label' not in overview_schema)
    check("workbench_daily_workflow_does_not_repeat_status_rows", True, '_workflow_status_label' not in workflow_schema and '_param_mode_detail_label' not in workflow_schema)
    check("workbench_dynamic_status_stays_out_of_footer", True, '_show_footer_hint(self._operations_next_var.get())' not in panel_source and '_dashboard_detail_label.pack(' not in panel_source)
    scanner_schema = panel_source.split('candidate_box = ttk.LabelFrame(content, text="侯選區"', 1)[1].split('trade_box = ttk.LabelFrame(content, text="買入成交登錄"', 1)[0]
    candidate_static_schema = panel_source.split('def _candidate_static_columns_after_dynamic', 1)[1].split('def _candidate_metric_formatter', 1)[0]
    check("workbench_scanner_pool_uses_take_profit_reference_qty_cost_without_summary", True, 'TableColumn("target_price", "停利線"' in candidate_static_schema and 'TableColumn("proj_qty", "參考股數"' in candidate_static_schema and 'TableColumn("proj_cost", "參考投入"' in candidate_static_schema and 'Scanner 摘要' not in scanner_schema and candidate_static_schema.index('"停利線"') < candidate_static_schema.index('"參考股數"') < candidate_static_schema.index('"參考投入"'))
    check("workbench_buy_details_follow_inventory_selection", True, "def _apply_inventory_filter" in accounting_source and "if row:" in accounting_source.split("def _apply_inventory_filter", 1)[1].split("def _parse_cash", 1)[0] and "list(self._all_buy_rows)" in accounting_source)
    inspector_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "single_stock_inspector.py").read_text(encoding="utf-8")
    check("workbench_single_stock_supports_research_trading_switch", True, all(text in inspector_source for text in ("檢視模式", 'values=("Research", "Trading")', "run_trading_candidate_scan", "load_trading_v2_sanitized_ohlcv_frame")))
    portfolio_inspector_source = (Path(__file__).resolve().parents[2] / "services" / "workbench_ui" / "portfolio_backtest_inspector.py").read_text(encoding="utf-8")
    check("workbench_backtest_stock_dropdowns_show_ticker_official_name_and_source", True, 'display_label = f"{ticker} | {name} | {TRADING_SOURCE_CUSTOM_LABEL}"' in inspector_source and 'format_workbench_stock_label(WORKBENCH_PROJECT_ROOT, ticker, source_label=source_label)' in inspector_source and 'format_workbench_stock_label(WORKBENCH_PROJECT_ROOT, ticker, source_label=TRADING_SOURCE_STRATEGY_LABEL)' in portfolio_inspector_source)
    check("workbench_sell_signal_hides_raw_stop_exit_label", True, 'sell_signal = "賣出訊號" if row.get("sell_signal") else "-"' in panel_source and 'trading_status += "｜賣出訊號"' in inspector_source and 'SELL訊號:' not in inspector_source)
    gui_payload_body = inspector_source.split("def _build_gui_chart_payload", 1)[1].split("def ", 1)[0]
    check("workbench_single_stock_trading_hides_backtest_forced_close_visual_only", True, 'self._runtime_domain_key() == "trading"' in gui_payload_body and 'hidden.add("強制結算")' in gui_payload_body and 'chart_payload["hidden_trace_names"]' in gui_payload_body)
    check(
        "workbench_single_stock_exposes_candidate_pending_holding_dropdowns",
        True,
        all(text in inspector_source for text in (
            "候選股",
            "掛單股",
            "持有股",
            "Scanner Pool",
            "get_trading_pending_entry_read_model",
            "get_trading_account_read_model",
            '("runtime", "identity", "candidate", "pending", "holdings", "volume")',
        )),
    )
    selected_sidebar_body = inspector_source.split("def _update_selected_value_sidebar", 1)[1].split("def ", 1)[0]
    check(
        "workbench_single_stock_trading_status_is_last_transaction_info_line",
        True,
        'capital_lines.append(trading_status)' in selected_sidebar_body
        and selected_sidebar_body.index('capital_lines.append(trading_status)')
        > selected_sidebar_body.index('self._format_sidebar_qty_value("持有股數", held_qty)')
        and '交易狀態:' in selected_sidebar_body
        and 'Trading狀態:' not in selected_sidebar_body,
    )
    open_ticker_body = inspector_source.split("def open_ticker", 1)[1].split("def ", 1)[0]
    check("workbench_single_stock_cross_panel_navigation_does_not_sync_refresh_auxiliary_lists", False, "_refresh_holdings_options()" in open_ticker_body or "_load_current_trading_candidate_pool()" in open_ticker_body)
    candidate_post_body = inspector_source.split("def _refresh_candidate_options_on_open", 1)[1].split("def ", 1)[0]
    check("workbench_single_stock_candidate_dropdown_lazy_loads_trading_pool", True, "postcommand=self._refresh_candidate_options_on_open" in inspector_source and "sync_ticker=False" in inspector_source)
    check("workbench_single_stock_candidate_dropdown_never_sync_loads_current_snapshot_on_post", False, "_load_current_trading_candidate_pool(" in candidate_post_body)
    check("workbench_single_stock_candidate_dropdown_prefetches_current_pool_in_background", True, "_request_trading_candidate_pool_refresh()" in candidate_post_body and "threading.Thread(" in inspector_source and 'name="workbench-trading-candidate-pool"' in inspector_source)
    check(
        "workbench_single_stock_candidate_pool_reads_account_aware_persisted_snapshot_without_recalculation",
        True,
        "load_trading_candidate_snapshot_for_account(" in inspector_source
        and "require_current=False" in inspector_source
        and "never triggers candidate recalculation" in inspector_source,
    )
    check("workbench_single_stock_combobox_popup_geometry_is_screen_limited", True, "_configure_combobox_popup_geometry" in inspector_source and "resolve_workbench_combobox_popup_rows" in workbench_source and "_fit_posted_combobox_popdown" in workbench_source and 'ttk::combobox::PopdownWindow' in workbench_source)
    check("workbench_single_stock_controls_reflow_with_available_width", True, "_apply_single_stock_controls_layout" in inspector_source and "resolve_single_stock_controls_rows" in inspector_source and "for row_index, row_keys in enumerate(rows)" in inspector_source)
    check(
        "workbench_combobox_popup_rows_shrink_to_available_screen_space",
        5,
        resolve_workbench_combobox_popup_rows(
            value_count=100, screen_height=300, widget_root_y=140, widget_height=20, row_height_px=24
        ),
    )
    check(
        "workbench_combobox_popup_rows_do_not_expand_short_lists",
        3,
        resolve_workbench_combobox_popup_rows(
            value_count=3, screen_height=1080, widget_root_y=80, widget_height=24, row_height_px=24
        ),
    )
    right_edge_geometry = resolve_workbench_combobox_popdown_geometry(
        widget_x=1700, widget_y=100, widget_width=180, widget_height=28,
        popup_width=520, popup_height=400, screen_x=0, screen_y=0,
        screen_width=1920, screen_height=1080,
    )
    check("workbench_combobox_popdown_repositions_inside_right_screen_edge", True, right_edge_geometry["x"] + right_edge_geometry["width"] <= 1920 - 18)
    bottom_edge_geometry = resolve_workbench_combobox_popdown_geometry(
        widget_x=200, widget_y=980, widget_width=180, widget_height=28,
        popup_width=320, popup_height=420, screen_x=0, screen_y=0,
        screen_width=1920, screen_height=1080,
    )
    check("workbench_combobox_popdown_repositions_above_when_bottom_space_is_insufficient", True, bottom_edge_geometry["y"] < 980 and bottom_edge_geometry["y"] >= 18)
    check("workbench_cross_panel_navigation_preserves_candidate_row_to_inspector", True, all(token in workbench_source for token in ('"candidate_row": dict(candidate_row or {})', 'candidate_row=dict(request.get("candidate_row") or {})')) and "on_open_stock=self._open_candidate_ticker_in_inspector" in panel_source and "candidate_row=dict(candidate_row or {})" in panel_source)
    check("workbench_cross_panel_navigation_shares_entire_trading_candidate_pool", True, all(token in workbench_source for token in ('"candidate_rows": [dict(row) for row in list(candidate_rows or [])]', 'candidate_rows=[dict(row) for row in list(request.get("candidate_rows") or [])]')) and "candidate_rows=[dict(row) for row in list(self._candidate_rows or [])]" in panel_source and 'candidate_latest_data_date=self._candidate_payload.get("latest_data_date")' in panel_source)
    check("workbench_single_stock_factory_stays_first_use_lazy", True, "def _prime_initial_panel_factory" in workbench_source and 'self._request_panel_load("single_stock_backtest_inspector")' not in workbench_source.split("def _prime_initial_panel_factory", 1)[1].split("def _build_ui", 1)[0] and 'self._request_panel_load(panel_id)' in workbench_source.split("def open_single_stock_inspector", 1)[1].split("def _consume_pending_single_stock_request", 1)[0])
    check("workbench_pending_single_stock_navigation_wins_lazy_import_selection_race", True, 'panel_id == "single_stock_backtest_inspector" and self._pending_single_stock_request' in workbench_source and 'self._notebook.select(host)' in workbench_source)
    check("workbench_single_stock_defaults_to_trading_mode", True, 'self._runtime_domain_var = tk.StringVar(value="Trading")' in inspector_source)
    check("workbench_single_stock_trading_hides_research_only_param_and_risk_controls", True, '("runtime", "identity", "candidate", "pending", "holdings", "volume")' in inspector_source and '"params"' not in inspector_source.split('if trading\n                else', 1)[0].split('visible_keys =', 1)[1])
    check("workbench_single_stock_trading_layout_omits_history_controls", True, '("runtime", "identity", "candidate", "pending", "holdings", "volume")' in inspector_source)
    check("workbench_single_stock_trading_uses_shared_candidate_label_instead_of_recompute_button", True, 'self._candidate_label = ttk.Label(candidate_group, text="候選股"' in inspector_source and 'self._candidate_label.pack(side="left", before=self._candidate_combo' in inspector_source and 'self._candidate_scan_button.pack(side="left", before=self._candidate_combo' in inspector_source)
    check("workbench_single_stock_controls_order_mode_first_volume_last", True, '("runtime", "identity", "candidate", "pending", "holdings", "volume")' in inspector_source and '("runtime", "identity", "candidate", "history", "params", "holdings", "volume")' in inspector_source)
    volume_group_source = inspector_source.split('volume_group = ttk.Frame(controls_bar', 1)[1].split('self._history_group = history_group', 1)[0]
    check("workbench_single_stock_chart_toggles_are_adjacent_and_compact", True, 'text="均線"' in volume_group_source and 'text="成交量"' in volume_group_source and '顯示均線' not in volume_group_source and '顯示成交量' not in volume_group_source)
    check("workbench_single_stock_ma_toggle_is_toolbar_control_not_chart_overlay", False, 'build_workbench_chart_overlay_checkbutton(' in inspector_source)
    check("workbench_single_stock_form_omits_scanner_annotation_row", False, '_scanner_info_label' in inspector_source)
    check("workbench_single_stock_prefetches_trading_pool_before_trading_mode_first_use", True, 'allow_inactive=True' in inspector_source and 'self.after_idle(lambda: self._request_trading_candidate_pool_refresh(allow_inactive=True))' in inspector_source)
    check("workbench_single_stock_prefetch_validates_same_candidate_freshness_as_trading_center", True, "get_trading_candidate_snapshot_read_model(WORKBENCH_PROJECT_ROOT)" in inspector_source and 'if not bool(read_model.get("fresh"))' in inspector_source)
    check("workbench_single_stock_bulk_prefetches_trading_ohlcv_once_per_candidate_pool", True, "build_trading_v2_ohlcv_frames(" in inspector_source and 'name="workbench-single-stock-analysis-prefetch"' in inspector_source)
    check("workbench_single_stock_analysis_cache_is_keyed_by_consumer_and_params_identity", True, 'cache_key = (context_key, str(ticker).strip().upper(), params_signature)' in inspector_source)
    check("workbench_single_stock_analysis_switch_emits_phase_timing_for_regression", True, "[single_stock_perf]" in inspector_source and "analysis_cache=" in inspector_source and "render=" in inspector_source)
    check("workbench_single_stock_trading_analysis_uses_finalized_consumer_view", True, "open_trading_v2_consumer_view(" in inspector_source and "TradingMarketDataV2View.open(WORKBENCH_PROJECT_ROOT)" not in inspector_source)
    check(
        "workbench_single_stock_trading_sidebar_reads_same_projected_lifecycle_as_chart",
        True,
        "trading_lifecycle_state" in inspector_source
        and "project_trading_single_stock_chart_payload(" in inspector_source
        and "resolve_trading_single_stock_sidebar_state" not in inspector_source,
    )
    _trading_sidebar_body = inspector_source.split("def _update_selected_value_sidebar(self, snapshot):", 1)[1].split("def _update_sidebar_from_result", 1)[0]
    check("workbench_single_stock_trading_sidebar_uses_one_effective_stop_value", True, 'self._format_sidebar_line_value("停損", canonical.get("stop_price"))' in _trading_sidebar_body)
    check("workbench_single_stock_trading_sidebar_marks_prefill_entry_as_shadow_not_fill", True, 'lifecycle_state in {"SIGNAL", "SHADOW"}' in _trading_sidebar_body and 'else "成交"' in _trading_sidebar_body)
    check("workbench_single_stock_trading_sidebar_does_not_expose_no_canonical_backend_state", False, "無 canonical" in _trading_sidebar_body)
    check("workbench_single_stock_trading_sidebar_surfaces_canonical_sell_signal", True, 'trading_status += "｜賣出訊號"' in inspector_source and "SELL狀態: ERROR" in inspector_source and "SELL訊號:" not in inspector_source)
    check("workbench_single_stock_held_ticker_replay_prefers_position_frozen_params", True, "position_frozen_params" in inspector_source and "load_trading_single_stock_position_binding" in inspector_source)
    check("workbench_single_stock_combobox_reflow_rechecks_after_autosize", True, "def _autosize_combobox" in inspector_source and "self._schedule_single_stock_controls_layout()" in inspector_source)

    from core.params_io import params_to_json_dict as _params_to_json_dict
    from core.exact_accounting import price_to_milli as _price_to_milli
    from core.price_utils import (
        calc_frozen_target_price as _calc_frozen_target_price,
        calc_initial_stop_from_reference as _calc_initial_stop_from_reference,
        calc_initial_trailing_stop_from_reference as _calc_initial_trailing_stop_from_reference,
    )
    _synth_limit = 100.0
    _synth_atr = 5.0
    _synth_stop = float(_calc_initial_stop_from_reference(_synth_limit, _synth_atr, base_params, ticker="2330", security_profile={}))
    _synth_trail = float(_calc_initial_trailing_stop_from_reference(_synth_limit, _synth_atr, base_params, ticker="2330", security_profile={}))
    _synth_tp = float(_calc_frozen_target_price(_synth_limit, _synth_stop, ticker="2330", security_profile={}))
    from services.trading.single_stock_inspection import (
        project_trading_single_stock_chart_payload,
        resolve_trading_single_stock_sidebar_state,
    )
    _inspection_candidate = {
        "ticker": "2330",
        "candidate": {
            "ticker": "2330",
            "trade_date": "2026-09-15",
            "signal_date": "2026-09-15",
            "ensemble_member_key": "1",
            "ensemble_member_params_by_key": {"1": _params_to_json_dict(base_params)},
            "proj_cost": 100000.0,
            "proj_qty": 1000,
            "execution_plan_seed": {
                "ticker": "2330", "trade_date": "2026-09-15",
                "limit_price": _synth_limit, "init_sl": _synth_stop, "init_trail": _synth_trail,
                "target_price": _synth_tp, "entry_atr": _synth_atr,
            },
        },
        "entry_orders": [], "account_events": [], "current_position": None,
    }
    check("workbench_single_stock_current_normal_candidate_is_user_facing_signal", "SIGNAL", resolve_trading_single_stock_sidebar_state(_inspection_candidate, "2026-09-15").get("state"))
    check(
        "workbench_single_stock_scanner_plan_persists_shadow_after_signal_without_fake_fill",
        "SHADOW",
        resolve_trading_single_stock_sidebar_state(
            _inspection_candidate, "2026-09-16", last_date="2026-09-16"
        ).get("state"),
    )

    _fill_qty = 1000
    _fill_price = 98.0
    _fill_ledger = build_buy_ledger_from_price(_fill_price, _fill_qty, base_params)
    _inspection_order = dict(_inspection_candidate)
    _inspection_order["entry_orders"] = [{
        "order_id": "SINGLE-STOCK-SYN-001", "ticker": "2330", "side": "BUY", "purpose": "ENTRY",
        "information_date": "2026-09-15", "ordered_at": "2026-09-15T18:00:00+08:00",
        "qty": _fill_qty, "limit_price_milli": _price_to_milli(_synth_limit),
        "init_sl_milli": _price_to_milli(_synth_stop), "init_trail_milli": _price_to_milli(_synth_trail),
        "target_price_milli": _price_to_milli(_synth_tp), "entry_atr_milli": _price_to_milli(_synth_atr),
        "reserved_cost_milli": int(build_buy_ledger_from_price(100.0, _fill_qty, base_params)["net_buy_total_milli"]),
        "frozen_params": _params_to_json_dict(base_params), "entry_type": "normal", "security_profile": {},
        "fills": [{
            "fill_id": "SINGLE-STOCK-FILL-001", "qty": _fill_qty,
            "fill_price_milli": _price_to_milli(_fill_price), "trade_date": "2026-09-18",
            "net_buy_total_milli": int(_fill_ledger["net_buy_total_milli"]),
            "confirmed_at": "2026-09-18T10:00:00+08:00",
        }],
    }]
    _ordered_sidebar = resolve_trading_single_stock_sidebar_state(_inspection_order, "2026-09-16")
    _filled_sidebar = resolve_trading_single_stock_sidebar_state(_inspection_order, "2026-09-18")
    _information_sidebar = resolve_trading_single_stock_sidebar_state(_inspection_order, "2026-09-15")
    _voided_fill_shadow = deepcopy(_inspection_order)
    _voided_fill_shadow["entry_orders"] = [deepcopy(_inspection_order["entry_orders"][0])]
    _voided_fill_shadow["entry_orders"][0]["qty"] = 333
    _voided_fill_shadow["entry_orders"][0]["fills"] = [{
        "fill_id": "VOIDED-FILL",
        "qty": 333,
        "fill_price_milli": _price_to_milli(98.0),
        "trade_date": "2026-09-16",
        "net_buy_total_milli": int(build_buy_ledger_from_price(98.0, 333, base_params)["net_buy_total_milli"]),
        "confirmed_at": "2026-09-16T10:00:00+08:00",
    }]
    _voided_fill_shadow["account_events"] = []
    _voided_fill_sidebar = resolve_trading_single_stock_sidebar_state(
        _voided_fill_shadow, "2026-09-16", last_date="2026-09-16"
    )
    check(
        "workbench_single_stock_voided_old_fill_does_not_override_current_scanner_reference_qty",
        _inspection_candidate["candidate"]["proj_qty"],
        None if _voided_fill_sidebar is None else _voided_fill_sidebar.get("planned_qty"),
    )
    check("workbench_single_stock_persisted_normal_order_information_date_remains_signal", "SIGNAL", _information_sidebar.get("state"))
    check("workbench_single_stock_order_can_remain_shadow_across_multiple_days", ["SHADOW", None], [_ordered_sidebar.get("state"), _ordered_sidebar.get("entry_price")])
    check(
        "workbench_single_stock_broker_fill_without_effective_account_transaction_remains_shadow",
        ["SHADOW", None],
        [_filled_sidebar.get("state"), _filled_sidebar.get("entry_price")],
    )

    # Trading chart must keep Research as historical context, but replace only
    # the persisted live lifecycle interval.  The frozen order plan stays shadow
    # until the real broker/account fill; only then may actual entry/stop/TP and
    # actual quantity replace the simulated replay transaction.
    from core.entry_plans import build_position_from_entry_fill as _build_position_from_entry_fill
    _overlay_dates = ["2026-09-14", "2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18"]
    _position_state = _build_position_from_entry_fill(
        buy_price=_fill_price,
        qty=333,
        init_sl=_synth_stop,
        init_trail=_synth_trail,
        target_price=_synth_tp,
        limit_price=_synth_limit,
        entry_atr=_synth_atr,
        params=base_params,
        ticker="2330",
        security_profile={},
        trade_date="2026-09-18",
    )
    _manual_activation_position = deepcopy(_position_state)
    _manual_activation_record = {
        "ticker": "2330",
        "source": "manual_managed",
        "broker": {
            "qty": 333,
            "initial_qty": 333,
            "initial_cost_basis_milli": int(_manual_activation_position["net_buy_total_milli"]),
            "remaining_cost_basis_milli": int(_manual_activation_position["remaining_cost_basis_milli"]),
            "realized_pnl_milli": 0,
            "entry_date": "2026-09-03",
        },
        "management_lineage": {
            "lineage_id": "MANUAL-ACTIVATED-LINEAGE",
            "planned_qty": 333,
            "planned_cost": None,
            "frozen_params": _params_to_json_dict(base_params),
            "execution_plan_seed": {
                "entry_type": "manual",
                "trade_date": "2026-09-03",
                "entry_atr": _synth_atr,
                "init_sl": _synth_stop,
                "init_trail": _synth_trail,
                "target_price": _synth_tp,
                "limit_price": None,
                "security_profile": {},
            },
        },
        "strategy_management": {
            "status": "active",
            "management_start_date": "2026-09-17",
            "last_rollforward_date": None,
            "position_state": _manual_activation_position,
        },
    }
    _manual_activation_event = {
        "mutation_type": "activate_manual_management",
        "timestamp": "2026-09-18T08:00:00+08:00",
        "details": {
            "ticker": "2330",
            "management_start_date": "2026-09-17",
            "position_after": deepcopy(_manual_activation_record),
        },
    }
    _manual_activation_chart = {
        "date_labels": ["2026-09-16", "2026-09-17"],
        "x": [0, 1],
        "open": [99.0, 100.0], "high": [101.0, 102.0], "low": [98.0, 99.0], "close": [100.0, 101.0],
        "volume": [1_000_000.0, 1_000_000.0],
        "strategy_lifecycle_inputs": {"atr": [_synth_atr, _synth_atr], "sell_signal": [False, False]},
        "marker_groups": {}, "signal_annotations": [],
    }
    _manual_activation_inspection = {
        "ticker": "2330", "candidate": {}, "entry_orders": [], "pending_entries": [],
        "account_events": [_manual_activation_event],
        "current_position": deepcopy(_manual_activation_record),
        "position_binding": {
            "lineage_id": "MANUAL-ACTIVATED-LINEAGE",
            "frozen_params": _params_to_json_dict(base_params),
            "execution_plan_seed": deepcopy(_manual_activation_record["management_lineage"]["execution_plan_seed"]),
        },
        "decision_errors": [],
        "protection": {"fresh": False, "positions": []},
        "indicator_exit": {"fresh": False, "exits": []},
    }
    # AI: A cropped chart no longer owns the acquisition replay. Build the
    # query projection from complete frozen history, then display two dates.
    from core.trading_position_projection import build_confirmed_position_origin as _origin
    from core.position_replay import replay_confirmed_position_management as _replay
    _manual_full_frame = pd.DataFrame({"Open": 99., "High": 101., "Low": 98., "Close": 100., "Volume": 1000000.},
        index=pd.bdate_range(end="2026-09-17", periods=340))
    def _manual_query_projection():
        return _replay(_origin(_manual_activation_record, binding=_manual_activation_inspection["position_binding"],
            params=base_params, account_events=[_manual_activation_event], frame=_manual_full_frame),
            frame=_manual_full_frame, params=base_params, start_date="2026-09-03")
    _manual_activation_inspection["management_projection"] = _manual_query_projection()
    _manual_activation_projected = project_synthetic_trading_chart_payload(
        _manual_activation_chart, _manual_activation_inspection, params=base_params
    )
    _manual_history_row0 = _manual_activation_projected.get("trading_lifecycle_by_index", {}).get(0) or {}
    _manual_history_row1 = _manual_activation_projected.get("trading_lifecycle_by_index", {}).get(1) or {}
    check(
        "workbench_single_stock_manual_managed_history_is_visible_before_legacy_takeover_date",
        ["POSITION", "POSITION", True, True, True, True, True],
        [
            _manual_history_row0.get("state"),
            _manual_history_row1.get("state"),
            _manual_activation_projected["entry_line"][0] == _manual_activation_projected["entry_line"][0],
            _manual_activation_projected["stop_line"][0] == _manual_activation_projected["stop_line"][0],
            _manual_activation_projected["tp_line"][0] == _manual_activation_projected["tp_line"][0],
            _manual_activation_projected["stop_line"][1] == _manual_activation_projected["stop_line"][1],
            "sell_signal" in _manual_history_row0 and "sell_signal" in _manual_history_row1,
        ],
    )
    _manual_activation_numpy_chart = deepcopy(_manual_activation_chart)
    for _array_key in ("open", "high", "low", "close", "volume"):
        _manual_activation_numpy_chart[_array_key] = pd.Series(
            _manual_activation_numpy_chart[_array_key]
        ).to_numpy()
    _manual_activation_numpy_chart["date_labels"] = pd.Series(
        _manual_activation_numpy_chart["date_labels"]
    ).to_numpy()
    _manual_activation_numpy_projected = project_synthetic_trading_chart_payload(
        _manual_activation_numpy_chart, _manual_activation_inspection, params=base_params
    )
    check(
        "workbench_single_stock_manual_managed_history_accepts_numpy_chart_vectors",
        ["POSITION", "POSITION", True, True],
        [
            (_manual_activation_numpy_projected.get("trading_lifecycle_by_index", {}).get(0) or {}).get("state"),
            (_manual_activation_numpy_projected.get("trading_lifecycle_by_index", {}).get(1) or {}).get("state"),
            _manual_activation_numpy_projected["stop_line"][0]
            == _manual_activation_numpy_projected["stop_line"][0],
            _manual_activation_numpy_projected["tp_line"][1]
            == _manual_activation_numpy_projected["tp_line"][1],
        ],
    )
    with patch(
        "core.position_replay.unpack_precomputed_signals",
        return_value=([_synth_atr] * len(_manual_full_frame), [False] * len(_manual_full_frame),
                      [False] * (len(_manual_full_frame) - 1) + [True], [None] * len(_manual_full_frame)),
    ):
        _manual_activation_inspection["management_projection"] = _manual_query_projection()
        _manual_sell_projected = project_synthetic_trading_chart_payload(
            _manual_activation_chart,
            _manual_activation_inspection,
            params=base_params,
        )
    _manual_sell_annotations = [
        row for row in _manual_sell_projected.get("signal_annotations", [])
        if str(row.get("signal_type") or "").lower() == "sell"
    ]
    check(
        "workbench_single_stock_manual_managed_frozen_replay_sell_signal_is_visible_in_sidebar_and_chart_from_same_lifecycle",
        ["INDICATOR SELL", [["2026-09-17", "賣出訊號", True]]],
        [
            (_manual_sell_projected.get("trading_lifecycle_by_index", {}).get(1) or {}).get("sell_signal"),
            [[
                row.get("date"), row.get("title"),
                bool((row.get("meta") or {}).get("canonical_lifecycle_sell")),
            ] for row in _manual_sell_annotations],
        ],
    )
    _overlay_order = deepcopy(_inspection_order["entry_orders"][0])
    _overlay_order["qty"] = 333
    _overlay_order["signal_date"] = "2026-09-14"
    # AI: These unchanged-behavior fixtures assert geometry already known at the
    # original signal, not a later snapshot retroactively applied to that date.
    _overlay_order["information_date"] = "2026-09-14"
    _overlay_order["fills"] = [{
        "fill_id": "SINGLE-STOCK-FILL-OVERLAY",
        "qty": 333,
        "fill_price_milli": _price_to_milli(_fill_price),
        "trade_date": "2026-09-18",
        "net_buy_total_milli": int(build_buy_ledger_from_price(_fill_price, 333, base_params)["net_buy_total_milli"]),
        "confirmed_at": "2026-09-18T10:00:00+08:00",
    }]
    _overlay_order["reserved_cost_milli"] = int(build_buy_ledger_from_price(100.0, 333, base_params)["net_buy_total_milli"])
    _overlay_event = {
        "mutation_type": "confirm_strategy_buy_fill",
        "timestamp": "2026-09-18T10:00:01+08:00",
        "details": {
            "ticker": "2330",
            "qty": 333,
            "trade_date": "2026-09-18",
            "entry_fill_price_milli": _price_to_milli(_fill_price),
            "gross_buy_milli": int(build_buy_ledger_from_price(_fill_price, 333, base_params)["gross_buy_milli"]),
            "net_buy_total_milli": int(build_buy_ledger_from_price(_fill_price, 333, base_params)["net_buy_total_milli"]),
            "entry_order_id": "SINGLE-STOCK-SYN-001",
            "strategy_lineage": {
                "execution_plan_seed": {
                    "trade_date": "2026-09-14",
                    "limit_price": _synth_limit,
                    "init_sl": _synth_stop,
                    "init_trail": _synth_trail,
                    "target_price": _synth_tp,
                    "entry_atr": _synth_atr,
                },
                "candidate_trade_date": "2026-09-15",
                "signal_date": "2026-09-14",
                "planned_qty": 333,
                "planned_cost": float(build_buy_ledger_from_price(_synth_limit, 333, base_params)["net_buy_total_milli"]) / 1000.0,
                "frozen_params": _params_to_json_dict(base_params),
            },
            "position_after": {
                "ticker": "2330",
                "source": "strategy_fill",
                "broker": {
                    "qty": 333,
                    "initial_qty": 333,
                    "entry_date": "2026-09-18",
                    "entry_order_id": "SINGLE-STOCK-SYN-001",
                },
                "strategy_management": {
                    "status": "active",
                    "management_start_date": "2026-09-18",
                    "position_state": _position_state,
                },
            },
        },
    }
    _rebuy_event = deepcopy(_overlay_event)
    _rebuy_event["details"]["entry_order_id"] = None
    _rebuy_event["details"]["qty"] = 1000
    _rebuy_event["details"]["strategy_lineage"]["planned_qty"] = 1000
    _rebuy_event["details"]["strategy_lineage"]["planned_cost"] = float(
        build_buy_ledger_from_price(_synth_limit, 1000, base_params)["net_buy_total_milli"]
    ) / 1000.0
    _rebuy_inspection = {
        "ticker": "2330",
        "candidate": {},
        "entry_orders": [deepcopy(_overlay_order)],
        "account_events": [_rebuy_event],
        "current_position": None,
        "decision_errors": [],
        "protection": {"fresh": False, "positions": []},
        "indicator_exit": {"fresh": False, "exits": []},
    }
    _rebuy_sidebar = resolve_trading_single_stock_sidebar_state(_rebuy_inspection, "2026-09-18")
    check(
        "workbench_single_stock_rebuy_ignores_stale_prior_cycle_entry_order_qty",
        1000,
        None if _rebuy_sidebar is None else _rebuy_sidebar.get("planned_qty"),
    )

    _overlay_inspection = {
        "ticker": "2330",
        "candidate": {},
        "entry_orders": [_overlay_order],
        "account_events": [_overlay_event],
        "current_position": None,
        "decision_errors": [],
        "protection": {"fresh": False, "positions": []},
        "indicator_exit": {"fresh": False, "exits": []},
    }
    _fake_replay_marker = {
        "trace_name": "買進",
        "date": "2026-09-18",
        "x": 4,
        "price": 101.0,
        "qty": 885,
        "meta": {"entry_type": "normal", "result": "成交"},
    }
    _nan = float("nan")
    _base_overlay_payload = {
        "date_labels": _overlay_dates,
        "x": list(range(len(_overlay_dates))),
        "open": [99.0, 102.0, 103.0, 104.0, 98.0],
        "high": [101.0, 103.0, 104.0, 105.0, 100.0],
        "low": [98.0, 101.0, 102.0, 103.0, 97.0],
        "close": [100.0, 102.5, 103.5, 104.0, 99.0],
        "volume": [1_000_000.0] * len(_overlay_dates),
        "strategy_lifecycle_inputs": {
            "atr": [_synth_atr] * len(_overlay_dates),
            "sell_signal": [False] * len(_overlay_dates),
        },
        # Research counterfactual strategy geometry: its simulated fill occurs on
        # 09/15, but Trading must reinterpret that evolving strategy position as
        # SHADOW until the effective account fill on 09/18.
        "stop_line": [_nan, 95.0, 96.0, 97.0, 98.0],
        "tp_line": [_nan, 105.0, 105.0, 105.0, 105.0],
        "limit_line": [_nan, 100.0, 100.0, 100.0, 100.0],
        "entry_line": [_nan, 99.0, 99.0, 99.0, 99.0],
        "shadow_stop_line": [_nan] * 5,
        "shadow_tp_line": [_nan] * 5,
        "shadow_limit_line": [_nan] * 5,
        "shadow_entry_line": [_nan] * 5,
        "marker_groups": {"買進": [_fake_replay_marker]},
        "signal_annotations": [{
            "signal_type": "buy",
            "date": "2026-09-14",
            "x": 0,
            "price": 99.0,
            "meta": {"qty": 885, "source": "research"},
        }],
        "future_preview": {"some": "research-only-preview"},
    }
    _projected = project_synthetic_trading_chart_payload(_base_overlay_payload, _overlay_inspection, params=base_params)
    check(
        "workbench_single_stock_trading_execution_layer_never_mixes_research_simulated_transaction_geometry",
        True,
        all(
            pd.isna(_projected[key][0])
            for key in (
                "stop_line", "tp_line", "limit_line", "entry_line",
                "shadow_stop_line", "shadow_tp_line", "shadow_limit_line", "shadow_entry_line",
            )
        ),
    )
    check(
        "workbench_single_stock_trading_chart_uses_one_signal_shadow_position_timeline",
        ["SIGNAL", "SHADOW", "SHADOW", "SHADOW", "POSITION"],
        [
            (_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("state")
            for idx in range(len(_overlay_dates))
        ],
    )
    # Regression: opening a ticker that is held *now* must still reconstruct the
    # pre-fill historical interval as SIGNAL/SHADOW.  The current position must
    # never be back-projected over dates before its effective account fill.
    _held_now_inspection = {
        **_overlay_inspection,
        "current_position": deepcopy(_overlay_event["details"]["position_after"]),
    }
    _held_now_projected = project_synthetic_trading_chart_payload(
        _base_overlay_payload, _held_now_inspection, params=base_params
    )
    check(
        "workbench_single_stock_currently_held_ticker_preserves_prefill_shadow_history",
        [
            ["SIGNAL", "SHADOW", "SHADOW", "SHADOW", "POSITION"],
            [100.0, 100.0, 100.0],
            [_synth_stop, _synth_stop, _synth_stop],
            [[4, 333, 98.0]],
        ],
        [
            [
                (_held_now_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("state")
                for idx in range(len(_overlay_dates))
            ],
            _held_now_projected["shadow_limit_line"][1:4],
            _held_now_projected["shadow_stop_line"][1:4],
            [
                [m.get("x"), m.get("qty"), m.get("price")]
                for m in _held_now_projected.get("marker_groups", {}).get("買進", [])
                if bool((m.get("meta") or {}).get("canonical_trading"))
            ],
        ],
    )
    check(
        "workbench_single_stock_trading_overlay_keeps_frozen_shadow_plan_until_real_fill",
        [True, [100.0, 100.0, 100.0], [_synth_stop, _synth_stop, _synth_stop], [_synth_tp, _synth_tp, _synth_tp]],
        [
            all(pd.isna(_projected[key][0]) for key in ("shadow_limit_line", "shadow_stop_line", "shadow_tp_line")),
            _projected["shadow_limit_line"][1:4],
            _projected["shadow_stop_line"][1:4],
            _projected["shadow_tp_line"][1:4],
        ],
    )
    check(
        "workbench_single_stock_trading_overlay_switches_to_actual_only_on_confirmed_fill",
        [True, 98.0, float(_position_state["sl"]), float(_position_state["tp_half"])],
        [
            all(pd.isna(_projected["entry_line"][idx]) for idx in (1, 2, 3)),
            _projected["entry_line"][4],
            _projected["stop_line"][4],
            _projected["tp_line"][4],
        ],
    )
    _canonical_buy_markers = [
        marker
        for marker in _projected.get("marker_groups", {}).get("買進", [])
        if bool((marker.get("meta") or {}).get("canonical_trading"))
    ]
    check(
        "workbench_single_stock_trading_overlay_replaces_replay_qty_with_actual_fill_qty",
        [[4, 333, 98.0]],
        [[marker.get("x"), marker.get("qty"), marker.get("price")] for marker in _canonical_buy_markers],
    )
    check(
        "workbench_single_stock_shadow_interval_never_synthesizes_buy_icon",
        [],
        [
            marker.get("x")
            for marker in _projected.get("marker_groups", {}).get("買進", [])
            if marker.get("x") in {1, 2, 3}
        ],
    )
    check(
        "workbench_single_stock_trading_overlay_keeps_research_signal_anchor_but_hides_replay_sizing",
        [0, "2026-09-14", None, ""],
        [
            _projected["signal_annotations"][0].get("x"),
            _projected["signal_annotations"][0].get("date"),
            (_projected["signal_annotations"][0].get("meta") or {}).get("qty"),
            _projected["signal_annotations"][0].get("detail_text"),
        ],
    )
    _indicator_payload = deepcopy(_base_overlay_payload)
    _indicator_payload["signal_annotations"] = list(_indicator_payload.get("signal_annotations") or []) + [{
        "signal_type": "sell", "date": "2026-09-17", "x": 3,
        "anchor_price": 105.0, "title": "Research SELL", "meta": {"source": "research"},
    }]
    _indicator_inspection = deepcopy(_overlay_inspection)
    _indicator_inspection["indicator_exit"] = {
        "fresh": True,
        "exits": [{
            # Canonical Trading SELL cannot precede this synthetic position's
            # effective 2026-09-18 account fill.  The Research SELL above is
            # intentionally earlier and must be discarded by Trading mode.
            "ticker": "2330", "signal_information_date": "2026-09-18",
            "signal_key": "TRADING-SELL-001", "qty": 333,
            "entry_order_id": "POSITION:LINEAGE-001", "frozen_params_sha256": "params-sha",
        }],
    }
    _indicator_projected = project_synthetic_trading_chart_payload(
        _indicator_payload, _indicator_inspection, params=base_params
    )
    _sell_annotations = [
        row for row in _indicator_projected.get("signal_annotations", [])
        if str(row.get("signal_type") or "").lower() == "sell"
    ]
    check(
        "workbench_single_stock_trading_sell_marker_uses_canonical_frozen_params_indicator_obligation",
        [["2026-09-18", "賣出訊號", True, "TRADING-SELL-001"]],
        [[
            row.get("date"), row.get("title"),
            bool((row.get("meta") or {}).get("canonical_indicator_exit")),
            (row.get("meta") or {}).get("signal_key"),
        ] for row in _sell_annotations],
    )
    from services.trading.single_stock_inspection import _canonical_trading_sell_signal_annotations
    _lifecycle_only_sell_annotations = _canonical_trading_sell_signal_annotations(
        lifecycle_by_index={
            0: {
                "state": "POSITION", "entry_date": "2026-09-14", "entry_order_id": "POSITION:MANUAL-001",
                "sell_signal": None, "entry_price": 98.0, "stop_price": 90.0,
            },
            1: {
                "state": "POSITION", "entry_date": "2026-09-14", "entry_order_id": "POSITION:MANUAL-001",
                "sell_signal": "INDICATOR SELL", "entry_price": 98.0, "stop_price": 90.0,
            },
            2: {
                "state": "POSITION", "entry_date": "2026-09-14", "entry_order_id": "POSITION:MANUAL-001",
                "sell_signal": "INDICATOR SELL", "entry_price": 98.0, "stop_price": 90.0,
            },
        },
        date_labels=["2026-09-16", "2026-09-17", "2026-09-18"],
        chart_payload={"high": [103.0, 105.0, 104.0], "close": [101.0, 100.0, 99.0]},
        indicator_exit={"fresh": False, "exits": []},
    )
    check(
        "workbench_single_stock_sell_annotation_follows_same_lifecycle_sell_signal_as_sidebar_even_without_fresh_exit_plan",
        [["2026-09-17", "賣出訊號", "INDICATOR SELL", True]],
        [[
            row.get("date"), row.get("title"),
            (row.get("meta") or {}).get("sell_signal"),
            bool((row.get("meta") or {}).get("canonical_lifecycle_sell")),
        ] for row in _lifecycle_only_sell_annotations],
    )
    check(
        "workbench_single_stock_carried_sell_obligation_draws_one_signal_annotation_not_one_per_bar",
        1,
        len(_lifecycle_only_sell_annotations),
    )
    from core.entry_plans import build_position_from_entry_fill as _build_sell_replay_position
    from core.position_step import resolve_position_intraday_exit_hits as _resolve_sell_exit_hits
    from services.trading.position_rollforward import _replay_position_sell_obligation as _replay_sell_obligation

    _stop_position = _build_sell_replay_position(
        buy_price=112.0,
        qty=5000,
        init_sl=102.0,
        init_trail=102.0,
        target_price=127.0,
        entry_atr=5.0,
        params=base_params,
        ticker="5443",
        security_profile={},
        trade_date="2026-09-09",
    )
    _touch_hit, _touch_tp = _resolve_sell_exit_hits(
        _stop_position,
        t_high=105.0,
        t_low=102.0,
        params=base_params,
    )
    _above_hit, _above_tp = _resolve_sell_exit_hits(
        _stop_position,
        t_high=105.0,
        t_low=102.01,
        params=base_params,
    )
    check("position_stop_touch_at_exact_stop_price_is_a_sell_trigger", [True, False], [_touch_hit, _touch_tp])
    check("position_low_above_stop_price_does_not_trigger_stop", [False, False], [_above_hit, _above_tp])

    _stop_replay_record = {
        "ticker": "5443",
        "broker": {
            "qty": 5000,
            "initial_qty": 5000,
            "entry_date": "2026-09-09",
        },
        "strategy_management": {
            "status": "active",
            "management_start_date": "2026-09-09",
            "position_state": deepcopy(_stop_position),
        },
    }
    _stop_replay_binding = {
        "execution_plan_seed": {
            "entry_type": "normal",
            "entry_atr": 5.0,
            "init_sl": 102.0,
            "init_trail": 102.0,
            "target_price": 127.0,
            "limit_price": 112.0,
            "security_profile": {},
        }
    }
    _stop_replay_frame = pd.DataFrame(
        {
            "Open": [112.0, 103.0],
            "High": [112.0, 105.0],
            "Low": [109.0, 102.0],
            "Close": [110.0, 102.5],
            "Volume": [1_000_000, 1_000_000],
        },
        index=pd.to_datetime(["2026-09-09", "2026-09-14"]),
    )
    with patch(
        "core.position_replay.generate_signals",
        return_value=([5.0, 5.0], [False, False], [False, False], [None, None]),
    ):
        _stop_obligation = _replay_sell_obligation(
            _stop_replay_record,
            binding=_stop_replay_binding,
            frame=_stop_replay_frame,
            params=base_params,
        )
    check(
        "position_frozen_replay_persists_stop_exit_when_completed_low_touches_effective_stop",
        ["STOP EXIT", "2026-09-14", 102_000],
        [
            None if _stop_obligation is None else _stop_obligation.get("sell_signal"),
            None if _stop_obligation is None else _stop_obligation.get("sell_signal_date"),
            None if _stop_obligation is None else _stop_obligation.get("sell_signal_trigger_price_milli"),
        ],
    )
    _stop_lifecycle_annotations = _canonical_trading_sell_signal_annotations(
        lifecycle_by_index={
            0: {
                "state": "POSITION", "entry_date": "2026-09-09", "entry_order_id": "POSITION:STOP-5443",
                "sell_signal": None, "entry_price": 112.0, "stop_price": 102.0,
            },
            1: {
                "state": "POSITION", "entry_date": "2026-09-09", "entry_order_id": "POSITION:STOP-5443",
                "sell_signal": "STOP EXIT", "entry_price": 112.0, "stop_price": 102.0,
            },
        },
        date_labels=["2026-09-09", "2026-09-14"],
        chart_payload={"high": [112.0, 105.0], "close": [110.0, 102.5]},
        indicator_exit={"fresh": False, "exits": []},
    )
    check(
        "workbench_single_stock_stop_exit_uses_same_account_lifecycle_signal_as_holding_table",
        [["2026-09-14", "STOP EXIT"]],
        [[row.get("date"), (row.get("meta") or {}).get("sell_signal")] for row in _stop_lifecycle_annotations],
    )
    check(
        "workbench_single_stock_trading_overlay_does_not_keep_simulated_fill_on_live_cycle",
        1,
        len(_projected.get("marker_groups", {}).get("買進", [])),
    )
    check(
        "workbench_single_stock_trading_buy_icon_requires_canonical_fill_evidence",
        [True],
        [
            bool((marker.get("meta") or {}).get("canonical_trading"))
            for marker in _projected.get("marker_groups", {}).get("買進", [])
        ],
    )
    _voided_fill_inspection = {
        **_overlay_inspection,
        # The immutable broker order still has a historical fill, but the account
        # transaction was voided/deleted and therefore is absent from effective
        # account_events. It must not resurrect POSITION or a buy marker.
        "account_events": [],
        "current_position": None,
    }
    _voided_fill_projected = project_synthetic_trading_chart_payload(
        _base_overlay_payload, _voided_fill_inspection, params=base_params
    )
    check(
        "workbench_single_stock_deleted_account_fill_never_reappears_as_actual_trade",
        [[], ["SIGNAL", "SHADOW", "SHADOW", "SHADOW", "SHADOW"]],
        [
            _voided_fill_projected.get("marker_groups", {}).get("買進", []),
            [
                (_voided_fill_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("state")
                for idx in range(len(_overlay_dates))
            ],
        ],
    )
    _direct_event = deepcopy(_overlay_event)
    _direct_event["details"]["entry_order_id"] = None
    _direct_event["details"]["position_after"]["broker"]["entry_order_id"] = None
    _direct_inspection = {
        **_overlay_inspection,
        "entry_orders": [],
        "account_events": [_direct_event],
    }
    _direct_projected = project_synthetic_trading_chart_payload(_base_overlay_payload, _direct_inspection, params=base_params)
    check(
        "workbench_single_stock_trading_overlay_reconstructs_non_oms_shadow_from_frozen_lineage",
        [True, [100.0, 100.0, 100.0], [_synth_stop, _synth_stop, _synth_stop], [_synth_tp, _synth_tp, _synth_tp], 333],
        [
            all(pd.isna(_direct_projected[key][0]) for key in ("shadow_limit_line", "shadow_stop_line", "shadow_tp_line")),
            _direct_projected["shadow_limit_line"][1:4],
            _direct_projected["shadow_stop_line"][1:4],
            _direct_projected["shadow_tp_line"][1:4],
            _direct_projected["marker_groups"]["買進"][0].get("qty"),
        ],
    )
    _candidate_chart = {
        "date_labels": ["2026-09-12", "2026-09-15"],
        "x": [0, 1],
        "open": [99.0, 102.0], "high": [101.0, 103.0],
        "low": [98.0, 101.0], "close": [100.0, 102.0],
        "volume": [1_000_000.0, 1_000_000.0],
        "strategy_lifecycle_inputs": {"atr": [_synth_atr, _synth_atr], "sell_signal": [False, False]},
        "stop_line": [_nan, _nan],
        "tp_line": [_nan, _nan],
        "limit_line": [_nan, _nan],
        "entry_line": [_nan, _nan],
        "shadow_stop_line": [_nan, _nan],
        "shadow_tp_line": [_nan, _nan],
        "shadow_limit_line": [_nan, _nan],
        "shadow_entry_line": [_nan, _nan],
        "marker_groups": {"買進": [{**_fake_replay_marker, "x": 1, "date": "2026-09-15"}]},
        "signal_annotations": [{
            "signal_type": "buy", "date": "2026-09-15", "x": 1,
            "price": 99.0, "detail_text": "股數: 885", "meta": {"qty": 885},
        }],
        "future_preview": {"limit_price": 999.0},
        "default_view": {"start_idx": 0, "end_idx": 0},
        "gui_render_window": {"start_idx": 0, "end_idx": 0},
    }
    _candidate_projected = project_synthetic_trading_chart_payload(_candidate_chart, _inspection_candidate, params=base_params)
    check(
        "workbench_single_stock_trading_scanner_uses_future_preview_not_signal_bar_transaction_lines",
        [True, {"limit_price": _synth_limit, "stop_price": None, "tp_half_price": None, "entry_price": None}, 0],
        [
            all(
                pd.isna(_candidate_projected[key][1])
                for key in (
                    "stop_line", "tp_line", "limit_line", "entry_line",
                    "shadow_stop_line", "shadow_tp_line", "shadow_limit_line", "shadow_entry_line",
                )
            ),
            _candidate_projected.get("future_preview"),
            len(_candidate_projected.get("marker_groups", {}).get("買進", [])),
        ],
    )
    check(
        "workbench_single_stock_trading_projection_invalidates_stale_research_view_window",
        [None, None],
        [_candidate_projected.get("default_view"), _candidate_projected.get("gui_render_window")],
    )
    _active_pending_overlay_row = {
        "pending_entry_id": "SINGLE-STOCK-PENDING-ACTIVE",
        "origin": "scanner_strategy",
        "ticker": "2330",
        "status": "ACTIVE",
        "information_date": "2026-09-15",
        "planned_trade_date": "2026-09-15",
        "signal_date": "2026-09-15",
        "planned_qty": 1000,
        "reserved_cost": 100000.0,
        "limit_price": _synth_limit,
        "init_sl": _synth_stop,
        "init_trail": _synth_trail,
        "target_price": _synth_tp,
        "entry_atr": _synth_atr,
        "execution_plan_seed": deepcopy(_inspection_candidate["candidate"]["execution_plan_seed"]),
        "management_lineage": {"lineage_id": "SINGLE-STOCK-PENDING-LINEAGE"},
    }
    _active_pending_inspection = deepcopy(_inspection_candidate)
    _active_pending_inspection["pending_entries"] = [deepcopy(_active_pending_overlay_row)]
    _active_pending_projected = project_synthetic_trading_chart_payload(
        _candidate_chart, _active_pending_inspection, params=base_params
    )
    check(
        "workbench_single_stock_active_pending_adds_distinct_order_annotation",
        ["掛單"],
        [
            str(item.get("title") or "")
            for item in _active_pending_projected.get("signal_annotations", [])
            if str(item.get("title") or "") == "掛單"
        ],
    )
    check(
        "workbench_single_stock_active_pending_signal_bar_has_no_stop_tp_entry_lines_and_limit_only_future_preview",
        [True, {"limit_price": _synth_limit, "stop_price": None, "tp_half_price": None, "entry_price": None}],
        [
            all(
                pd.isna(_active_pending_projected[key][1])
                for key in (
                    "stop_line", "tp_line", "limit_line", "entry_line",
                    "shadow_stop_line", "shadow_tp_line", "shadow_limit_line", "shadow_entry_line",
                )
            ),
            _active_pending_projected.get("future_preview"),
        ],
    )

    _orphan_filled_pending = deepcopy(_active_pending_overlay_row)
    _orphan_filled_pending["pending_entry_id"] = "SINGLE-STOCK-PENDING-ORPHAN-FILLED"
    _orphan_filled_pending["status"] = "FILLED"
    _orphan_filled_pending["fill"] = {
        "ticker": "2330", "qty": 1000, "price": 99.0, "trade_date": "2026-09-16"
    }
    _orphan_filled_inspection = deepcopy(_inspection_candidate)
    _orphan_filled_inspection["pending_entries"] = [_orphan_filled_pending]
    _orphan_filled_projected = project_synthetic_trading_chart_payload(
        _candidate_chart, _orphan_filled_inspection, params=base_params
    )
    check(
        "workbench_single_stock_filled_pending_without_effective_account_buy_does_not_create_phantom_order",
        [[], "scanner_candidate"],
        [
            [
                str(item.get("title") or "")
                for item in _orphan_filled_projected.get("signal_annotations", [])
                if str(item.get("title") or "") == "掛單"
            ],
            (_orphan_filled_projected.get("trading_lifecycle_by_index", {}).get(1) or {}).get("source"),
        ],
    )
    _effective_filled_inspection = deepcopy(_orphan_filled_inspection)
    _effective_filled_inspection["account_events"] = [{
        "mutation_type": "confirm_strategy_buy_fill",
        "timestamp": "2026-09-16T10:00:00+08:00",
        "details": {
            "ticker": "2330",
            "qty": 1000,
            "trade_date": "2026-09-16",
            "strategy_lineage": {"lineage_id": "SINGLE-STOCK-PENDING-LINEAGE"},
        },
    }]
    _effective_filled_projected = project_synthetic_trading_chart_payload(
        _candidate_chart, _effective_filled_inspection, params=base_params
    )
    check(
        "workbench_single_stock_filled_pending_with_matching_effective_account_lineage_keeps_historical_order",
        ["掛單"],
        [
            str(item.get("title") or "")
            for item in _effective_filled_projected.get("signal_annotations", [])
            if str(item.get("title") or "") == "掛單"
        ],
    )
    # Regression: an unheld ticker that remains in the current Scanner pool may
    # have an older signal date.  Every bar after that signal must be SHADOW with
    # the same L/S/TP contract; the latest bar is not a special line-less state.
    _cross_day_candidate = deepcopy(_inspection_candidate)
    _cross_day_candidate["candidate"] = deepcopy(_inspection_candidate["candidate"])
    _cross_day_candidate["candidate"]["signal_date"] = "2026-09-15"
    _cross_day_candidate["candidate"]["trade_date"] = "2026-09-17"
    _cross_day_candidate["candidate"]["execution_plan_seed"]["trade_date"] = "2026-09-15"
    _cross_day_chart = {
        "date_labels": ["2026-09-15", "2026-09-16", "2026-09-17"],
        "x": [0, 1, 2],
        "open": [99.0, 102.0, 103.0], "high": [101.0, 103.0, 104.0],
        "low": [98.0, 101.0, 102.0], "close": [100.0, 102.0, 103.0],
        "volume": [1_000_000.0] * 3,
        "strategy_lifecycle_inputs": {"atr": [_synth_atr] * 3, "sell_signal": [False] * 3},
        "stop_line": [_nan] * 3, "tp_line": [_nan] * 3,
        "limit_line": [_nan] * 3, "entry_line": [_nan] * 3,
        "shadow_stop_line": [_nan] * 3, "shadow_tp_line": [_nan] * 3,
        "shadow_limit_line": [_nan] * 3, "shadow_entry_line": [_nan] * 3,
        "marker_groups": {"買進": []},
        "signal_annotations": [{
            "signal_type": "buy", "date": "2026-09-15", "x": 0,
            "price": 99.0, "meta": {},
        }],
    }
    _cross_day_projected = project_synthetic_trading_chart_payload(
        _cross_day_chart, _cross_day_candidate, params=base_params
    )
    check(
        "workbench_single_stock_unheld_scanner_signal_becomes_cross_day_shadow_with_lines",
        [
            ["SIGNAL", "SHADOW", "SHADOW"],
            [_synth_limit, _synth_limit], [_synth_stop, _synth_stop], [_synth_tp, _synth_tp],
            [],
        ],
        [
            [
                (_cross_day_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("state")
                for idx in range(3)
            ],
            _cross_day_projected["shadow_limit_line"][1:3],
            _cross_day_projected["shadow_stop_line"][1:3],
            _cross_day_projected["shadow_tp_line"][1:3],
            _cross_day_projected.get("marker_groups", {}).get("買進", []),
        ],
    )
    check(
        "workbench_single_stock_cross_day_shadow_keeps_reservation_not_actual_spend",
        [[100000.0, None], [100000.0, None]],
        [
            [
                (_cross_day_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("reserved_capital"),
                (_cross_day_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("buy_capital"),
            ]
            for idx in (1, 2)
        ],
    )

    # Architecture regression: Trading SHADOW must be the same completed-bar
    # counterfactual lifecycle that Research produces when the same signal has
    # not filled.  This compares the real Research entry-flow producer against
    # the Trading projection instead of comparing two hand-written fixtures.
    import pandas as _pd
    from core.fee_rebate import create_fee_rebate_state as _create_fee_rebate_state
    from services.trade_analysis.charting import (
        create_debug_chart_context as _create_debug_chart_context,
        _render_bar_scoped_transaction_line as _render_bar_scoped_transaction_line,
    )
    from services.trade_analysis.entry_flow import process_debug_entry_for_day as _process_debug_entry_for_day
    _parity_dates = _pd.to_datetime(["2026-09-15", "2026-09-16", "2026-09-17"])
    _parity_df = _pd.DataFrame(
        {
            "Open": [99.0, 102.0, 103.0],
            "High": [101.0, 103.0, 104.0],
            "Low": [98.0, 101.0, 102.0],
            "Close": [100.0, 102.0, 103.0],
            "Volume": [1_000_000.0] * 3,
        },
        index=_parity_dates,
    )
    _research_ctx = _create_debug_chart_context(_parity_df)
    _research_position = {"qty": 0}
    _research_signal = None
    _research_logs = []
    _research_fee_state = _create_fee_rebate_state()
    _sizing_capital = float(base_params.initial_capital)
    _research_position, _research_signal, _spent = _process_debug_entry_for_day(
        position=_research_position, pos_qty_start_of_bar=0, active_extended_signal=_research_signal,
        buy_condition_prev=True, buy_limit_prev=_synth_limit, atr_prev=_synth_atr,
        close_prev=100.0, high_prev=101.0, sell_condition_prev=False,
        sizing_cap=_sizing_capital, t_open=102.0, t_high=103.0, t_low=101.0,
        t_close=102.0, t_volume=1_000_000.0, current_date=_parity_dates[1],
        params=base_params, trade_logs=_research_logs, chart_context=_research_ctx,
        current_capital=_sizing_capital, ticker="2330", security_profile={},
        trade_date=_parity_dates[1], signal_date=_parity_dates[0],
        fee_rebate_state=_research_fee_state,
    )
    _research_position, _research_signal, _spent = _process_debug_entry_for_day(
        position=_research_position, pos_qty_start_of_bar=0, active_extended_signal=_research_signal,
        buy_condition_prev=False, buy_limit_prev=float("nan"), atr_prev=_synth_atr,
        close_prev=102.0, high_prev=103.0, sell_condition_prev=False,
        sizing_cap=_sizing_capital, t_open=103.0, t_high=104.0, t_low=102.0,
        t_close=103.0, t_volume=1_000_000.0, current_date=_parity_dates[2],
        params=base_params, trade_logs=_research_logs, chart_context=_research_ctx,
        current_capital=_sizing_capital, ticker="2330", security_profile={},
        trade_date=_parity_dates[2], signal_date=None, fee_rebate_state=_research_fee_state,
    )
    check(
        "workbench_single_stock_trading_shadow_geometry_matches_research_entry_flow",
        [
            list(_research_ctx["shadow_limit_line"][1:3]),
            list(_research_ctx["shadow_stop_line"][1:3]),
            list(_research_ctx["shadow_tp_line"][1:3]),
        ],
        [
            _cross_day_projected["shadow_limit_line"][1:3],
            _cross_day_projected["shadow_stop_line"][1:3],
            _cross_day_projected["shadow_tp_line"][1:3],
        ],
    )
    _finite_shadow_stops = [
        float(v) for v in _cross_day_projected["shadow_stop_line"] if not pd.isna(v)
    ]
    check(
        "workbench_single_stock_shadow_stop_never_moves_backward_after_shadow_starts",
        True,
        all(right + 1e-9 >= left for left, right in zip(_finite_shadow_stops, _finite_shadow_stops[1:])),
    )

    # End-to-end architecture regression: the Research analysis must emit a
    # fill-independent strategy pre-fill timeline from the signal/plan itself.
    # Trading consumes that timeline even when Research simulated a fill on D+1.
    # This is the critical seam that keeps historical never-filled trades and a
    # currently-held ticker's pre-actual-fill SHADOW history visible.
    import numpy as _np
    from services.trade_analysis.backtest import run_debug_analysis as _run_debug_analysis
    _history_dates = _pd.to_datetime([
        "2026-09-01", "2026-09-02", "2026-09-03",
        "2026-09-04", "2026-09-07", "2026-09-08",
    ])
    _history_df = _pd.DataFrame(
        {
            # Research simulates a fill at 99 on 09/03.  Trading may still have
            # no actual fill, so its lifecycle must remain SHADOW after 09/03.
            "Open": [99.0, 99.0, 99.0, 100.0, 101.0, 102.0],
            "High": [100.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            "Low": [98.0, 98.0, 98.0, 99.0, 100.0, 101.0],
            "Close": [99.0, 99.0, 100.0, 101.0, 102.0, 103.0],
            "Volume": [1_000_000.0] * 6,
        },
        index=_history_dates,
    )
    _history_precomputed = (
        _np.asarray([_synth_atr] * 6, dtype=float),
        _np.asarray([False, True, False, False, False, False], dtype=bool),
        _np.asarray([False] * 6, dtype=bool),
        _np.asarray([_np.nan, _synth_limit, _np.nan, _np.nan, _np.nan, _np.nan], dtype=float),
    )
    from .synthetic_portfolio_market import declare_synthetic_frame_market
    declare_synthetic_frame_market({"2330": _history_df}, calendar=_history_dates)
    with tempfile.TemporaryDirectory(prefix="stock2_strategy_prefill_") as _history_tmp:
        _history_result = _run_debug_analysis(
            _history_df,
            "2330",
            base_params,
            _history_tmp,
            colors={"yellow": "", "reset": "", "green": "", "cyan": ""},
            export_excel=False,
            export_chart=False,
            return_chart_payload=True,
            verbose=False,
            precomputed_signals=_history_precomputed,
        )
    _history_payload = _history_result["chart_payload"]
    _strategy_prefill = _history_payload.get("strategy_prefill_lifecycle_by_index", {})
    check(
        "workbench_single_stock_research_emits_fill_independent_historical_prefill_lifecycle",
        ["SIGNAL", "SHADOW", "SHADOW", "SHADOW", "SHADOW"],
        [(_strategy_prefill.get(idx) or {}).get("state") for idx in range(1, 6)],
    )
    check(
        "workbench_single_stock_research_prefill_survives_research_simulated_fill",
        ["2026-09-03", True],
        [
            str((_history_payload.get("marker_groups", {}).get("買進", [{}])[0] or {}).get("date"))[:10],
            bool((_strategy_prefill.get(3) or {}).get("state") == "SHADOW"),
        ],
    )

    _history_no_fill_inspection = {
        "ticker": "2330",
        "candidate": {},
        "entry_orders": [],
        "account_events": [],
        "current_position": None,
        "decision_errors": [],
        "protection": {"fresh": False, "positions": []},
        "indicator_exit": {"fresh": False, "exits": []},
    }
    _history_no_fill_projected = project_synthetic_trading_chart_payload(
        _history_payload, _history_no_fill_inspection, params=base_params
    )
    check(
        "workbench_single_stock_historical_never_filled_signal_keeps_shadow_until_invalidation",
        [
            ["SIGNAL", "SHADOW", "SHADOW", "SHADOW", "SHADOW"],
            [2, 3, 4, 5],
            [],
            [],
        ],
        [
            [
                (_history_no_fill_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("state")
                for idx in range(1, 6)
            ],
            [
                idx for idx, value in enumerate(_history_no_fill_projected.get("shadow_limit_line", []))
                if not _pd.isna(value)
            ],
            _history_no_fill_projected.get("marker_groups", {}).get("買進", []),
            [
                idx for idx, value in enumerate(_history_no_fill_projected.get("entry_line", []))
                if not _pd.isna(value)
            ],
        ],
    )

    _history_actual_position = _build_position_from_entry_fill(
        buy_price=101.0,
        qty=333,
        init_sl=_synth_stop,
        init_trail=_synth_trail,
        target_price=_synth_tp,
        limit_price=_synth_limit,
        entry_atr=_synth_atr,
        params=base_params,
        ticker="2330",
        security_profile={},
        trade_date="2026-09-07",
    )
    _history_fill_ledger = build_buy_ledger_from_price(101.0, 333, base_params)
    _history_actual_event = {
        "mutation_type": "confirm_strategy_buy_fill",
        "timestamp": "2026-09-07T10:00:00+08:00",
        "details": {
            "ticker": "2330",
            "qty": 333,
            "trade_date": "2026-09-07",
            "entry_fill_price_milli": _price_to_milli(101.0),
            "net_buy_total_milli": int(_history_fill_ledger["net_buy_total_milli"]),
            "position_after": {
                "ticker": "2330",
                "source": "strategy_fill",
                "broker": {
                    "qty": 333,
                    "initial_qty": 333,
                    "entry_date": "2026-09-07",
                },
                "strategy_management": {
                    "status": "active",
                    "management_start_date": "2026-09-07",
                    "position_state": _history_actual_position,
                },
            },
        },
    }
    _history_held_inspection = {
        **_history_no_fill_inspection,
        "account_events": [_history_actual_event],
        "current_position": deepcopy(_history_actual_event["details"]["position_after"]),
    }
    _history_held_projected = project_synthetic_trading_chart_payload(
        _history_payload, _history_held_inspection, params=base_params
    )
    check(
        "workbench_single_stock_actual_fill_replaces_shared_shadow_only_on_effective_fill_date",
        [
            ["SIGNAL", "SHADOW", "SHADOW", "POSITION", "POSITION"],
            [2, 3],
            [[4, 333, 101.0]],
        ],
        [
            [
                (_history_held_projected.get("trading_lifecycle_by_index", {}).get(idx) or {}).get("state")
                for idx in range(1, 6)
            ],
            [
                idx for idx, value in enumerate(_history_held_projected.get("shadow_limit_line", []))
                if not _pd.isna(value)
            ],
            [
                [marker.get("x"), marker.get("qty"), marker.get("price")]
                for marker in _history_held_projected.get("marker_groups", {}).get("買進", [])
            ],
        ],
    )

    from core.trade_lifecycle import build_prefill_lifecycle_timeline as _build_prefill_lifecycle_timeline
    _expiry_dates = ["2026-09-01", "2026-09-02", "2026-09-03", "2026-09-04", "2026-09-07"]
    _expiry_timeline = _build_prefill_lifecycle_timeline(
        date_labels=_expiry_dates,
        open_values=[99.0, 99.0, 100.0, 100.0, 100.0],
        high_values=[100.0, 101.0, 102.0, 101.0, 101.0],
        low_values=[98.0, 98.0, 99.0, 88.0, 99.0],
        close_values=[99.0, 100.0, 101.0, 90.0, 100.0],
        volume_values=[1_000_000.0] * 5,
        atr_values=[_synth_atr] * 5,
        sell_signals=[False] * 5,
        plan={
            "signal_date": "2026-09-01",
            "information_date": "2026-09-01",
            "limit_price": _synth_limit,
            "stop_price": _synth_stop,
            "init_trail": _synth_trail,
            "tp_price": _synth_tp,
            "entry_atr": _synth_atr,
            "planned_qty": 1000,
            "ticker": "2330",
            "security_profile": {},
        },
        params=base_params,
    )
    check(
        "workbench_single_stock_historical_shadow_stays_visible_through_terminal_invalidation_bar_then_ends",
        ["SIGNAL", "SHADOW", "SHADOW", "SHADOW", None],
        [(_expiry_timeline.get(idx) or {}).get("state") for idx in range(5)],
    )
    # Rendering regression: a latest-bar SHADOW value is one finite bar between
    # NaNs.  It must still produce a visible horizontal segment.
    from matplotlib.figure import Figure as _Figure
    _figure = _Figure(figsize=(2, 1))
    _axis = _figure.add_subplot(111)
    _artists = _render_bar_scoped_transaction_line(
        _axis, [0.0, 1.0, 2.0], [float("nan"), float("nan"), _synth_limit],
        color="black", linewidth=1.0,
    )
    _segments = [] if not _artists else list(_artists[0].get_segments())
    check(
        "workbench_single_stock_latest_shadow_bar_renders_visible_level_segment",
        True,
        bool(_segments) and abs(float(_segments[0][0][0]) - 1.5) < 1e-9 and abs(float(_segments[0][1][0]) - 2.5) < 1e-9,
    )
    _extended_candidate_inspection = deepcopy(_inspection_candidate)
    _extended_candidate_inspection["candidate"] = deepcopy(_inspection_candidate["candidate"])
    _extended_candidate_inspection["candidate"]["kind"] = "extended"
    _extended_candidate_inspection["candidate"]["signal_date"] = "2026-09-12"
    _extended_candidate_inspection["candidate"]["execution_plan_seed"]["trade_date"] = "2026-09-12"
    _extended_candidate_inspection["candidate"]["execution_plan_seed"]["entry_source"] = "extended"
    _extended_state = resolve_trading_single_stock_sidebar_state(_extended_candidate_inspection, "2026-09-15")
    _extended_projected = project_synthetic_trading_chart_payload(_candidate_chart, _extended_candidate_inspection, params=base_params)
    check(
        "workbench_single_stock_current_extended_candidate_is_continuing_shadow",
        ["SHADOW", _synth_limit, _synth_stop, _synth_tp],
        [_extended_state.get("state"), _extended_state.get("limit_price"), _extended_state.get("stop_price"), _extended_state.get("tp_price")],
    )
    check(
        "workbench_single_stock_current_extended_candidate_keeps_shadow_lines_and_forward_preview",
        [[_synth_limit, _synth_stop, _synth_tp], {"limit_price": _synth_limit, "stop_price": _synth_stop, "tp_half_price": _synth_tp, "entry_price": _synth_limit}],
        [[_extended_projected["shadow_limit_line"][1], _extended_projected["shadow_stop_line"][1], _extended_projected["shadow_tp_line"][1]], _extended_projected.get("future_preview")],
    )

    _rollforward_payload = deepcopy(_base_overlay_payload)
    _rollforward_dates = [
        "2026-09-14", "2026-09-15", "2026-09-16", "2026-09-17",
        "2026-09-18", "2026-09-21", "2026-09-22",
    ]
    _rollforward_payload["date_labels"] = _rollforward_dates
    _rollforward_payload["x"] = list(range(len(_rollforward_dates)))
    _rollforward_payload["open"] = [99.0, 102.0, 103.0, 104.0, 98.0, 101.0, 102.0]
    _rollforward_payload["high"] = [101.0, 103.0, 104.0, 105.0, 100.0, 104.0, 105.0]
    _rollforward_payload["low"] = [98.0, 101.0, 102.0, 103.0, 97.0, 100.0, 101.0]
    _rollforward_payload["close"] = [100.0, 102.5, 103.5, 104.0, 99.0, 103.0, 104.0]
    _rollforward_payload["volume"] = [1_000_000.0] * len(_rollforward_dates)
    _rollforward_payload["strategy_lifecycle_inputs"] = {"atr": [_synth_atr] * len(_rollforward_dates), "sell_signal": [False] * len(_rollforward_dates)}
    for _line_key in (
        "stop_line", "tp_line", "limit_line", "entry_line",
        "shadow_stop_line", "shadow_tp_line", "shadow_limit_line", "shadow_entry_line",
    ):
        _rollforward_payload[_line_key] = [70.0] * len(_rollforward_dates)
    _rollforward_payload["marker_groups"] = {"買進": [{**_fake_replay_marker, "x": 4, "date": "2026-09-18"}]}
    _rollforward_event = {
        "mutation_type": "rollforward_strategy_management",
        "timestamp": "2026-09-21T18:00:00+08:00",
        "details": {
            "positions": [{
                "ticker": "2330",
                "processed_through_date": "2026-09-21",
                "stop_milli": _price_to_milli(92.0),
            }],
        },
    }
    _rollforward_inspection = {
        **_direct_inspection,
        "account_events": [_direct_event, _rollforward_event],
    }
    _rollforward_projected = project_synthetic_trading_chart_payload(_rollforward_payload, _rollforward_inspection, params=base_params)
    check(
        "workbench_single_stock_trading_actual_stop_follows_persisted_rollforward_evidence",
        [float(_position_state["sl"]), 92.0, 92.0],
        [_rollforward_projected["stop_line"][4], _rollforward_projected["stop_line"][5], _rollforward_projected["stop_line"][6]],
    )
    check(
        "workbench_single_stock_trading_gui_applies_lifecycle_overlay_only_in_trading_mode",
        True,
        "project_trading_single_stock_chart_payload(" in gui_payload_body,
    )
    check("workbench_combobox_popdown_fit_retries_until_tcl_window_is_mapped", True, "WORKBENCH_COMBOBOX_POPUP_FIT_RETRIES" in workbench_source and "int(attempt) + 1" in workbench_source)

    from services.workbench_ui import single_stock_inspector as single_stock_inspector_module
    from services.workbench_ui.single_stock_inspector import (
        SingleStockBacktestInspectorPanel,
        resolve_single_stock_controls_rows,
    )
    class _SingleStockVarProbe:
        def __init__(self, value=""):
            self.value = value

        def get(self):
            return self.value

        def set(self, value):
            self.value = value

    class _SingleStockComboProbe:
        def __init__(self):
            self.options = {}

        def configure(self, **kwargs):
            self.options.update(kwargs)

    _pending_dropdown_panel = object.__new__(SingleStockBacktestInspectorPanel)
    _pending_dropdown_panel._runtime_domain_var = _SingleStockVarProbe("Trading")
    _pending_dropdown_panel._pending_display_var = _SingleStockVarProbe("")
    _pending_dropdown_panel._pending_map = {}
    _pending_dropdown_panel._pending_combo = _SingleStockComboProbe()
    _pending_dropdown_panel._autosize_combobox = lambda *args, **kwargs: None
    def _synthetic_pending_stock_name(_project_root, ticker, *, default="-"):
        return {"2317": "鴻海", "2330": "台積電"}.get(str(ticker), default)

    with (
        patch.object(
            single_stock_inspector_module,
            "get_trading_pending_entry_read_model",
            return_value={
                "entries": [
                    {"status": "FILLED", "ticker": "1101", "planned_trade_date": "2026-09-15", "origin": "scanner_strategy"},
                    {"status": "ACTIVE", "ticker": "2330", "planned_trade_date": "2026-09-16", "origin": "scanner_strategy"},
                    {"status": "ACTIVE", "ticker": "2317", "planned_trade_date": "2026-09-17", "origin": "manual_selected"},
                ]
            },
        ),
        patch("services.workbench_ui.stock_names.workbench_stock_name", side_effect=_synthetic_pending_stock_name),
    ):
        SingleStockBacktestInspectorPanel._refresh_pending_options(_pending_dropdown_panel)
    check(
        "workbench_single_stock_pending_dropdown_lists_active_orders_only_sorted_by_ticker",
        ("2317 | 鴻海 | 自選", "2330 | 台積電 | 策略"),
        tuple(_pending_dropdown_panel._pending_combo.options.get("values") or ()),
    )
    check(
        "workbench_single_stock_pending_dropdown_maps_labels_to_tickers",
        {"2317 | 鴻海 | 自選": "2317", "2330 | 台積電 | 策略": "2330"},
        dict(_pending_dropdown_panel._pending_map),
    )
    _pending_selected_runs = []
    _pending_dropdown_panel._pending_display_var.set("2330 | 台積電 | 策略")
    _pending_dropdown_panel._ticker_var = _SingleStockVarProbe("")
    _pending_dropdown_panel._apply_runtime_domain_controls = lambda: None
    _pending_dropdown_panel._run_analysis = lambda: _pending_selected_runs.append(_pending_dropdown_panel._ticker_var.get())
    _pending_dropdown_panel.after_idle = lambda callback: callback()
    SingleStockBacktestInspectorPanel._on_pending_selected(_pending_dropdown_panel)
    check(
        "workbench_single_stock_pending_dropdown_navigates_trading_ticker",
        ("Trading", "2330", ["2330"]),
        (
            _pending_dropdown_panel._runtime_domain_var.get(),
            _pending_dropdown_panel._ticker_var.get(),
            _pending_selected_runs,
        ),
    )
    with tempfile.TemporaryDirectory() as identity_temp_dir:
        identity_root = Path(identity_temp_dir)
        candidate_path = identity_root / "candidate.json"
        consumer_path = identity_root / "consumer.json"
        binding_path = identity_root / "binding.json"
        for fixture_path in (candidate_path, consumer_path, binding_path):
            fixture_path.write_text("{}", encoding="utf-8")
        with (
            patch.object(single_stock_inspector_module, "WORKBENCH_PROJECT_ROOT", str(identity_root)),
            patch.object(
                single_stock_inspector_module,
                "resolve_trading_candidate_snapshot_path",
                return_value=candidate_path,
            ),
            patch.object(
                single_stock_inspector_module,
                "TRADING_V2_CONSUMER_STATE_RELATIVE_PATH",
                Path("consumer.json"),
            ),
            patch.object(
                single_stock_inspector_module,
                "resolve_trading_strategy_param_binding_path",
                return_value=binding_path,
            ),
            patch.object(
                single_stock_inspector_module,
                "resolve_trading_account_state_path",
                return_value=candidate_path,
            ),
            patch.object(
                single_stock_inspector_module,
                "resolve_trading_pending_entry_state_path",
                return_value=candidate_path,
            ),
        ):
            first_use_identity = SingleStockBacktestInspectorPanel._candidate_snapshot_identity()
    check(
        "workbench_single_stock_first_use_candidate_identity_executes_without_nameerror",
        True,
        len(first_use_identity) == 5 and all(value is not None for value in first_use_identity),
    )

    # Execute the Trading analysis cache path, not just source-string checks.
    # The second request for the same finalized consumer + ticker + Params must
    # reuse both OHLCV and analysis result without another V2 read/backtest.
    from collections import OrderedDict as _OrderedDict
    import threading as _threading
    cache_panel = object.__new__(SingleStockBacktestInspectorPanel)
    cache_panel._trading_cache_lock = _threading.RLock()
    cache_panel._trading_ohlcv_cache = _OrderedDict()
    cache_panel._trading_analysis_cache = _OrderedDict()
    cache_panel._trading_prefetch_thread = None
    cache_panel._trading_prefetch_data_ready = None
    cache_panel._trading_prefetch_tickers = set()
    cache_panel._resolve_cached_trading_consumer_context = lambda: (
        {"market_date": "2026-09-15"}, object(), ("consumer-fp", "view-fp", "2026-09-15")
    )
    cache_panel._resolve_trading_analysis_params = lambda _ticker, _path, _row: (base_params, "params-sig", "scanner_frozen_candidate")
    cache_rows = max(400, int(single_stock_inspector_module.get_required_min_rows(base_params)) + 5)
    cache_df = pd.DataFrame(
        {
            "Open": [100.0] * cache_rows,
            "High": [101.0] * cache_rows,
            "Low": [99.0] * cache_rows,
            "Close": [100.5] * cache_rows,
            "Volume": [1000000.0] * cache_rows,
        },
        index=pd.bdate_range("2025-01-01", periods=cache_rows),
    )
    with tempfile.TemporaryDirectory() as cache_output_dir:
        with (
            patch.object(single_stock_inspector_module, "load_trading_v2_sanitized_ohlcv_frame", return_value=cache_df) as cached_data_read,
            patch.object(
                single_stock_inspector_module,
                "run_trade_analysis",
                return_value={"trade_logs_df": pd.DataFrame(), "chart_payload": {"x": [0.0], "date_labels": ["2026-09-15"]}},
            ) as cached_analysis_run,
            patch.object(single_stock_inspector_module, "resolve_runtime_output_dir", return_value=cache_output_dir),
            patch.object(
                single_stock_inspector_module,
                "build_trading_single_stock_inspection",
                return_value={"ticker": "2330", "canonical": True},
            ) as canonical_inspection_read,
        ):
            first_cached_result = SingleStockBacktestInspectorPanel._build_cached_trading_analysis_result(
                cache_panel, "2330", "params.json", {"ticker": "2330"}
            )
            second_cached_result = SingleStockBacktestInspectorPanel._build_cached_trading_analysis_result(
                cache_panel, "2330", "params.json", {"ticker": "2330"}
            )
    check("workbench_single_stock_trading_cache_reads_v2_once_for_repeat_switch", 1, cached_data_read.call_count)
    check("workbench_single_stock_trading_cache_runs_analysis_once_for_repeat_switch", 1, cached_analysis_run.call_count)
    check("workbench_single_stock_trading_cache_marks_second_result_as_hit", True, bool((second_cached_result.get("_workbench_perf") or {}).get("analysis_cache_hit")))
    check("workbench_single_stock_trading_cache_never_caches_canonical_account_truth", 2, canonical_inspection_read.call_count)

    prefetch_panel = object.__new__(SingleStockBacktestInspectorPanel)
    prefetch_panel._trading_cache_lock = _threading.RLock()
    prefetch_panel._trading_ohlcv_cache = _OrderedDict()
    prefetch_panel._trading_analysis_cache = _OrderedDict()
    prefetch_panel._trading_prefetch_thread = object()
    prefetch_panel._trading_prefetch_pending_rows = None
    prefetch_panel._trading_prefetch_tickers = {"2330", "2317"}
    prefetch_panel._trading_prefetch_data_ready = _threading.Event()
    prefetch_panel._resolve_cached_trading_consumer_context = lambda: (
        {"market_date": "2026-09-15"}, object(), ("consumer-fp", "view-fp", "2026-09-15")
    )
    prefetch_panel._resolve_trading_analysis_params = lambda _ticker, _path, _row: (base_params, "params-sig", "scanner_frozen_candidate")
    prefetch_panel.after = lambda _delay, callback, *args: callback(*args)
    prefetch_panel._append_console_text = lambda _text: None
    raw_prefetch = cache_df.reset_index().rename(columns={"index": "Date"})
    with tempfile.TemporaryDirectory() as prefetch_output_dir:
        with (
            patch.object(
                single_stock_inspector_module,
                "build_trading_v2_ohlcv_frames",
                return_value={"2330": raw_prefetch, "2317": raw_prefetch},
            ) as bulk_ohlcv_read,
            patch.object(
                single_stock_inspector_module,
                "run_trade_analysis",
                return_value={"trade_logs_df": pd.DataFrame(), "chart_payload": {"x": [0.0], "date_labels": ["2026-09-15"]}},
            ) as prefetched_analysis_run,
            patch.object(single_stock_inspector_module, "resolve_runtime_output_dir", return_value=prefetch_output_dir),
            patch.object(single_stock_inspector_module, "resolve_trading_selected_strategy_param_path", return_value=Path(prefetch_output_dir) / "params.json"),
            patch.object(
                single_stock_inspector_module,
                "build_trading_single_stock_inspection",
                side_effect=lambda _root, ticker, candidate_row=None: {"ticker": ticker},
            ),
        ):
            SingleStockBacktestInspectorPanel._trading_analysis_prefetch_worker(
                prefetch_panel, [{"ticker": "2330"}, {"ticker": "2317"}]
            )
    check("workbench_single_stock_prefetch_bulk_reads_candidate_pool_once", 1, bulk_ohlcv_read.call_count)
    check("workbench_single_stock_prefetch_warms_each_candidate_analysis", 2, prefetched_analysis_run.call_count)
    check("workbench_single_stock_prefetch_warms_two_ohlcv_cache_entries", 2, len(prefetch_panel._trading_ohlcv_cache))
    check("workbench_single_stock_prefetch_warms_two_analysis_cache_entries", 2, len(prefetch_panel._trading_analysis_cache))

    # Market Data same-day revisions must invalidate both replay caches.  A
    # worker that started before invalidation may finish later, so generation
    # fencing must also prevent stale prefetch data from repopulating the cache.
    invalidation_panel = object.__new__(SingleStockBacktestInspectorPanel)
    invalidation_panel._trading_cache_lock = _threading.RLock()
    invalidation_panel._trading_market_cache_generation = 7
    invalidation_panel._trading_consumer_cache_file_identity = (1, 2, 3)
    invalidation_panel._trading_consumer_cache_state = {"market_date": "2026-09-29"}
    invalidation_panel._trading_consumer_cache_view = object()
    invalidation_panel._trading_consumer_cache_key = ("old-consumer", "old-view", "2026-09-29")
    invalidation_panel._trading_ohlcv_cache = _OrderedDict({(("old-consumer", "old-view", "2026-09-29"), "5443"): cache_df})
    invalidation_panel._trading_analysis_cache = _OrderedDict({("old", "5443", "params"): {"cached": True}})
    invalidation_panel._trading_prefetch_tickers = {"5443"}
    invalidation_panel._trading_prefetch_data_ready = _threading.Event()
    next_generation = SingleStockBacktestInspectorPanel._invalidate_trading_market_data_caches(invalidation_panel)
    check("workbench_single_stock_market_data_change_advances_cache_generation", 8, next_generation)
    check("workbench_single_stock_market_data_change_clears_ohlcv_cache", 0, len(invalidation_panel._trading_ohlcv_cache))
    check("workbench_single_stock_market_data_change_clears_analysis_cache", 0, len(invalidation_panel._trading_analysis_cache))
    check("workbench_single_stock_market_data_change_clears_consumer_context", None, invalidation_panel._trading_consumer_cache_key)
    check("workbench_single_stock_market_data_change_releases_old_prefetch_waiters", True, invalidation_panel._trading_prefetch_data_ready.is_set())

    stale_prefetch_panel = object.__new__(SingleStockBacktestInspectorPanel)
    stale_prefetch_panel._trading_cache_lock = _threading.RLock()
    stale_prefetch_panel._trading_market_cache_generation = 2
    stale_prefetch_panel._trading_ohlcv_cache = _OrderedDict()
    stale_prefetch_panel._trading_analysis_cache = _OrderedDict()
    stale_prefetch_panel._trading_prefetch_data_ready = _threading.Event()
    stale_prefetch_panel._trading_prefetch_thread = None
    stale_prefetch_panel._trading_prefetch_pending_rows = None
    stale_prefetch_panel.after = lambda _delay, callback, *args: None
    stale_prefetch_panel._resolve_cached_trading_consumer_context = lambda: (
        {"market_date": "2026-09-30"}, object(), ("consumer-new", "view-new", "2026-09-30")
    )
    with patch.object(single_stock_inspector_module, "build_trading_v2_ohlcv_frames") as stale_bulk_read:
        SingleStockBacktestInspectorPanel._trading_analysis_prefetch_worker(
            stale_prefetch_panel, [{"ticker": "5443"}], generation=1
        )
    check("workbench_single_stock_stale_prefetch_generation_cannot_read_new_market_context", 0, stale_bulk_read.call_count)
    check("workbench_single_stock_stale_prefetch_generation_cannot_repopulate_ohlcv_cache", 0, len(stale_prefetch_panel._trading_ohlcv_cache))

    foreground_panel = object.__new__(SingleStockBacktestInspectorPanel)
    foreground_panel._trading_cache_lock = _threading.RLock()
    foreground_panel._trading_market_cache_generation = 1
    foreground_panel._trading_ohlcv_cache = _OrderedDict()
    foreground_panel._trading_analysis_cache = _OrderedDict()
    foreground_panel._trading_prefetch_thread = None
    foreground_panel._trading_prefetch_data_ready = None
    foreground_panel._trading_prefetch_tickers = set()
    foreground_context = ("consumer-same-day", "view-same-day", "2026-09-30")
    foreground_panel._resolve_cached_trading_consumer_context = lambda: (
        {"market_date": "2026-09-30"}, object(), foreground_context
    )

    def _foreground_load_then_invalidate(*_args, **_kwargs):
        foreground_panel._trading_market_cache_generation = 2
        return cache_df

    with patch.object(
        single_stock_inspector_module,
        "load_trading_v2_sanitized_ohlcv_frame",
        side_effect=_foreground_load_then_invalidate,
    ):
        try:
            SingleStockBacktestInspectorPanel._get_cached_trading_clean_df(
                foreground_panel, foreground_context, "5443", 1, generation=1
            )
        except RuntimeError as exc:
            foreground_generation_rejected = "Market Data" in str(exc)
        else:
            foreground_generation_rejected = False
    check("workbench_single_stock_foreground_load_rejects_generation_change_mid_read", True, foreground_generation_rejected)
    check("workbench_single_stock_foreground_load_cannot_repopulate_stale_ohlcv_cache", 0, len(foreground_panel._trading_ohlcv_cache))

    class _Var:
        def __init__(self, value=""):
            self.value = value
        def set(self, value):
            self.value = value
        def get(self):
            return self.value
    trading_layout_widths = [("runtime", 150), ("identity", 420), ("candidate", 330), ("pending", 220), ("holdings", 280), ("volume", 120)]
    trading_rows_1680 = resolve_single_stock_controls_rows(
        available_width=1680, ordered_widths=trading_layout_widths
    )
    check(
        "workbench_single_stock_trading_controls_stay_one_row_when_they_fit",
        (("runtime", "identity", "candidate", "pending", "holdings", "volume"),),
        trading_rows_1680,
    )
    check(
        "workbench_single_stock_trading_controls_wrap_when_not_enough_width",
        True,
        len(resolve_single_stock_controls_rows(
            available_width=1200, ordered_widths=trading_layout_widths
        )) > 1,
    )
    research_layout_widths = [
        ("runtime", 150),
        ("identity", 420),
        ("candidate", 330),
        ("history", 420),
        ("params", 500),
        ("holdings", 280),
        ("volume", 120),
    ]
    check(
        "workbench_single_stock_research_controls_wrap_only_when_required",
        True,
        len(resolve_single_stock_controls_rows(available_width=1680, ordered_widths=research_layout_widths)) > 1,
    )

    queued = []
    candidate_prefetch_calls = []
    analysis_prefetch_calls = []
    shared_pool_calls = []
    navigation_panel = SimpleNamespace(
        _runtime_domain_var=_Var("Research"),
        _ticker_var=_Var("00938"),
        _trading_candidate_rows_by_ticker={},
        _prefetched_trading_candidate_rows=[],
        _prefetched_trading_candidate_latest_data_date=None,
        _candidate_pool_refresh_token=0,
        _candidate_pool_last_error="old",
        _candidate_pool_checked_identity=None,
        _apply_runtime_domain_controls=lambda: None,
        _apply_trading_candidate_rows=lambda rows, **kwargs: (
            navigation_panel._trading_candidate_rows_by_ticker.update({str(row.get("ticker")): dict(row) for row in rows}),
            shared_pool_calls.append((list(rows), dict(kwargs))),
        ),
        _candidate_snapshot_identity=lambda: ("snapshot",),
        _select_candidate_dropdown_ticker=lambda ticker: None,
        _request_trading_candidate_pool_refresh=lambda: candidate_prefetch_calls.append(True),
        _schedule_trading_analysis_prefetch=lambda rows: analysis_prefetch_calls.append([dict(row) for row in rows]),
        after_idle=lambda callback: queued.append(callback),
        _run_analysis=lambda: None,
    )
    SingleStockBacktestInspectorPanel.open_ticker(
        navigation_panel,
        "2455",
        runtime_domain="trading",
        auto_run=True,
        candidate_row={"ticker": "2455", "kind": "extended_tbd"},
        candidate_rows=[
            {"ticker": "00938", "kind": "extended_tbd"},
            {"ticker": "2455", "kind": "extended_tbd"},
        ],
        candidate_latest_data_date="2026-09-15",
    )
    check("workbench_single_stock_link_keeps_requested_row_ticker", "2455", navigation_panel._ticker_var.get())
    check("workbench_single_stock_link_keeps_requested_candidate_frozen_context", "2455", navigation_panel._trading_candidate_rows_by_ticker.get("2455", {}).get("ticker"))
    check("workbench_single_stock_link_schedules_analysis_without_auxiliary_refresh", 1, len(queued))
    check("workbench_single_stock_link_receives_entire_trading_candidate_pool_immediately", 2, len(shared_pool_calls[0][0]) if shared_pool_calls else 0)
    check("workbench_single_stock_link_does_not_reload_pool_when_trading_center_already_supplied_it", 0, len(candidate_prefetch_calls))
    check("workbench_single_stock_link_warms_shared_pool_analysis_cache", 2, len(analysis_prefetch_calls[0]) if analysis_prefetch_calls else 0)
    check("workbench_single_stock_link_invalidates_older_background_pool_prefetch", 1, navigation_panel._candidate_pool_refresh_token)
    check("workbench_single_stock_link_clears_stale_pool_prefetch_error", None, navigation_panel._candidate_pool_last_error)

    # First cross-panel navigation must survive a lazy factory import without any
    # prior manual interaction with the single-stock panel.
    selected = {"panel_id": "trading_account"}
    selected_calls = []
    constructed = []
    class _FakeNotebook:
        def select(self, host):
            selected_calls.append(host)
            selected["panel_id"] = "single_stock_backtest_inspector"
    lazy_nav = SimpleNamespace(
        _panel_loading={"single_stock_backtest_inspector"},
        _panel_hosts={"single_stock_backtest_inspector": "single-host"},
        _panel_status_labels={"single_stock_backtest_inspector": None},
        _panel_factories={},
        _pending_single_stock_request={"ticker": "2455"},
        _notebook=_FakeNotebook(),
        _selected_panel_id=lambda: selected["panel_id"],
        _schedule_ready_panel_construction=lambda panel_id: constructed.append(panel_id),
    )
    StockToolsWorkbench._finish_panel_load(
        lazy_nav, "single_stock_backtest_inspector", object(), None
    )
    check("workbench_first_trading_link_selects_lazy_single_stock_panel", ["single-host"], selected_calls)
    check("workbench_first_trading_link_constructs_lazy_single_stock_panel", ["single_stock_backtest_inspector"], constructed)

    research_prefetch_apply_calls = []
    research_prefetch_panel = SimpleNamespace(
        _candidate_pool_refresh_token=7,
        _candidate_pool_refresh_thread=object(),
        _candidate_pool_checked_identity=None,
        _candidate_pool_last_error="old",
        _prefetched_trading_candidate_rows=[],
        _prefetched_trading_candidate_latest_data_date=None,
        _runtime_domain_key=lambda: "research",
        _schedule_trading_analysis_prefetch=lambda _rows: None,
        _apply_trading_candidate_rows=lambda *args, **kwargs: research_prefetch_apply_calls.append((args, kwargs)),
        _configure_combobox_popup_geometry=lambda *_args, **_kwargs: None,
        _candidate_combo=object(),
    )
    SingleStockBacktestInspectorPanel._finish_trading_candidate_pool_refresh(
        research_prefetch_panel,
        7,
        ("snapshot",),
        {
            "candidate_rows": [{"ticker": "00938"}, {"ticker": "2455"}],
            "latest_data_date": "2026-09-15",
        },
    )
    check("workbench_single_stock_startup_prefetch_caches_trading_pool_while_research_visible", 2, len(research_prefetch_panel._prefetched_trading_candidate_rows))
    check("workbench_single_stock_startup_prefetch_does_not_pollute_research_candidate_dropdown", 0, len(research_prefetch_apply_calls))

    dropdown_ticker_var = _Var("2455")
    dropdown_value_var = _Var("")
    dropdown_mapping = {}
    dropdown_combo = SimpleNamespace(configure=lambda **_kwargs: None)
    dropdown_panel = SimpleNamespace(
        _ticker_var=dropdown_ticker_var,
        _autosize_combobox=lambda *_args, **_kwargs: None,
    )
    SingleStockBacktestInspectorPanel._apply_scan_dropdown(
        dropdown_panel,
        combo=dropdown_combo,
        value_var=dropdown_value_var,
        mapping=dropdown_mapping,
        display_values=["00938|延續|超限幅 0.00%|勝率 0.0%|次 1", "2455|延續|超限幅 0.00%|勝率 31.0%|次 29"],
        rule_key="candidate",
        sync_ticker=False,
    )
    check("workbench_lazy_candidate_dropdown_does_not_overwrite_opened_ticker", "2455", dropdown_ticker_var.get())

    # AI: Exercise persisted read-model reload without creating a Tk window.
    persisted_rows, persisted_status = [], []
    persisted_panel = SimpleNamespace(
        _reload_proposed_order_rows=lambda rows: persisted_rows.extend(list(rows or [])),
        _proposed_status_var=SimpleNamespace(set=persisted_status.append),
    )
    with (
        patch("services.workbench_ui.trading_account_panel_scanner.get_trading_proposed_order_plan_read_model", return_value={"exists": True, "valid": True, "fresh": True}),
        patch("services.workbench_ui.trading_account_panel_scanner.load_current_trading_proposed_order_plan", return_value={
            "orders": [{"rank": 1, "ticker": "2820"}],
            "account_revision": 0, "sizing_equity": 1_500_000, "reserved_total": 500_000, "cash_after_reservation": 1_000_000,
        }),
    ):
        TradingAccountPanel.refresh_proposed_order_plan(persisted_panel)
    check("workbench_persisted_proposed_plan_reloads_rows", "2820", persisted_rows[0]["ticker"] if persisted_rows else None)
    check_true("workbench_persisted_proposed_plan_refreshes_status", bool(persisted_status and "PROPOSED" in persisted_status[-1]))

    # AI: Completion callbacks now render only compact progress + next-step text;
    # canonical counts/dates remain in the dashboard and state refresh is applied once.
    messages = []
    panel = SimpleNamespace(_operations_next_var=SimpleNamespace(set=messages.append))
    TradingAccountPanel._finish_workflow_success(panel, "params", {"status": "READY"})
    check("workbench_params_completion_is_compact_progress_and_next_step", True, all(
        text in messages[-1] for text in ("DONE", "Params 套用完成", "下一步：3 Scanner 候選")
    ))
    check("workbench_params_completion_has_no_retired_data_or_batch_status", False, any(
        text in messages[-1] for text in ("資料更新完成", "每日流程 1→2→3 完成", "V2 UPDATED")
    ))
    # AI: Obsolete actions must reject even direct internal callers, not
    # silently route to an all-in-one batch or report a false DONE status.
    rejected_actions = []
    for retired_action in ("data", "all"):
        try:
            TradingAccountPanel._run_workflow_command(retired_action, "reuse")
        except ValueError:
            rejected_actions.append((retired_action, "run"))
        try:
            TradingAccountPanel._finish_workflow_success(panel, retired_action, {"status": "READY"})
        except ValueError:
            rejected_actions.append((retired_action, "finish"))
    check("retired_data_all_actions_fail_closed_including_callbacks", 4, len(rejected_actions))

    command_worker_body = panel_source.split("def _execute_trading_command", 1)[1].split("def _finish_trading_command", 1)[0]
    command_finish_body = panel_source.split("def _finish_trading_command", 1)[1].split("def _request_state_refresh", 1)[0]
    workflow_success_body = panel_source.split("def _finish_workflow_success", 1)[1].split("def _current_revision", 1)[0]
    check("workbench_trading_commands_use_single_background_executor", True, "def _submit_trading_command" in panel_source and "self._command_thread = runner.submit(" in panel_source)
    check("workbench_trading_command_worker_never_calls_tk", False, "self.after(" in command_worker_body or "messagebox." in command_worker_body)
    check("workbench_trading_command_builds_one_consolidated_state_bundle", True, "build_trading_account_panel_initial_bundle" in command_worker_body)
    check("workbench_trading_command_finish_applies_bundle_once", 1, command_finish_body.count("self._apply_state_bundle(bundle)"))
    check("workbench_workflow_completion_no_longer_reloads_disk_models", False, "self.refresh_" in workflow_success_body)
    check("workbench_user_refresh_uses_background_executor", True, "def _request_state_refresh" in panel_source and '"全狀態刷新"' in panel_source and "self._submit_trading_command(" in panel_source.split("def _refresh_all_trading_state", 1)[1].split("def _apply_workflow_action_availability", 1)[0])
    fill_confirmation_body = panel_source.split("def _confirm_selected_fill", 1)[1].split("def _cancel_selected_order", 1)[0]
    check("workbench_fill_confirmation_runs_through_background_executor", True, "self._submit_trading_command(" in fill_confirmation_body)
    check("workbench_fill_post_plan_errors_are_traceable", True, "indicator_error = str(exc)" in fill_confirmation_body and "Indicator 計畫刷新失敗" in fill_confirmation_body)
    check("workbench_account_mutations_run_through_background_executor", True, "def _submit_account_mutation" in panel_source and "self._submit_trading_command(" in panel_source.split("def _submit_account_mutation", 1)[1].split("def refresh_account", 1)[0])

    with patch("services.workbench_ui.trading_account_panel_runtime.build_trading_account_panel_initial_bundle", return_value={"operations": (True, {"overall_status": "READY"})}):
        result, command_error, bundle, bundle_error = TradingAccountPanel._execute_trading_command(lambda: {"ok": True}, True)
    check("workbench_background_command_preserves_result", [True, None, None], [bool(result.get("ok")), command_error, bundle_error])
    check("workbench_background_command_returns_consolidated_bundle", True, isinstance(bundle, dict) and "operations" in bundle)

    summary["checks"] = len(results)
    return results, summary


__all__ = [
    "validate_trading_account_state_contract_case",
    "validate_trading_daily_workflow_contract_case",
    "validate_trading_proposed_order_plan_contract_case",
    "validate_trading_pending_order_state_contract_case",
    "validate_trading_confirmed_fill_reconciliation_contract_case",
    "validate_trading_protection_plan_contract_case",
    "validate_trading_protection_order_submission_contract_case",
    "validate_trading_protection_sell_fill_reconciliation_contract_case",
    "validate_trading_position_rollforward_contract_case",
    "validate_trading_indicator_sell_execution_contract_case",
    "validate_trading_operations_status_contract_case",
    "validate_trading_workbench_account_panel_contract_case",
]


def validate_trading_prelive_operational_audit_contract_case(_base_params):
    case_id = "TRADING_PRELIVE_OPERATIONAL_AUDIT"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_prelive')

    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    from core.trading_capabilities import build_trading_capability_snapshot
    from core.trading_market_clock import (
        assert_completed_daily_information_date,
        latest_allowed_completed_daily_date,
        select_latest_completed_daily_date,
        trading_daily_bar_complete_time,
    )
    from services.trading.operational_audit import (
        TRADING_OPERATIONAL_AUDIT_STATUS_LIVE_BLOCKED,
        build_trading_operational_audit,
        run_trading_operational_audit,
    )

    tz = ZoneInfo("Asia/Taipei")
    publish_hour, publish_minute = trading_daily_bar_complete_time()
    after_close = datetime(2026, 9, 5, publish_hour, publish_minute, tzinfo=tz)
    before_provider_publish = after_close - timedelta(minutes=1)
    morning = datetime(2026, 9, 5, 10, 0, tzinfo=tz)
    check("morning_completed_daily_cutoff_excludes_today", "2026-09-04", latest_allowed_completed_daily_date(now=morning))
    check("before_provider_publication_cutoff_excludes_today", "2026-09-04", latest_allowed_completed_daily_date(now=before_provider_publish))
    check("after_provider_publication_grace_allows_today", "2026-09-05", latest_allowed_completed_daily_date(now=after_close))
    check("provider_provisional_today_row_is_ignored_before_cutoff", "2026-09-04", select_latest_completed_daily_date(["2026-09-04", "2026-09-05"], now=morning))
    check("provider_today_row_is_ignored_before_documented_publish", "2026-09-04", select_latest_completed_daily_date(["2026-09-04", "2026-09-05"], now=before_provider_publish))
    check("provider_today_row_is_eligible_after_documented_publish_grace", "2026-09-05", select_latest_completed_daily_date(["2026-09-04", "2026-09-05"], now=after_close))
    try:
        assert_completed_daily_information_date("2026-09-05", now=morning)
    except RuntimeError:
        provisional_rejected = True
    else:
        provisional_rejected = False
    check("intraday_today_information_date_is_rejected", True, provisional_rejected)

    capability = build_trading_capability_snapshot()
    blockers = set(capability.get("live_blocking_capabilities") or [])
    check("daily_position_rollforward_is_implemented_and_no_longer_live_blocker", False, "daily_position_rollforward" in blockers)
    check("indicator_sell_execution_is_implemented_and_no_longer_live_blocker", False, "indicator_sell_execution" in blockers)
    check("completed_daily_bar_seal_is_implemented", True, bool((capability["capabilities"]["completed_daily_bar_seal"]["implemented"])))

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        reduced = root / "data" / "tw_stock_data_vip_reduced"
        reduced.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "Date": ["2026-03-02", "2026-03-03"],
                "Open": [1, 1], "High": [1, 1], "Low": [1, 1], "Close": [1, 1], "Volume": [1, 1],
            }
        ).to_csv(reduced / "2330.csv", index=False)
        audit = build_trading_operational_audit(root)
        check("research_cutoff_breach_blocks_live_readiness", TRADING_OPERATIONAL_AUDIT_STATUS_LIVE_BLOCKED, audit["status"])
        check("research_cutoff_breach_is_reported", True, any("Research reduced dataset 超過 cutoff" in item for item in audit["blockers"]))
        report = run_trading_operational_audit(root)
        check("operational_audit_writes_human_readable_report", True, (root / report["markdown_path"]).is_file())
        check("operational_audit_writes_machine_readable_report", True, (root / report["json_path"]).is_file())

    project_root = Path(__file__).resolve().parents[2]
    panel_source = read_trading_account_panel_source(project_root)
    audit_source = (project_root / "services" / "trading" / "operational_audit.py").read_text(encoding="utf-8")
    check("workbench_exposes_explicit_prelive_audit_action", True, "實盤就緒檢查" in panel_source)
    check("operational_audit_does_not_mutate_trading_state", False, any(token in audit_source for token in ("confirm_trading_", "mutate_trading_", "set_trading_cash_balance(")))

    summary["checks"] = len(results)
    return results, summary


def validate_trading_live_readiness_hardening_contract_case(base_params):
    """Audit-derived guards for actionable signal date and TP retry integrity."""
    case_id = "TRADING_LIVE_READINESS_HARDENING"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_live_readiness')

    from datetime import datetime
    from zoneinfo import ZoneInfo

    from core.file_integrity import atomic_write_json, canonical_json_sha256
    from core.params_io import params_to_json_dict
    from core.price_utils import calc_half_take_profit_sell_qty
    from core.trading_order_state import (
        TRADING_ORDER_PURPOSE_PROTECTION_STOP,
        TRADING_ORDER_PURPOSE_PROTECTION_TP,
        append_ordered_trading_proposal,
        build_empty_trading_order_state,
    )
    from services.trading.fill_reconciliation import (
        confirm_trading_buy_order_fill,
        confirm_trading_protection_sell_order_fill,
    )
    from services.trading.order_state import (
        confirm_trading_order_cancellation,
        resolve_trading_order_state_path,
    )
    from services.trading.protection_order_submission import (
        confirm_trading_protection_oco_submission,
        confirm_trading_protection_leg_submission,
    )
    from services.trading.protection_planning import build_trading_protection_plan
    from services.trading.scanner_state import partition_trading_candidate_rows_for_information_date

    current_row = {
        "ticker": "2330",
        "kind": "buy",
        "trade_date": "2026-09-04",
        "signal_date": "2026-09-02",
        "execution_plan_seed": {"ticker": "2330", "trade_date": "2026-09-04"},
    }
    stale_row = {
        "ticker": "2454",
        "kind": "buy",
        "trade_date": "2026-09-03",
        "signal_date": "2026-09-02",
        "execution_plan_seed": {"ticker": "2454", "trade_date": "2026-09-03"},
    }
    current, stale = partition_trading_candidate_rows_for_information_date(
        [current_row, stale_row], information_date="2026-09-04"
    )
    check("old_ticker_signal_is_not_actionable_on_dataset_latest_date", ["2330"], [row["ticker"] for row in current])
    check("stale_signal_is_explicitly_reported", [{"ticker": "2454", "trade_date": "2026-09-03"}], stale)
    try:
        partition_trading_candidate_rows_for_information_date(
            [{**current_row, "execution_plan_seed": {"ticker": "2330", "trade_date": "2026-09-03"}}],
            information_date="2026-09-04",
        )
    except ValueError:
        seed_mismatch_rejected = True
    else:
        seed_mismatch_rejected = False
    check("candidate_and_execution_seed_date_mismatch_is_fail_fast", True, seed_mismatch_rejected)

    frozen_params = params_to_json_dict(base_params)
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        qty = 100
        tp_target = calc_half_take_profit_sell_qty(qty, base_params.tp_percent)
        if tp_target <= 1:
            raise RuntimeError("synthetic TP target 太小，無法驗 partial-cancel retry")
        reserved = build_buy_ledger_from_price(100.0, qty, base_params)["net_buy_total_milli"]
        order_state = build_empty_trading_order_state(
            timestamp="2026-09-03T09:00:00+08:00", mutation_id="live-hardening-init"
        )
        plan = {
            "plan_fingerprint": "live-hardening-entry-plan",
            "information_date": "2026-09-02",
            "account_revision": int(account["revision"]),
            "selected_params_sha256": canonical_json_sha256(frozen_params),
            "candidate_snapshot_sha256": "live-hardening-candidate",
            "strategy_id": "full_rule_based_no_dl",
            "param_selector": "base_finalist_best",
        }
        proposal = {
            "rank": 1,
            "ticker": "2454",
            "kind": "buy",
            "entry_type": "normal",
            "qty": qty,
            "limit_price": 100.0,
            "reserved_cost_milli": int(reserved),
            "init_sl": 90.0,
            "init_trail": 90.0,
            "target_price": 110.0,
            "entry_atr": 5.0,
            "security_profile": {},
        }
        order_state = append_ordered_trading_proposal(
            order_state,
            order_id="live-hardening-entry",
            proposal=proposal,
            plan=plan,
            timestamp="2026-09-03T09:01:00+08:00",
            mutation_id="live-hardening-submit",
            frozen_params=frozen_params,
        )
        atomic_write_json(resolve_trading_order_state_path(root), order_state)
        bought = confirm_trading_buy_order_fill(
            root,
            order_id="live-hardening-entry",
            fill_qty=qty,
            fill_price=99.0,
            trade_date="2026-09-03",
            expected_order_revision=int(order_state["revision"]),
            expected_account_revision=int(account["revision"]),
        )
        first_plan = build_trading_protection_plan(root)
        first_row = first_plan["positions"][0]
        check("tp_target_is_bound_to_original_entry_qty", tp_target, int(first_row["tp_target_qty"]))
        oco = confirm_trading_protection_oco_submission(
            root,
            ticker="2454",
            expected_order_revision=int(bought["order_revision"]),
            broker_oco_group_id="LIVE-HARDENING-OCO",
            stop_broker_order_id="LIVE-HARDENING-STOP",
            tp_broker_order_id="LIVE-HARDENING-TP",
        )
        tp_order = next(
            row for row in oco["orders"].values()
            if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_TP
        )
        partial_qty = max(1, tp_target // 2)
        partial = confirm_trading_protection_sell_order_fill(
            root,
            order_id=tp_order["order_id"],
            fill_qty=partial_qty,
            fill_price=111.0,
            trade_date="2026-09-04",
            expected_order_revision=int(oco["revision"]),
            expected_account_revision=int(bought["account_revision"]),
        )
        cancelled_tp = confirm_trading_order_cancellation(
            root,
            order_id=tp_order["order_id"],
            expected_revision=int(partial["order_revision"]),
            note="synthetic partial TP broker cancel",
        )
        stop_order = next(
            row for row in cancelled_tp["orders"].values()
            if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_STOP
        )
        cancelled = confirm_trading_order_cancellation(
            root,
            order_id=stop_order["order_id"],
            expected_revision=int(cancelled_tp["revision"]),
            note="synthetic explicit broker OCO stop-peer cancellation",
        )
        retry_plan = build_trading_protection_plan(root)
        retry_row = retry_plan["positions"][0]
        expected_remaining = tp_target - partial_qty
        check("tp_retry_keeps_original_target_after_partial_cancel", expected_remaining, int(retry_row["tp_sell_qty"]))
        check("tp_retry_reports_cumulative_confirmed_qty", partial_qty, int(retry_row["tp_confirmed_qty"]))
        wrong_rederived = calc_half_take_profit_sell_qty(qty - partial_qty, base_params.tp_percent)
        check("tp_retry_is_not_rederived_from_reduced_position", False, int(retry_row["tp_sell_qty"]) == int(wrong_rederived) and int(wrong_rederived) != expected_remaining)

        retry_order_state = confirm_trading_protection_leg_submission(
            root,
            ticker="2454",
            action="TP_HALF",
            expected_order_revision=int(cancelled["revision"]),
            broker_order_id="LIVE-HARDENING-TP-RETRY",
        )
        retry_order = next(
            row for row in retry_order_state["orders"].values()
            if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_TP
            and row.get("broker_order_id") == "LIVE-HARDENING-TP-RETRY"
        )
        completed = confirm_trading_protection_sell_order_fill(
            root,
            order_id=retry_order["order_id"],
            fill_qty=expected_remaining,
            fill_price=112.0,
            trade_date="2026-09-04",
            expected_order_revision=int(retry_order_state["revision"]),
            expected_account_revision=int(partial["account_revision"]),
        )
        final_position = completed["account"]["positions"]["2454"]
        check("fragmented_tp_attempts_complete_canonical_sold_half_once", True, bool(final_position["strategy_management"]["position_state"]["sold_half"]))
        check("fragmented_tp_attempts_sell_exact_original_target", qty - tp_target, int(final_position["broker"]["qty"]))

    summary["checks"] = len(results)
    return results, summary


def validate_trading_stop_remainder_forced_exit_contract_case(base_params):
    """A triggered STOP remains a persistent full-exit obligation until flat."""
    case_id = "TRADING_STOP_REMAINDER_FORCED_EXIT"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_stop_remainder')

    from core.file_integrity import atomic_write_json, canonical_json_sha256
    from core.params_io import params_to_json_dict
    from core.trading_account_state import build_trading_account_read_model
    from core.trading_order_state import (
        TRADING_ORDER_PURPOSE_PROTECTION_STOP,
        TRADING_ORDER_PURPOSE_PROTECTION_STOP_REMAINDER,
        TRADING_ORDER_STATUS_PARTIAL,
        append_ordered_trading_proposal,
        build_empty_trading_order_state,
        build_trading_order_read_model,
    )
    from core.trading_stop_exit_progress import build_trading_stop_exit_progress
    from services.trading.account_state import initialize_trading_account_state, load_trading_account_state
    from services.trading.fill_reconciliation import (
        confirm_trading_buy_order_fill,
        confirm_trading_protection_sell_order_fill,
    )
    from services.trading.operations_status import (
        NEXT_RECONCILE_STOP_REMAINDER,
        NEXT_SUBMIT_STOP_REMAINDER,
        derive_trading_operations_status,
    )
    from services.trading.order_state import (
        confirm_trading_order_cancellation,
        load_trading_order_state,
        resolve_trading_order_state_path,
    )
    from services.trading.protection_order_submission import confirm_trading_protection_leg_submission
    from services.trading.protection_planning import (
        PROTECTION_STOP_REMAINDER_ACTION,
        build_trading_protection_plan,
        get_trading_protection_plan_read_model,
    )

    frozen_params = params_to_json_dict(base_params)
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        account = initialize_trading_account_state(root, cash=1_000_000)
        qty = 100
        reserved = build_buy_ledger_from_price(100.0, qty, base_params)["net_buy_total_milli"]
        state = build_empty_trading_order_state(
            timestamp="2026-09-03T09:00:00+08:00", mutation_id="stop-rem-init"
        )
        entry_plan = {
            "plan_fingerprint": "stop-rem-entry-plan",
            "information_date": "2026-09-02",
            "account_revision": int(account["revision"]),
            "selected_params_sha256": canonical_json_sha256(frozen_params),
            "candidate_snapshot_sha256": "stop-rem-candidate",
            "strategy_id": "full_rule_based_no_dl",
            "param_selector": "base_finalist_best",
        }
        proposal = {
            "rank": 1, "ticker": "2454", "kind": "buy", "entry_type": "normal", "qty": qty,
            "limit_price": 100.0, "reserved_cost_milli": int(reserved), "init_sl": 90.0, "init_trail": 90.0,
            "target_price": 110.0, "entry_atr": 5.0, "security_profile": {},
        }
        state = append_ordered_trading_proposal(
            state, order_id="stop-rem-entry", proposal=proposal, plan=entry_plan,
            timestamp="2026-09-03T09:01:00+08:00", mutation_id="stop-rem-submit", frozen_params=frozen_params,
        )
        atomic_write_json(resolve_trading_order_state_path(root), state)
        bought = confirm_trading_buy_order_fill(
            root, order_id="stop-rem-entry", fill_qty=qty, fill_price=99.0, trade_date="2026-09-03",
            expected_order_revision=int(state["revision"]), expected_account_revision=int(account["revision"]),
        )
        build_trading_protection_plan(root)
        stop_state = confirm_trading_protection_leg_submission(
            root, ticker="2454", action="STOP_FULL", expected_order_revision=int(bought["order_revision"]),
            broker_order_id="STOP-ORIGINAL",
        )
        stop_order = next(
            row for row in stop_state["orders"].values()
            if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_STOP
        )

        first_stop_qty = 20
        partial = confirm_trading_protection_sell_order_fill(
            root, order_id=stop_order["order_id"], fill_qty=first_stop_qty, fill_price=89.0,
            trade_date="2026-09-04", expected_order_revision=int(stop_state["revision"]),
            expected_account_revision=int(bought["account_revision"]),
        )
        partial_stop = partial["orders"]["orders"][stop_order["order_id"]]
        check("original_stop_partial_fill_stays_active_for_broker_reconciliation", TRADING_ORDER_STATUS_PARTIAL, partial_stop["status"])
        check("first_stop_fill_reduces_real_position", qty - first_stop_qty, int(partial["account"]["positions"]["2454"]["broker"]["qty"]))

        progress = build_trading_stop_exit_progress(
            partial["orders"], ticker="2454", entry_order_id="stop-rem-entry"
        )
        forced_key = str(progress.get("forced_exit_key") or "")
        check("any_confirmed_original_stop_fill_latches_forced_exit", True, bool(progress.get("triggered")))
        check("forced_exit_identity_is_persistent_and_nonempty", True, bool(forced_key))
        check("active_original_stop_remaining_matches_current_position", qty - first_stop_qty, int(progress.get("active_exit_remaining_qty") or 0))

        forced_plan_while_active = build_trading_protection_plan(root)
        forced_row = forced_plan_while_active["positions"][0]
        forced_leg = forced_row["legs"][0]
        check("triggered_stop_plan_never_returns_to_waiting_stop", PROTECTION_STOP_REMAINDER_ACTION, forced_leg["action"])
        check("triggered_stop_plan_is_market_full_remainder", ["MARKET", qty - first_stop_qty], [forced_leg["order_type"], int(forced_leg["qty"])])
        check("triggered_stop_plan_removes_take_profit", 1, len(forced_row["legs"]))
        protection_rm = get_trading_protection_plan_read_model(root, recover_pending_fill=False)
        check("active_partial_original_stop_is_not_false_stale_after_position_qty_reduces", [], protection_rm["stale_active_protection_order_ids"])

        def operation_status(order_state, protection_model):
            return derive_trading_operations_status(
                workflow={"latest_data_date": "2026-09-04", "params_ready_for_scan": True, "param_selector": "base_finalist_best"},
                account={"initialized": True, **build_trading_account_read_model(load_trading_account_state(root, required=True))},
                orders=build_trading_order_read_model(order_state),
                candidate={"exists": True, "valid": True, "fresh": True, "candidate_count": 0, "information_date": "2026-09-04"},
                proposed={"exists": True, "valid": True, "fresh": True, "order_count": 0, "information_date": "2026-09-04"},
                protection=protection_model,
                indicator_exit={"exists": True, "fresh": True, "exit_count": 0, "exits": [], "active_indicator_exit_order_count": 0, "active_indicator_exit_tickers": []},
                position_rollforward={"due_tickers": []},
            )

        active_ops = operation_status(partial["orders"], protection_rm)
        check("active_triggered_stop_surfaces_manual_exit_action_without_oms_reconciliation_gate", NEXT_SUBMIT_STOP_REMAINDER, active_ops["next_action_code"])

        try:
            confirm_trading_protection_leg_submission(
                root, ticker="2454", action=PROTECTION_STOP_REMAINDER_ACTION,
                expected_order_revision=int(partial["order_revision"]), broker_order_id="FORCED-TOO-EARLY",
            )
        except RuntimeError:
            active_original_blocks_duplicate = True
        else:
            active_original_blocks_duplicate = False
        check("forced_market_cannot_duplicate_active_original_stop", True, active_original_blocks_duplicate)

        cancelled = confirm_trading_order_cancellation(
            root, order_id=stop_order["order_id"], expected_revision=int(partial["order_revision"]),
            note="synthetic broker cancelled original stop remainder",
        )
        retry_plan = build_trading_protection_plan(root)
        retry_row = retry_plan["positions"][0]
        retry_leg = retry_row["legs"][0]
        check("cancelled_original_stop_rebuilds_market_remainder_not_stop_market", [PROTECTION_STOP_REMAINDER_ACTION, "MARKET"], [retry_leg["action"], retry_leg["order_type"]])
        check("first_forced_market_qty_is_all_current_remaining_position", qty - first_stop_qty, int(retry_leg["qty"]))
        after_cancel_rm = get_trading_protection_plan_read_model(root, recover_pending_fill=False)
        cancelled_ops = operation_status(cancelled, after_cancel_rm)
        check("cancelled_triggered_stop_requires_forced_market_submission", NEXT_SUBMIT_STOP_REMAINDER, cancelled_ops["next_action_code"])

        forced_state = confirm_trading_protection_leg_submission(
            root, ticker="2454", action=PROTECTION_STOP_REMAINDER_ACTION,
            expected_order_revision=int(cancelled["revision"]), broker_order_id="FORCED-1",
        )
        forced_order = next(
            row for row in forced_state["orders"].values()
            if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_STOP_REMAINDER
            and row.get("broker_order_id") == "FORCED-1"
        )
        check("forced_remainder_order_is_market", "MARKET", forced_order["order_type"])
        check("forced_remainder_order_binds_original_trigger_identity", forced_key, forced_order["stop_forced_exit_key"])
        check("first_forced_remainder_attempt_is_one", 1, int(forced_order["stop_forced_exit_attempt"]))

        reloaded = load_trading_order_state(root, required=True)
        restarted_progress = build_trading_stop_exit_progress(
            reloaded, ticker="2454", entry_order_id="stop-rem-entry"
        )
        check("restart_reconstructs_same_forced_exit_obligation_from_order_history", forced_key, restarted_progress["forced_exit_key"])

        forced_partial_qty = 30
        forced_partial = confirm_trading_protection_sell_order_fill(
            root, order_id=forced_order["order_id"], fill_qty=forced_partial_qty, fill_price=88.0,
            trade_date="2026-09-04", expected_order_revision=int(forced_state["revision"]),
            expected_account_revision=int(partial["account_revision"]),
        )
        remaining_after_two_fills = qty - first_stop_qty - forced_partial_qty
        check("forced_market_partial_fill_keeps_same_stop_accounting_lineage", remaining_after_two_fills, int(forced_partial["account"]["positions"]["2454"]["broker"]["qty"]))
        cancelled_forced = confirm_trading_order_cancellation(
            root, order_id=forced_order["order_id"], expected_revision=int(forced_partial["order_revision"]),
            note="synthetic broker cancelled forced remainder",
        )
        second_plan = build_trading_protection_plan(root)
        second_row = second_plan["positions"][0]
        second_leg = second_row["legs"][0]
        check("forced_retry_qty_rebinds_to_entire_current_remaining_position", remaining_after_two_fills, int(second_leg["qty"]))
        second_state = confirm_trading_protection_leg_submission(
            root, ticker="2454", action=PROTECTION_STOP_REMAINDER_ACTION,
            expected_order_revision=int(cancelled_forced["revision"]), broker_order_id="FORCED-2",
        )
        second_order = next(
            row for row in second_state["orders"].values()
            if row.get("purpose") == TRADING_ORDER_PURPOSE_PROTECTION_STOP_REMAINDER
            and row.get("broker_order_id") == "FORCED-2"
        )
        check("forced_retry_increments_attempt_without_changing_obligation_key", [forced_key, 2], [second_order["stop_forced_exit_key"], int(second_order["stop_forced_exit_attempt"])])
        completed = confirm_trading_protection_sell_order_fill(
            root, order_id=second_order["order_id"], fill_qty=remaining_after_two_fills, fill_price=87.0,
            trade_date="2026-09-04", expected_order_revision=int(second_state["revision"]),
            expected_account_revision=int(forced_partial["account_revision"]),
        )
        check("forced_exit_retries_continue_until_position_is_flat", False, "2454" in completed["account"]["positions"])

    project_root = Path(__file__).resolve().parents[2]
    planner_source = (project_root / "services" / "trading" / "indicator_exit_planning.py").read_text(encoding="utf-8")
    submit_source = (project_root / "services" / "trading" / "indicator_exit_order_submission.py").read_text(encoding="utf-8")
    audit_source = (project_root / "services" / "trading" / "operational_audit.py").read_text(encoding="utf-8")
    panel_source = read_trading_account_panel_source(project_root)
    check("indicator_plan_explicitly_skips_stop_forced_exit_lineage", True, "stop_forced_exit_skipped" in planner_source and "build_trading_stop_exit_progress" in planner_source)
    check("indicator_submission_defensively_rejects_already_triggered_stop_lineage", True, "剩餘持股必須沿 STOP forced-exit obligation" in submit_source)
    check("prelive_audit_has_explicit_forced_stop_continuity_gate", True, "trading_stop_forced_exit_continuity" in audit_source)
    check("workbench_exposes_explicit_stop_remainder_market_submission", True, "確認 Stop 剩餘 MARKET 已送單" in panel_source)

    summary["checks"] = len(results)
    return results, summary

def validate_trading_ssot_identity_path_scale_contract_case(base_params):
    """Trading identity, current-state paths, and milli scale have one canonical owner."""
    case_id = "TRADING_SSOT_IDENTITY_PATH_SCALE"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_ssot')

    import ast
    import tempfile
    from pathlib import Path

    from core.event_hash_chain import compute_event_hash
    from core.exit_priority import EXIT_SAME_BAR_PRIORITY_STOP_OVER_TP, resolve_stop_tp_hits
    from core.trading_identity import (
        normalize_trading_date,
        normalize_trading_ticker,
        require_trading_date_after,
    )
    from core.trading_state_paths import (
        resolve_trading_account_state_path as core_account_path,
        resolve_trading_fill_transaction_path as core_fill_path,
        resolve_trading_order_state_path as core_order_path,
    )
    from services.trading.account_state import resolve_trading_account_state_path as service_account_path
    from services.trading.fill_reconciliation import resolve_trading_fill_transaction_path as service_fill_path
    from services.trading.order_state import resolve_trading_order_state_path as service_order_path
    from services.trading.scanner_state import partition_trading_candidate_rows_for_information_date

    sample_event = {"revision": 1, "details": {"x": 2}, "event_hash": "must-not-self-hash"}
    check("account_and_order_event_chain_share_canonical_hash_primitive", compute_event_hash({"revision": 1, "details": {"x": 2}}), compute_event_hash(sample_event))
    check("same_bar_stop_tp_priority_has_single_identity", "STOP_OVER_TP", EXIT_SAME_BAR_PRIORITY_STOP_OVER_TP)
    check("same_bar_stop_dominates_tp_in_canonical_helper", (True, False), resolve_stop_tp_hits(stop_hit=True, tp_hit=True))
    check("ticker_identity_strips_outer_space_and_uppercases", "2330", normalize_trading_ticker(" 2330 "))
    try:
        normalize_trading_ticker("23 30")
    except ValueError:
        embedded_space_rejected = True
    else:
        embedded_space_rejected = False
    check("ticker_identity_rejects_embedded_whitespace", True, embedded_space_rejected)

    try:
        partition_trading_candidate_rows_for_information_date(
            [{"ticker": "23 30", "trade_date": "2026-09-05", "execution_plan_seed": {"ticker": "23 30", "trade_date": "2026-09-05"}}],
            information_date="2026-09-05",
        )
    except ValueError:
        scanner_uses_identity_contract = True
    else:
        scanner_uses_identity_contract = False
    check("scanner_consumes_same_ticker_identity_contract", True, scanner_uses_identity_contract)
    check("canonical_trading_date_normalizer_accepts_iso_date", "2026-09-05", normalize_trading_date("2026-09-05", allow_none=False))
    try:
        require_trading_date_after("2026-09-05", after="2026-09-05", field_name="fill", after_field_name="information")
    except ValueError:
        same_day_chronology_rejected = True
    else:
        same_day_chronology_rejected = False
    check("canonical_trading_chronology_rejects_same_day_signal_and_fill", True, same_day_chronology_rejected)

    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        check("account_service_path_delegates_to_core_owner", core_account_path(root), service_account_path(root))
        check("order_service_path_delegates_to_core_owner", core_order_path(root), service_order_path(root))
        check("fill_journal_service_path_delegates_to_core_owner", core_fill_path(root), service_fill_path(root))
        check("account_current_truth_path_is_canonical", root / "state" / "trading" / "account.json", core_account_path(root))
        check("order_current_truth_path_is_canonical", root / "state" / "trading" / "orders.json", core_order_path(root))
        check("fill_journal_path_is_canonical", root / "state" / "trading" / "fill_transaction.json", core_fill_path(root))

    project_root = Path(__file__).resolve().parents[2]
    scale_modules = [
        project_root / "core" / "position_step.py",
        project_root / "core" / "backtest_core.py",
        project_root / "services" / "trading" / "fill_reconciliation.py",
    ]
    raw_scale_sites = []
    for path in scale_modules:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.BinOp, ast.AugAssign)):
                continue
            op = node.op
            if not isinstance(op, (ast.Div, ast.Mult)):
                continue
            values = []
            if isinstance(node, ast.BinOp):
                values = [node.left, node.right]
            elif isinstance(node, ast.AugAssign):
                values = [node.value]
            if any(isinstance(v, ast.Constant) and isinstance(v.value, (int, float)) and float(v.value) == 1000.0 for v in values):
                raw_scale_sites.append(f"{path.relative_to(project_root)}:{getattr(node, 'lineno', '?')}")
    check("execution_consumers_do_not_rederive_milli_scale_with_raw_1000_arithmetic", [], raw_scale_sites)

    order_planning_source = (project_root / "services" / "trading" / "order_planning.py").read_text(encoding="utf-8")
    # AI: Price display semantics belong to the management owner; the
    # Research accounting adapter reexports its compatibility API only.
    position_step_source = (project_root / "core" / "position_management.py").read_text(encoding="utf-8")
    account_state_source = (project_root / "core" / "trading_account_state.py").read_text(encoding="utf-8")
    order_state_source = (project_root / "core" / "trading_order_state.py").read_text(encoding="utf-8")
    scanner_state_source = (project_root / "services" / "trading" / "scanner_state.py").read_text(encoding="utf-8")
    position_market_source = (project_root / "services" / "trading" / "position_market_context.py").read_text(encoding="utf-8")
    account_service_source = (project_root / "services" / "trading" / "account_state.py").read_text(encoding="utf-8")
    operations_source = (project_root / "services" / "trading" / "operations_status.py").read_text(encoding="utf-8")
    audit_source = (project_root / "services" / "trading" / "operational_audit.py").read_text(encoding="utf-8")
    entry_submission_source = (project_root / "services" / "trading" / "entry_order_submission.py").read_text(encoding="utf-8")
    proposed_state_source = (project_root / "services" / "trading" / "proposed_order_state.py").read_text(encoding="utf-8")
    check("order_planning_has_no_private_duplicate_order_state_path_resolver", False, "def _resolve_trading_order_state_path" in order_planning_source)
    check("account_and_order_state_do_not_duplicate_event_hash_payload_logic", False, "def _event_hash_payload" in account_state_source or "def _event_hash_payload" in order_state_source)
    check("price_state_display_uses_price_semantic_helper_not_money_alias", True, all(fragment in position_step_source for fragment in (
        "milli_to_price(position['highest_high_since_entry_milli'])",
        "milli_to_price(position['trailing_stop_milli'])",
        "milli_to_price(position['sl_milli'])",
    )))
    check("scanner_and_position_market_context_do_not_define_private_trading_date_normalizers", False, "def _normalize_candidate_date" in scanner_state_source or "def normalize_trading_date" in position_market_source)
    check("runtime_account_service_has_no_direct_fill_mutation_bypass", False, "def confirm_trading_strategy_buy_fill(" in account_service_source or "def confirm_trading_sell_fill(" in account_service_source)
    check("operations_reads_proposed_artifact_from_state_contract_not_allocation_producer", True, "from services.trading.proposed_order_state import" in operations_source and "from services.trading.order_planning import" not in operations_source)
    check("prelive_audit_consumes_operations_sell_coverage_ssot", True, "open_position_sell_coverage_safe" in audit_source and "open_position_sell_coverage_blockers" in audit_source)
    check("entry_submission_rechecks_operations_guard_at_broker_submission_boundary", True, "assert_trading_proposed_submission_allowed" in entry_submission_source)
    check("proposed_artifact_contract_is_separate_from_allocation_producer", True, "def load_current_trading_proposed_order_plan" in proposed_state_source and "def build_trading_proposed_order_plan" not in proposed_state_source)

    summary["checks"] = len(results)
    return results, summary



def validate_trading_operational_safety_ssot_contract_case(base_params):
    """Trading allocation/submission/chronology safety must have canonical owners."""
    case_id = "TRADING_OPERATIONAL_SAFETY_SSOT"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_safety_ssot')

    from core.trading_identity import normalize_trading_date, require_trading_date_after

    check("canonical_trading_date_normalizes_iso_date", "2026-09-04", normalize_trading_date("2026-09-04", allow_none=False))
    try:
        require_trading_date_after(
            "2026-09-04",
            after="2026-09-04",
            field_name="fill_date",
            after_field_name="information_date",
        )
    except ValueError:
        same_day_rejected = True
    else:
        same_day_rejected = False
    check("canonical_chronology_rejects_same_day_completed_bar_fill", True, same_day_rejected)

    project_root = Path(__file__).resolve().parents[2]
    order_core = (project_root / "core" / "trading_order_state.py").read_text(encoding="utf-8")
    operations = (project_root / "services" / "trading" / "operations_status.py").read_text(encoding="utf-8")
    planning = (project_root / "services" / "trading" / "order_planning.py").read_text(encoding="utf-8")
    proposed_state = (project_root / "services" / "trading" / "proposed_order_state.py").read_text(encoding="utf-8")
    entry_submission = (project_root / "services" / "trading" / "entry_order_submission.py").read_text(encoding="utf-8")
    generic_order_state = (project_root / "services" / "trading" / "order_state.py").read_text(encoding="utf-8")
    account_service = (project_root / "services" / "trading" / "account_state.py").read_text(encoding="utf-8")
    audit = (project_root / "services" / "trading" / "operational_audit.py").read_text(encoding="utf-8")
    panel = read_trading_account_panel_source(project_root)
    coverage = (project_root / "tools" / "local_regression" / "meta_quality_targets.py").read_text(encoding="utf-8")

    check("core_order_state_consumes_canonical_date_chronology_helpers", True, "require_trading_date_after" in order_core and "require_trading_date_not_before" in order_core)
    check("operations_reads_proposed_state_contract_not_allocation_producer", True, "from services.trading.proposed_order_state import" in operations and "from services.trading.order_planning import" not in operations)
    check("proposed_artifact_contract_has_independent_state_owner", True, "PROPOSED_ORDER_SCHEMA_VERSION" in proposed_state and "def load_current_trading_proposed_order_plan" in proposed_state)
    check("allocation_producer_consumes_operations_canonical_guard_before_and_after_compute", True, planning.count("assert_trading_new_allocation_allowed(") >= 2 and "build_trading_operations_status" in planning)
    check("entry_submission_rechecks_operations_safety_at_ordered_boundary", True, entry_submission.count("assert_trading_proposed_submission_allowed(") >= 2 and "pre_persist_guard=source_guard" in entry_submission)
    check("entry_submission_revalidates_account_proposed_and_param_sources", True, "account_sha_before" in entry_submission and "proposed_sha_before" in entry_submission and "selected_params_sha256" in entry_submission)
    check("generic_order_state_no_longer_owns_entry_submission_orchestration", False, "def confirm_trading_order_submission(" in generic_order_state)
    check("runtime_account_service_has_no_direct_fill_mutation_bypass", False, "def confirm_trading_strategy_buy_fill(" in account_service or "def confirm_trading_sell_fill(" in account_service)
    check("operations_consumes_canonical_stop_progress_owner", True, "is_trading_stop_exit_triggered_from_order_rows" in operations)
    check("prelive_audit_consumes_operations_sell_coverage_instead_of_recomputing", True, "open_position_sell_coverage_safe" in audit and "open_position_sell_coverage_blockers" in audit)
    check("workbench_routes_entry_submission_through_dedicated_safety_service", True, "from services.trading.entry_order_submission import confirm_trading_order_submission" in panel)
    check("new_operational_state_and_submission_modules_are_coverage_targets", True, '"services/trading/entry_order_submission.py"' in coverage and '"services/trading/proposed_order_state.py"' in coverage)

    # Exercise actual isolated state barriers and worker delivery, independent
    # of UI/file layout. These contracts are also directly runnable via unittest.
    import unittest
    from .test_trading_snapshot_tasks import SnapshotTests, BackgroundTaskTests
    from .test_trading_publication_boundaries import JournalGateTests, ConsumerPublicationTests, AccountingRefreshTests
    from .test_market_data_dataset_state_concurrency import DatasetStateConcurrencyTests
    for test_class in (SnapshotTests, BackgroundTaskTests, JournalGateTests, ConsumerPublicationTests, AccountingRefreshTests, DatasetStateConcurrencyTests):
        for method in unittest.defaultTestLoader.getTestCaseNames(test_class):
            test = test_class(method)
            outcome = unittest.TestResult()
            test.run(outcome)
            details = "\n".join(text for _case, text in outcome.failures + outcome.errors)
            check("trading_snapshot_task_" + method, True, outcome.wasSuccessful(), note=details)

    summary["checks"] = len(results)
    return results, summary

def validate_trading_live_reentry_broker_truth_contract_case(base_params):
    """Live re-entry must be rebuilt from broker-confirmed STOP truth and frozen entry voters."""
    case_id = "TRADING_LIVE_REENTRY_BROKER_TRUTH"
    results, summary, check, check_true = bind_synthetic_case(case_id, "trading_live_reentry")

    from core.params_io import params_to_json_dict
    from core.portfolio_param_runtime import build_portfolio_params_signature
    from services.trading.live_reentry import (
        build_trading_live_reentry_candidate_rows,
        build_trading_live_reentry_watch_records,
    )
    from services.trading.strategy_param_runtime import serialize_trading_candidate_member_params
    import services.trading.daily_workflow as daily_workflow
    import services.trading.live_reentry as live_reentry

    params_a = deepcopy(base_params)
    params_b = deepcopy(base_params)
    params_a.use_breakout_reclaim_reentry = True
    params_b.use_breakout_reclaim_reentry = True
    params_b.high_len = int(params_a.high_len) + 5
    payload_a = params_to_json_dict(params_a)
    payload_b = params_to_json_dict(params_b)
    sig_a = build_portfolio_params_signature(params_a)
    sig_b = build_portfolio_params_signature(params_b)

    entry_order = {
        "order_id": "ENTRY-1",
        "side": "BUY",
        "purpose": "ENTRY_BUY",
        "ticker": "2330",
        "ensemble_member_count": 2,
        "ensemble_min_agree": 2,
        "ensemble_member_key": "m1",
        "ensemble_member_keys": ["m1", "m2"],
        "ensemble_member_params_by_key": {"m1": payload_a, "m2": payload_b},
        "ensemble_member_quality_rank_by_key": {},
        "frozen_params": payload_a,
        "fills": [{
            "fill_id": "BUY-1",
            "trade_date": "2026-09-01",
            "confirmed_at": "2026-09-01T10:00:00+08:00",
        }],
    }
    first_position = {
        "ticker": "2330",
        "entry_type": "normal",
        "entry_trade_date": "2026-09-01",
        "entry_fill_price": 100.0,
        "pure_buy_price": 100.0,
        "initial_stop": 90.0,
        "initial_stop_milli": 90_000,
        "sl": 95.0,
        "sl_milli": 95_000,
        "trailing_stop": 95.0,
        "trailing_stop_milli": 95_000,
        "qty": 100,
    }
    stop_order = {
        "order_id": "STOP-1",
        "side": "SELL",
        "purpose": "PROTECTION_STOP",
        "ticker": "2330",
        "entry_order_id": "ENTRY-1",
        "qty": 100,
        "fills": [
            {
                "fill_id": "STOP-F1",
                "trade_date": "2026-09-10",
                "confirmed_at": "2026-09-10T10:00:00+08:00",
                "qty": 40,
                "position_qty_before_fill": 100,
                "position_qty_after_fill": 60,
                "strategy_position_before_fill": dict(first_position),
            },
            {
                "fill_id": "STOP-F2",
                "trade_date": "2026-09-10",
                "confirmed_at": "2026-09-10T10:01:00+08:00",
                "qty": 60,
                "position_qty_before_fill": 60,
                "position_qty_after_fill": 0,
                "strategy_position_before_fill": {**first_position, "qty": 60},
            },
        ],
    }
    order_state = {"orders": {"ENTRY-1": entry_order, "STOP-1": stop_order}}
    empty_account = {"positions": {}}
    with patch.object(live_reentry, "load_trading_order_state", return_value=order_state), patch.object(
        live_reentry, "load_trading_account_state", return_value=empty_account
    ):
        watches = build_trading_live_reentry_watch_records(Path("/tmp/trading-live-reentry"))
    check("full_broker_stop_creates_one_live_reentry_watch", 1, len(watches))
    watch = watches[0]
    check("live_reentry_watch_uses_original_stop_order_qty", 100, watch.get("exit_qty"))
    check("partial_stop_reconciliation_preserves_pre_stop_position_snapshot", 100, (watch.get("position_snapshot") or {}).get("qty"))
    check("live_reentry_watch_preserves_original_voter_keys", ["m1", "m2"], watch.get("member_keys"))
    check("live_reentry_watch_preserves_original_min_agree", 2, watch.get("min_agree"))
    check_true("live_reentry_watch_preserves_both_voter_params", set((watch.get("member_params_by_key") or {})) == {"m1", "m2"})

    partial_only = deepcopy(order_state)
    partial_only["orders"]["STOP-1"]["fills"] = [deepcopy(stop_order["fills"][0])]
    with patch.object(live_reentry, "load_trading_order_state", return_value=partial_only), patch.object(
        live_reentry, "load_trading_account_state", return_value=empty_account
    ):
        check("partial_stop_does_not_start_reentry_watch", [], build_trading_live_reentry_watch_records(Path("/tmp/trading-live-reentry")))

    tp_only = deepcopy(order_state)
    tp_only["orders"]["STOP-1"]["purpose"] = "PROTECTION_TP"
    with patch.object(live_reentry, "load_trading_order_state", return_value=tp_only), patch.object(
        live_reentry, "load_trading_account_state", return_value=empty_account
    ):
        check("tp_fill_does_not_start_reentry_watch", [], build_trading_live_reentry_watch_records(Path("/tmp/trading-live-reentry")))

    later_buy = deepcopy(order_state)
    later_buy["orders"]["ENTRY-2"] = {
        **deepcopy(entry_order),
        "order_id": "ENTRY-2",
        "fills": [{"fill_id": "BUY-2", "trade_date": "2026-09-11", "confirmed_at": "2026-09-11T10:00:00+08:00"}],
    }
    with patch.object(live_reentry, "load_trading_order_state", return_value=later_buy), patch.object(
        live_reentry, "load_trading_account_state", return_value=empty_account
    ):
        check("later_broker_buy_supersedes_old_stop_reentry_watch", [], build_trading_live_reentry_watch_records(Path("/tmp/trading-live-reentry")))

    held_account = {"positions": {"2330": {"broker": {"qty": 100}}}}
    with patch.object(live_reentry, "load_trading_order_state", return_value=order_state), patch.object(
        live_reentry, "load_trading_account_state", return_value=held_account
    ):
        check("currently_held_ticker_suppresses_reentry_watch", [], build_trading_live_reentry_watch_records(Path("/tmp/trading-live-reentry")))

    legacy_ensemble = deepcopy(order_state)
    legacy_ensemble["orders"]["ENTRY-1"].pop("ensemble_member_params_by_key", None)
    with patch.object(live_reentry, "load_trading_order_state", return_value=legacy_ensemble), patch.object(
        live_reentry, "load_trading_account_state", return_value=empty_account
    ):
        try:
            build_trading_live_reentry_watch_records(Path("/tmp/trading-live-reentry"))
        except RuntimeError as exc:
            legacy_fail_closed = "禁止推測 live re-entry" in str(exc)
        else:
            legacy_fail_closed = False
    check("legacy_ensemble_without_voter_lineage_fails_closed", True, legacy_fail_closed)

    candidate_watch = {
        **watch,
        "member_params_by_key": {"m1": payload_a, "m2": payload_b},
        "member_quality_rank_by_key": {},
    }
    fake_frame = pd.DataFrame({
        "Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0],
        "Close": [101.0, 102.0], "Volume": [1000.0, 1000.0],
    }, index=pd.to_datetime(["2026-09-10", "2026-09-11"]))
    from core.market_data_premarket_policy import PremarketEvidenceContext
    from services.trading.premarket_context import TradingPremarketContext
    from .synthetic_market_evidence_fixtures import make_synthetic_premarket_evidence
    from .synthetic_live_reentry_premarket_cases import SyntheticReentryMarketView, run_live_reentry_premarket_checks
    fixture_calendar = ("2026-09-10", "2026-09-11", "2026-09-14")
    fixture_premarket = TradingPremarketContext(
        "2026-09-11", "2026-09-14", fixture_calendar,
        PremarketEvidenceContext.from_payload(make_synthetic_premarket_evidence(["2330"])),
    )
    fixture_view = SyntheticReentryMarketView(fake_frame, fixture_calendar)
    plan = {
        "limit_price": 101.0, "init_sl": 95.0, "init_trail": 95.0, "target_price": 110.0,
        "entry_atr": 2.0, "entry_source": "reentry", "source_entry_order_id": "ENTRY-1",
        "signal_date": "2026-09-11",
    }
    row_template = {
        "ticker": "2330", "kind": "reentry", "sort_value": 1.0,
        "execution_plan_seed": dict(plan), "entry_source": "reentry", "source_entry_order_id": "ENTRY-1",
        "signal_date": "2026-09-11",
    }
    with patch.object(live_reentry, "build_trading_live_reentry_watch_records", return_value=[candidate_watch]), patch.object(
        live_reentry, "open_trading_v2_consumer_view", return_value=fixture_view
    ), patch.object(live_reentry, "resolve_trading_premarket_context", return_value=fixture_premarket
    ), patch.object(live_reentry, "load_trading_v2_sanitized_ohlcv_frame", return_value=fake_frame), patch.object(
        live_reentry, "_replay_member_reentry_signal", return_value=({"source": "reentry"}, plan, True)
    ), patch.object(live_reentry, "run_v16_backtest", return_value={}), patch.object(
        live_reentry, "build_extended_scanner_row_from_plan", return_value=row_template
    ):
        live_rows = build_trading_live_reentry_candidate_rows(
            Path("/tmp/trading-live-reentry"), information_date="2026-09-11"
        )
    check("agreeing_frozen_voters_produce_one_live_reentry_candidate", 1, len(live_rows))
    live_row = live_rows[0]
    check("live_reentry_candidate_identity_is_explicit", "reentry", live_row.get("kind"))
    check("live_reentry_candidate_source_entry_is_preserved", "ENTRY-1", live_row.get("source_entry_order_id"))
    check("live_reentry_candidate_lineage_is_frozen_entry_ensemble", "entry_order_frozen_ensemble", live_row.get("param_lineage_source"))
    check("live_reentry_candidate_reapplies_original_min_agree", 2, live_row.get("ensemble_min_agree"))
    check("live_reentry_candidate_records_two_votes", 2, live_row.get("ensemble_vote_count"))
    persisted_lineage = serialize_trading_candidate_member_params(live_row)
    check_true("live_reentry_candidate_persists_both_voter_params", set(persisted_lineage) == {"m1", "m2"})
    check_true("live_reentry_candidate_preserves_representative_signature", str(live_row.get("params_signature") or "") in {sig_a, sig_b})
    check("live_reentry_candidate_uses_original_reclaim_date", "2026-09-11", live_row.get("signal_date"))

    # One entry-order ensemble may have members that reclaim on different days.
    # Re-entry can only reform min-agree when the underlying reclaim signal is
    # the SAME dated event; ticker-only agreement must not reappear here.
    def _different_reclaim_dates(*, params, **_kwargs):
        replay_plan = dict(plan)
        replay_plan["signal_date"] = (
            "2026-09-10" if int(params.high_len) == int(params_a.high_len) else "2026-09-11"
        )
        return {"source": "reentry"}, replay_plan, True

    def _row_from_reclaim_plan(**kwargs):
        candidate_plan = dict(kwargs["candidate_plan"])
        return {
            **row_template,
            "execution_plan_seed": candidate_plan,
            "signal_date": candidate_plan["signal_date"],
        }

    with patch.object(live_reentry, "build_trading_live_reentry_watch_records", return_value=[candidate_watch]), patch.object(
        live_reentry, "open_trading_v2_consumer_view", return_value=fixture_view
    ), patch.object(live_reentry, "resolve_trading_premarket_context", return_value=fixture_premarket
    ), patch.object(live_reentry, "load_trading_v2_sanitized_ohlcv_frame", return_value=fake_frame), patch.object(
        live_reentry, "_replay_member_reentry_signal", side_effect=_different_reclaim_dates
    ), patch.object(live_reentry, "run_v16_backtest", return_value={}), patch.object(
        live_reentry, "build_extended_scanner_row_from_plan", side_effect=_row_from_reclaim_plan
    ):
        split_reclaim_rows = build_trading_live_reentry_candidate_rows(
            Path("/tmp/trading-live-reentry"), information_date="2026-09-11"
        )
    check("different_reclaim_dates_cannot_combine_frozen_voter_quorum", 0, len(split_reclaim_rows))

    from core.file_integrity import canonical_json_sha256
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING
    from core.trading_order_state import build_empty_trading_order_state, append_ordered_trading_proposal, validate_trading_order_state
    from services.trading.proposed_order_state import (
        PROPOSED_ORDER_SCHEMA_VERSION,
        PROPOSED_ORDER_STATUS,
        load_current_trading_proposed_order_plan,
        resolve_trading_proposed_orders_json_path,
    )
    from services.trading.strategy_param_runtime import resolve_trading_candidate_frozen_params

    persisted_live_row = {**live_row, "ensemble_member_params_by_key": persisted_lineage}
    representative_params, representative_lineage = resolve_trading_candidate_frozen_params(persisted_live_row)
    representative_payload = params_to_json_dict(representative_params)
    reentry_proposal = {
        **persisted_live_row,
        "rank": 1,
        "qty": 100,
        "limit_price": 101.0,
        "reserved_cost_milli": 10_100_000,
        "init_sl": 95.0,
        "init_trail": 95.0,
        "target_price": 110.0,
        "entry_atr": 2.0,
        "entry_type": "reentry",
        "kind": "reentry",
        "ensemble_member_params_by_key": persisted_lineage,
    }
    order_plan = {
        "plan_fingerprint": "plan-live-reentry",
        "information_date": "2026-09-11",
        "account_revision": 0,
        "selected_params_sha256": "a" * 64,
        "candidate_snapshot_sha256": "b" * 64,
        "strategy_id": "synthetic",
        "param_selector": "synthetic",
    }
    order_state_seed = build_empty_trading_order_state(timestamp="2026-09-11T15:00:00+08:00", mutation_id="init")
    ordered_state = append_ordered_trading_proposal(
        order_state_seed, order_id="REENTRY-ORDER-1", proposal=reentry_proposal, plan=order_plan,
        timestamp="2026-09-11T15:01:00+08:00", mutation_id="ordered", frozen_params=representative_payload,
    )
    validate_trading_order_state(ordered_state)
    ordered = ordered_state["orders"]["REENTRY-ORDER-1"]
    check("reentry_order_identity_survives_submission", "reentry", ordered.get("entry_type"))
    check("reentry_order_source_entry_survives_submission", "ENTRY-1", ordered.get("source_entry_order_id"))
    check("reentry_order_frozen_lineage_source_survives_submission", "entry_order_frozen_ensemble", ordered.get("param_lineage_source"))
    check("reentry_order_preserves_original_min_agree", 2, ordered.get("ensemble_min_agree"))
    check_true("reentry_order_persists_all_agreeing_voter_params", set(ordered.get("ensemble_member_params_by_key") or {}) == {"m1", "m2"})
    check("reentry_order_frozen_params_match_representative_member", representative_payload, ordered.get("frozen_params"))
    check("reentry_order_representative_key_matches_candidate", live_row.get("ensemble_member_key"), representative_lineage.get("member_key"))

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        proposed_path = resolve_trading_proposed_orders_json_path(temp_root)
        proposed_path.parent.mkdir(parents=True, exist_ok=True)
        proposed_payload = {
            "schema_version": PROPOSED_ORDER_SCHEMA_VERSION,
            "status": PROPOSED_ORDER_STATUS,
            "runtime_domain": RUNTIME_DOMAIN_TRADING,
            "information_date": "2026-09-11",
            "strategy_id": "synthetic",
            "param_selector": "synthetic",
            "selected_params_sha256": "a" * 64,
            "candidate_snapshot_sha256": "b" * 64,
            "account_revision": 0,
            "param_member_count": 8,
            "param_min_agree": 5,
            "orders": [reentry_proposal],
        }
        from .trading_premarket_fixtures import publish_trading_premarket_fixture
        from core.market_data_premarket_policy import load_premarket_evidence_context
        from services.trading.premarket_context import TradingPremarketContext
        publish_trading_premarket_fixture(temp_root, tickers=[reentry_proposal["ticker"]], effective_from="2026-09-11")
        proposed_payload["premarket_eligibility"] = TradingPremarketContext(
            "2026-09-11", "2026-09-14", ("2026-09-11", "2026-09-14"),
            load_premarket_evidence_context(temp_root),
        ).receipt()
        proposed_payload["plan_fingerprint"] = canonical_json_sha256(proposed_payload)
        atomic_write_json(proposed_path, proposed_payload)
        loaded_proposed = load_current_trading_proposed_order_plan(temp_root, require_current=False)
    check("reentry_proposed_order_allows_frozen_row_level_ensemble_identity", "reentry", loaded_proposed["orders"][0].get("entry_type"))
    check("reentry_proposed_order_row_min_agree_is_independent_of_current_artifact", 2, loaded_proposed["orders"][0].get("ensemble_min_agree"))

    historical_reentry = {
        "ticker": "2330", "kind": "extended", "sort_value": 9.0,
        "execution_plan_seed": {"entry_source": "reentry"},
    }
    normal_row = {
        "ticker": "2317", "kind": "buy", "sort_value": 1.0,
        "execution_plan_seed": {"entry_source": "normal"},
    }
    member = {"member_key": "m1", "member_index": 1, "params_obj": params_a, "params_signature": sig_a}
    fake_scan = {"scanned_tickers": ["2330", "2317"], "candidate_rows": [historical_reentry, normal_row], "elapsed_time": 0.1}
    with patch.object(daily_workflow, "run_daily_scanner", return_value=fake_scan):
        filtered = daily_workflow._run_trading_scanner_param_runtime(
            runtime={"data_dir": Path("/tmp/trading-live-reentry"), "param_members": [member], "param_min_agree": 1},
            output_dir=Path("/tmp/trading-live-reentry/out"),
            expected_scanned_tickers=["2330", "2317"],
            prepared_frames={"2330": fake_frame, "2317": fake_frame},
        )
    check("historical_scanner_reentry_is_not_live_candidate_truth", ["2317"], [row.get("ticker") for row in filtered.get("candidate_rows") or []])

    project_root = Path(__file__).resolve().parents[2]
    fill_source = (project_root / "services" / "trading" / "fill_reconciliation.py").read_text(encoding="utf-8")
    consumer_source = (project_root / "services" / "trading" / "market_data_consumer.py").read_text(encoding="utf-8")
    consumer_promotion_source = (project_root / "services" / "trading" / "market_data_consumer_promotion.py").read_text(encoding="utf-8")
    check_true("stop_fill_persists_pre_fill_strategy_snapshot", "strategy_position_before_fill=stop_snapshot" in fill_source)
    check_true("stop_fill_persists_before_after_broker_qty", "position_qty_before_fill=position_qty_before_fill" in fill_source and "position_qty_after_fill=position_qty_after_fill" in fill_source)
    check_true("reentry_tickers_are_kept_in_v2_training_membership", "set(required_reentry)" in consumer_source and "required_reentry_tickers" in consumer_source)
    check_true("market_update_derives_reentry_data_obligations_from_broker_truth", "resolve_trading_live_reentry_required_tickers" in consumer_promotion_source)
    check("market_data_consumer_has_no_hardcoded_active_strategy_identity", False, 'get_trading_data_dependency_spec("full_rule_based_no_dl")' in consumer_source)
    check_true("market_data_consumer_uses_canonical_trading_strategy_identity", "get_trading_strategy_profile().strategy_id" in consumer_source)

    run_live_reentry_premarket_checks(check, check_true)
    summary["checks"] = len(results)
    return results, summary


def validate_trading_market_data_lineage_contract_case(base_params):
    """Trading V2 Data→Params→Scanner lineage is identity-bound and fail-closed."""
    case_id = "TRADING_MARKET_DATA_LINEAGE"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'trading_data_lineage')

    from core.file_integrity import canonical_json_sha256, compute_file_sha256
    from core.params_io import params_to_json_dict
    from core.runtime_domains import RUNTIME_DOMAIN_TRADING, resolve_runtime_domain_paths
    from core.trading_policy import get_trading_strategy_profile, resolve_trading_selected_strategy_param_path
    import services.trading.daily_workflow as daily_workflow
    import services.trading.strategy_param_training as param_training
    from services.trading.market_data_consumer import (
        TRADING_V2_CONSUMER_STATE_RELATIVE_PATH,
        get_trading_v2_consumer_state_sha256,
        load_trading_v2_consumer_state,
    )
    from services.trading.scanner_state import (
        load_trading_candidate_snapshot,
        load_trading_scanner_runtime,
        resolve_trading_candidate_snapshot_path,
    )
    from services.trading.strategy_param_state import (
        load_trading_strategy_param_binding,
        publish_trading_strategy_param_binding,
    )

    profile = get_trading_strategy_profile()
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        paths = resolve_runtime_domain_paths(
            root, domain=RUNTIME_DOMAIN_TRADING, dataset_profile=profile.dataset_profile
        )
        legacy_data_dir = Path(paths.data_dir)
        legacy_data_dir.mkdir(parents=True)
        csv_path = legacy_data_dir / "2330.csv"
        base_frame = pd.DataFrame({
            "Date": ["2026-09-03", "2026-09-04"],
            "Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0],
            "Close": [101.0, 102.0], "Volume": [1000, 1100],
        })
        base_frame.to_csv(csv_path, index=False)
        original_legacy_bytes = csv_path.read_bytes()

        selected_path = Path(resolve_trading_selected_strategy_param_path(root))
        selected_path.parent.mkdir(parents=True, exist_ok=True)
        selected_path.write_text(json.dumps(_build_synthetic_trading_pit_param_payload(
            members=[{"member_index": 1, "seed": 1, "params": params_to_json_dict(base_params)}],
            selector=profile.param_selector,
            meta={"selected_model_mode": "trade", "walk_forward_policy": {"latest_data_date": "2026-09-04"}},
        ), ensure_ascii=False), encoding="utf-8")

        _publish_synthetic_trading_input_lineage(
            root,
            market_date="2026-09-04",
            current_universe_tickers=["2330"],
        )
        consumer = load_trading_v2_consumer_state(root, required=True, verify_current_view=True)
        binding = load_trading_strategy_param_binding(
            root, required=True, verify_current=True, verify_dataset_content=True
        )
        runtime = load_trading_scanner_runtime(root, verify_dataset_content=True)
        consumer_state_sha = get_trading_v2_consumer_state_sha256(root)
        check("params_bind_exact_v2_view_identity", consumer["source_view_fingerprint"], binding["market_data_source_view_fingerprint"])
        check("scanner_runtime_consumes_same_v2_view_identity", binding["market_data_source_view_fingerprint"], runtime["market_data_source_view_fingerprint"])
        check("params_bind_exact_v2_consumer_state_sha", consumer_state_sha, binding["market_data_consumer_state_sha256"])
        check("scanner_runtime_consumes_same_v2_consumer_state_sha", consumer_state_sha, runtime["market_data_consumer_state_sha256"])
        check("scanner_runtime_reports_v2_market_data_source", "trading_market_data_v2_historical_latest_view", runtime["market_data_source"])

        changed_legacy = base_frame.copy()
        changed_legacy.loc[1, "Close"] = 999.0
        changed_legacy.to_csv(csv_path, index=False)
        legacy_ignored = load_trading_scanner_runtime(root, verify_dataset_content=True)
        check("legacy_csv_content_drift_no_longer_changes_v2_lineage", runtime["market_data_source_view_fingerprint"], legacy_ignored["market_data_source_view_fingerprint"])
        check("legacy_csv_content_drift_no_longer_changes_v2_consumer_state_sha", runtime["market_data_consumer_state_sha256"], legacy_ignored["market_data_consumer_state_sha256"])
        csv_path.write_bytes(original_legacy_bytes)

        legacy_snapshot_path = root / "state" / "trading" / "market_data_snapshot.json"
        legacy_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_snapshot_path.write_text('{"obsolete": true}', encoding="utf-8")
        legacy_snapshot_ignored = load_trading_scanner_runtime(root, verify_dataset_content=True)
        check("retired_legacy_snapshot_file_no_longer_changes_v2_lineage", runtime["market_data_source_view_fingerprint"], legacy_snapshot_ignored["market_data_source_view_fingerprint"])

        consumer_state_path = root / TRADING_V2_CONSUMER_STATE_RELATIVE_PATH
        original_consumer_state = consumer_state_path.read_bytes()
        _mutate_synthetic_trading_v2_consumer_membership(root, ticker="9999")
        try:
            load_trading_strategy_param_binding(
                root, required=True, verify_current=True, verify_dataset_content=True
            )
        except RuntimeError:
            v2_state_invalidates_params = True
        else:
            v2_state_invalidates_params = False
        check("v2_consumer_state_change_invalidates_existing_params_binding", True, v2_state_invalidates_params)
        try:
            load_trading_scanner_runtime(root, verify_dataset_content=True)
        except RuntimeError:
            v2_state_invalidates_scanner = True
        else:
            v2_state_invalidates_scanner = False
        check("v2_consumer_state_change_invalidates_scanner_runtime", True, v2_state_invalidates_scanner)
        consumer_state_path.write_bytes(original_consumer_state)

        fake_scan = {
            "count_scanned": 1, "elapsed_time": 0.01, "count_history_qualified": 1,
            "count_skipped_insufficient": 0, "count_sanitized_candidates": 0, "max_workers": 1,
            "pool_start_method": "spawn", "scanner_issue_log_path": None,
            "scanned_tickers": ["2330"],
            "candidate_rows": [{
                "ticker": "2330", "trade_date": "2026-09-04", "signal_date": "2026-09-04", "kind": "buy", "sort_value": 1.0,
                "expected_value": 0.2,
                "execution_plan_seed": {
                    "ticker": "2330", "trade_date": "2026-09-04", "limit_price": 102.0,
                    "init_sl": 98.0, "init_trail": 99.0, "target_price": 106.0, "entry_atr": 2.0,
                },
            }],
        }

        def _scan_and_mutate(*_args, **_kwargs):
            _mutate_synthetic_trading_v2_consumer_membership(root, ticker="9999")
            return fake_scan

        with patch.object(daily_workflow, "run_daily_scanner", side_effect=_scan_and_mutate):
            try:
                daily_workflow.run_trading_candidate_scan(project_root=root)
            except RuntimeError:
                scan_toctou_rejected = not resolve_trading_candidate_snapshot_path(root).is_file()
            else:
                scan_toctou_rejected = False
        check("scanner_refuses_publish_when_v2_consumer_state_changes_during_scan", True, scan_toctou_rejected)
        consumer_state_path.write_bytes(original_consumer_state)

        def _optimizer_and_mutate(**_kwargs):
            _mutate_synthetic_trading_v2_consumer_membership(root, ticker="9999")
            return {
                "status": "READY",
                "selected_params_path": str(selected_path),
                "manifest_path": str(selected_path.parent / "manifest.json"),
            }

        with patch.object(param_training, "run_static_strategy_parameter_training", side_effect=_optimizer_and_mutate):
            try:
                param_training.run_trading_strategy_param_training(project_root=root, environ={})
            except RuntimeError as exc:
                params_toctou_rejected = "consumer state" in str(exc) or "view identity" in str(exc)
            else:
                params_toctou_rejected = False
        check("params_producer_refuses_publish_when_v2_consumer_state_changes_during_training", True, params_toctou_rejected)
        consumer_state_path.write_bytes(original_consumer_state)
        publish_trading_strategy_param_binding(root)

        with patch.object(daily_workflow, "run_daily_scanner", return_value=fake_scan):
            daily_workflow.run_trading_candidate_scan(project_root=root)

        from services.trading.proposed_order_state import (
            PROPOSED_ORDER_SCHEMA_VERSION,
            PROPOSED_ORDER_STATUS,
            load_current_trading_proposed_order_plan,
            resolve_trading_proposed_orders_json_path,
        )
        account = initialize_trading_account_state(root, cash=500_000)
        current_runtime = load_trading_scanner_runtime(root, verify_dataset_content=True)
        proposed_payload = {
            "schema_version": PROPOSED_ORDER_SCHEMA_VERSION,
            "status": PROPOSED_ORDER_STATUS,
            "runtime_domain": "trading",
            "information_date": current_runtime["latest_data_date"],
            "strategy_id": current_runtime["profile"].strategy_id,
            "param_selector": current_runtime["profile"].param_selector,
            "selected_params_sha256": current_runtime["selected_params_sha256"],
            "param_member_count": int(current_runtime["member_count"]),
            "param_min_agree": int(current_runtime["param_min_agree"]),
            "candidate_snapshot_sha256": compute_file_sha256(resolve_trading_candidate_snapshot_path(root)),
            "account_revision": int(account["revision"]),
            "reserved_total": 0.0,
            "orders": [],
        }
        proposed_payload["plan_fingerprint"] = canonical_json_sha256(proposed_payload)
        atomic_write_json(resolve_trading_proposed_orders_json_path(root), proposed_payload)

        _mutate_synthetic_trading_v2_consumer_membership(root, ticker="9999")
        try:
            load_trading_candidate_snapshot(root, require_current=True)
        except RuntimeError:
            candidate_v2_drift_rejected = True
        else:
            candidate_v2_drift_rejected = False
        check("candidate_currentness_rechecks_v2_consumer_state_identity", True, candidate_v2_drift_rejected)
        try:
            load_current_trading_proposed_order_plan(root, require_current=True)
        except RuntimeError:
            proposed_v2_drift_rejected = True
        else:
            proposed_v2_drift_rejected = False
        check("proposed_order_currentness_rechecks_v2_consumer_state_identity", True, proposed_v2_drift_rejected)
        consumer_state_path.write_bytes(original_consumer_state)

    summary["checks"] = len(results)
    return results, summary
