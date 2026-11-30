"""Trading account-aware proposed-order planning using canonical portfolio reservation semantics."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd

from config.execution_policy import DEFAULT_PORTFOLIO_MAX_POSITIONS, DEFAULT_PORTFOLIO_ROTATION
from core.capital_policy import resolve_portfolio_sizing_equity, resolve_scanner_live_capital
from core.console_report import project_relative_display_path
from core.entry_plans import resize_candidate_plan_to_capital
from core.exact_accounting import (
    build_buy_ledger_from_price,
    calc_average_price_from_total_milli,
    milli_to_money,
)
from core.file_integrity import (
    atomic_write_json,
    atomic_write_text,
    canonical_json_sha256,
    compute_file_sha256,
)
from core.portfolio_entry_selection import (
    build_reserved_candidate_order_plan,
    reorder_candidates_for_resource_aware_quality,
    select_resource_aware_action_candidates,
)
from core.portfolio_fast_data import calc_mark_to_market_equity, pack_static_market_data
from core.runtime_domains import RUNTIME_DOMAIN_TRADING
from services.trading.account_state import load_trading_account_state
from services.trading.market_data_consumer import load_trading_v2_sanitized_ohlcv_frame, open_trading_v2_consumer_view
from services.trading.premarket_context import (
    require_trading_lifecycle_observations, resolve_trading_premarket_context,
)
from services.trading.proposed_order_state import (
    PROPOSED_ORDER_SCHEMA_VERSION,
    PROPOSED_ORDER_STATUS,
    get_trading_proposed_order_plan_read_model,
    load_current_trading_proposed_order_plan,
    resolve_trading_proposed_orders_dir,
    resolve_trading_proposed_orders_json_path,
    resolve_trading_proposed_orders_text_path,
)
from services.trading.operations_status import (
    assert_trading_new_allocation_allowed,
    build_trading_operations_status,
)
from services.trading.strategy_param_runtime import resolve_trading_candidate_frozen_params
from services.trading.scanner_state import (
    load_trading_candidate_snapshot,
    load_trading_scanner_runtime,
    resolve_trading_candidate_snapshot_path,
)

def _position_security_profile(record: dict[str, Any]):
    management = record.get("strategy_management") or {}
    state = management.get("position_state")
    if isinstance(state, dict):
        return state.get("security_profile")
    return None


def _build_account_mark_inputs(*, project_root: Path, state: dict[str, Any], information_date: str, view=None):
    target_date = pd.Timestamp(information_date)
    portfolio: dict[str, dict[str, Any]] = {}
    all_dfs_fast: dict[str, dict[pd.Timestamp, dict[str, float]]] = {}
    marks: list[dict[str, Any]] = []
    view = view if view is not None else open_trading_v2_consumer_view(project_root)

    for ticker, record in sorted((state.get("positions") or {}).items()):
        broker = record.get("broker") or {}
        qty = int(broker.get("qty") or 0)
        if qty <= 0:
            continue
        df = load_trading_v2_sanitized_ohlcv_frame(
            view,
            ticker=str(ticker),
            through_date=information_date,
            min_rows=1,
        )
        usable = df.loc[df.index <= target_date]
        if usable.empty:
            raise RuntimeError(f"Trading 持股 {ticker} 在 {information_date} 前沒有合法收盤價")
        mark_date = pd.Timestamp(usable.index[-1])
        require_trading_lifecycle_observations(
            project_root, view=view, ticker=ticker, frame=usable,
            start_date=mark_date.strftime("%Y-%m-%d"), through_date=information_date,
        )
        mark_close = float(usable["Close"].iloc[-1])
        remaining_cost_milli = int(broker.get("remaining_cost_basis_milli") or 0)
        average_cost = calc_average_price_from_total_milli(remaining_cost_milli, qty)
        portfolio[str(ticker)] = {
            "ticker": str(ticker),
            "qty": qty,
            "entry": average_cost,
            "pure_buy_price": average_cost,
            "last_px": mark_close,
            "security_profile": _position_security_profile(record),
        }
        all_dfs_fast[str(ticker)] = pack_static_market_data(usable)
        marks.append({
            "ticker": str(ticker),
            "qty": qty,
            "mark_date": mark_date.date().isoformat(),
            "mark_close": mark_close,
        })
    return portfolio, all_dfs_fast, marks

def _build_allocator_candidate(row: dict[str, Any], *, sizing_equity: float, params) -> dict[str, Any] | None:
    seed = row.get("execution_plan_seed")
    if not isinstance(seed, dict):
        raise RuntimeError(f"Trading Scanner 候選缺少 canonical execution_plan_seed: {row.get('ticker')}")

    ticker = str(row.get("ticker") or seed.get("ticker") or "").strip()
    if not ticker:
        raise RuntimeError("Trading Scanner 候選缺少 ticker")

    # Scanner already owns the canonical reference sizing for this signal.
    # The account allocator may cash-cap that frozen quantity when resources
    # compete, but it must not create a second full-size quantity merely because
    # current account equity differs from scanner_live_capital.
    qty = int(row.get("proj_qty") or 0)
    if qty <= 0:
        # Backward-compatible snapshot fallback: reconstruct the Scanner-sized
        # plan with Scanner capital, never with current account equity.
        fallback_plan = resize_candidate_plan_to_capital(
            dict(seed),
            float(seed.get("sizing_capital") or resolve_scanner_live_capital(params)),
            params,
        )
        qty = 0 if fallback_plan is None else int(fallback_plan.get("qty") or 0)
        if qty <= 0:
            return None
    limit_price = seed.get("limit_price", row.get("limit_price"))
    if limit_price is None:
        raise RuntimeError(f"Trading Scanner 候選缺少 canonical limit_price: {ticker}")
    limit_price = float(limit_price)
    ledger = build_buy_ledger_from_price(limit_price, qty, params)
    kind = str(row.get("kind") or "")
    candidate_type = "normal" if kind == "buy" else kind
    scanner_sizing_capital = seed.get("sizing_capital")
    return {
        "ticker": ticker,
        "type": candidate_type,
        "kind": kind,
        "limit_px": limit_price,
        "init_sl": seed.get("init_sl"),
        "init_trail": seed.get("init_trail"),
        "target_price": seed.get("target_price"),
        "entry_atr": seed.get("entry_atr"),
        "security_profile": deepcopy(seed.get("security_profile")),
        "trade_date": seed.get("trade_date", row.get("trade_date")),
        "signal_date": row.get("signal_date"),
        "qty": qty,
        "proj_cost_milli": int(ledger["net_buy_total_milli"]),
        "proj_cost": milli_to_money(int(ledger["net_buy_total_milli"])),
        "sizing_capital": (float(scanner_sizing_capital) if scanner_sizing_capital is not None else float(sizing_equity)),
        "max_qty": seed.get("max_qty"),
        "orig_limit": seed.get("orig_limit", limit_price),
        "orig_atr": seed.get("orig_atr", seed.get("entry_atr")),
        "entry_source": seed.get("entry_source", candidate_type),
        "is_orderable": True,
        "params_obj": params,
        "params_signature": str(row.get("params_signature") or ""),
        "ensemble_member_key": str(row.get("ensemble_member_key") or ""),
        "ensemble_vote_count": int(row.get("ensemble_vote_count") or 1),
        "ensemble_min_agree": int(row.get("ensemble_min_agree") or 1),
        "ensemble_member_count": int(row.get("ensemble_member_count") or 1),
        "ensemble_member_keys": list(row.get("ensemble_member_keys") or []),
        "ensemble_member_params_by_key": deepcopy(row.get("ensemble_member_params_by_key") or {}),
        "ensemble_member_quality_rank_by_key": deepcopy(row.get("ensemble_member_quality_rank_by_key") or {}),
        "param_lineage_source": str(row.get("param_lineage_source") or "current_selected_artifact"),
        "source_entry_order_id": row.get("source_entry_order_id"),
        "sort_value": row.get("sort_value"),
        "ev": row.get("expected_value", row.get("ev")),
        "expected_value": row.get("expected_value", row.get("ev")),
        "use_breakout_quality_ranking": bool(row.get("use_breakout_quality_ranking", False)),
        "breakout_quality_ranking_policy": row.get("breakout_quality_ranking_policy"),
        "breakout_quality_ranking_options": dict(row.get("breakout_quality_ranking_options") or {}),
    }


def _render_proposed_orders_text(payload: dict[str, Any]) -> str:
    lines = [
        "Trading Proposed Orders",
        "=" * 80,
        f"Status        : {payload['status']}",
        f"Information   : {payload['information_date']}",
        f"Account rev   : {payload['account_revision']}",
        f"Cash          : {payload['cash']:,.2f}",
        f"Sizing equity : {payload['sizing_equity']:,.2f}",
        f"Positions     : {payload['occupied_positions']}/{payload['max_positions']}",
        f"Free slots    : {payload['free_slots']}",
        f"Reserved      : {payload['reserved_total']:,.2f}",
        f"Cash remain   : {payload['cash_after_reservation']:,.2f}",
        "",
        "注意：這是盤前建議掛單，不代表已送單或已成交。",
        "說明：新訊號／再進場的停利線是盤前策略參考；延續／延續(TBD) 的停利線欄沿用 inherited shadow completion barrier。",
        "      是否建立券商 TP 仍由成交後 entry order frozen params 的 tp_percent 決定；tp_percent=0 時不建立 TP 券商單。",
        "",
    ]
    orders = list(payload.get("orders") or [])
    if not orders:
        lines.append("今日沒有可建立的建議買單。")
    else:
        lines.append("#  股票      類型          限價      股數       預留資金       Stop       停利線")
        for row in orders:
            lines.append(
                f"{int(row['rank']):>2} {str(row['ticker']):<8} {str(row['kind']):<12} "
                f"{float(row['limit_price']):>9.2f} {int(row['qty']):>8,d} "
                f"{float(row['reserved_cost']):>13,.2f} "
                f"{float(row['init_sl']):>10.2f} {float(row['target_price']):>11.2f}"
            )
    return "\n".join(lines) + "\n"


def build_trading_proposed_order_plan(*, project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    runtime = load_trading_scanner_runtime(root)
    operations = build_trading_operations_status(root)
    assert_trading_new_allocation_allowed(operations)
    snapshot_path = resolve_trading_candidate_snapshot_path(root)
    snapshot = load_trading_candidate_snapshot(root, require_current=True)
    candidate_snapshot_sha = compute_file_sha256(snapshot_path)
    current_param_sha = compute_file_sha256(runtime["selected_path"])

    state = load_trading_account_state(root, required=True)
    if state.get("cash_milli") is None:
        raise RuntimeError("Trading cash 尚未設定，不能建立建議掛單")
    account_revision = int(state["revision"])
    cash = milli_to_money(int(state["cash_milli"]))
    max_positions = int(DEFAULT_PORTFOLIO_MAX_POSITIONS)
    if str(DEFAULT_PORTFOLIO_ROTATION).strip().lower() != "off":
        raise RuntimeError("Trading proposed-order allocator 本輪只支援 canonical Rotation=off")
    occupied = len(state.get("positions") or {})
    free_slots = max(0, max_positions - occupied)

    view = open_trading_v2_consumer_view(root)
    premarket = resolve_trading_premarket_context(
        root, view=view, information_date=str(runtime["latest_data_date"]),
    )

    portfolio, all_dfs_fast, marks = _build_account_mark_inputs(
        project_root=root,
        state=state,
        information_date=str(runtime["latest_data_date"]),
        view=view,
    )
    sizing_equity = float(
        calc_mark_to_market_equity(
            cash,
            portfolio,
            all_dfs_fast,
            pd.Timestamp(runtime["latest_data_date"]),
            runtime["params"],
        )
    )
    sizing_equity = float(
        resolve_portfolio_sizing_equity(
            sizing_equity,
            float(runtime["params"].initial_capital),
            runtime["params"],
        )
    )

    held_tickers = {str(ticker) for ticker in (state.get("positions") or {}).keys()}
    allocator_candidates: list[dict[str, Any]] = []
    skipped_held: list[str] = []
    skipped_zero_qty: list[str] = []
    skipped_premarket: list[str] = []
    for raw_row in list(snapshot.get("candidate_rows") or []):
        row = dict(raw_row)
        ticker = str(row.get("ticker") or "").strip()
        if ticker in held_tickers:
            skipped_held.append(ticker)
            continue
        if not premarket.permits(ticker):
            skipped_premarket.append(ticker)
            continue
        candidate_params, _representative_member = resolve_trading_candidate_frozen_params(row)
        candidate = _build_allocator_candidate(row, sizing_equity=sizing_equity, params=candidate_params)
        if candidate is None:
            skipped_zero_qty.append(ticker)
            continue
        allocator_candidates.append(candidate)

    resource_order, resource_diag = reorder_candidates_for_resource_aware_quality(
        allocator_candidates,
        available_cash=cash,
        sizing_equity=sizing_equity,
        pre_market_occupied=occupied,
        max_positions=max_positions,
        params=runtime["params"],
    )
    action_candidates = select_resource_aware_action_candidates(resource_order, resource_diag)
    reservation = build_reserved_candidate_order_plan(
        action_candidates,
        available_cash=cash,
        sizing_equity=sizing_equity,
        free_slots=free_slots,
        params=runtime["params"],
    )

    orders = []
    for rank, (row, plan) in enumerate(zip(reservation["selected_rows"], reservation["selected_plans"]), 1):
        orders.append({
            "rank": rank,
            "ticker": str(row["ticker"]),
            "signal_date": str(row.get("signal_date") or ""),
            "kind": str(row.get("kind") or row.get("type") or ""),
            "limit_price": float(plan["limit_price"]),
            "qty": int(plan["qty"]),
            "reserved_cost_milli": int(plan["reserved_cost_milli"]),
            "reserved_cost": float(plan["reserved_cost"]),
            "init_sl": float(plan["init_sl"]),
            "init_trail": float(plan["init_trail"]),
            "target_price": float(plan["target_price"]),
            "entry_atr": None if plan.get("entry_atr") is None else float(plan["entry_atr"]),
            "entry_type": str(row.get("entry_source") or row.get("type") or row.get("kind") or "normal"),
            "security_profile": deepcopy(plan.get("security_profile")),
            "execution_plan_seed": deepcopy(plan),
            "signal_lineage": deepcopy(row.get("signal_lineage")),
            "sort_value": row.get("sort_value"),
            "expected_value": row.get("expected_value", row.get("ev")),
            "params_signature": str(row.get("params_signature") or ""),
            "ensemble_member_key": str(row.get("ensemble_member_key") or ""),
            "ensemble_vote_count": int(row.get("ensemble_vote_count") or 1),
            "ensemble_min_agree": int(row.get("ensemble_min_agree") or 1),
            "ensemble_member_count": int(row.get("ensemble_member_count") or 1),
            "ensemble_member_keys": list(row.get("ensemble_member_keys") or []),
            "ensemble_member_params_by_key": deepcopy(row.get("ensemble_member_params_by_key") or {}),
            "ensemble_member_quality_rank_by_key": deepcopy(row.get("ensemble_member_quality_rank_by_key") or {}),
            "param_lineage_source": str(row.get("param_lineage_source") or "current_selected_artifact"),
            "source_entry_order_id": row.get("source_entry_order_id"),
            "use_breakout_quality_ranking": bool(row.get("use_breakout_quality_ranking", False)),
            "breakout_quality_ranking_policy": row.get("breakout_quality_ranking_policy"),
            "breakout_quality_ranking_options": deepcopy(row.get("breakout_quality_ranking_options") or {}),
        })

    latest_state = load_trading_account_state(root, required=True)
    if int(latest_state["revision"]) != account_revision:
        raise RuntimeError("Trading account 在建立建議掛單期間已變更；禁止使用 stale allocation，請重跑")
    if compute_file_sha256(runtime["selected_path"]) != current_param_sha:
        raise RuntimeError("Trading selected strategy params 在建立建議掛單期間已變更；請重跑")
    if compute_file_sha256(snapshot_path) != candidate_snapshot_sha:
        raise RuntimeError("Trading candidate snapshot 在建立建議掛單期間已變更；請重跑")
    latest_operations = build_trading_operations_status(root)
    assert_trading_new_allocation_allowed(latest_operations)

    reserved_total_milli = int(reservation["reserved_cost_milli"])
    payload_core = {
        "schema_version": PROPOSED_ORDER_SCHEMA_VERSION,
        "status": PROPOSED_ORDER_STATUS,
        "runtime_domain": RUNTIME_DOMAIN_TRADING,
        "strategy_id": runtime["profile"].strategy_id,
        "param_selector": runtime["profile"].param_selector,
        "information_date": str(runtime["latest_data_date"]),
        "execution_date": premarket.execution_date,
        "premarket_eligibility": premarket.receipt(),
        "account_revision": account_revision,
        "selected_params_sha256": current_param_sha,
        "param_member_count": int(runtime["member_count"]),
        "param_min_agree": int(runtime["param_min_agree"]),
        "candidate_snapshot_sha256": candidate_snapshot_sha,
        "max_positions": max_positions,
        "rotation": str(DEFAULT_PORTFOLIO_ROTATION),
        "occupied_positions": occupied,
        "free_slots": free_slots,
        "cash_milli": int(state["cash_milli"]),
        "cash": cash,
        "sizing_equity": sizing_equity,
        "reserved_total_milli": reserved_total_milli,
        "reserved_total": milli_to_money(reserved_total_milli),
        "cash_after_reservation_milli": int(reservation["remaining_cash_milli"]),
        "cash_after_reservation": milli_to_money(int(reservation["remaining_cash_milli"])),
        "held_tickers_skipped": sorted(set(skipped_held)),
        "zero_qty_candidates_skipped": sorted(set(skipped_zero_qty)),
        "premarket_excluded_tickers": sorted(set(skipped_premarket)),
        "position_marks": marks,
        "orders": orders,
        "account_mutated": False,
        "confirmed": False,
    }
    payload = {**payload_core, "plan_fingerprint": canonical_json_sha256(payload_core)}
    json_path = resolve_trading_proposed_orders_json_path(root)
    text_path = resolve_trading_proposed_orders_text_path(root)
    atomic_write_json(json_path, payload)
    atomic_write_text(text_path, _render_proposed_orders_text(payload))
    return {
        **deepcopy(payload),
        "json_path": project_relative_display_path(json_path, project_root=root),
        "text_path": project_relative_display_path(text_path, project_root=root),
    }


__all__ = [
    "PROPOSED_ORDER_SCHEMA_VERSION",
    "PROPOSED_ORDER_STATUS",
    "resolve_trading_proposed_orders_dir",
    "resolve_trading_proposed_orders_json_path",
    "resolve_trading_proposed_orders_text_path",
    "load_current_trading_proposed_order_plan",
    "get_trading_proposed_order_plan_read_model",
    "build_trading_proposed_order_plan",
]
