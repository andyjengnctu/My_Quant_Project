import pandas as pd

from filters.breakout_quality import runtime as _breakout_quality_runtime_adapter

from core.backtest_core import run_v16_backtest
from core.market_data_premarket_policy import MarketEvidenceBlocked
from core.buy_sort import calc_buy_sort_value
from core.config import get_buy_sort_method
from core.data_utils import get_required_min_rows, resolve_latest_trade_date_from_frame, sanitize_ohlcv_dataframe
from core.exact_accounting import calc_entry_total_cost
from core.capital_policy import resolve_scanner_live_capital
from core.price_utils import calc_reference_candidate_qty, can_execute_half_take_profit
from core.trade_plans import build_normal_candidate_plan
from core.signal_utils import extract_precomputed_signals as _build_precomputed_signals
from core.scanner_display import build_scanner_sort_probe_text
from .runtime_common import is_insufficient_data_error
from services.market_data.research_execution_context import bind_research_execution_context


def _build_sanitize_issue(ticker, sanitize_stats):
    invalid_row_count = int(sanitize_stats.get('invalid_row_count', 0))
    duplicate_date_count = int(sanitize_stats.get('duplicate_date_count', 0))
    dropped_row_count = int(sanitize_stats.get('dropped_row_count', 0))
    if dropped_row_count <= 0:
        return None
    return (
        f"{ticker}: 清洗移除 {dropped_row_count} 列 "
        f"(異常OHLCV={invalid_row_count}, 重複日期={duplicate_date_count})"
    )


def _build_stat_str(*, expected_value, win_rate_pct, trade_count, asset_growth_pct, sort_value):
    return build_scanner_sort_probe_text(
        ev=expected_value,
        win_rate=win_rate_pct,
        trade_count=trade_count,
        asset_growth_pct=asset_growth_pct,
        sort_value=sort_value,
        method=get_buy_sort_method(),
    )


def _calc_sort_value(*, expected_value, proj_cost, win_rate_pct, trade_count, asset_growth_pct, prev_close=None, limit_price=None):
    return calc_buy_sort_value(
        get_buy_sort_method(),
        expected_value,
        0.0 if proj_cost is None else proj_cost,
        win_rate_pct / 100.0,
        trade_count,
        asset_growth_pct,
        prev_close=prev_close,
        limit_price=limit_price,
    )


def _normalize_scanner_trade_date(value):
    if value is None:
        return None
    # AI: Scanner artifacts cross process/JSON boundaries; persist calendar dates in one stable form.
    return pd.Timestamp(value).date().isoformat()


def _normalize_execution_plan_seed(candidate_plan, *, ticker, trade_date):
    if not isinstance(candidate_plan, dict):
        return None
    keys = (
        'limit_price', 'init_sl', 'init_trail', 'target_price', 'entry_atr',
        'security_profile', 'max_qty', 'orig_limit', 'orig_atr', 'entry_source',
        'entry_ref_price', 'shadow_entry_price', 'continuation_invalidation_barrier',
        'continuation_completion_barrier', 'shadow_position_state', 'sizing_capital',
    )
    seed = {key: candidate_plan.get(key) for key in keys if candidate_plan.get(key) is not None}
    seed['ticker'] = str(ticker)
    seed['trade_date'] = _normalize_scanner_trade_date(trade_date)
    return seed


def _build_scanner_row(*, kind, ticker, expected_value, win_rate_pct, trade_count, asset_growth_pct, proj_cost, detail, sanitize_issue, prev_close=None, limit_price=None, execution_plan_seed=None, trade_date=None, signal_date=None, proj_qty=None):
    sort_value = _calc_sort_value(
        expected_value=expected_value,
        proj_cost=proj_cost,
        win_rate_pct=win_rate_pct,
        trade_count=trade_count,
        asset_growth_pct=asset_growth_pct,
        prev_close=prev_close,
        limit_price=limit_price,
    )
    stat_str = _build_stat_str(
        expected_value=expected_value,
        win_rate_pct=win_rate_pct,
        trade_count=trade_count,
        asset_growth_pct=asset_growth_pct,
        sort_value=sort_value,
    )
    return {
        'kind': kind,
        'ticker': ticker,
        'proj_cost': proj_cost,
        'proj_qty': proj_qty,
        'ev': expected_value,
        'expected_value': expected_value,
        'sort_value': sort_value,
        'prev_close': prev_close,
        'limit_price': limit_price,
        'text': f"{ticker:<6} | {stat_str} | {detail}",
        'sanitize_issue': sanitize_issue,
        'win_rate': win_rate_pct,
        'trade_count': trade_count,
        'asset_growth': asset_growth_pct,
        'trade_date': _normalize_scanner_trade_date(trade_date),
        'signal_date': _normalize_scanner_trade_date(signal_date),
        'execution_plan_seed': execution_plan_seed,
    }


def _build_extended_like_row(*, ticker, expected_value, win_rate_pct, trade_count, asset_growth_pct, params, trade_date, sanitize_issue, candidate_plan, orderable_today, label_prefix, kind_if_orderable, prev_close=None):
    limit_price = candidate_plan.get('limit_price') if candidate_plan is not None else None
    init_sl = candidate_plan.get('init_sl') if candidate_plan is not None else None
    proj_cost = None
    barrier_parts = []
    if limit_price is not None and not pd.isna(limit_price):
        barrier_parts.append(f"{label_prefix}掛單:{float(limit_price):>6.2f}")
    else:
        barrier_parts.append(f"{label_prefix}掛單:-")

    invalidation_barrier = candidate_plan.get('continuation_invalidation_barrier') if candidate_plan is not None else None
    completion_barrier = candidate_plan.get('continuation_completion_barrier') if candidate_plan is not None else None
    shadow_entry_price = None
    if candidate_plan is not None:
        shadow_entry_price = candidate_plan.get('shadow_entry_price', candidate_plan.get('entry_ref_price'))
    if shadow_entry_price is not None and not pd.isna(shadow_entry_price):
        barrier_parts.append(f"Shadow買進:{float(shadow_entry_price):>6.2f}")
    if invalidation_barrier is not None and not pd.isna(invalidation_barrier):
        barrier_parts.append(f"失效線:{float(invalidation_barrier):>6.2f}")
    if completion_barrier is not None and not pd.isna(completion_barrier):
        barrier_parts.append(f"達標線:{float(completion_barrier):>6.2f}")

    proj_qty = 0
    if limit_price is not None and init_sl is not None and not pd.isna(limit_price) and not pd.isna(init_sl):
        proj_qty = calc_reference_candidate_qty(limit_price, init_sl, params, ticker=ticker, trade_date=trade_date)
        if proj_qty > 0:
            proj_cost = calc_entry_total_cost(limit_price, proj_qty, params)
            barrier_parts.append(f"參考投入:{proj_cost:>7,.0f}")
            if not can_execute_half_take_profit(proj_qty, params.tp_percent):
                barrier_parts.append("半倉停利:股數不足")

    if kind_if_orderable == 'extended_tbd':
        barrier_parts.append("需確認實際投組是否已買入")

    if orderable_today and proj_qty > 0:
        kind = kind_if_orderable
    else:
        kind = 'candidate'
        if not orderable_today:
            barrier_parts.append("今日不可掛單")
        elif proj_qty == 0:
            barrier_parts.append("股數不足，今日不掛單")
        else:
            barrier_parts.append("今日延續觀察")

    return _build_scanner_row(
        kind=kind,
        ticker=ticker,
        expected_value=expected_value,
        win_rate_pct=win_rate_pct,
        trade_count=trade_count,
        asset_growth_pct=asset_growth_pct,
        proj_cost=proj_cost,
        proj_qty=proj_qty,
        detail=' | '.join(barrier_parts),
        sanitize_issue=sanitize_issue,
        prev_close=prev_close,
        limit_price=limit_price,
        execution_plan_seed=_normalize_execution_plan_seed(candidate_plan, ticker=ticker, trade_date=trade_date),
        trade_date=trade_date,
        signal_date=(candidate_plan or {}).get('signal_date'),
    )


def build_extended_scanner_row_from_plan(
    *,
    ticker,
    stats,
    params,
    trade_date,
    candidate_plan,
    orderable_today,
    label_prefix,
    kind_if_orderable,
    sanitize_issue=None,
):
    """Build a scanner row from an externally-owned canonical extended/reentry plan."""

    if not stats or not bool(stats.get("is_candidate")) or candidate_plan is None:
        return None
    return _build_extended_like_row(
        ticker=ticker,
        expected_value=float(stats["expected_value"]),
        win_rate_pct=float(stats["win_rate"]),
        trade_count=int(stats["trade_count"]),
        asset_growth_pct=float(stats.get("asset_growth", 0.0)),
        params=params,
        trade_date=trade_date,
        sanitize_issue=sanitize_issue,
        candidate_plan=candidate_plan,
        orderable_today=bool(orderable_today),
        label_prefix=label_prefix,
        kind_if_orderable=kind_if_orderable,
        prev_close=stats.get("close_last"),
    )


def build_history_qualified_row_from_stats(*, ticker, stats, params, sanitize_stats, trade_date=None):
    if not stats or not stats['is_candidate']:
        return None

    has_terminal_position = bool(stats.get('hasOpenPositionAtEnd')) or int(stats.get('current_position', 0) or 0) > 0

    sanitize_issue = _build_sanitize_issue(ticker, sanitize_stats)
    expected_value = float(stats['expected_value'])
    win_rate_pct = float(stats['win_rate'])
    trade_count = int(stats['trade_count'])
    asset_growth_pct = float(stats.get('asset_growth', 0.0))
    prev_close = stats.get('close_last')

    extended_candidate = stats.get('extended_candidate_today')
    extended_orderable_today = bool(stats.get('extended_orderable_today', extended_candidate is not None))
    extended_candidate_tbd = stats.get('extended_candidate_tbd_today')
    has_actionable_signal = stats['is_setup_today'] or extended_candidate is not None or extended_candidate_tbd is not None

    if has_terminal_position:
        if extended_candidate_tbd is None:
            return None
        extended_tbd_orderable_today = bool(stats.get('extended_tbd_orderable_today', True))
        return _build_extended_like_row(
            ticker=ticker,
            expected_value=expected_value,
            win_rate_pct=win_rate_pct,
            trade_count=trade_count,
            asset_growth_pct=asset_growth_pct,
            params=params,
            trade_date=trade_date,
            sanitize_issue=sanitize_issue,
            candidate_plan=extended_candidate_tbd,
            orderable_today=extended_tbd_orderable_today,
            label_prefix='延續(TBD)',
            kind_if_orderable='extended_tbd',
            prev_close=prev_close,
        )

    if stats['is_setup_today']:
        normal_candidate_plan = build_normal_candidate_plan(
            stats['buy_limit'],
            stats.get('entry_atr'),
            resolve_scanner_live_capital(params),
            params,
            ticker=ticker,
            trade_date=trade_date,
        )
        proj_qty = calc_reference_candidate_qty(stats['buy_limit'], stats['stop_loss'], params, ticker=ticker, trade_date=trade_date)
        if proj_qty > 0:
            proj_cost = calc_entry_total_cost(stats['buy_limit'], proj_qty, params)
            half_tp_note = " | 半倉停利:股數不足" if not can_execute_half_take_profit(proj_qty, params.tp_percent) else ""
            detail = f"限價買進:{stats['buy_limit']:>6.2f} | 參考投入:{proj_cost:>7,.0f}{half_tp_note}"
            kind = 'buy'
        else:
            proj_cost = 0.0
            detail = "新訊號成立 | 股數不足，今日不掛單"
            kind = 'candidate'
        return _build_scanner_row(
            kind=kind,
            ticker=ticker,
            expected_value=expected_value,
            win_rate_pct=win_rate_pct,
            trade_count=trade_count,
            asset_growth_pct=asset_growth_pct,
            proj_cost=proj_cost,
            proj_qty=proj_qty,
            detail=detail,
            sanitize_issue=sanitize_issue,
            prev_close=prev_close,
            limit_price=stats['buy_limit'],
            execution_plan_seed=_normalize_execution_plan_seed(normal_candidate_plan, ticker=ticker, trade_date=trade_date),
            trade_date=trade_date,
            signal_date=trade_date,
        )

    if extended_candidate is not None:
        return _build_extended_like_row(
            ticker=ticker,
            expected_value=expected_value,
            win_rate_pct=win_rate_pct,
            trade_count=trade_count,
            asset_growth_pct=asset_growth_pct,
            params=params,
            trade_date=trade_date,
            sanitize_issue=sanitize_issue,
            candidate_plan=extended_candidate,
            orderable_today=extended_orderable_today,
            label_prefix='延續',
            kind_if_orderable='extended',
            prev_close=prev_close,
        )

    extended_tbd_orderable_today = bool(stats.get('extended_tbd_orderable_today', extended_candidate_tbd is not None))
    if extended_candidate_tbd is not None:
        return _build_extended_like_row(
            ticker=ticker,
            expected_value=expected_value,
            win_rate_pct=win_rate_pct,
            trade_count=trade_count,
            asset_growth_pct=asset_growth_pct,
            params=params,
            trade_date=trade_date,
            sanitize_issue=sanitize_issue,
            candidate_plan=extended_candidate_tbd,
            orderable_today=extended_tbd_orderable_today,
            label_prefix='延續(TBD)',
            kind_if_orderable='extended_tbd',
            prev_close=prev_close,
        )

    return _build_scanner_row(
        kind='candidate',
        ticker=ticker,
        expected_value=expected_value,
        win_rate_pct=win_rate_pct,
        trade_count=trade_count,
        asset_growth_pct=asset_growth_pct,
        proj_cost=None,
        detail='僅歷績符合：今日無新訊號 / 延續掛單',
        sanitize_issue=sanitize_issue,
        trade_date=trade_date,
    )


def build_scanner_response_from_stats(*, ticker, stats, params, sanitize_stats, trade_date=None):
    history_row = build_history_qualified_row_from_stats(
        ticker=ticker,
        stats=stats,
        params=params,
        sanitize_stats=sanitize_stats,
        trade_date=trade_date,
    )
    if history_row is None:
        return None

    if history_row['kind'] not in ('buy', 'extended', 'extended_tbd'):
        return ('candidate', None, None, None, None, ticker, history_row['sanitize_issue'])

    return (
        history_row['kind'],
        history_row['proj_cost'],
        history_row['expected_value'],
        history_row['sort_value'],
        history_row['text'],
        history_row['ticker'],
        history_row['sanitize_issue'],
    )



def process_prepared_stock_actionable_detail(
    df, ticker, params, sanitize_stats=None, *, include_lifecycle_evidence=False
):
    bind_research_execution_context({ticker: df})
    sanitize_stats = sanitize_stats or {}
    precomputed_signals = _build_precomputed_signals(df)
    stats = run_v16_backtest(
        df, params, precomputed_signals=precomputed_signals, ticker=ticker,
        **({'include_tracking_evidence': True} if include_lifecycle_evidence else {}),
    )
    trade_date = resolve_latest_trade_date_from_frame(df)
    row = build_history_qualified_row_from_stats(
        ticker=ticker,
        stats=stats,
        params=params,
        sanitize_stats=sanitize_stats,
        trade_date=trade_date,
    )
    if row is None and not include_lifecycle_evidence:
        return None
    detailed = dict(row) if row is not None else {
        'ticker': ticker, 'trade_date': _normalize_scanner_trade_date(trade_date),
        'kind': 'not_qualified',
    }
    detailed['status'] = detailed['kind']
    if include_lifecycle_evidence:
        # AI: Backtest owns the signal state and its termination. Historical
        # eligibility is not evidence of termination; return both independently.
        detailed['canonical_tracking_evidence'] = {
            'through_date': _normalize_scanner_trade_date(trade_date),
            'tracked_signal_date': _normalize_scanner_trade_date(
                stats.get('tracked_signal_date_at_end')
            ),
            'today_new_signal_date': (
                _normalize_scanner_trade_date(trade_date)
                if bool(stats.get('is_setup_today')) else None
            ),
        }
    return detailed


def process_prepared_stock(df, ticker, params, sanitize_stats=None):
    bind_research_execution_context({ticker: df})
    sanitize_stats = sanitize_stats or {}
    precomputed_signals = _build_precomputed_signals(df)
    stats = run_v16_backtest(df, params, precomputed_signals=precomputed_signals, ticker=ticker)
    trade_date = resolve_latest_trade_date_from_frame(df)
    return build_scanner_response_from_stats(ticker=ticker, stats=stats, params=params, sanitize_stats=sanitize_stats, trade_date=trade_date)


def process_prepared_history_qualified_stock(df, ticker, params, sanitize_stats=None):
    bind_research_execution_context({ticker: df})
    sanitize_stats = sanitize_stats or {}
    precomputed_signals = _build_precomputed_signals(df)
    stats = run_v16_backtest(df, params, precomputed_signals=precomputed_signals, ticker=ticker)
    trade_date = resolve_latest_trade_date_from_frame(df)
    history_row = build_history_qualified_row_from_stats(
        ticker=ticker,
        stats=stats,
        params=params,
        sanitize_stats=sanitize_stats,
        trade_date=trade_date,
    )
    if history_row is None:
        return None
    history_row['status'] = history_row['kind']
    return history_row


def process_raw_stock_frame(raw_df, ticker, params):
    try:
        min_rows_needed = get_required_min_rows(params)
        df, sanitize_stats = sanitize_ohlcv_dataframe(raw_df, ticker, min_rows=min_rows_needed)
        return process_prepared_stock(df, ticker, params, sanitize_stats=sanitize_stats)
    except MarketEvidenceBlocked:
        raise
    except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as e:
        if is_insufficient_data_error(e):
            return ('skip_insufficient', None, None, None, None, ticker, None)
        raise RuntimeError(f"{ticker} 處理失敗 | {type(e).__name__}: {e}") from e


def process_raw_stock_frame_actionable_detail(
    raw_df, ticker, params, *, include_lifecycle_evidence=False
):
    try:
        min_rows_needed = get_required_min_rows(params)
        df, sanitize_stats = sanitize_ohlcv_dataframe(raw_df, ticker, min_rows=min_rows_needed)
        return process_prepared_stock_actionable_detail(
            df, ticker, params, sanitize_stats=sanitize_stats,
            include_lifecycle_evidence=include_lifecycle_evidence,
        )
    except MarketEvidenceBlocked:
        raise
    except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as e:
        if is_insufficient_data_error(e):
            return {'status': 'skip_insufficient', 'ticker': ticker, 'sanitize_issue': None}
        raise RuntimeError(f"{ticker} 處理失敗 | {type(e).__name__}: {e}") from e


def process_raw_history_qualified_stock_frame(raw_df, ticker, params):
    try:
        min_rows_needed = get_required_min_rows(params)
        df, sanitize_stats = sanitize_ohlcv_dataframe(raw_df, ticker, min_rows=min_rows_needed)
        return process_prepared_history_qualified_stock(df, ticker, params, sanitize_stats=sanitize_stats)
    except MarketEvidenceBlocked:
        raise
    except (ValueError, KeyError, IndexError, TypeError, RuntimeError) as e:
        if is_insufficient_data_error(e):
            return {'status': 'skip_insufficient', 'ticker': ticker, 'sanitize_issue': None}
        raise RuntimeError(f"{ticker} 處理失敗 | {type(e).__name__}: {e}") from e


def process_single_stock(file_path, ticker, params):
    try:
        return process_raw_stock_frame(pd.read_csv(file_path), ticker, params)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise RuntimeError(f"{ticker} 處理失敗 | {type(e).__name__}: {e}") from e


def process_single_stock_actionable_detail(file_path, ticker, params):
    try:
        return process_raw_stock_frame_actionable_detail(pd.read_csv(file_path), ticker, params)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise RuntimeError(f"{ticker} 處理失敗 | {type(e).__name__}: {e}") from e


def process_single_stock_history_qualified(file_path, ticker, params):
    try:
        return process_raw_history_qualified_stock_frame(pd.read_csv(file_path), ticker, params)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as e:
        raise RuntimeError(f"{ticker} 處理失敗 | {type(e).__name__}: {e}") from e

