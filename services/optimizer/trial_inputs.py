import inspect
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context

import pandas as pd

from filters.breakout_quality import runtime as _breakout_quality_runtime_adapter

from core.data_utils import get_required_min_rows
from core.market_data_premarket_policy import MarketEvidenceBlocked
from core.portfolio_entry_policy import resolve_portfolio_execution_contract
from core.training_performance import resolve_optimizer_feature_bank_max_items_default
from core.feature_bank import FeatureBank
from core.log_utils import format_exception_summary
from core.portfolio_fast_data import merge_static_market_with_dynamic, prep_optimizer_stock_data_bundle, pack_static_market_data
from core.runtime_utils import get_process_pool_executor_kwargs
from services.optimizer.raw_cache import is_insufficient_data_error, resolve_optimizer_max_workers

_WORKER_RAW_DATA_CACHE = None
_WORKER_FEATURE_BANK = None


def _resolve_optimizer_feature_bank_max_items():
    policy_default = resolve_optimizer_feature_bank_max_items_default()
    raw_value = os.environ.get("OPTIMIZER_FEATURE_BANK_MAX_ITEMS", str(policy_default))
    try:
        resolved = int(raw_value)
    except (TypeError, ValueError):
        resolved = int(policy_default)
    return max(0, min(65536, resolved))


def _build_optimizer_feature_bank():
    max_items = _resolve_optimizer_feature_bank_max_items()
    if max_items <= 0:
        return None
    return FeatureBank(max_items)


def init_worker_raw_data_cache(raw_data_cache):
    from services.market_data.research_execution_context import bind_research_execution_context
    bind_research_execution_context(raw_data_cache, declare_batch_end=True)
    global _WORKER_RAW_DATA_CACHE, _WORKER_FEATURE_BANK
    _WORKER_RAW_DATA_CACHE = raw_data_cache
    _WORKER_FEATURE_BANK = _build_optimizer_feature_bank()


def _empty_worker_profile(worker_start=None):
    return {
        "worker_total_sec": 0.0 if worker_start is None else time.perf_counter() - worker_start,
        "prep_total_sec": 0.0,
        "copy_sec": 0.0,
        "generate_signals_sec": 0.0,
        "assign_columns_sec": 0.0,
        "run_backtest_sec": 0.0,
        "to_dict_sec": 0.0,
        "feature_bank_hits": 0,
        "feature_bank_misses": 0,
        "feature_bank_size": 0,
        "feature_bank_max_items": 0,
    }


def _snapshot_feature_bank(feature_bank):
    snapshot_stats = getattr(feature_bank, "snapshot_stats", None)
    if not callable(snapshot_stats):
        return {"hits": 0, "misses": 0, "size": 0, "max_items": 0}
    stats = snapshot_stats() or {}
    return {
        "hits": int(stats.get("hits", 0) or 0),
        "misses": int(stats.get("misses", 0) or 0),
        "size": int(stats.get("size", 0) or 0),
        "max_items": int(stats.get("max_items", 0) or 0),
    }


def _feature_bank_profile_delta(before, after):
    before = dict(before or {})
    after = dict(after or {})
    return {
        "feature_bank_hits": max(0, int(after.get("hits", 0) or 0) - int(before.get("hits", 0) or 0)),
        "feature_bank_misses": max(0, int(after.get("misses", 0) or 0) - int(before.get("misses", 0) or 0)),
        "feature_bank_size": int(after.get("size", 0) or 0),
        "feature_bank_max_items": int(after.get("max_items", 0) or 0),
    }


def worker_prep_data(ticker, df, params, include_trade_logs=True, include_pit_stats_index=False, feature_bank=None, profile_enabled=True, daily_execution_contract=None, execution_contract=None, prepared_dynamic_data=None):
    worker_start = time.perf_counter() if profile_enabled else None
    profile_stats = {} if profile_enabled else None
    feature_bank_before = _snapshot_feature_bank(feature_bank) if profile_enabled else None
    try:
        min_rows_needed = get_required_min_rows(params)
        if len(df) < min_rows_needed:
            return {
                "ticker": ticker,
                "ok": False,
                "reason": f"有效資料不足: 清洗後僅剩 {len(df)} 列，至少需要 {min_rows_needed} 列",
                "dynamic": None,
                "logs": None,
                "pit_stats_index": None,
                "profile": _empty_worker_profile(worker_start),
            }

        # The caller passes this across process/thread boundaries explicitly.
        # Do not rely on ContextVar inheritance from the parent replay.
        execution_contract = resolve_portfolio_execution_contract(
            execution_contract, daily_execution_contract=daily_execution_contract,
        )
        dynamic_data, logs, pit_stats_index = prep_optimizer_stock_data_bundle(
            df,
            params,
            profile_stats=profile_stats,
            ticker=ticker,
            include_trade_logs=include_trade_logs,
            include_pit_stats_index=include_pit_stats_index,
            feature_bank=feature_bank,
            execution_contract=execution_contract,
            **({"prepared_dynamic_data": prepared_dynamic_data} if prepared_dynamic_data is not None else {}),
        )
        if profile_stats is None:
            worker_profile = _empty_worker_profile(worker_start)
        else:
            worker_profile = {
                "worker_total_sec": time.perf_counter() - worker_start,
                "prep_total_sec": float(profile_stats.get("total_sec", 0.0)),
                "copy_sec": float(profile_stats.get("copy_sec", 0.0)),
                "generate_signals_sec": float(profile_stats.get("generate_signals_sec", 0.0)),
                "assign_columns_sec": float(profile_stats.get("assign_columns_sec", 0.0)),
                "run_backtest_sec": float(profile_stats.get("run_backtest_sec", 0.0)),
                "to_dict_sec": float(profile_stats.get('to_dict_sec', 0.0)),
            }
            worker_profile.update(_feature_bank_profile_delta(feature_bank_before, _snapshot_feature_bank(feature_bank)))
        return {
            "ticker": ticker,
            "ok": True,
            "reason": "",
            "dynamic": dynamic_data,
            "logs": logs,
            "pit_stats_index": pit_stats_index,
            "profile": worker_profile,
        }
    except MarketEvidenceBlocked:
        # AI註: Unknown necessary execution evidence aborts the trial/study;
        # it must never become a skipped ticker or an invalid-score candidate.
        raise
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as exc:
        if is_insufficient_data_error(exc):
            tb_lines = traceback.format_exc().strip().splitlines()
            tb_tail = " | ".join(tb_lines[-3:]) if tb_lines else ""
            return {
                "ticker": ticker,
                "ok": False,
                "reason": f"{type(exc).__name__}: {exc}" + (f" | Traceback: {tb_tail}" if tb_tail else ""),
                "dynamic": None,
                "logs": None,
                "pit_stats_index": None,
                "profile": (
                    _empty_worker_profile(worker_start)
                    if profile_stats is None
                    else {
                        "worker_total_sec": time.perf_counter() - worker_start,
                        "prep_total_sec": float(profile_stats.get("total_sec", 0.0)),
                        "copy_sec": float(profile_stats.get("copy_sec", 0.0)),
                        "generate_signals_sec": float(profile_stats.get("generate_signals_sec", 0.0)),
                        "assign_columns_sec": float(profile_stats.get("assign_columns_sec", 0.0)),
                        "run_backtest_sec": float(profile_stats.get("run_backtest_sec", 0.0)),
                        "to_dict_sec": 0.0,
                        **_feature_bank_profile_delta(feature_bank_before, _snapshot_feature_bank(feature_bank)),
                    }
                ),
            }
        raise RuntimeError(
            f"optimizer 候選資料準備失敗: ticker={ticker} | {format_exception_summary(exc)}"
        ) from exc


def worker_prep_data_from_cache(ticker, params, include_trade_logs=True, include_pit_stats_index=False, profile_enabled=True, daily_execution_contract=None, execution_contract=None):
    global _WORKER_RAW_DATA_CACHE, _WORKER_FEATURE_BANK
    if _WORKER_RAW_DATA_CACHE is None:
        raise RuntimeError("optimizer worker raw_data_cache 尚未初始化")
    try:
        df = _WORKER_RAW_DATA_CACHE[ticker]
    except KeyError as exc:
        raise RuntimeError(f"optimizer worker 找不到 ticker={ticker} 的快取資料") from exc
    return worker_prep_data(ticker, df, params, include_trade_logs=include_trade_logs, include_pit_stats_index=include_pit_stats_index, feature_bank=_WORKER_FEATURE_BANK, profile_enabled=profile_enabled, daily_execution_contract=daily_execution_contract, execution_contract=execution_contract)


def merge_prep_result(result, all_dfs_fast, all_trade_logs, all_pit_stats_index, master_dates, prep_failures, prep_profile, static_fast_cache, ok_tickers=None, update_master_dates=True):
    ticker = result["ticker"]
    result_profile = result.get("profile", {})

    prep_profile["worker_total_sum_sec"] += float(result_profile.get("worker_total_sec", 0.0))
    prep_profile["prep_total_sum_sec"] += float(result_profile.get("prep_total_sec", 0.0))
    prep_profile["copy_sum_sec"] += float(result_profile.get("copy_sec", 0.0))
    prep_profile["generate_signals_sum_sec"] += float(result_profile.get("generate_signals_sec", 0.0))
    prep_profile["assign_sum_sec"] += float(result_profile.get("assign_columns_sec", 0.0))
    prep_profile["run_backtest_sum_sec"] += float(result_profile.get("run_backtest_sec", 0.0))
    prep_profile["to_dict_sum_sec"] += float(result_profile.get("to_dict_sec", 0.0))
    prep_profile["feature_bank_hits"] += int(result_profile.get("feature_bank_hits", 0) or 0)
    prep_profile["feature_bank_misses"] += int(result_profile.get("feature_bank_misses", 0) or 0)
    prep_profile["feature_bank_size_max"] = max(
        int(prep_profile.get("feature_bank_size_max", 0) or 0),
        int(result_profile.get("feature_bank_size", 0) or 0),
    )
    prep_profile["feature_bank_max_items"] = max(
        int(prep_profile.get("feature_bank_max_items", 0) or 0),
        int(result_profile.get("feature_bank_max_items", 0) or 0),
    )

    if result["ok"]:
        prep_profile["ok_count"] += 1
        all_dfs_fast[ticker] = merge_static_market_with_dynamic(static_fast_cache[ticker], result["dynamic"])
        all_trade_logs[ticker] = result["logs"]
        all_pit_stats_index[ticker] = result.get("pit_stats_index")
        if ok_tickers is not None:
            ok_tickers.append(ticker)
        if update_master_dates:
            master_dates.update(static_fast_cache[ticker]['dates'])
        return

    prep_profile["fail_count"] += 1
    prep_failures.append((ticker, result["reason"]))


def _new_prep_profile(*, static_pack_sec=0.0):
    return {
        "worker_total_sum_sec": 0.0,
        "prep_total_sum_sec": 0.0,
        "copy_sum_sec": 0.0,
        "generate_signals_sum_sec": 0.0,
        "assign_sum_sec": 0.0,
        "run_backtest_sum_sec": 0.0,
        "to_dict_sum_sec": 0.0,
        "feature_bank_hits": 0,
        "feature_bank_misses": 0,
        "feature_bank_size_max": 0,
        "feature_bank_max_items": 0,
        "static_pack_sec": float(static_pack_sec),
        "executor_setup_sec": 0.0,
        "executor_submit_sec": 0.0,
        "executor_collect_sec": 0.0,
        "executor_shutdown_sec": 0.0,
        "merge_sum_sec": 0.0,
        "master_union_sec": 0.0,
        "ticker_count": 0,
        "batch_count": 0,
        "ok_count": 0,
        "fail_count": 0,
    }


def _run_prep_inline(
    *,
    raw_data_cache,
    tickers,
    params,
    all_dfs_fast,
    all_trade_logs,
    all_pit_stats_index,
    master_dates,
    prep_failures,
    prep_profile,
    static_fast_cache,
    include_trade_logs,
    include_pit_stats_index,
    ok_tickers=None,
    update_master_dates=True,
    profile_enabled=True,
    feature_bank=None,
    daily_execution_contract=None,
    execution_contract=None,
    prepared_fast_cache=None,
):
    if feature_bank is None:
        feature_bank = _build_optimizer_feature_bank()
    prep_profile["ticker_count"] += int(len(tickers))
    prep_profile["batch_count"] += 1 if tickers else 0
    for ticker in tickers:
        result = worker_prep_data(
            ticker,
            raw_data_cache[ticker],
            params,
            include_trade_logs=include_trade_logs,
            include_pit_stats_index=include_pit_stats_index,
            feature_bank=feature_bank,
            profile_enabled=profile_enabled,
            daily_execution_contract=daily_execution_contract,
            execution_contract=execution_contract,
            **({"prepared_dynamic_data": prepared_fast_cache.get(ticker)} if prepared_fast_cache is not None else {}),
        )
        t_merge = time.perf_counter()
        merge_prep_result(
            result,
            all_dfs_fast,
            all_trade_logs,
            all_pit_stats_index,
            master_dates,
            prep_failures,
            prep_profile,
            static_fast_cache,
            ok_tickers=ok_tickers,
            update_master_dates=update_master_dates,
        )
        prep_profile["merge_sum_sec"] += time.perf_counter() - t_merge


def _build_process_pool_executor(max_workers, raw_data_cache):
    process_pool_kwargs, pool_start_method = get_process_pool_executor_kwargs()
    executor_kwargs = dict(process_pool_kwargs)
    if os.name != "nt" and "mp_context" in inspect.signature(ProcessPoolExecutor).parameters:
        try:
            executor_kwargs["mp_context"] = get_context("fork")
            pool_start_method = "fork"
        except ValueError as exc:
            pool_start_method = (
                f"{pool_start_method or 'default'}|fork_unavailable:{type(exc).__name__}"
            )
    supports_initializer = "initializer" in inspect.signature(ProcessPoolExecutor).parameters
    if supports_initializer:
        executor_kwargs["initializer"] = init_worker_raw_data_cache
        executor_kwargs["initargs"] = (raw_data_cache,)
    return ProcessPoolExecutor(max_workers=max_workers, **executor_kwargs), pool_start_method, supports_initializer




def worker_prep_batch(raw_data_cache, tickers, params, include_trade_logs=True, include_pit_stats_index=False, profile_enabled=True, daily_execution_contract=None, execution_contract=None):
    feature_bank = _build_optimizer_feature_bank()
    return [
        worker_prep_data(
            ticker,
            raw_data_cache[ticker],
            params,
            include_trade_logs=include_trade_logs,
            include_pit_stats_index=include_pit_stats_index,
            feature_bank=feature_bank,
            profile_enabled=profile_enabled,
            daily_execution_contract=daily_execution_contract,
            execution_contract=execution_contract,
        )
        for ticker in tickers
    ]


def worker_prep_batch_from_cache(tickers, params, include_trade_logs=True, include_pit_stats_index=False, profile_enabled=True, daily_execution_contract=None, execution_contract=None):
    return [worker_prep_data_from_cache(ticker, params, include_trade_logs=include_trade_logs, include_pit_stats_index=include_pit_stats_index, profile_enabled=profile_enabled, daily_execution_contract=daily_execution_contract, execution_contract=execution_contract) for ticker in tickers]


def _build_balanced_ticker_batches(raw_data_cache, tickers, max_workers):
    worker_count = max(1, int(max_workers))
    if len(tickers) <= worker_count:
        return [[ticker] for ticker in tickers]

    target_batch_count = min(len(tickers), worker_count)
    ordered_tickers = sorted(
        tickers,
        key=lambda ticker: len(raw_data_cache.get(ticker, ())),
        reverse=True,
    )
    batch_rows = [0] * target_batch_count
    batches = [[] for _ in range(target_batch_count)]

    for ticker in ordered_tickers:
        row_count = len(raw_data_cache.get(ticker, ()))
        target_idx = min(range(target_batch_count), key=lambda idx: batch_rows[idx])
        batches[target_idx].append(ticker)
        batch_rows[target_idx] += row_count

    return [batch for batch in batches if batch]


def _run_prep_with_executor(executor, tickers, params, all_dfs_fast, all_trade_logs, all_pit_stats_index, master_dates, prep_failures, prep_profile, raw_data_cache, static_fast_cache, max_workers, executor_kind, include_trade_logs, include_pit_stats_index, ok_tickers=None, update_master_dates=True, profile_enabled=True, daily_execution_contract=None, execution_contract=None):
    ticker_batches = _build_balanced_ticker_batches(raw_data_cache, tickers, max_workers)
    prep_profile["ticker_count"] += int(len(tickers))
    prep_profile["batch_count"] += int(len(ticker_batches))
    t_submit = time.perf_counter()
    if executor_kind == 'thread':
        futures = [executor.submit(worker_prep_batch, raw_data_cache, batch, params, include_trade_logs, include_pit_stats_index, profile_enabled, daily_execution_contract, execution_contract) for batch in ticker_batches]
    else:
        futures = [executor.submit(worker_prep_batch_from_cache, batch, params, include_trade_logs, include_pit_stats_index, profile_enabled, daily_execution_contract, execution_contract) for batch in ticker_batches]
    prep_profile["executor_submit_sec"] += time.perf_counter() - t_submit
    t_collect = time.perf_counter()
    for future in as_completed(futures):
        batch_results = future.result()
        now = time.perf_counter()
        prep_profile["executor_collect_sec"] += now - t_collect
        for result in batch_results:
            t_merge = time.perf_counter()
            merge_prep_result(result, all_dfs_fast, all_trade_logs, all_pit_stats_index, master_dates, prep_failures, prep_profile, static_fast_cache, ok_tickers=ok_tickers, update_master_dates=update_master_dates)
            prep_profile["merge_sum_sec"] += time.perf_counter() - t_merge
        t_collect = time.perf_counter()


def prepare_trial_inputs(raw_data_cache, params, default_max_workers, executor_bundle=None, static_fast_cache=None, static_master_dates=None, include_trade_logs=True, include_pit_stats_index=False, profile_enabled=True, execution_contract=None, prepared_fast_cache=None):
    from services.market_data.research_execution_context import bind_research_execution_context, research_preparation_dates
    bind_research_execution_context(raw_data_cache, declare_batch_end=True)
    t_static_pack = time.perf_counter()
    if static_fast_cache is None:
        resolved_static_fast_cache = {ticker: pack_static_market_data(df) for ticker, df in raw_data_cache.items()}
    else:
        resolved_static_fast_cache = {
            ticker: {**data, **{key: raw_data_cache[ticker].attrs.get(key) for key in (
                'premarket_evidence', 'exchange_calendar', 'exchange_calendar_evidence',
                'execution_evaluation_start', 'execution_evaluation_end')}}
            for ticker, data in static_fast_cache.items() if ticker in raw_data_cache
        }
    static_pack_sec = time.perf_counter() - t_static_pack
    all_dfs_fast, all_trade_logs, all_pit_stats_index = {}, {}, {}
    master_dates = set()
    prep_failures = []
    defer_master_date_union = static_master_dates is not None
    ok_tickers = [] if defer_master_date_union else None
    prep_profile = _new_prep_profile(static_pack_sec=static_pack_sec)
    max_workers = resolve_optimizer_max_workers(params, default_max_workers)
    prep_mode = "parallel"
    pool_start_method = None
    prep_wall_start = time.perf_counter()
    pool_error_text = None
    tickers = list(raw_data_cache.keys())
    # Explicit signal semantics cross the ProcessPool/ThreadPool boundary.
    execution_contract = resolve_portfolio_execution_contract(execution_contract)
    daily_execution_contract = execution_contract.daily_execution_contract
    created_executor = None
    executor_kind = 'process'

    try:
        if executor_bundle is not None and str(executor_bundle.get("executor_kind", "")).strip().lower() == "inline":
            prep_mode = "inline"
            pool_start_method = "inline"
            _run_prep_inline(
                raw_data_cache=raw_data_cache,
                tickers=tickers,
                params=params,
                all_dfs_fast=all_dfs_fast,
                all_trade_logs=all_trade_logs,
                all_pit_stats_index=all_pit_stats_index,
                master_dates=master_dates,
                prep_failures=prep_failures,
                prep_profile=prep_profile,
                static_fast_cache=resolved_static_fast_cache,
                include_trade_logs=include_trade_logs,
                include_pit_stats_index=include_pit_stats_index,
                ok_tickers=ok_tickers,
                update_master_dates=not defer_master_date_union,
                profile_enabled=profile_enabled,
                feature_bank=executor_bundle.get("feature_bank"),
                daily_execution_contract=daily_execution_contract,
                execution_contract=execution_contract,
                prepared_fast_cache=prepared_fast_cache,
            )
        elif executor_bundle is not None and int(executor_bundle.get("max_workers", 0)) == max_workers:
            created_executor = executor_bundle["executor"]
            pool_start_method = executor_bundle.get("pool_start_method")
            executor_kind = executor_bundle.get("executor_kind", 'process')
            _run_prep_with_executor(created_executor, tickers, params, all_dfs_fast, all_trade_logs, all_pit_stats_index, master_dates, prep_failures, prep_profile, raw_data_cache, resolved_static_fast_cache, max_workers, executor_kind, include_trade_logs, include_pit_stats_index, ok_tickers=ok_tickers, update_master_dates=not defer_master_date_union, profile_enabled=profile_enabled, daily_execution_contract=daily_execution_contract, execution_contract=execution_contract)
        else:
            t_setup = time.perf_counter()
            created_executor, pool_start_method, supports_initializer = _build_process_pool_executor(max_workers, raw_data_cache)
            prep_profile["executor_setup_sec"] += time.perf_counter() - t_setup
            executor_kind = 'process'
            try:
                if executor_kind == 'thread':
                    _run_prep_with_executor(created_executor, tickers, params, all_dfs_fast, all_trade_logs, all_pit_stats_index, master_dates, prep_failures, prep_profile, raw_data_cache, resolved_static_fast_cache, max_workers, executor_kind, include_trade_logs, include_pit_stats_index, ok_tickers=ok_tickers, update_master_dates=not defer_master_date_union, profile_enabled=profile_enabled, daily_execution_contract=daily_execution_contract, execution_contract=execution_contract)
                elif supports_initializer:
                    _run_prep_with_executor(created_executor, tickers, params, all_dfs_fast, all_trade_logs, all_pit_stats_index, master_dates, prep_failures, prep_profile, raw_data_cache, resolved_static_fast_cache, max_workers, executor_kind, include_trade_logs, include_pit_stats_index, ok_tickers=ok_tickers, update_master_dates=not defer_master_date_union, profile_enabled=profile_enabled, daily_execution_contract=daily_execution_contract, execution_contract=execution_contract)
                else:
                    futures = [created_executor.submit(worker_prep_data, ticker, df, params, include_trade_logs, include_pit_stats_index, None, profile_enabled, daily_execution_contract, execution_contract) for ticker, df in raw_data_cache.items()]
                    for future in as_completed(futures):
                        result = future.result()
                        merge_prep_result(result, all_dfs_fast, all_trade_logs, all_pit_stats_index, master_dates, prep_failures, prep_profile, resolved_static_fast_cache, ok_tickers=ok_tickers, update_master_dates=not defer_master_date_union)
            finally:
                t_shutdown = time.perf_counter()
                created_executor.shutdown(wait=True, cancel_futures=False)
                prep_profile["executor_shutdown_sec"] += time.perf_counter() - t_shutdown
                created_executor = None
    except BrokenProcessPool as exc:
        prep_mode = "sequential_fallback"
        pool_error_text = f"{type(exc).__name__}: {exc}"
        all_dfs_fast, all_trade_logs, all_pit_stats_index = {}, {}, {}
        master_dates = set()
        prep_failures = []
        ok_tickers = [] if defer_master_date_union else None
        prep_profile = _new_prep_profile(static_pack_sec=static_pack_sec)
        _run_prep_inline(
            raw_data_cache=raw_data_cache,
            tickers=list(raw_data_cache.keys()),
            params=params,
            all_dfs_fast=all_dfs_fast,
            all_trade_logs=all_trade_logs,
            all_pit_stats_index=all_pit_stats_index,
            master_dates=master_dates,
            prep_failures=prep_failures,
            prep_profile=prep_profile,
            static_fast_cache=resolved_static_fast_cache,
            include_trade_logs=include_trade_logs,
            include_pit_stats_index=include_pit_stats_index,
            ok_tickers=ok_tickers,
            update_master_dates=not defer_master_date_union,
            profile_enabled=profile_enabled,
            daily_execution_contract=daily_execution_contract,
            execution_contract=execution_contract,
        )

    if defer_master_date_union:
        t_master_union = time.perf_counter()
        if prep_profile.get("fail_count", 0) == 0:
            master_dates = set(static_master_dates)
        else:
            master_dates = set()
            for ticker in ok_tickers or []:
                master_dates.update(resolved_static_fast_cache[ticker]["dates"])
        prep_profile["master_union_sec"] += time.perf_counter() - t_master_union

    trading_calendar, execution_dates = research_preparation_dates(all_dfs_fast)
    master_dates = set(execution_dates)
    prep_wall_sec = time.perf_counter() - prep_wall_start
    return {
        "all_dfs_fast": all_dfs_fast,
        "all_trade_logs": all_trade_logs,
        "all_pit_stats_index": all_pit_stats_index,
        "master_dates": master_dates,
        "trading_calendar": trading_calendar,
        "prep_failures": prep_failures,
        "prep_profile": prep_profile,
        "prep_mode": prep_mode,
        "pool_start_method": pool_start_method,
        "pool_error_text": pool_error_text,
        "prep_wall_sec": prep_wall_sec,
    }
