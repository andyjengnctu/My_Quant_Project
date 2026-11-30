import os
import sys
import warnings


BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from core.dataset_profiles import (
    DEFAULT_DATASET_PROFILE,
    build_empty_dataset_dir_message,
    build_missing_dataset_dir_message,
    get_dataset_dir,
    get_dataset_profile_label,
    normalize_dataset_profile_key,
    resolve_dataset_profile_from_cli_env,
)
from core.capital_policy import resolve_scanner_live_capital
from core.params_io import load_params_from_json
from core.strategy_params import V16StrategyParams, strategy_params_to_dict
from core.output_paths import build_output_dir
from core.model_paths import resolve_run_best_params_path
from core.console_report import project_relative_display_path
from core.display_common import C_CYAN, C_GREEN, C_YELLOW, C_RED, C_RESET
from core.runtime_utils import enable_line_buffered_stdout, has_help_flag, resolve_cli_program_name, safe_prompt, validate_cli_args

warnings.simplefilter("default")
warnings.filterwarnings("once", category=RuntimeWarning)

COLOR_MAP = {
    "cyan": C_CYAN,
    "green": C_GREEN,
    "yellow": C_YELLOW,
    "red": C_RED,
    "reset": C_RESET,
}

DATA_DIR = get_dataset_dir(BASE_DIR, DEFAULT_DATASET_PROFILE)
OUTPUT_DIR = build_output_dir(BASE_DIR, "debug_trade_log")


def load_params(json_file=None, *, verbose=True):
    resolved_json_file = resolve_run_best_params_path(BASE_DIR) if json_file is None else os.path.abspath(str(json_file))
    params = load_params_from_json(resolved_json_file)
    if verbose:
        print(f"{C_GREEN}成功載入參數大腦: {project_relative_display_path(resolved_json_file, project_root=BASE_DIR)}{C_RESET}")
    return params




def build_debug_view_params(params):
    param_payload = strategy_params_to_dict(params, include_runtime=True)
    cloned_params = V16StrategyParams(**strategy_params_to_dict(params, include_runtime=False))
    for runtime_field in ("optimizer_max_workers", "scanner_max_workers", "scanner_live_capital"):
        if runtime_field in param_payload:
            setattr(cloned_params, runtime_field, param_payload[runtime_field])
    cloned_params.initial_capital = resolve_scanner_live_capital(cloned_params)
    return cloned_params


def build_trade_analysis_view_params(params):
    return build_debug_view_params(params)


def resolve_trade_analysis_data_dir(dataset_profile_key=DEFAULT_DATASET_PROFILE):
    return resolve_debug_data_dir(dataset_profile_key)


def resolve_debug_data_dir(dataset_profile_key=DEFAULT_DATASET_PROFILE):
    normalized_key = normalize_dataset_profile_key(dataset_profile_key, default=DEFAULT_DATASET_PROFILE)
    return get_dataset_dir(BASE_DIR, normalized_key)


def resolve_trade_analysis_file_path(ticker, *, dataset_profile_key=DEFAULT_DATASET_PROFILE, data_dir=None):
    return resolve_debug_file_path(ticker, dataset_profile_key=dataset_profile_key, data_dir=data_dir)


def resolve_debug_file_path(ticker, *, dataset_profile_key=DEFAULT_DATASET_PROFILE, data_dir=None):
    from core.data_utils import discover_unique_csv_inputs, resolve_unique_csv_path

    normalized_key = normalize_dataset_profile_key(dataset_profile_key, default=DEFAULT_DATASET_PROFILE)
    resolved_data_dir = resolve_trade_analysis_data_dir(normalized_key) if data_dir is None else os.path.abspath(str(data_dir))

    manual_csv_path = os.path.abspath(f"{ticker}.csv")
    if os.path.exists(manual_csv_path):
        return manual_csv_path, resolved_data_dir, "MANUAL"

    if not os.path.isdir(resolved_data_dir):
        raise FileNotFoundError(build_missing_dataset_dir_message(normalized_key, resolved_data_dir))

    csv_inputs, _duplicate_file_issue_lines = discover_unique_csv_inputs(resolved_data_dir)
    if not csv_inputs:
        raise FileNotFoundError(build_empty_dataset_dir_message(normalized_key, resolved_data_dir))

    file_path, _duplicate_file_issue_lines = resolve_unique_csv_path(resolved_data_dir, ticker)
    return file_path, resolved_data_dir, "DATASET"


def load_trade_analysis_price_frame(ticker, *, dataset_profile_key=DEFAULT_DATASET_PROFILE, data_dir=None, params=None):
    return load_debug_price_frame(ticker, dataset_profile_key=dataset_profile_key, data_dir=data_dir, params=params)


def load_debug_price_frame(ticker, *, dataset_profile_key=DEFAULT_DATASET_PROFILE, data_dir=None, params=None):
    from core.data_utils import get_required_min_rows, sanitize_ohlcv_dataframe
    import pandas as pd

    normalized_key = normalize_dataset_profile_key(dataset_profile_key, default=DEFAULT_DATASET_PROFILE)
    file_path, resolved_data_dir, source = resolve_trade_analysis_file_path(
        ticker,
        dataset_profile_key=normalized_key,
        data_dir=data_dir,
    )
    raw_df = pd.read_csv(file_path)
    resolved_params = load_params(verbose=False) if params is None else params
    min_rows_needed = get_required_min_rows(resolved_params)
    clean_df, sanitize_stats = sanitize_ohlcv_dataframe(raw_df, ticker, min_rows=min_rows_needed)
    from services.market_data.research_execution_context import bind_research_execution_context
    bind_research_execution_context({ticker: clean_df})
    return {
        "ticker": ticker,
        "params": resolved_params,
        "file_path": file_path,
        "data_dir": resolved_data_dir,
        "source": source,
        "dataset_profile_key": normalized_key,
        "dataset_label": get_dataset_profile_label(normalized_key),
        "raw_df": raw_df,
        "clean_df": clean_df,
        "sanitize_stats": sanitize_stats,
    }




def run_trade_analysis(df, ticker, params, export_excel=True, export_chart=True, return_chart_payload=False, verbose=True, precomputed_signals=None, output_dir=None):
    from services.trade_analysis.backtest import run_debug_analysis as _run_debug_analysis

    return _run_debug_analysis(
        df=df,
        ticker=ticker,
        params=params,
        output_dir=OUTPUT_DIR if output_dir is None else output_dir,
        colors=COLOR_MAP,
        export_excel=export_excel,
        export_chart=export_chart,
        return_chart_payload=return_chart_payload,
        verbose=verbose,
        precomputed_signals=precomputed_signals,
    )


def run_debug_analysis(df, ticker, params, export_excel=True, export_chart=True, return_chart_payload=False, verbose=True, precomputed_signals=None, output_dir=None):
    return run_trade_analysis(
        df=df,
        ticker=ticker,
        params=params,
        export_excel=export_excel,
        export_chart=export_chart,
        return_chart_payload=return_chart_payload,
        verbose=verbose,
        precomputed_signals=precomputed_signals,
        output_dir=output_dir,
    )


def run_trade_backtest(df, ticker, params, export_excel=True, verbose=True, precomputed_signals=None):
    result = run_trade_analysis(
        df=df,
        ticker=ticker,
        params=params,
        export_excel=export_excel,
        export_chart=False,
        verbose=verbose,
        precomputed_signals=precomputed_signals,
    )
    return result["trade_logs_df"]


def run_debug_backtest(df, ticker, params, export_excel=True, verbose=True, precomputed_signals=None):
    return run_trade_backtest(
        df,
        ticker,
        params,
        export_excel=export_excel,
        verbose=verbose,
        precomputed_signals=precomputed_signals,
    )


def run_prepared_trade_backtest(prepared_df, ticker, params, export_excel=True, verbose=True):
    return run_trade_backtest(
        prepared_df,
        ticker,
        params,
        export_excel=export_excel,
        verbose=verbose,
        precomputed_signals=None,
    )


def run_debug_prepared_backtest(prepared_df, ticker, params, export_excel=True, verbose=True):
    return run_prepared_trade_backtest(
        prepared_df,
        ticker,
        params,
        export_excel=export_excel,
        verbose=verbose,
    )


def run_ticker_analysis(
    ticker,
    *,
    dataset_profile_key=DEFAULT_DATASET_PROFILE,
    data_dir=None,
    params=None,
    export_excel=True,
    export_chart=True,
    return_chart_payload=False,
    verbose=False,
    output_dir=None,
):
    load_result = load_debug_price_frame(ticker, dataset_profile_key=dataset_profile_key, data_dir=data_dir, params=params)
    resolved_params = load_result["params"] if params is None else params
    debug_params = build_debug_view_params(resolved_params)
    analysis_result = run_trade_analysis(
        load_result["clean_df"],
        ticker,
        debug_params,
        export_excel=export_excel,
        export_chart=export_chart,
        return_chart_payload=return_chart_payload,
        verbose=verbose,
        output_dir=output_dir,
    )
    return {
        **load_result,
        **analysis_result,
    }


def run_debug_ticker_analysis(
    ticker,
    *,
    dataset_profile_key=DEFAULT_DATASET_PROFILE,
    data_dir=None,
    params=None,
    export_excel=True,
    export_chart=True,
    return_chart_payload=False,
    verbose=False,
    output_dir=None,
):
    return run_ticker_analysis(
        ticker,
        dataset_profile_key=dataset_profile_key,
        data_dir=data_dir,
        params=params,
        export_excel=export_excel,
        export_chart=export_chart,
        return_chart_payload=return_chart_payload,
        verbose=verbose,
        output_dir=output_dir,
    )


def main(argv=None, environ=None):
    global DATA_DIR

    enable_line_buffered_stdout()
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    validate_cli_args(argv, value_options=("--dataset",))
    if has_help_flag(argv):
        program_name = resolve_cli_program_name(argv, "services/trade_analysis/trade_log.py")
        print(f"用法: python {program_name} [--dataset reduced|full]")
        print("說明: 開發輔助 CLI；正式使用者入口為 apps/workbench.py。非互動模式可用 pipe 輸入股票代號；資料集預設為完整。")
        return 0

    try:
        dataset_profile_key, dataset_source = resolve_dataset_profile_from_cli_env(
            argv,
            environ,
            default=DEFAULT_DATASET_PROFILE,
        )
        DATA_DIR = resolve_trade_analysis_data_dir(dataset_profile_key)
    except ValueError as e:
        raise ValueError(str(e)) from e

    dataset_dir_exists = os.path.isdir(DATA_DIR)
    csv_inputs = []
    if dataset_dir_exists:
        from core.data_utils import discover_unique_csv_inputs

        csv_inputs, _duplicate_file_issue_lines = discover_unique_csv_inputs(DATA_DIR)

    ticker = safe_prompt("\n👉 請輸入要分析的股票代號 (例如: 00972): ", "").strip()
    if not ticker:
        if not dataset_dir_exists:
            raise FileNotFoundError(build_missing_dataset_dir_message(dataset_profile_key, DATA_DIR))
        if not csv_inputs:
            raise FileNotFoundError(build_empty_dataset_dir_message(dataset_profile_key, DATA_DIR))
        raise ValueError("未輸入股票代號，工具已取消。")

    print(f"{C_CYAN}================================================================================{C_RESET}")
    print(f"🛠️ {C_YELLOW}V16 放大鏡：單股 trade-analysis 交易明細工具{C_RESET}")
    print(f"{C_CYAN}================================================================================{C_RESET}")
    print(
        f"📁 使用資料集: {get_dataset_profile_label(dataset_profile_key)} | "
        f"來源: {dataset_source} | 路徑: {project_relative_display_path(DATA_DIR, project_root=BASE_DIR)}"
    )

    analysis_result = run_ticker_analysis(
        ticker,
        dataset_profile_key=dataset_profile_key,
        export_excel=True,
        export_chart=True,
        verbose=False,
    )
    sanitize_stats = analysis_result["sanitize_stats"]

    print(f"讀取 {project_relative_display_path(analysis_result['file_path'], project_root=BASE_DIR)}...")
    print(f"{C_GREEN}成功載入參數大腦: {project_relative_display_path(resolve_run_best_params_path(BASE_DIR), project_root=BASE_DIR)}{C_RESET}")

    dropped_row_count = sanitize_stats['dropped_row_count']
    invalid_row_count = sanitize_stats['invalid_row_count']
    duplicate_date_count = sanitize_stats['duplicate_date_count']

    if dropped_row_count > 0:
        print(
            f"{C_YELLOW}注意：{ticker} 清洗移除 {dropped_row_count} 列 "
            f"(異常OHLCV={invalid_row_count}, 重複日期={duplicate_date_count}){C_RESET}"
        )

    if analysis_result["trade_logs_df"] is None:
        print(f"{C_YELLOW}注意：這檔股票沒有任何交易紀錄。{C_RESET}")
        return 0

    if analysis_result["excel_path"]:
        print(f"{C_GREEN}交易明細已成功匯出至：{project_relative_display_path(analysis_result['excel_path'], project_root=BASE_DIR)}{C_RESET}")
    if analysis_result["chart_path"]:
        print(f"{C_GREEN}K 線交易檢視已成功匯出至：{project_relative_display_path(analysis_result['chart_path'], project_root=BASE_DIR)}{C_RESET}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"{C_RED}❌ {e}{C_RESET}", file=sys.stderr)
        raise SystemExit(1)


__all__ = [
    "load_params",
    "build_trade_analysis_view_params",
    "build_debug_view_params",
    "resolve_trade_analysis_data_dir",
    "resolve_debug_data_dir",
    "resolve_trade_analysis_file_path",
    "resolve_debug_file_path",
    "load_trade_analysis_price_frame",
    "load_debug_price_frame",
    "run_trade_analysis",
    "run_trade_backtest",
    "run_prepared_trade_backtest",
    "run_ticker_analysis",
    "run_debug_analysis",
    "run_debug_backtest",
    "run_debug_prepared_backtest",
    "run_debug_ticker_analysis",
    "main",
]
