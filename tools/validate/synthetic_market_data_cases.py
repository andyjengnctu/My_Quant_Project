from __future__ import annotations

from .checks import run_bound_checks

from dataclasses import replace

import pandas as pd

from .checks import raises_expected, bind_synthetic_case, bind_checks, add_check




def _publish_ready_provider_snapshot_fixture(
    *,
    root,
    manifest,
    manifest_fingerprint,
    frame_by_request,
    owner_id,
    started_at,
    finalized_at,
    missing_columns_message,
):
    """Publish a synthetic completed provider snapshot and return its deterministic frame reader."""
    from datetime import timedelta

    from core.file_integrity import atomic_write_json, compute_file_sha256
    from core.market_data_provider_snapshot import ProviderArtifactEvidence, build_provider_snapshot_payload
    from core.market_data_storage_contract import (
        resolve_market_data_provider_snapshot_path,
        resolve_market_data_request_parquet_path,
    )
    from services.downloader.market_data_ledger import MarketDataJobLedger

    ledger_path = root / "data" / "market_data_v2" / "bootstrap" / manifest_fingerprint / "bootstrap_ledger.sqlite3"
    ledger = MarketDataJobLedger(ledger_path)
    workload_id = ledger.seed_manifest(manifest, now=started_at)
    evidence = []
    current = started_at
    while True:
        job = ledger.claim_next_job(
            workload_id,
            owner_id=owner_id,
            now=current,
            lease_until=current + timedelta(minutes=5),
        )
        if job is None:
            break
        request = job.to_request()
        path = resolve_market_data_request_parquet_path(root, manifest_fingerprint, request)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = frame_by_request[request.request_id]
        frame.to_parquet(path, index=False)
        digest = compute_file_sha256(path)
        ledger.mark_done(
            workload_id,
            request.request_id,
            row_count=len(frame),
            content_sha256=digest,
            now=current,
        )
        evidence.append(ProviderArtifactEvidence(
            request_id=request.request_id,
            dataset=request.dataset,
            row_count=len(frame),
            content_sha256=digest,
        ))
        current += timedelta(seconds=1)
    ledger.set_workload_status(workload_id, status="DONE", now=current)
    provider_payload = build_provider_snapshot_payload(
        manifest=manifest,
        artifacts=evidence,
        finalized_at=finalized_at,
    )
    atomic_write_json(resolve_market_data_provider_snapshot_path(root, manifest_fingerprint), provider_payload)

    def frame_reader(path, columns):
        frame = frame_by_request[path.stem].copy()
        if columns:
            missing = [column for column in columns if column not in frame.columns]
            if missing:
                raise ValueError(f"{missing_columns_message}: {missing}")
            frame = frame.loc[:, list(columns)]
        return frame

    return provider_payload, frame_reader


def validate_market_data_v2_preflight_planner_contract_case(_base_params):
    """Round-1 primitives remain registry-driven, quota-visible and fail closed."""

    from core.market_data_bootstrap_planner import DatasetProbeEvidence, build_bootstrap_request_plan
    from core.market_data_dataset_registry import (
        BOOTSTRAP_BULK_REFERENCE_DATES,
        BOOTSTRAP_FIXED_DATA_ID_FULL_RANGE,
        BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE,
        BOOTSTRAP_SINGLE_FULL_RANGE,
        BOOTSTRAP_SINGLE_NO_DATES,
        get_market_dataset_display_name_zh,
        get_market_dataset_spec,
        get_market_dataset_specs,
        get_market_dataset_spec,
        resolve_market_dataset_row_identity,
        validate_market_dataset_registry,
    )
    from core.market_data_instrument_universe import historical_stock_etf_universe_contract_fingerprint
    from services.downloader.finmind_http import FinMindHttpClient, FinMindHttpError
    from services.downloader.market_data_preflight import _historical_instruments

    case_id = "MARKET_DATA_V2_PREFLIGHT_PLANNER"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    registry_summary = validate_market_dataset_registry()
    specs = get_market_dataset_specs(included_only=True)
    excluded = tuple(spec for spec in get_market_dataset_specs() if not spec.included)
    datasets = {spec.dataset for spec in specs}
    excluded_ids = {spec.dataset for spec in excluded}
    check("registry_has_included_datasets", True, bool(specs))
    check("registry_has_explicit_exclusions", True, bool(excluded))
    check("raw_price_is_archived", True, "TaiwanStockPrice" in datasets)
    check("adjusted_price_is_archived", True, "TaiwanStockPriceAdj" in datasets)
    check("sponsor_margin_maintenance_is_not_backer_required", True, "TaiwanStockMarginMaintenance" in excluded_ids)
    check("industry_chain_classification_is_archived", True, "TaiwanStockIndustryChain" in datasets)
    check("derivative_product_master_is_archived", True, "TaiwanFutOptDailyInfo" in datasets)
    check("market_data_display_names_cover_all_included_datasets", len(specs), sum(bool(get_market_dataset_display_name_zh(spec.dataset)) for spec in specs))
    check("market_value_uses_canonical_zh_display_name", "台灣股價市值表", get_market_dataset_display_name_zh("TaiwanStockMarketValue"))
    check("price_limit_bootstrap_is_per_instrument", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, get_market_dataset_spec("TaiwanStockPriceLimit").bootstrap_mode)
    large_trader_spec = get_market_dataset_spec("TaiwanFuturesOpenInterestLargeTraders")
    check("futures_large_trader_bootstrap_identity_retains_provider_alias", ("TXF",), large_trader_spec.fixed_data_ids)
    check("futures_large_trader_trading_query_uses_raw_api_product_code", ("TX",), large_trader_spec.trading_fixed_data_ids)

    stock_info = pd.DataFrame(
        [
            {"stock_id": "2330", "type": "twse", "industry_category": "半導體業"},
            {"stock_id": "0050", "type": "twse", "industry_category": "ETF"},
            {"stock_id": "6488", "type": "tpex", "industry_category": "半導體業"},
            {"stock_id": "7777", "type": "emerging", "industry_category": "其他"},
            {"stock_id": "TAIEX", "type": "twse", "industry_category": "大盤"},
            {"stock_id": "TPEx", "type": "tpex", "industry_category": "Index"},
            {"stock_id": "02001L", "type": "twse", "industry_category": "ETN"},
            {"stock_id": "ALL", "type": "twse", "industry_category": "所有證券"},
        ]
    )
    delisting = pd.DataFrame([{"stock_id": "1204"}])
    instruments = _historical_instruments(stock_info, delisting)
    check("historical_universe_keeps_stock_etf_and_delisting", ("0050", "1204", "2330", "6488"), instruments)
    check("historical_universe_excludes_index_aggregate_and_etn_rows", True, all(value not in instruments for value in ("TAIEX", "TPEx", "02001L", "ALL")))
    check("historical_universe_contract_has_stable_fingerprint", 64, len(historical_stock_etf_universe_contract_fingerprint()))

    evidence = {}
    for spec in specs:
        observed_dates = ("2020-01-31", "2020-02-29") if spec.bootstrap_mode == BOOTSTRAP_BULK_REFERENCE_DATES else ()
        evidence[spec.dataset] = DatasetProbeEvidence(
            dataset=spec.dataset,
            status="PASS",
            request_count=1,
            row_count=1,
            columns=("date",),
            observed_dates=observed_dates,
            earliest_date=observed_dates[0] if observed_dates else None,
            latest_date=observed_dates[-1] if observed_dates else None,
        )

    plan3 = build_bootstrap_request_plan(
        specs=specs,
        historical_instruments=("1101", "2330", "0050"),
        evidence_by_dataset=evidence,
        as_of_date="2020-12-31",
        quota_limit=1600,
    )
    expected_total = 0
    for spec in specs:
        if spec.bootstrap_mode in {BOOTSTRAP_SINGLE_NO_DATES, BOOTSTRAP_SINGLE_FULL_RANGE}:
            expected_total += 1
        elif spec.bootstrap_mode == BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE:
            expected_total += 3
        elif spec.bootstrap_mode == BOOTSTRAP_BULK_REFERENCE_DATES:
            expected_total += 2
        elif spec.bootstrap_mode == BOOTSTRAP_FIXED_DATA_ID_FULL_RANGE:
            if spec.bootstrap_chunk_months > 0:
                start = max("1900-01-01", str(spec.bootstrap_start_date or "1900-01-01"))
                sy, sm = int(start[:4]), int(start[5:7])
                ey, em = 2020, 12
                total_months = (ey - sy) * 12 + (em - sm) + 1
                chunk_count = (total_months + spec.bootstrap_chunk_months - 1) // spec.bootstrap_chunk_months
                expected_total += len(spec.fixed_data_ids) * chunk_count
            elif spec.bootstrap_chunk_years > 0:
                start_year = int(max("1900-01-01", str(spec.bootstrap_start_date or "1900-01-01"))[:4])
                end_year = 2020
                chunk_count = (end_year - start_year) // spec.bootstrap_chunk_years + 1
                expected_total += len(spec.fixed_data_ids) * chunk_count
            else:
                expected_total += len(spec.fixed_data_ids)
    check("planner_total_is_registry_derived", expected_total, plan3.total_requests)
    check("planner_uses_live_quota_limit", 1600, plan3.quota_limit)

    plan4 = build_bootstrap_request_plan(
        specs=specs,
        historical_instruments=("1101", "2330", "0050", "2317"),
        evidence_by_dataset=evidence,
        as_of_date="2020-12-31",
        quota_limit=1600,
    )
    per_instrument_count = sum(spec.bootstrap_mode == BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE for spec in specs)
    check("planner_has_no_hardcoded_instrument_count", per_instrument_count, plan4.total_requests - plan3.total_requests)

    first = specs[0]
    failed = dict(evidence)
    failed[first.dataset] = replace(failed[first.dataset], status="FAIL", error="synthetic denial")
    try:
        build_bootstrap_request_plan(
            specs=specs,
            historical_instruments=("2330",),
            evidence_by_dataset=failed,
            as_of_date="2020-12-31",
            quota_limit=1600,
        )
    except ValueError:
        failed_probe_blocks = True
    else:
        failed_probe_blocks = False
    check("failed_probe_blocks_exact_plan", True, failed_probe_blocks)

    class _Response:
        def __init__(self, payload, status_code=200):
            self._payload = payload
            self.status_code = status_code

        def json(self):
            return self._payload

    class _Session:
        def __init__(self, responses):
            self.responses = list(responses)
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return self.responses.pop(0)

    session = _Session(
        [
            _Response({"user_count": 7, "api_request_limit": 1600}),
            _Response({"status": 200, "data": [{"date": "2020-01-02", "stock_id": "2330"}]}),
            _Response({"status": 403, "msg": "denied"}, status_code=403),
        ]
    )
    client = FinMindHttpClient(token="synthetic-token", session=session)
    usage = client.get_usage()
    frame = client.get_data(dataset="TaiwanStockPrice", data_id="2330", start_date="2020-01-02", end_date="2020-01-02")
    try:
        client.get_data(dataset="DeniedDataset", start_date="2020-01-02")
    except FinMindHttpError:
        denied_raised = True
    else:
        denied_raised = False
    check("http_usage_reads_live_limit", 1600, usage.api_request_limit)
    check("http_success_decodes_rows", 1, len(frame))
    check("http_client_counts_data_attempts", 2, client.data_request_count)
    check("http_4xx_is_not_hidden_retry", 3, len(session.calls))
    check("http_4xx_fails_closed", True, denied_raised)

    summary.update(
        {
            "included_dataset_count": registry_summary["included"],
            "excluded_dataset_count": registry_summary["excluded"],
            "per_instrument_dataset_count": plan3.per_instrument_dataset_count,
            "synthetic_total_requests": plan3.total_requests,
        }
    )
    return results, summary



def validate_market_data_v2_resumable_executor_contract_case(_base_params):
    """Round-2 request identity, ledger resume, quota wait and retry semantics."""

    from datetime import date, datetime, timedelta, timezone
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from core.market_data_bootstrap_planner import DatasetProbeEvidence, build_bootstrap_request_plan
    from core.market_data_bootstrap_requests import build_bootstrap_request_manifest
    from core.market_data_dataset_registry import get_market_dataset_specs
    from core.market_data_execution_policy import MarketDataExecutionPolicy
    from services.downloader.finmind_http import FinMindHttpError, FinMindUsage
    from services.downloader.market_data_executor import MarketDataBootstrapExecutor, MarketDataCommitReceipt
    from services.downloader.market_data_ledger import JOB_PENDING, WORKLOAD_BLOCKED, WORKLOAD_DONE, MarketDataJobLedger

    case_id = "MARKET_DATA_V2_RESUMABLE_EXECUTOR"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    specs_all = get_market_dataset_specs(included_only=True)
    # One single request + one per-instrument dataset gives a compact manifest
    # while exercising different registry expansion modes.
    selected = tuple(
        spec
        for spec in specs_all
        if spec.dataset in {"TaiwanStockTradingDate", "TaiwanStockPrice"}
    )
    evidence = {
        spec.dataset: DatasetProbeEvidence(
            dataset=spec.dataset,
            status="PASS",
            request_count=1,
            row_count=1,
            columns=("date", "stock_id"),
        )
        for spec in selected
    }
    instruments = ("1101", "2330")
    manifest = build_bootstrap_request_manifest(
        specs=selected,
        historical_instruments=instruments,
        evidence_by_dataset=evidence,
        as_of_date="2026-09-04",
    )
    plan = build_bootstrap_request_plan(
        specs=selected,
        historical_instruments=instruments,
        evidence_by_dataset=evidence,
        as_of_date="2026-09-04",
        quota_limit=1600,
    )
    check("planner_and_executor_manifest_count_same", plan.total_requests, manifest.total_requests)
    check("planner_and_executor_manifest_identity_same", plan.manifest_fingerprint, manifest.manifest_fingerprint)
    check("logical_request_ids_unique", manifest.total_requests, len({item.request_id for item in manifest.requests}))

    class _Clock:
        def __init__(self):
            self.value = datetime(2026, 9, 6, 10, 0, tzinfo=timezone.utc)
            self.sleeps = []

        def now(self):
            return self.value

        def sleep(self, seconds):
            seconds = float(seconds)
            self.sleeps.append(seconds)
            self.value += timedelta(seconds=seconds)

    policy = MarketDataExecutionPolicy(
        quota_reserve_requests=1,
        quota_resume_headroom_requests=1,
        quota_refresh_every_requests=99,
        quota_poll_seconds=2.0,
        max_retryable_attempts=3,
        retry_backoff_seconds=(1.0, 2.0),
        job_lease_seconds=5.0,
        executor_lock_seconds=4.0,
        progress_every_committed_requests=2,
    )

    with TemporaryDirectory() as td:
        ledger = MarketDataJobLedger(Path(td) / "resume.sqlite3")
        workload_id = ledger.seed_manifest(manifest, now=datetime(2026, 9, 6, 10, 0, tzinfo=timezone.utc))
        first = ledger.claim_next_job(
            workload_id,
            owner_id="crashed-worker",
            now=datetime(2026, 9, 6, 10, 0, tzinfo=timezone.utc),
            lease_until=datetime(2026, 9, 6, 10, 0, 5, tzinfo=timezone.utc),
        )
        ledger.record_http_attempt(workload_id, first.request_id, now=datetime(2026, 9, 6, 10, 0, tzinfo=timezone.utc))
        resumed = ledger.claim_next_job(
            workload_id,
            owner_id="replacement-worker",
            now=datetime(2026, 9, 6, 10, 0, 6, tzinfo=timezone.utc),
            lease_until=datetime(2026, 9, 6, 10, 0, 11, tzinfo=timezone.utc),
        )
        check("expired_running_job_is_reclaimed", first.request_id, resumed.request_id)
        check("resume_preserves_http_attempt_history", 1, resumed.http_attempt_count)
        check("resume_increments_execution_attempt", 2, resumed.attempt_count)

    with TemporaryDirectory() as td:
        lock_ledger = MarketDataJobLedger(Path(td) / "lock.sqlite3")
        lock_workload = lock_ledger.seed_manifest(manifest, now=datetime(2026, 9, 6, 10, 0, tzinfo=timezone.utc))
        lock_ledger.acquire_executor_lock(
            lock_workload,
            owner_id="owner-a",
            now=datetime(2026, 9, 6, 10, 0, tzinfo=timezone.utc),
            lease_until=datetime(2026, 9, 6, 10, 1, tzinfo=timezone.utc),
        )
        try:
            lock_ledger.acquire_executor_lock(
                lock_workload,
                owner_id="owner-b",
                now=datetime(2026, 9, 6, 10, 0, 30, tzinfo=timezone.utc),
                lease_until=datetime(2026, 9, 6, 10, 1, 30, tzinfo=timezone.utc),
            )
        except RuntimeError:
            concurrent_blocked = True
        else:
            concurrent_blocked = False
        check("active_executor_lock_blocks_concurrent_executor", True, concurrent_blocked)
        lock_ledger.acquire_executor_lock(
            lock_workload,
            owner_id="owner-b",
            now=datetime(2026, 9, 6, 10, 1, 1, tzinfo=timezone.utc),
            lease_until=datetime(2026, 9, 6, 10, 2, 1, tzinfo=timezone.utc),
        )
        check("expired_executor_lock_can_be_taken_over", True, True)

    class _QuotaThenSuccessClient:
        def __init__(self):
            self.usage_request_count = 0
            self.data_request_count = 0
            self.usage_values = [
                FinMindUsage(user_count=0, api_request_limit=4),
                FinMindUsage(user_count=4, api_request_limit=4),
                FinMindUsage(user_count=4, api_request_limit=4),
                FinMindUsage(user_count=0, api_request_limit=4),
            ]
            self.quota_raised = False

        def get_usage(self):
            self.usage_request_count += 1
            if self.usage_values:
                return self.usage_values.pop(0)
            return FinMindUsage(user_count=0, api_request_limit=4)

        def get_data(self, *, dataset, data_id=None, start_date=None, end_date=None):
            self.data_request_count += 1
            if not self.quota_raised:
                self.quota_raised = True
                raise FinMindHttpError(
                    "synthetic quota",
                    http_status=402,
                    api_status=402,
                    retryable=True,
                    quota_exhausted=True,
                )
            return pd.DataFrame([{"dataset": dataset, "data_id": data_id, "date": end_date or start_date}])

    clock = _Clock()
    quota_client = _QuotaThenSuccessClient()
    quota_wait_events = []
    executor_progress_events = []
    committed = []

    def _sink(request, frame):
        committed.append(request.request_id)
        return MarketDataCommitReceipt(committed=True, row_count=len(frame), content_sha256=f"sha-{request.request_id[:8]}")

    with TemporaryDirectory() as td:
        ledger = MarketDataJobLedger(Path(td) / "quota.sqlite3")
        executor = MarketDataBootstrapExecutor(
            ledger=ledger,
            client=quota_client,
            policy=policy,
            now_fn=clock.now,
            sleep_fn=clock.sleep,
            owner_id="quota-worker",
            quota_wait_observer=quota_wait_events.append,
            progress_observer=executor_progress_events.append,
        )
        execution_summary = executor.run(manifest=manifest, sink=_sink)
        check("quota_402_waits_and_resumes_to_done", WORKLOAD_DONE, execution_summary.workload_status)
        check("quota_resume_commits_every_logical_request", manifest.total_requests, execution_summary.done)
        check("quota_402_is_counted_as_actual_http_attempt", manifest.total_requests + 1, execution_summary.http_attempts)
        check("quota_wait_uses_injected_polling", True, bool(clock.sleeps))
        check("quota_wait_emits_heartbeat_each_poll", True, len(quota_wait_events) >= 2)
        check("quota_wait_heartbeat_does_not_add_usage_refresh", 4, quota_client.usage_request_count)
        last_wait = quota_wait_events[-1]
        check("quota_wait_heartbeat_uses_live_limit", 4, last_wait.get("quota_limit"))
        check("quota_wait_heartbeat_reports_stop_threshold", 2, last_wait.get("quota_safe_used_max"))
        check("quota_wait_heartbeat_reports_resume_headroom", 1, last_wait.get("quota_resume_headroom"))
        check("quota_wait_heartbeat_reports_resume_threshold", 2, last_wait.get("quota_resume_used_max"))
        check("quota_wait_heartbeat_reports_required_drop", 2, last_wait.get("quota_needed_drop"))
        check("quota_wait_heartbeat_accumulates_wait_time", True, float(last_wait.get("waited_seconds") or 0.0) >= policy.quota_poll_seconds)
        done_progress = [event for event in executor_progress_events if event.get("phase") == "DONE"]
        check("executor_progress_reports_every_committed_request", manifest.total_requests, len(done_progress))
        check("executor_progress_reports_provider_request_usage", True, all("process_data_requests" in event and "process_usage_requests" in event for event in done_progress))
        check("executor_progress_reports_quota_snapshot", True, any(event.get("quota_limit") == 4 for event in done_progress))

        sponsor_policy = MarketDataExecutionPolicy(
            quota_reserve_requests=50,
            quota_resume_headroom_requests=500,
            quota_refresh_every_requests=25,
            quota_poll_seconds=30.0,
            max_retryable_attempts=4,
            retry_backoff_seconds=(5.0, 30.0, 120.0),
            job_lease_seconds=300.0,
            executor_lock_seconds=300.0,
            progress_every_committed_requests=100,
        )
        with TemporaryDirectory() as sponsor_td:
            sponsor_ledger = MarketDataJobLedger(Path(sponsor_td) / "sponsor_hysteresis.sqlite3")
            sponsor_executor = MarketDataBootstrapExecutor(
                ledger=sponsor_ledger,
                client=_SuccessClient() if "_SuccessClient" in locals() else quota_client,
                policy=sponsor_policy,
                now_fn=clock.now,
                sleep_fn=clock.sleep,
                owner_id="sponsor-hysteresis-worker",
            )
            sponsor_executor._quota.usage = FinMindUsage(user_count=5968, api_request_limit=6000)
            check("quota_hysteresis_stop_threshold_still_uses_reserve", False, sponsor_executor._quota_has_capacity())
            check("quota_hysteresis_waits_until_500_safe_headroom", False, sponsor_executor._quota_has_resume_capacity())
            sponsor_executor._quota.usage = FinMindUsage(user_count=5450, api_request_limit=6000)
            check("quota_hysteresis_resumes_at_500_safe_headroom", True, sponsor_executor._quota_has_resume_capacity())

        from core.market_data_bootstrap_progress import estimate_bootstrap_eta_seconds

        early_resume_eta = estimate_bootstrap_eta_seconds(
            done=5700,
            initial_done=5665,
            total=69360,
            elapsed_seconds=402.0,
            quota_wait_seconds=390.0,
            quota_limit=6000,
            quota_reserve=50,
            observed_sample_floor=100,
        )
        rolling_wait_eta = estimate_bootstrap_eta_seconds(
            done=5800,
            initial_done=5665,
            total=69360,
            elapsed_seconds=886.0,
            quota_wait_seconds=826.0,
            quota_limit=6000,
            quota_reserve=50,
            observed_sample_floor=100,
        )
        check("eta_early_resume_uses_sustainable_quota_not_tiny_sample", True, early_resume_eta is not None and early_resume_eta < 12 * 3600)
        check("eta_excludes_quota_wait_from_active_throughput", True, rolling_wait_eta is not None and rolling_wait_eta < 12 * 3600)

        class _NoCallClient:
            def __init__(self):
                self.usage_request_count = 0
                self.data_request_count = 0

            def get_usage(self):
                self.usage_request_count += 1
                raise AssertionError("DONE workload 不應再次讀 quota")

            def get_data(self, **kwargs):
                self.data_request_count += 1
                raise AssertionError("DONE workload 不應重抓 HTTP data")

        no_call = _NoCallClient()
        second_executor = MarketDataBootstrapExecutor(
            ledger=ledger,
            client=no_call,
            policy=policy,
            now_fn=clock.now,
            sleep_fn=clock.sleep,
            owner_id="quota-worker-second-run",
        )
        second_summary = second_executor.run(manifest=manifest, sink=_sink)
        check("restart_reuses_all_done_jobs_without_http", 0, no_call.data_request_count)
        check("restart_done_summary_stays_done", WORKLOAD_DONE, second_summary.workload_status)

    class _TransientClient:
        def __init__(self):
            self.usage_request_count = 0
            self.data_request_count = 0
            self.failed_once = False

        def get_usage(self):
            self.usage_request_count += 1
            return FinMindUsage(user_count=0, api_request_limit=100)

        def get_data(self, *, dataset, data_id=None, start_date=None, end_date=None):
            self.data_request_count += 1
            if not self.failed_once:
                self.failed_once = True
                raise FinMindHttpError("synthetic 503", http_status=503, retryable=True)
            return pd.DataFrame([{"dataset": dataset, "data_id": data_id}])

    transient_clock = _Clock()
    with TemporaryDirectory() as td:
        ledger = MarketDataJobLedger(Path(td) / "transient.sqlite3")
        executor = MarketDataBootstrapExecutor(
            ledger=ledger,
            client=_TransientClient(),
            policy=policy,
            now_fn=transient_clock.now,
            sleep_fn=transient_clock.sleep,
            owner_id="retry-worker",
        )
        retry_summary = executor.run(manifest=manifest, sink=_sink)
        check("transient_error_retries_to_done", WORKLOAD_DONE, retry_summary.workload_status)
        check("transient_retry_adds_one_http_attempt", manifest.total_requests + 1, retry_summary.http_attempts)

    one_spec = tuple(spec for spec in selected if spec.dataset == "TaiwanStockTradingDate")
    one_evidence = {"TaiwanStockTradingDate": evidence["TaiwanStockTradingDate"]}
    one_manifest = build_bootstrap_request_manifest(
        specs=one_spec,
        historical_instruments=instruments,
        evidence_by_dataset=one_evidence,
        as_of_date="2026-09-04",
    )

    class _SuccessClient:
        def __init__(self):
            self.usage_request_count = 0
            self.data_request_count = 0

        def get_usage(self):
            self.usage_request_count += 1
            return FinMindUsage(user_count=0, api_request_limit=100)

        def get_data(self, *, dataset, data_id=None, start_date=None, end_date=None):
            self.data_request_count += 1
            return pd.DataFrame([{"dataset": dataset}])

    commit_clock = _Clock()
    with TemporaryDirectory() as td:
        ledger = MarketDataJobLedger(Path(td) / "commit_gate.sqlite3")
        executor = MarketDataBootstrapExecutor(
            ledger=ledger,
            client=_SuccessClient(),
            policy=policy,
            now_fn=commit_clock.now,
            sleep_fn=commit_clock.sleep,
            owner_id="commit-gate-worker",
        )
        commit_blocked = executor.run(
            manifest=one_manifest,
            sink=lambda request, frame: MarketDataCommitReceipt(committed=False, row_count=len(frame)),
        )
        check("http_success_without_commit_does_not_mark_done", 0, commit_blocked.done)
        check("uncommitted_sink_blocks_workload", WORKLOAD_BLOCKED, commit_blocked.workload_status)
        quota_snapshot = executor.quota_progress_snapshot()
        check("progress_quota_snapshot_uses_live_limit", 100, quota_snapshot["quota_limit"])
        check("progress_quota_snapshot_reports_effective_used", 1, quota_snapshot["quota_user_count"])
        check("progress_quota_snapshot_deducts_local_attempt", 99, quota_snapshot["quota_remaining"])
        check("progress_quota_snapshot_applies_reserve", 98, quota_snapshot["quota_usable_remaining"])

        from core.market_data_bootstrap_progress import estimate_bootstrap_eta_seconds, format_bootstrap_duration
        eta_seconds = estimate_bootstrap_eta_seconds(
            done=3900,
            initial_done=0,
            total=69360,
            elapsed_seconds=15 * 60,
            quota_limit=6000,
            quota_reserve=50,
        )
        check("bootstrap_eta_is_capped_by_safe_quota_rate", "11:00:06", format_bootstrap_duration(eta_seconds))

    class _PermanentClient:
        def __init__(self):
            self.usage_request_count = 0
            self.data_request_count = 0

        def get_usage(self):
            self.usage_request_count += 1
            return FinMindUsage(user_count=0, api_request_limit=100)

        def get_data(self, *, dataset, data_id=None, start_date=None, end_date=None):
            self.data_request_count += 1
            raise FinMindHttpError("synthetic 403", http_status=403, retryable=False)

    class _AlwaysTransientClient:
        def __init__(self):
            self.usage_request_count = 0
            self.data_request_count = 0

        def get_usage(self):
            self.usage_request_count += 1
            return FinMindUsage(user_count=0, api_request_limit=100)

        def get_data(self, *, dataset, data_id=None, start_date=None, end_date=None):
            self.data_request_count += 1
            raise FinMindHttpError("synthetic persistent 503", http_status=503, retryable=True)

    exhausted_clock = _Clock()
    with TemporaryDirectory() as td:
        ledger = MarketDataJobLedger(Path(td) / "retry_exhausted.sqlite3")
        executor = MarketDataBootstrapExecutor(
            ledger=ledger,
            client=_AlwaysTransientClient(),
            policy=policy,
            now_fn=exhausted_clock.now,
            sleep_fn=exhausted_clock.sleep,
            owner_id="retry-exhausted-worker",
        )
        exhausted_summary = executor.run(manifest=one_manifest, sink=_sink)
        check("retry_budget_exhaustion_blocks_workload", WORKLOAD_BLOCKED, exhausted_summary.workload_status)
        check("retry_budget_is_bounded_by_policy", policy.max_retryable_attempts, exhausted_summary.http_attempts)

    permanent_clock = _Clock()
    with TemporaryDirectory() as td:
        ledger = MarketDataJobLedger(Path(td) / "permanent.sqlite3")
        executor = MarketDataBootstrapExecutor(
            ledger=ledger,
            client=_PermanentClient(),
            policy=policy,
            now_fn=permanent_clock.now,
            sleep_fn=permanent_clock.sleep,
            owner_id="permanent-worker",
        )
        blocked_summary = executor.run(manifest=manifest, sink=_sink)
        check("permanent_4xx_blocks_workload", WORKLOAD_BLOCKED, blocked_summary.workload_status)
        check("permanent_4xx_no_hidden_retry", 1, blocked_summary.http_attempts)
        check("permanent_block_leaves_unstarted_jobs_pending", True, blocked_summary.pending > 0)

    # AI: A slow sink must retain ownership after both ledger leases expire.
    # The contender must fail before provider use or a duplicate commit.
    with TemporaryDirectory() as td:
        live_clock = _Clock()
        live_ledger = MarketDataJobLedger(Path(td) / "live.sqlite3")
        first_client, second_client = _QuotaThenSuccessClient(), _QuotaThenSuccessClient()
        first_client.quota_raised = second_client.quota_raised = True
        first_client.usage_values = second_client.usage_values = []
        first_executor = MarketDataBootstrapExecutor(ledger=live_ledger, client=first_client, policy=policy, now_fn=live_clock.now, sleep_fn=live_clock.sleep, owner_id="live-first")
        second_executor = MarketDataBootstrapExecutor(ledger=live_ledger, client=second_client, policy=policy, now_fn=live_clock.now, sleep_fn=live_clock.sleep, owner_id="live-second")
        attempts = []

        def slow_sink(request, frame):
            if not attempts:
                live_clock.sleep(max(policy.executor_lock_seconds, policy.job_lease_seconds) + 1)
                try:
                    second_executor.run(manifest=manifest, sink=_sink)
                except RuntimeError:
                    attempts.append("blocked")
                else:
                    attempts.append("entered")
            return MarketDataCommitReceipt(committed=True, row_count=len(frame), content_sha256="a" * 64)

        live_summary = first_executor.run(manifest=manifest, sink=slow_sink)
        check("slow_commit_retains_live_executor_ownership_past_lease", ["blocked"], attempts)
        check("slow_commit_finishes_every_request_once", (WORKLOAD_DONE, manifest.total_requests), (live_summary.workload_status, live_summary.http_attempts))
        check("live_executor_contender_uses_zero_provider_calls", (0, 0), (second_client.data_request_count, second_client.usage_request_count))
        resumed_done = second_executor.run(manifest=manifest, sink=_sink)
        check("completed_executor_releases_lock_for_done_resume", WORKLOAD_DONE, resumed_done.workload_status)
        check("done_resume_still_uses_zero_provider_calls", (0, 0), (second_client.data_request_count, second_client.usage_request_count))

    # AI: An execution-scoped SQLite connection must not change the per-job
    # transaction boundary, cross-thread isolation, or read-only durability.
    from unittest.mock import patch as session_patch
    from threading import Thread
    import sqlite3
    with TemporaryDirectory() as td:
        session_ledger = MarketDataJobLedger(Path(td) / "session.sqlite3")
        with session_ledger._connection() as conn:
            conn.execute("CREATE TABLE session_probe (value INTEGER NOT NULL)")
        original_connect = session_ledger._connect
        with session_patch.object(session_ledger, "_connect", wraps=original_connect) as connect_probe:
            with session_ledger.execution_session():
                with session_ledger._connection() as first:
                    first_id = id(first)
                    check("ledger_execution_session_keeps_wal_and_full_sync", ("wal", 2, 1), (
                        str(first.execute("PRAGMA journal_mode").fetchone()[0]).lower(),
                        int(first.execute("PRAGMA synchronous").fetchone()[0]),
                        int(first.execute("PRAGMA foreign_keys").fetchone()[0]),
                    ))
                    first.execute("BEGIN IMMEDIATE")
                    first.execute("INSERT INTO session_probe(value) VALUES (1)")
                    first.execute("COMMIT")
                with session_ledger._connection() as second:
                    check("ledger_session_reuses_one_physical_connection", first_id, id(second))
                check("ledger_session_single_connect_for_multiple_operations", 1, connect_probe.call_count)
                nested_rejected = False
                try:
                    with session_ledger.execution_session():
                        pass
                except RuntimeError as exc:
                    nested_rejected = "不可巢狀" in str(exc)
                check("ledger_session_rejects_nested_open", True, nested_rejected)
                independent = MarketDataJobLedger(Path(td) / "session.sqlite3", read_only=True)
                with independent._connection() as reader:
                    committed_before_close = reader.execute("SELECT value FROM session_probe").fetchall()
                check("ledger_session_commits_are_readable_before_session_close", [1], [int(row[0]) for row in committed_before_close])
                try:
                    with session_ledger._connection() as connection:
                        connection.execute("BEGIN IMMEDIATE")
                        connection.execute("INSERT INTO session_probe(value) VALUES (2)")
                        raise RuntimeError("synthetic rollback")
                except RuntimeError:
                    pass
                with session_ledger._connection() as connection:
                    check("ledger_session_rolls_back_failed_operation_only", [1], [int(row[0]) for row in connection.execute("SELECT value FROM session_probe").fetchall()])
                with session_ledger._connection() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute("INSERT INTO session_probe(value) VALUES (4)")
                with session_ledger._connection() as connection:
                    check("ledger_session_rolls_back_uncommitted_successful_operation", [1], [int(row[0]) for row in connection.execute("SELECT value FROM session_probe").fetchall()])
                separate_thread_connections = []
                def _thread_probe():
                    with session_ledger._connection() as connection:
                        separate_thread_connections.append(id(connection) != first_id)
                worker = Thread(target=_thread_probe)
                worker.start()
                worker.join()
                check("ledger_session_does_not_share_connection_across_threads", [True], separate_thread_connections)
            with session_ledger._connection() as connection:
                check("ledger_session_closure_preserves_committed_only", [1], [int(row[0]) for row in connection.execute("SELECT value FROM session_probe").fetchall()])
            check("ledger_session_closes_handle_and_restores_default_connections", 3, connect_probe.call_count)
        closed_connection_rejected = False
        try:
            first.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            closed_connection_rejected = True
        check("ledger_session_physical_connection_closed_on_exit", True, closed_connection_rejected)

        deliberately_aborted = False
        try:
            with session_ledger.execution_session():
                with session_ledger._connection() as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute("INSERT INTO session_probe(value) VALUES (3)")
                raise RuntimeError("synthetic session abort")
        except RuntimeError as exc:
            deliberately_aborted = str(exc) == "synthetic session abort"
        check("ledger_session_explicit_abort_path_reached", True, deliberately_aborted)
        with MarketDataJobLedger(Path(td) / "session.sqlite3", read_only=True)._connection() as reader:
            check("ledger_session_abort_rolls_back_pending_transaction", [1], [int(row[0]) for row in reader.execute("SELECT value FROM session_probe").fetchall()])

    summary.update(
        {
            "logical_requests": manifest.total_requests,
            "manifest_fingerprint": manifest.manifest_fingerprint,
            "quota_wait_sleep_calls": len(clock.sleeps),
        }
    )
    return results, summary




def validate_market_data_v2_parquet_storage_contract_case(_base_params):
    """Round-3 atomic storage, schema drift, disk gate and commit recovery."""

    from collections import namedtuple
    from datetime import datetime, timezone
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from core.file_integrity import compute_file_sha256, load_json_strict
    from core.market_data_bootstrap_requests import build_bootstrap_request_manifest
    from core.market_data_dataset_registry import get_market_dataset_specs
    from core.market_data_execution_policy import MarketDataExecutionPolicy
    from core.market_data_storage_contract import (
        MARKET_DATA_BOOTSTRAP_MANIFEST_FILENAME,
        MARKET_DATA_DATASET_SCHEMA_FILENAME,
        MarketDataCommitError,
        resolve_market_data_bootstrap_archive_dir,
        resolve_market_data_request_parquet_path,
    )
    from core.market_data_storage_policy import MarketDataStoragePolicy, get_market_data_storage_policy
    from services.downloader.finmind_http import FinMindUsage
    from services.downloader.market_data_executor import MarketDataBootstrapExecutor
    from services.downloader.market_data_ledger import WORKLOAD_DONE, MarketDataJobLedger
    from services.downloader.market_data_storage import (
        MarketDataBootstrapStorageSink,
        ParquetArtifactInspection,
    )

    case_id = "MARKET_DATA_V2_PARQUET_STORAGE"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    trading_date_specs = tuple(
        spec for spec in get_market_dataset_specs(included_only=True)
        if spec.dataset == "TaiwanStockTradingDate"
    )
    trading_date_evidence = {
        "TaiwanStockTradingDate": {"status": "PASS", "observed_dates": ("2026-09-04",)}
    }
    recovery_manifest = build_bootstrap_request_manifest(
        specs=trading_date_specs,
        historical_instruments=("2330",),
        evidence_by_dataset=trading_date_evidence,
        as_of_date="2026-09-04",
    )
    recovery_request = recovery_manifest.requests[0]

    price_specs = tuple(
        spec for spec in get_market_dataset_specs(included_only=True)
        if spec.dataset == "TaiwanStockPrice"
    )
    price_evidence = {"TaiwanStockPrice": {"status": "PASS"}}
    manifest = build_bootstrap_request_manifest(
        specs=price_specs,
        historical_instruments=("1101", "2330"),
        evidence_by_dataset=price_evidence,
        as_of_date="2026-09-04",
    )
    request, second_request = manifest.requests

    class _JsonParquetCodec:
        def __init__(self):
            self.write_count = 0

        def write(self, frame, path, *, metadata, compression):
            self.write_count += 1
            payload = {
                "compression": compression,
                "row_count": len(frame),
                "columns": list(frame.columns),
                "metadata": metadata,
            }
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")

        def inspect(self, path):
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            return ParquetArtifactInspection(
                row_count=int(payload["row_count"]),
                columns=tuple(payload["columns"]),
                metadata=dict(payload["metadata"]),
            )

    tiny_policy = MarketDataStoragePolicy(
        format="parquet",
        compression="zstd",
        minimum_free_bytes=0,
        staging_headroom_multiplier=1.0,
        minimum_staging_headroom_bytes=0,
    )
    DiskUsage = namedtuple("DiskUsage", "total used free")
    enough_disk = lambda _path: DiskUsage(10**9, 0, 10**9)

    with TemporaryDirectory() as td:
        root = Path(td)
        codec = _JsonParquetCodec()
        sink = MarketDataBootstrapStorageSink(
            project_root=root,
            manifest=manifest,
            policy=tiny_policy,
            codec=codec,
            disk_usage_fn=enough_disk,
        )
        archive_dir = resolve_market_data_bootstrap_archive_dir(root, manifest.manifest_fingerprint)
        check("archive_root_is_neutral_market_data_v2_namespace", True, "data/market_data_v2/bootstrap" in archive_dir.as_posix())
        bootstrap_payload = load_json_strict(archive_dir / MARKET_DATA_BOOTSTRAP_MANIFEST_FILENAME)
        check("bootstrap_manifest_binds_request_manifest_fingerprint", manifest.manifest_fingerprint, bootstrap_payload["manifest_fingerprint"])
        check("bootstrap_storage_format_is_parquet", "parquet", bootstrap_payload["format"])
        check("bootstrap_storage_compression_is_zstd", "zstd", bootstrap_payload["compression"])

        frame = pd.DataFrame([{"date": "2026-09-03", "stock_id": "2330"}, {"date": "2026-09-04", "stock_id": "2330"}])
        receipt = sink(request, frame)
        parquet_path = resolve_market_data_request_parquet_path(root, manifest.manifest_fingerprint, request)
        check("commit_receipt_true_after_atomic_publication", True, receipt.committed)
        check("commit_receipt_row_count_matches_frame", len(frame), receipt.row_count)
        check("commit_receipt_hash_matches_published_file", compute_file_sha256(parquet_path), receipt.content_sha256)
        check("published_request_artifact_exists", True, parquet_path.is_file())
        temp_files = list(parquet_path.parent.glob("*.parquet.tmp")) + list(parquet_path.parent.glob(".*.parquet.tmp"))
        check("atomic_commit_leaves_no_temp_file", 0, len(temp_files))
        schema_payload = load_json_strict(parquet_path.parent / MARKET_DATA_DATASET_SCHEMA_FILENAME)
        check("dataset_schema_preserves_provider_column_order", list(frame.columns), schema_payload["columns"])

        recovered = sink.recover_committed(request)
        check("committed_artifact_is_recoverable", True, recovered is not None and recovered.committed)
        check("recovery_hash_matches_original_receipt", receipt.content_sha256, recovered.content_sha256)
        check("recovery_does_not_rewrite_artifact", 1, codec.write_count)

        try:
            sink(second_request, pd.DataFrame([{"date": "2026-09-04", "new_column": 1}]))
        except MarketDataCommitError:
            drift_blocked = True
        else:
            drift_blocked = False
        check("provider_schema_drift_fails_closed", True, drift_blocked)

    with TemporaryDirectory() as td:
        low_disk = lambda _path: DiskUsage(100, 99, 1)
        policy = MarketDataStoragePolicy(
            format="parquet",
            compression="zstd",
            minimum_free_bytes=100,
            staging_headroom_multiplier=1.0,
            minimum_staging_headroom_bytes=10,
        )
        sink = MarketDataBootstrapStorageSink(
            project_root=Path(td),
            manifest=manifest,
            policy=policy,
            codec=_JsonParquetCodec(),
            disk_usage_fn=low_disk,
        )
        try:
            sink(request, pd.DataFrame([{"date": "2026-09-04"}]))
        except MarketDataCommitError as exc:
            low_disk_blocked = "free-space gate" in str(exc)
        else:
            low_disk_blocked = False
        check("low_disk_space_fails_before_publication", True, low_disk_blocked)

    # Crash window regression: file is already atomically published but ledger
    # was not marked DONE.  Executor must recover storage before issuing data HTTP.
    class _RecoveryClient:
        def __init__(self):
            self.usage_request_count = 0
            self.data_request_count = 0

        def get_usage(self):
            self.usage_request_count += 1
            return FinMindUsage(user_count=0, api_request_limit=10)

        def get_data(self, **_kwargs):
            self.data_request_count += 1
            raise AssertionError("committed artifact recovery 不應重新下載 FinMind data")

    execution_policy = MarketDataExecutionPolicy(
        quota_reserve_requests=1,
        quota_resume_headroom_requests=1,
        quota_refresh_every_requests=99,
        quota_poll_seconds=1.0,
        max_retryable_attempts=2,
        retry_backoff_seconds=(1.0,),
        job_lease_seconds=5.0,
        executor_lock_seconds=5.0,
        progress_every_committed_requests=1,
    )
    with TemporaryDirectory() as td:
        root = Path(td)
        sink = MarketDataBootstrapStorageSink(
            project_root=root,
            manifest=recovery_manifest,
            policy=tiny_policy,
            codec=_JsonParquetCodec(),
            disk_usage_fn=enough_disk,
        )
        sink(recovery_request, pd.DataFrame([{"date": "2026-09-04"}]))
        client = _RecoveryClient()
        ledger = MarketDataJobLedger(root / "ledger.sqlite3")
        executor = MarketDataBootstrapExecutor(
            ledger=ledger,
            client=client,
            policy=execution_policy,
            now_fn=lambda: datetime(2026, 9, 6, 15, 0, tzinfo=timezone.utc),
            sleep_fn=lambda _seconds: None,
            owner_id="recovery-worker",
        )
        execution_summary = executor.run(manifest=recovery_manifest, sink=sink)
        check("post_commit_pre_ledger_crash_recovers_to_done", WORKLOAD_DONE, execution_summary.workload_status)
        check("post_commit_recovery_uses_zero_data_http", 0, client.data_request_count)
        check("post_commit_recovery_ledger_http_attempts_zero", 0, execution_summary.http_attempts)

    project_root = Path(__file__).resolve().parents[2]
    requirements = (project_root / "requirements" / "requirements.txt").read_text(encoding="utf-8")
    lock = (project_root / "requirements" / "requirements-lock.txt").read_text(encoding="utf-8")
    check("pyarrow_declared_in_requirements", True, any(line.strip() == "pyarrow" for line in requirements.splitlines()))
    check("pyarrow_exact_version_locked", True, any(line.strip().startswith("pyarrow==") for line in lock.splitlines()))
    check("default_storage_policy_is_parquet_zstd", ("parquet", "zstd"), (get_market_data_storage_policy().format, get_market_data_storage_policy().compression))

    summary.update({"checks": len(results), "manifest_fingerprint": manifest.manifest_fingerprint})
    return results, summary


def validate_market_data_v2_bootstrap_activation_contract_case(_base_params):
    """Round-4 activation requires newest READY evidence and exact identity parity."""

    from dataclasses import asdict
    from datetime import datetime, timezone
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from core.market_data_bootstrap_planner import DatasetProbeEvidence, build_bootstrap_request_plan
    from core.market_data_dataset_registry import (
        BOOTSTRAP_BULK_REFERENCE_DATES,
        BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE,
        get_market_dataset_spec,
        get_market_dataset_specs,
    )
    from core.market_data_execution_policy import MarketDataExecutionPolicy
    from core.market_data_instrument_universe import historical_stock_etf_universe_contract_fingerprint
    from core.market_data_storage_contract import MarketDataCommitError, MarketDataCommitReceipt
    from services.downloader.finmind_http import FinMindUsage
    from services.downloader.market_data_bootstrap_activation import (
        MarketDataBootstrapActivationError,
        execute_market_data_v2_bootstrap,
        get_existing_bootstrap_summary,
        prepare_market_data_v2_bootstrap_activation,
    )
    from services.downloader.market_data_ledger import WORKLOAD_DONE

    case_id = "MARKET_DATA_V2_BOOTSTRAP_ACTIVATION"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    # Full-history completeness may not depend on one reference stock's observed
    # dates. These historically sparse/periodic datasets therefore use the
    # correctness-first per-instrument mode before activation is allowed.
    correctness_first = (
        "TaiwanStockHoldingSharesPer",
        "TaiwanStockFinancialStatements",
        "TaiwanStockBalanceSheet",
        "TaiwanStockCashFlowsStatement",
        "TaiwanStockMonthRevenue",
        "TaiwanStockMarketValueWeight",
    )
    run_bound_checks(
        check,
        (
            ('periodic_full_history_does_not_depend_on_probe_stock_date_union', True, all((get_market_dataset_spec(dataset).bootstrap_mode == BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE for dataset in correctness_first)),),
            ('current_registry_has_no_probe_date_union_bootstrap_dependency', 0, sum((spec.bootstrap_mode == BOOTSTRAP_BULK_REFERENCE_DATES for spec in get_market_dataset_specs(included_only=True))),),
        ),
    )

    specs = get_market_dataset_specs(included_only=True)
    instruments = ("1101", "2330")
    evidence = {
        spec.dataset: DatasetProbeEvidence(
            dataset=spec.dataset,
            status="PASS",
            request_count=1,
            row_count=1,
            columns=("date", "stock_id"),
            observed_dates=(),
            earliest_date="2026-09-04",
            latest_date="2026-09-04",
        )
        for spec in specs
    }
    plan = build_bootstrap_request_plan(
        specs=specs,
        historical_instruments=instruments,
        evidence_by_dataset=evidence,
        as_of_date="2026-09-04",
        quota_limit=1600,
    )

    def _payload(*, status="READY", manifest_fingerprint=None):
        payload = {
            "schema_version": 3,
            "status": status,
            "historical_universe_contract_fingerprint": historical_stock_etf_universe_contract_fingerprint(),
            "generated_at": "2026-09-06T23:00:00+08:00",
            "as_of_date": "2026-09-04",
            "historical_instrument_count": len(instruments),
            "historical_instruments": list(instruments),
            "included_dataset_count": len(specs),
            "excluded_dataset_count": 0,
            "quota": {
                "user_count_before": 0,
                "user_count_after": 1,
                "api_request_limit": 1600,
                "observed_usage_delta": 1,
                "accounting_warning": None,
            },
            "probes": [asdict(evidence[spec.dataset]) for spec in specs],
            "probe_failures": [] if status == "READY" else [{"dataset": specs[0].dataset, "error": "synthetic"}],
            "plan_error": None,
            "plan": asdict(plan) if status == "READY" else None,
        }
        if manifest_fingerprint is not None and payload["plan"] is not None:
            payload["plan"]["manifest_fingerprint"] = manifest_fingerprint
        return payload

    with TemporaryDirectory() as td:
        root = Path(td)
        output_dir = root / "outputs" / "trading" / "smart_downloader" / "market_data_v2"
        output_dir.mkdir(parents=True)
        older = output_dir / "market_data_v2_preflight_plan_20260906_220000.json"
        newer = output_dir / "market_data_v2_preflight_plan_20260906_230000.json"
        older.write_text(json.dumps(_payload(), ensure_ascii=False), encoding="utf-8")
        newer.write_text(json.dumps(_payload(status="BLOCKED"), ensure_ascii=False), encoding="utf-8")
        try:
            prepare_market_data_v2_bootstrap_activation(output_dir=output_dir)
        except MarketDataBootstrapActivationError:
            newest_blocked_stops = True
        else:
            newest_blocked_stops = False
        check("newest_blocked_preflight_cannot_fall_back_to_older_ready", True, newest_blocked_stops)

        newer.write_text(json.dumps(_payload(manifest_fingerprint="0" * 64), ensure_ascii=False), encoding="utf-8")
        try:
            prepare_market_data_v2_bootstrap_activation(output_dir=output_dir)
        except MarketDataBootstrapActivationError:
            drift_blocks = True
        else:
            drift_blocks = False
        check("manifest_fingerprint_drift_blocks_activation", True, drift_blocks)

        stale_universe = _payload()
        stale_universe["historical_universe_contract_fingerprint"] = "0" * 64
        newer.write_text(json.dumps(stale_universe, ensure_ascii=False), encoding="utf-8")
        try:
            prepare_market_data_v2_bootstrap_activation(output_dir=output_dir)
        except MarketDataBootstrapActivationError:
            universe_drift_blocks = True
        else:
            universe_drift_blocks = False
        check("historical_universe_contract_drift_blocks_activation", True, universe_drift_blocks)

        newer.write_text(json.dumps(_payload(), ensure_ascii=False), encoding="utf-8")
        activation = prepare_market_data_v2_bootstrap_activation(output_dir=output_dir)
        check("ready_preflight_rederives_exact_manifest", plan.manifest_fingerprint, activation.manifest.manifest_fingerprint)
        check("ready_preflight_request_count_matches_plan", plan.total_requests, activation.planned_total_requests)
        check("no_ledger_is_created_by_read_only_activation_prepare", None, get_existing_bootstrap_summary(project_root=root, activation=activation))

        class _Client:
            def __init__(self):
                self.data_request_count = 0
                self.usage_request_count = 0

            def get_usage(self):
                self.usage_request_count += 1
                return FinMindUsage(user_count=0, api_request_limit=10000)

            def get_data(self, *, dataset, data_id=None, start_date=None, end_date=None):
                self.data_request_count += 1
                return pd.DataFrame(
                    [{"date": end_date or start_date or "2026-09-04", "stock_id": data_id or "ALL"}]
                )

        class _Sink:
            def recover_committed(self, _request):
                return None

            def __call__(self, _request, frame):
                return MarketDataCommitReceipt(committed=True, row_count=len(frame), content_sha256="a" * 64)

        policy = MarketDataExecutionPolicy(
            quota_reserve_requests=1,
            quota_resume_headroom_requests=1,
            quota_refresh_every_requests=9999,
            quota_poll_seconds=1.0,
            max_retryable_attempts=2,
            retry_backoff_seconds=(1.0,),
            job_lease_seconds=5.0,
            executor_lock_seconds=5.0,
            progress_every_committed_requests=10,
        )
        fixed_now = lambda: datetime(2026, 9, 6, 23, 30, tzinfo=timezone.utc)
        class _RuntimeBlockedSink:
            def validate_activation_readiness(self):
                raise MarketDataCommitError("synthetic missing parquet runtime")

        blocked_client = _Client()
        try:
            execute_market_data_v2_bootstrap(
                activation=activation,
                token="synthetic",
                project_root=root / "runtime_blocked",
                output_dir=output_dir,
                client=blocked_client,
                sink=_RuntimeBlockedSink(),
                policy=policy,
                now_fn=fixed_now,
                sleep_fn=lambda _seconds: None,
            )
        except MarketDataCommitError:
            startup_blocked = True
        else:
            startup_blocked = False
        check("storage_runtime_gate_blocks_before_any_data_http", True, startup_blocked and blocked_client.data_request_count == 0)

        progress = []
        client = _Client()
        result = execute_market_data_v2_bootstrap(
            activation=activation,
            token="synthetic",
            project_root=root,
            output_dir=output_dir,
            client=client,
            sink=_Sink(),
            policy=policy,
            now_fn=fixed_now,
            sleep_fn=lambda _seconds: None,
            progress_fn=progress.append,
        )
        check("explicit_activation_executes_manifest_to_done", WORKLOAD_DONE, result["status"])
        check("activation_done_count_equals_exact_plan", plan.total_requests, result["done"])
        check("activation_first_run_data_http_equals_logical_requests", plan.total_requests, client.data_request_count)
        check("activation_emits_bounded_progress_events", True, 0 < len(progress) <= (plan.total_requests // 10 + 1))
        check("activation_status_paths_are_project_relative", True, not str(result["archive_dir"]).startswith(str(root)))

        resumed = get_existing_bootstrap_summary(project_root=root, activation=activation)
        check("completed_ledger_is_visible_for_resume_preview", plan.total_requests, resumed.done if resumed else -1)
        second_client = _Client()
        second = execute_market_data_v2_bootstrap(
            activation=activation,
            token="synthetic",
            project_root=root,
            output_dir=output_dir,
            client=second_client,
            sink=_Sink(),
            policy=policy,
            now_fn=fixed_now,
            sleep_fn=lambda _seconds: None,
        )
        check("completed_resume_stays_done", WORKLOAD_DONE, second["status"])
        check("completed_resume_uses_zero_data_http", 0, second_client.data_request_count)

    summary.update(
        {
            "checks": len(results),
            "synthetic_exact_requests": plan.total_requests,
            "per_instrument_dataset_count": plan.per_instrument_dataset_count,
        }
    )
    return results, summary


def validate_market_data_v2_adjusted_price_representation_invariance_contract_case(_base_params):
    """Round-13 proves scoped price-representation invariance without authorizing raw levels or dataset scope."""

    import numpy as np
    import pandas as pd

    from core.market_data_adjusted_price_invariance import (
        ADJUSTED_PRICE_PROOF_STATUS,
        ADJUSTED_PRICE_REPRESENTATION_SCHEMA_VERSION,
        ADJUSTED_PRICE_VENDOR_CORRECTION_STATUS,
        PRICE_REPRESENTATION_STATUS_BLOCKED,
        PRICE_REPRESENTATION_STATUS_DEFERRED,
        PRICE_REPRESENTATION_STATUS_INVARIANT,
        adjusted_price_representation_contract_fingerprint,
        adjusted_price_representation_contract_payload,
        get_adjusted_price_representation_contract,
        validate_adjusted_price_representation_contract,
    )
    from core.market_data_research_pit_contract import (
        PIT_LEGALITY_STATUS_CURRENT_VINTAGE_BLOCKED,
        build_research_v2_pit_review_contracts,
        validate_research_v2_pit_review_contracts,
    )
    from core.market_data_research_v2 import (
        RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS,
        RESEARCH_V2_CANDIDATE_SCHEMA_VERSION,
    )
    from filters.breakout_quality.contract import BreakoutQualityLabelPolicy
    from filters.breakout_quality.features import (
        build_breakout_quality_context,
        build_candidate_event_positions,
        label_from_cached_path,
        normalize_ohlcv_array_window,
    )
    from core.market_data_research_scope import (
        RESEARCH_V2_ADJUSTED_PRICE_DATASET as SCOPE_ADJUSTED_PRICE_DATASET,
        build_research_v2_dataset_scope_contracts,
    )

    case_id = "MARKET_DATA_V2_ADJUSTED_PRICE_REPRESENTATION_INVARIANCE"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    contract = get_adjusted_price_representation_contract()
    stats = validate_adjusted_price_representation_contract(contract)
    payload = adjusted_price_representation_contract_payload(contract)
    rules = {row.representation_id: row for row in contract.rules}

    check("round13_adjusted_price_representation_contract_is_versioned", True, ADJUSTED_PRICE_REPRESENTATION_SCHEMA_VERSION >= 1)
    check("round13_corporate_action_restatement_proof_is_explicit", ADJUSTED_PRICE_PROOF_STATUS, contract.proof_status)
    check("round13_arbitrary_vendor_corrections_are_not_claimed_invariant", ADJUSTED_PRICE_VENDOR_CORRECTION_STATUS, contract.vendor_correction_status)
    check("round13_representation_fingerprint_is_deterministic", adjusted_price_representation_contract_fingerprint(contract), adjusted_price_representation_contract_fingerprint())
    check("round13_raw_absolute_price_levels_remain_blocked", PRICE_REPRESENTATION_STATUS_BLOCKED, rules["absolute_adjusted_price_level_v1"].status)
    check("round13_volume_field_is_outside_price_restatement_proof", PRICE_REPRESENTATION_STATUS_DEFERRED, rules["adjusted_dataset_volume_field_v1"].status)
    check("round13_relative_price_primitives_are_proven_invariant", True, all(rules[key].status == PRICE_REPRESENTATION_STATUS_INVARIANT for key in ("predecision_price_order_relations_v1", "anchor_relative_ohlc_v1", "relative_price_context_v1", "matured_anchor_relative_future_path_v1")))
    check("round13_never_authorizes_dataset_scope", False, bool(stats["scientific_input_authorized"]))
    check("round13_payload_keeps_proof_and_vendor_revision_scope_separate", True, payload["proof_status"] == ADJUSTED_PRICE_PROOF_STATUS and payload["vendor_correction_status"] == ADJUSTED_PRICE_VENDOR_CORRECTION_STATUS)

    dates = pd.date_range("2026-01-01", periods=8, freq="D")
    base = pd.DataFrame(
        {
            "Open": [10.0, 10.5, 11.0, 11.0, 11.5, 12.0, 13.0, 13.0],
            "High": [10.5, 11.0, 11.5, 11.2, 12.0, 12.2, 13.5, 13.2],
            "Low": [9.8, 10.2, 10.8, 10.7, 11.2, 11.8, 12.5, 12.7],
            "Close": [10.2, 10.8, 11.2, 11.0, 11.8, 12.1, 13.2, 13.0],
            "Volume": [100, 110, 120, 130, 140, 150, 160, 170],
        },
        index=dates,
    )
    scale = 0.25
    restated = base.copy()
    restated.loc[:, ["Open", "High", "Low", "Close"]] *= scale
    base_events = build_candidate_event_positions(base, (3,))
    restated_events = build_candidate_event_positions(restated, (3,))
    event_signature = [(int(row["pos"]), int(row["high_len"])) for row in base_events]
    restated_signature = [(int(row["pos"]), int(row["high_len"])) for row in restated_events]
    check("predecision_candidate_membership_is_scale_invariant", event_signature, restated_signature)

    event = base_events[0]
    event_pos = int(event["pos"])
    feature_window = base.iloc[event_pos - 3:event_pos + 1][["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=np.float64)
    restated_window = restated.iloc[event_pos - 3:event_pos + 1][["Open", "High", "Low", "Close", "Volume"]].to_numpy(dtype=np.float64)
    normalized = normalize_ohlcv_array_window(feature_window, float(base["Close"].iloc[event_pos]))
    normalized_restated = normalize_ohlcv_array_window(restated_window, float(restated["Close"].iloc[event_pos]))
    check("anchor_relative_ohlcv_feature_is_scale_invariant", True, bool(np.allclose(normalized, normalized_restated, rtol=0.0, atol=1e-7)))

    benchmark_scale = 0.4
    benchmark = feature_window.copy()
    benchmark[:, :4] *= 2.0
    benchmark_restated = benchmark.copy()
    benchmark_restated[:, :4] *= benchmark_scale
    benchmark_norm = normalize_ohlcv_array_window(benchmark, float(benchmark[-1, 3]))
    benchmark_norm_restated = normalize_ohlcv_array_window(benchmark_restated, float(benchmark_restated[-1, 3]))
    check("benchmark_price_representation_allows_independent_positive_scale", True, bool(np.allclose(benchmark_norm, benchmark_norm_restated, rtol=0.0, atol=1e-7)))

    policy = BreakoutQualityLabelPolicy(
        feature_window_bars=4,
        label_horizon_bars=3,
        label_path_cache_bars=3,
        high_len_values=(3, 4),
        min_mfe_return=0.05,
        min_reward_risk_ratio=2.0,
        max_adverse_return=-0.10,
    )
    context = build_breakout_quality_context(base, event_pos=event_pos, high_len=int(event["high_len"]), breakout_level=float(event["breakout_level"]), policy=policy)
    restated_context = build_breakout_quality_context(restated, event_pos=event_pos, high_len=int(restated_events[0]["high_len"]), breakout_level=float(restated_events[0]["breakout_level"]), policy=policy)
    check("relative_price_context_is_scale_invariant", True, bool(np.allclose(context, restated_context, rtol=0.0, atol=1e-7)))

    anchor = 100.0
    highs = np.asarray([106.0, 108.0, 109.0], dtype=np.float64)
    lows = np.asarray([99.0, 98.0, 97.0], dtype=np.float64)
    label = label_from_cached_path(highs, lows, anchor_price=anchor, available_bars=3, policy=policy)
    later_restatement_scale = 0.37
    label_restated = label_from_cached_path(highs * later_restatement_scale, lows * later_restatement_scale, anchor_price=anchor * later_restatement_scale, available_bars=3, policy=policy)
    label_signature = (label.label, label.reason, label.max_upside_return, label.max_downside_return, label.decision_mfe_return, label.decision_mae_return, label.decision_reward_risk_ratio, label.first_hit_bar)
    restated_label_signature = (label_restated.label, label_restated.reason, label_restated.max_upside_return, label_restated.max_downside_return, label_restated.decision_mfe_return, label_restated.decision_mae_return, label_restated.decision_reward_risk_ratio, label_restated.first_hit_bar)
    check("matured_ratio_target_and_hit_order_are_scale_invariant", True, bool(np.allclose(np.asarray(label_signature[2:7], dtype=float), np.asarray(restated_label_signature[2:7], dtype=float), equal_nan=True, rtol=0.0, atol=1e-12) and label_signature[:2] == restated_label_signature[:2] and label_signature[7] == restated_label_signature[7]))
    check("raw_absolute_anchor_level_is_not_invariant", True, anchor != anchor * later_restatement_scale)

    pit_contracts = build_research_v2_pit_review_contracts()
    pit_stats = validate_research_v2_pit_review_contracts(pit_contracts)
    adjusted = next(row for row in pit_contracts if row.dataset == "TaiwanStockPriceAdj")
    check("pit_review_binds_adjusted_price_representation_proof_identity", adjusted_price_representation_contract_fingerprint(), adjusted.representation_contract_fingerprint)
    check("pit_review_keeps_raw_current_vintage_level_fail_closed", PIT_LEGALITY_STATUS_CURRENT_VINTAGE_BLOCKED, adjusted.pit_legality_status)
    check("pit_review_exposes_proven_representation_status", ADJUSTED_PRICE_PROOF_STATUS, pit_stats["adjusted_price_representation_proof_status"])
    check("candidate_identity_pins_adjusted_price_representation_proof", True, RESEARCH_V2_CANDIDATE_SCHEMA_VERSION >= 5 and "adjusted_price_representation_contract_fingerprint" in RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS)

    scope_adjusted = next(
        row for row in build_research_v2_dataset_scope_contracts()
        if row.dataset == SCOPE_ADJUSTED_PRICE_DATASET
    )
    scope_direct_fields = {
        field
        for rule in scope_adjusted.field_authorizations
        if rule.direct_scientific_use_authorized
        for field in rule.fields
    }
    invariant_ids = {
        rule.representation_id for rule in contract.rules
        if rule.status == PRICE_REPRESENTATION_STATUS_INVARIANT
    }
    check("round13_proof_owner_remains_separate_from_later_scope_authorization", False, bool(stats["scientific_input_authorized"]))
    check("round14_scope_never_authorizes_raw_adjusted_price_fields_directly", set(), scope_direct_fields)
    check("round14_scope_uses_exactly_round13_invariant_representations", invariant_ids, set(scope_adjusted.authorized_representation_ids))

    summary.update({
        "checks": len(results),
        "proof_status": contract.proof_status,
        "contract_fingerprint": stats["contract_fingerprint"],
    })
    return results, summary


__all__ = [
    "validate_market_data_v2_preflight_planner_contract_case",
    "validate_market_data_v2_resumable_executor_contract_case",
    "validate_market_data_v2_parquet_storage_contract_case",
    "validate_market_data_v2_bootstrap_activation_contract_case",
    "validate_market_data_v2_provider_snapshot_completion_contract_case",
    "validate_market_data_v2_trading_workbench_sidecar_contract_case",
    "validate_market_data_v2_trading_historical_latest_view_contract_case",
    "validate_market_data_v2_research_candidate_contract_case",
    "validate_market_data_v2_research_pit_review_contract_case",
    "validate_market_data_v2_research_required_cutoff_isolation_contract_case",
    "validate_market_data_v2_research_non_daily_pit_legality_contract_case",
    "validate_market_data_v2_adjusted_price_representation_invariance_contract_case",
    "validate_market_data_v2_research_scope_field_authorization_contract_case",
]

def validate_market_data_v2_provider_snapshot_completion_contract_case(_base_params):
    """Round-5 finalization publishes READY only after full local artifact verification."""

    from datetime import datetime, timedelta, timezone
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from core.file_integrity import canonical_json_sha256, load_json_strict
    from core.market_data_bootstrap_requests import BootstrapHttpRequest, BootstrapRequestManifest
    from core.market_data_storage_contract import MarketDataCommitReceipt, resolve_market_data_provider_snapshot_path
    from services.downloader.market_data_bootstrap_activation import MarketDataBootstrapActivation
    from services.downloader.market_data_bootstrap_completion import (
        MarketDataBootstrapCompletionError,
        finalize_market_data_v2_provider_snapshot,
    )
    from services.downloader.market_data_ledger import MarketDataJobLedger, WORKLOAD_DONE

    case_id = "MARKET_DATA_V2_PROVIDER_SNAPSHOT_COMPLETION"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    requests = (
        BootstrapHttpRequest("TaiwanStockPriceAdj", "per_instrument_full_range", "2330", "1900-01-01", "2026-09-07"),
        BootstrapHttpRequest("TaiwanStockPrice", "per_instrument_full_range", "2330", "1900-01-01", "2026-09-07"),
    )
    manifest = BootstrapRequestManifest(
        as_of_date="2026-09-07",
        full_range_start="1900-01-01",
        registry_fingerprint=canonical_json_sha256({"registry": "synthetic"}),
        manifest_fingerprint=canonical_json_sha256({"manifest": [request.request_id for request in requests]}),
        historical_instrument_count=1,
        requests=requests,
    )
    activation = MarketDataBootstrapActivation(
        preflight_path=Path("outputs/trading/smart_downloader/market_data_v2/synthetic_preflight.json"),
        manifest=manifest,
        preflight_quota_limit=1600,
        planned_total_requests=manifest.total_requests,
    )
    now = datetime(2026, 9, 7, 0, 30, tzinfo=timezone.utc)
    receipts = {
        requests[0].request_id: MarketDataCommitReceipt(True, 100, "a" * 64),
        requests[1].request_id: MarketDataCommitReceipt(True, 120, "b" * 64),
    }

    class _Storage:
        def __init__(self, values):
            self.values = values

        def recover_committed(self, request):
            return self.values.get(request.request_id)

    def _write_storage_manifest(root: Path):
        from core.file_integrity import atomic_write_json
        from core.market_data_storage_contract import (
            MARKET_DATA_BOOTSTRAP_MANIFEST_FILENAME,
            build_bootstrap_storage_manifest_payload,
            resolve_market_data_bootstrap_archive_dir,
        )
        from core.market_data_storage_policy import get_market_data_storage_policy

        archive_dir = resolve_market_data_bootstrap_archive_dir(root, manifest.manifest_fingerprint)
        archive_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            archive_dir / MARKET_DATA_BOOTSTRAP_MANIFEST_FILENAME,
            build_bootstrap_storage_manifest_payload(manifest, get_market_data_storage_policy()),
        )

    def _seed_done(root: Path):
        from core.market_data_storage_contract import resolve_market_data_bootstrap_ledger_path

        _write_storage_manifest(root)
        ledger = MarketDataJobLedger(
            resolve_market_data_bootstrap_ledger_path(root, manifest.manifest_fingerprint)
        )
        workload_id = ledger.seed_manifest(manifest, now=now)
        owner = "synthetic-finalizer"
        ledger.acquire_executor_lock(
            workload_id,
            owner_id=owner,
            now=now,
            lease_until=now + timedelta(minutes=5),
        )
        for request in requests:
            job = ledger.claim_next_job(
                workload_id,
                owner_id=owner,
                now=now,
                lease_until=now + timedelta(minutes=5),
            )
            if job is None or job.request_id != request.request_id:
                raise AssertionError("synthetic ledger claim order mismatch")
            receipt = receipts[request.request_id]
            ledger.mark_done(
                workload_id,
                request.request_id,
                row_count=receipt.row_count,
                content_sha256=receipt.content_sha256,
                now=now,
            )
        ledger.set_workload_status(workload_id, status=WORKLOAD_DONE, now=now)
        return ledger, workload_id

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _ledger, _workload_id = _seed_done(root)
        output_dir = root / "outputs" / "trading" / "smart_downloader" / "market_data_v2"
        progress = []
        result = finalize_market_data_v2_provider_snapshot(
            activation=activation,
            project_root=root,
            output_dir=output_dir,
            now_fn=lambda: now,
            storage=_Storage(receipts),
            progress_fn=lambda event: progress.append(dict(event)),
            progress_every=1,
        )
        snapshot_path = resolve_market_data_provider_snapshot_path(root, manifest.manifest_fingerprint)
        payload = load_json_strict(snapshot_path)
        check("done_archive_finalizes_ready_snapshot", "READY", result["status"])
        check("all_requests_verified_before_ready", manifest.total_requests, result["verified_requests"])
        check("provider_snapshot_total_rows_are_ledger_derived", 220, result["total_rows"])
        check("provider_snapshot_manifest_is_persisted", True, snapshot_path.is_file())
        check("provider_snapshot_identity_matches_report", result["snapshot_fingerprint"], payload["snapshot_fingerprint"])
        check("provider_snapshot_path_is_project_relative", False, str(result["provider_snapshot_path"]).startswith(str(root)))
        check("verification_progress_reaches_total", manifest.total_requests, progress[-1]["verified"])

        from core.market_data_storage_contract import (
            MARKET_DATA_BOOTSTRAP_MANIFEST_FILENAME,
            resolve_market_data_bootstrap_archive_dir,
        )
        bootstrap_manifest_path = resolve_market_data_bootstrap_archive_dir(
            root, manifest.manifest_fingerprint
        ) / MARKET_DATA_BOOTSTRAP_MANIFEST_FILENAME
        bootstrap_manifest_path.unlink()
        try:
            finalize_market_data_v2_provider_snapshot(
                activation=activation,
                project_root=root,
                output_dir=output_dir,
                now_fn=lambda: now,
                storage=_Storage(receipts),
            )
        except MarketDataBootstrapCompletionError:
            missing_storage_manifest_blocks = True
        else:
            missing_storage_manifest_blocks = False
        check("missing_storage_manifest_blocks_snapshot", True, missing_storage_manifest_blocks)
        _write_storage_manifest(root)

        reused = finalize_market_data_v2_provider_snapshot(
            activation=activation,
            project_root=root,
            output_dir=output_dir,
            now_fn=lambda: now + timedelta(minutes=1),
            storage=_Storage(receipts),
            progress_every=10,
        )
        check("immutable_snapshot_is_reused_after_reverification", True, reused["reused_existing_snapshot"])
        check("reverify_keeps_same_snapshot_fingerprint", result["snapshot_fingerprint"], reused["snapshot_fingerprint"])

        bad_receipts = dict(receipts)
        bad_receipts[requests[0].request_id] = MarketDataCommitReceipt(True, 100, "c" * 64)
        try:
            finalize_market_data_v2_provider_snapshot(
                activation=activation,
                project_root=root,
                output_dir=output_dir,
                now_fn=lambda: now,
                storage=_Storage(bad_receipts),
            )
        except MarketDataBootstrapCompletionError:
            sha_mismatch_blocks = True
        else:
            sha_mismatch_blocks = False
        check("artifact_sha_mismatch_blocks_snapshot", True, sha_mismatch_blocks)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        from core.market_data_storage_contract import resolve_market_data_bootstrap_ledger_path

        _write_storage_manifest(root)
        ledger = MarketDataJobLedger(
            resolve_market_data_bootstrap_ledger_path(root, manifest.manifest_fingerprint)
        )
        ledger.seed_manifest(manifest, now=now)
        try:
            finalize_market_data_v2_provider_snapshot(
                activation=activation,
                project_root=root,
                output_dir=root / "outputs",
                now_fn=lambda: now,
                storage=_Storage(receipts),
            )
        except MarketDataBootstrapCompletionError:
            incomplete_blocks = True
        else:
            incomplete_blocks = False
        check("unfinished_ledger_cannot_publish_provider_snapshot", True, incomplete_blocks)

    summary.update({"checks": len(results), "manifest_fingerprint": manifest.manifest_fingerprint})
    return results, summary


def validate_market_data_v2_trading_workbench_sidecar_contract_case(_base_params):
    """Round-6 Trading integration stays isolated, resumable and non-blocking for current rule-based execution."""

    from dataclasses import replace
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from unittest.mock import patch

    from core.file_integrity import atomic_write_json, canonical_json_sha256
    from core.market_data_bootstrap_requests import build_registry_fingerprint
    from core.market_data_dataset_registry import (
        DAILY_PERIODIC_REPAIR,
        TRADING_QUERY_AUTO,
        get_market_dataset_specs,
        get_market_dataset_spec,
        resolve_market_dataset_row_identity,
        validate_market_dataset_registry,
    )
    from core.market_data_provider_snapshot import (
        MARKET_DATA_PROVIDER_NAME,
        MARKET_DATA_PROVIDER_SNAPSHOT_ROLE,
        MARKET_DATA_PROVIDER_SNAPSHOT_SCHEMA_VERSION,
    )
    from core.market_data_integrity_contract import (
        DATE_SEMANTIC_ATTENTION,
        DATE_SEMANTIC_FAIL,
        DATE_SEMANTIC_PARTIAL,
        DATE_SEMANTIC_PASS,
        DATE_SEMANTIC_TRADING_CALENDAR_DENSE,
        DATE_SEMANTIC_TRADING_CALENDAR_SPARSE,
        DATE_SEMANTIC_UNVERIFIED_STATUS,
        evaluate_date_semantics,
        validate_market_data_integrity_contract,
    )
    from services.downloader.market_data_integrity_audit import (
        _corroborated_stock_session_dates,
        _dataset_validation_summary,
        _natural_key_issue_counts,
        _resolve_validation_target_date,
    )
    from core.market_data_storage_contract import resolve_market_data_provider_snapshot_path
    from core.market_data_trading_storage_contract import (
        resolve_trading_market_data_v2_root,
        resolve_trading_market_data_v2_state_path,
    )
    from core.market_data_trading_sync import build_trading_sync_request_manifest
    from core.market_data_trading_sync_policy import get_market_data_trading_sync_policy
    from services.downloader.finmind_http import FinMindUsage
    from services.downloader.market_data_trading_sync import sync_market_data_v2_trading_archive

    case_id = "MARKET_DATA_V2_TRADING_WORKBENCH_SIDECAR"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    registry = validate_market_dataset_registry()
    specs = get_market_dataset_specs(included_only=True)
    integrity_contract = validate_market_data_integrity_contract()
    check("integrity_contract_covers_current_included_registry", len(specs), integrity_contract["dataset_count"])
    check("integrity_contract_has_authoritative_calendar_owner", 1, integrity_contract["authoritative_calendar_count"])
    check("integrity_contract_has_dense_trading_date_scope", True, integrity_contract["dense_trading_calendar_count"] > 0)
    # AI: Operational publication policy changes can be made in-place. Cached
    # contracts must still observe a changed time and restore the old semantics.
    from core import market_data_freshness_contract as freshness_owner
    with patch.object(
        freshness_owner, "_build_freshness_contracts",
        wraps=freshness_owner._build_freshness_contracts,
    ) as builder:
        freshness_owner._cached_freshness_contracts.cache_clear()
        first_contracts = freshness_owner.get_market_data_freshness_contracts(specs=specs)
        cached_contracts = freshness_owner.get_market_data_freshness_contracts(specs=tuple(specs))
        with patch.dict(
            freshness_owner.MARKET_DATA_V2_PUBLICATION_POLICY["conservative_fallback"],
            {"first_check_time": "22:17"},
        ):
            changed_contracts = freshness_owner.get_market_data_freshness_contracts(specs=specs)
        restored_contracts = freshness_owner.get_market_data_freshness_contracts(specs=specs)
        check(
            "trading_freshness_reuses_immutable_registry_and_publication_policy",
            (first_contracts, first_contracts, 2),
            (cached_contracts, restored_contracts, builder.call_count),
        )
        check(
            "trading_freshness_policy_in_place_drift_cannot_reuse_stale_contract",
            True,
            any(a != b for a, b in zip(first_contracts, changed_contracts, strict=True)),
        )
        with patch.object(freshness_owner, "MARKET_DATA_V2_PUBLICATION_POLICY", {"invalid": True}):
            try:
                freshness_owner.get_market_data_freshness_contracts(specs=specs)
            except ValueError:
                invalid_rejected = True
            else:
                invalid_rejected = False
        check("trading_freshness_rejects_invalid_policy_after_cache_warmup", True, invalid_rejected)

    date_pass = evaluate_date_semantics(
        mode=DATE_SEMANTIC_TRADING_CALENDAR_DENSE,
        observed_dates=("2026-09-07", "2026-09-08", "2026-09-09"),
        trading_calendar_dates=("2026-09-07", "2026-09-08", "2026-09-09"),
    )
    check("date_semantic_dense_presence_passes_complete_calendar_span", DATE_SEMANTIC_PASS, date_pass.status)
    date_gap = evaluate_date_semantics(
        mode=DATE_SEMANTIC_TRADING_CALENDAR_DENSE,
        observed_dates=("2026-09-07", "2026-09-09"),
        trading_calendar_dates=("2026-09-07", "2026-09-08", "2026-09-09"),
    )
    check("date_semantic_dense_presence_reports_provider_gap_without_local_corruption", DATE_SEMANTIC_ATTENTION, date_gap.status)
    check("date_semantic_gap_reports_missing_date", ("2026-09-08",), date_gap.missing_dates)
    historical_weekend_limit = evaluate_date_semantics(
        mode=DATE_SEMANTIC_TRADING_CALENDAR_DENSE,
        observed_dates=("2007-03-02", "2007-03-05"),
        trading_calendar_dates=("2007-03-02", "2007-03-03", "2007-03-05"),
    )
    check(
        "historical_weekend_session_absence_is_evidence_limit_not_provider_gap",
        DATE_SEMANTIC_PARTIAL,
        historical_weekend_limit.status,
    )
    check(
        "historical_weekend_session_is_reported_as_unverified_scope",
        ("2007-03-03",),
        historical_weekend_limit.unverified_dates,
    )
    check(
        "historical_weekend_session_is_not_reported_as_missing_provider_date",
        (),
        historical_weekend_limit.missing_dates,
    )
    date_unverified = evaluate_date_semantics(
        mode=DATE_SEMANTIC_TRADING_CALENDAR_DENSE,
        observed_dates=("2026-09-06", "2026-09-07"),
        trading_calendar_dates=("2026-09-07", "2026-09-08"),
    )
    check("date_semantic_marks_partial_when_calendar_covers_only_overlap", DATE_SEMANTIC_PARTIAL, date_unverified.status)
    sparse_presence = evaluate_date_semantics(
        mode=DATE_SEMANTIC_TRADING_CALENDAR_SPARSE,
        observed_dates=("2026-09-07", "2026-09-09"),
        trading_calendar_dates=("2026-09-07", "2026-09-08", "2026-09-09"),
    )
    check("sparse_stock_session_feed_does_not_require_rows_every_market_day", DATE_SEMANTIC_PASS, sparse_presence.status)
    synthetic_semantic_rows = {
        "TaiwanStockTradingDate": {"observed_dates": {"2026-07-09", "2026-07-10", "2026-07-13"}},
        "TaiwanStockPrice": {"observed_dates": {"2026-07-09", "2026-07-13"}},
        "TaiwanStockPriceAdj": {"observed_dates": {"2026-07-09", "2026-07-13"}},
        "TaiwanStockTotalReturnIndex": {"observed_dates": {"2026-07-09", "2026-07-13"}},
    }
    corroborated_sessions = _corroborated_stock_session_dates(synthetic_semantic_rows)
    check(
        "exceptional_calendar_only_closure_is_not_treated_as_actual_stock_session",
        ("2026-07-09", "2026-07-13"),
        corroborated_sessions,
    )
    anchor_excluded_sessions = _corroborated_stock_session_dates(
        synthetic_semantic_rows,
        exclude_dataset="TaiwanStockPrice",
    )
    check(
        "activity_anchor_does_not_self_prove_its_own_date_presence",
        ("2026-07-09", "2026-07-13"),
        anchor_excluded_sessions,
    )
    key_nulls, key_duplicates = _natural_key_issue_counts(
        pd.DataFrame({"date": ["2026-09-08", "2026-09-08", None], "stock_id": ["2330", "2330", "2317"]}),
        ("date", "stock_id"),
    )
    check("natural_key_audit_detects_null_key_rows", 1, key_nulls)
    check("natural_key_audit_detects_duplicate_key_rows", 2, key_duplicates)
    stock_info_key = resolve_market_dataset_row_identity(get_market_dataset_spec("TaiwanStockInfo"))
    option_vix_key = resolve_market_dataset_row_identity(get_market_dataset_spec("TaiwanOptionVix"))
    check("stock_info_row_identity_preserves_industry_category", ("stock_id", "type", "date", "industry_category"), stock_info_key)
    check("option_vix_row_identity_preserves_intraday_time", ("date", "time"), option_vix_key)
    from core.market_data_integrity_contract import resolve_date_semantic_mode
    check(
        "securities_lending_uses_sparse_stock_session_presence_contract",
        DATE_SEMANTIC_TRADING_CALENDAR_SPARSE,
        resolve_date_semantic_mode(get_market_dataset_spec("TaiwanStockSecuritiesLending")),
    )
    check(
        "day_trading_borrow_fee_uses_sparse_stock_session_presence_contract",
        DATE_SEMANTIC_TRADING_CALENDAR_SPARSE,
        resolve_date_semantic_mode(get_market_dataset_spec("TaiwanStockDayTradingBorrowingFeeRate")),
    )
    from core.market_data_trading_view import merge_market_data_v2_fragments
    stock_info_merged = merge_market_data_v2_fragments(
        [pd.DataFrame({
            "stock_id": ["2330", "2330"],
            "type": ["twse", "twse"],
            "date": ["2026-09-11", "2026-09-11"],
            "industry_category": ["半導體業", "上市"],
        })],
        primary_key=stock_info_key,
    )
    check("stock_info_latest_view_does_not_collapse_legitimate_category_rows", 2, len(stock_info_merged))
    vix_merged = merge_market_data_v2_fragments(
        [pd.DataFrame({
            "date": ["2026-09-11", "2026-09-11"],
            "time": ["09:00:00", "09:01:00"],
            "vix": [18.1, 18.2],
        })],
        primary_key=option_vix_key,
    )
    check("option_vix_latest_view_does_not_collapse_intraday_rows", 2, len(vix_merged))
    from services.downloader.market_data_trading_storage import MarketDataTradingStorageSink
    observed_bounds = MarketDataTradingStorageSink._frame_date_bounds(
        pd.DataFrame({"date": ["2026-09-05", "2026-09-07", "bad"]})
    )
    check("trading_storage_observes_actual_frame_date_bounds", ("2026-09-05", "2026-09-07"), observed_bounds)
    periodic = tuple(spec for spec in specs if spec.daily_mode == DAILY_PERIODIC_REPAIR)
    check("registry_remains_valid_after_trading_query_contract", True, registry["included"] > 0)
    check("periodic_datasets_have_explicit_query_policy", True, all(spec.trading_query_mode != TRADING_QUERY_AUTO for spec in periodic))
    check("periodic_datasets_have_positive_lookback", True, all(spec.trading_lookback_periods > 0 for spec in periodic))
    from core.console_report import format_datetime_in_timezone
    check(
        "pending_console_timestamp_uses_publication_timezone",
        "2026-09-11 19:49",
        format_datetime_in_timezone(
            "2026-09-11T11:49:00+00:00",
            timezone_name="Asia/Taipei",
        ),
    )

    registry_fp = build_registry_fingerprint(specs)
    first_spec = specs[0]
    # AI: A cached registry digest is legal only for identical immutable inputs.
    # Never let the cache hide a provider-identity drift or reuse an old schema.
    from core import market_data_bootstrap_requests as bootstrap_requests
    with patch.object(
        bootstrap_requests,
        "_compute_registry_fingerprint",
        wraps=bootstrap_requests._compute_registry_fingerprint,
    ) as compute_fp:
        bootstrap_requests._cached_registry_fingerprint.cache_clear()
        first = build_registry_fingerprint(iter(specs))
        repeated = build_registry_fingerprint(specs)
        changed_specs = (
            replace(first_spec, bootstrap_mode="isolated_changed_bootstrap_mode"),
            *specs[1:],
        )
        changed = build_registry_fingerprint(changed_specs)
        restored = build_registry_fingerprint(specs)
        check(
            "provider_registry_digest_reuses_only_identical_immutable_registry",
            (first, first, first, 2),
            (repeated, restored, registry_fp, compute_fp.call_count),
        )
        check(
            "provider_registry_digest_recomputes_changed_bootstrap_semantics",
            True,
            changed != first,
        )
    # A legacy caller may supply a nonhashable nested field despite the tuple
    # annotation. It must still use the canonical digest implementation.
    nonhashable_specs = (replace(first_spec, fixed_data_ids=["TEST"]), *specs[1:])
    check(
        "provider_registry_digest_keeps_nonhashable_inputs_compatible",
        bootstrap_requests._compute_registry_fingerprint(nonhashable_specs),
        build_registry_fingerprint(nonhashable_specs),
    )
    specs_with_view_only_row_identity_change = tuple(
        replace(spec, row_identity_hint=("synthetic_row_id",)) if spec.dataset == first_spec.dataset else spec
        for spec in specs
    )
    check(
        "row_identity_hint_does_not_mutate_provider_registry_fingerprint",
        registry_fp,
        build_registry_fingerprint(specs_with_view_only_row_identity_change),
    )
    check(
        "integrity_target_prefers_latest_dataset_attempt_over_completed_rollup",
        "2026-09-11",
        _resolve_validation_target_date(
            {"datasets": {"synthetic": {"last_attempt_target_date": "2026-09-11", "last_ready_target_date": "2026-09-10"}}},
            fallback="2026-09-10",
        ),
    )
    from core.market_data_dataset_readiness import (
        MARKET_DATA_DATASET_VALIDATION_CONTRACT_VERSION,
        VALIDATION_STATUS_READY,
    )
    incomplete_rows = {
        spec.dataset: {
            "validation_contract_version": MARKET_DATA_DATASET_VALIDATION_CONTRACT_VERSION,
            "schema_status": VALIDATION_STATUS_READY,
            "coverage_status": VALIDATION_STATUS_READY,
            "status": "WAIT_PUBLISH",
            "last_attempt_target_date": "2026-09-11",
            "last_ready_target_date": "2026-09-10",
        }
        for spec in specs
    }
    with patch(
        "services.downloader.market_data_integrity_audit.load_market_data_dataset_state",
        return_value={"datasets": incomplete_rows},
    ):
        incomplete_summary = _dataset_validation_summary(Path.cwd(), fallback_target_date="2026-09-10")
    check("integrity_state_contract_does_not_fail_for_current_publication_wait", "PASS", incomplete_summary["state_contract_status"])
    check("integrity_current_target_readiness_remains_incomplete_while_waiting", "INCOMPLETE", incomplete_summary["current_target_status"])
    check("integrity_current_target_uses_latest_attempt_date", "2026-09-11", incomplete_summary["target_date"])
    provider = {
        "status": "READY",
        "snapshot_fingerprint": "a" * 64,
        "manifest_fingerprint": "b" * 64,
        "registry_fingerprint": registry_fp,
        "as_of_date": "2026-09-04",
        "historical_instrument_count": 3210,
    }
    policy = get_market_data_trading_sync_policy()
    manifest_a = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
    )
    manifest_b = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
    )
    check("trading_manifest_is_deterministic", manifest_a.manifest_fingerprint, manifest_b.manifest_fingerprint)
    check("trading_manifest_covers_every_included_dataset", {spec.dataset for spec in specs}, {request.dataset for request in manifest_a.requests})
    def _allowed_trading_data_ids(dataset):
        spec = next(item for item in specs if item.dataset == dataset)
        return spec.trading_fixed_data_ids or spec.fixed_data_ids
    check("trading_manifest_never_expands_to_historical_stock_universe", True, all(request.data_id is None or request.data_id in _allowed_trading_data_ids(request.dataset) for request in manifest_a.requests))
    large_trader_requests = [request for request in manifest_a.requests if request.dataset == "TaiwanFuturesOpenInterestLargeTraders"]
    check("trading_large_trader_manifest_uses_raw_api_tx_code", True, bool(large_trader_requests) and {request.data_id for request in large_trader_requests} == {"TX"})
    price_adj_requests = [request for request in manifest_a.requests if request.dataset == "TaiwanStockPriceAdj"]
    check("trading_priceadj_daily_sync_uses_full_market_exact_date_requests", True, bool(price_adj_requests) and all(request.data_id is None and request.start_date == request.end_date for request in price_adj_requests))
    check("trading_policy_is_non_blocking_for_current_execution", False, policy.execution_fail_closed)
    selective_manifest = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"TaiwanStockPrice", "TaiwanStockPER"},
        previous_ready_dates_by_dataset={"TaiwanStockPrice": "2026-09-04", "TaiwanStockPER": "2026-09-04"},
    )
    check("selective_due_manifest_keeps_full_registry_identity", manifest_a.registry_fingerprint, selective_manifest.registry_fingerprint)
    check("selective_due_manifest_only_contains_due_datasets", {"TaiwanStockPrice", "TaiwanStockPER"}, {request.dataset for request in selective_manifest.requests})
    check("selective_due_manifest_is_smaller_than_full_daily_manifest", True, 0 < selective_manifest.total_requests < manifest_a.total_requests)
    retry_manifest_a = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"TaiwanStockPrice", "TaiwanStockPER"},
        previous_ready_dates_by_dataset={"TaiwanStockPrice": "2026-09-04", "TaiwanStockPER": "2026-09-04"},
        refresh_token="synthetic-publication-retry-a",
    )
    retry_manifest_b = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"TaiwanStockPrice", "TaiwanStockPER"},
        previous_ready_dates_by_dataset={"TaiwanStockPrice": "2026-09-04", "TaiwanStockPER": "2026-09-04"},
        refresh_token="synthetic-publication-retry-b",
    )
    check("publication_retry_token_keeps_normal_due_request_geometry", [r.request_id for r in selective_manifest.requests], [r.request_id for r in retry_manifest_a.requests])
    check("publication_retry_token_creates_fresh_batch_identity", True, retry_manifest_a.manifest_fingerprint != retry_manifest_b.manifest_fingerprint)
    force_manifest_a = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"TaiwanStockPriceAdj", "GovernmentBondsYield"},
        previous_ready_dates_by_dataset={"TaiwanStockPriceAdj": "2026-09-07", "GovernmentBondsYield": "2026-09-07"},
        previous_latest_data_dates_by_dataset={
            "GovernmentBondsYield": {
                "latest_data_date": "2026-09-02",
                "latest_data_date_by_data_id": {"United States 10-Year": "2026-08-29"},
            }
        },
        force_refresh_current_target=True,
        refresh_token="synthetic-force-a",
    )
    force_manifest_b = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"TaiwanStockPriceAdj", "GovernmentBondsYield"},
        previous_ready_dates_by_dataset={"TaiwanStockPriceAdj": "2026-09-07", "GovernmentBondsYield": "2026-09-07"},
        previous_latest_data_dates_by_dataset={
            "GovernmentBondsYield": {
                "latest_data_date": "2026-09-02",
                "latest_data_date_by_data_id": {"United States 10-Year": "2026-08-29"},
            }
        },
        force_refresh_current_target=True,
        refresh_token="synthetic-force-b",
    )
    force_price = [request for request in force_manifest_a.requests if request.dataset == "TaiwanStockPriceAdj"]
    force_bonds = [request for request in force_manifest_a.requests if request.dataset == "GovernmentBondsYield"]
    check("force_refresh_target_price_is_exact_current_target", [("2026-09-07", "2026-09-07", None)], [(r.start_date, r.end_date, r.data_id) for r in force_price])
    bond_starts = {r.data_id: r.start_date for r in force_bonds}
    check("force_refresh_latest_available_uses_observed_lane_even_before_provider_asof", "2026-08-29", bond_starts.get("United States 10-Year"))
    check("force_refresh_latest_available_other_lanes_use_recent_anchor", "2026-09-01", bond_starts.get("United States 30-Year"))
    older_provider = dict(provider)
    older_provider["as_of_date"] = "2026-08-20"
    force_crude = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=older_provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"CrudeOilPrices"},
        previous_ready_dates_by_dataset={"CrudeOilPrices": "2026-09-07"},
        previous_latest_data_dates_by_dataset={
            "CrudeOilPrices": {
                "latest_data_date": "2026-09-01",
                "latest_data_date_by_data_id": {"WTI": "2026-08-28", "Brent": "2026-09-01"},
            }
        },
        force_refresh_current_target=True,
        refresh_token="synthetic-force-crude",
    )
    crude_starts = {r.data_id: r.start_date for r in force_crude.requests}
    check("force_refresh_latest_available_uses_lane_last_observed_date_when_older_than_recent_window", "2026-08-28", crude_starts.get("WTI"))
    check("force_refresh_latest_available_uses_recent_window_when_lane_is_newer", "2026-09-01", crude_starts.get("Brent"))
    check("force_refresh_token_creates_non_reusable_batch_identity", True, force_manifest_a.manifest_fingerprint != force_manifest_b.manifest_fingerprint)
    check("force_refresh_manifest_preserves_logical_request_geometry_across_tokens", [r.request_id for r in force_manifest_a.requests], [r.request_id for r in force_manifest_b.requests])
    force_no_latest = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"GovernmentBondsYield"},
        previous_ready_dates_by_dataset={"GovernmentBondsYield": "2026-09-07"},
        previous_latest_data_dates_by_dataset={},
        force_refresh_current_target=True,
        refresh_token="synthetic-force-no-latest",
    )
    check("force_refresh_latest_available_without_operational_date_falls_back_to_provider_anchor", True, all(r.start_date == "2026-09-04" and r.end_date == "2026-09-07" for r in force_no_latest.requests))
    force_snapshot_seeded_crude = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"CrudeOilPrices"},
        previous_ready_dates_by_dataset={"CrudeOilPrices": "2026-09-07"},
        previous_latest_data_dates_by_dataset={
            "CrudeOilPrices": {
                "latest_data_date": "2026-09-01",
                "latest_data_date_by_data_id": {"WTI": "2026-09-01", "Brent": "2026-09-01"},
            }
        },
        force_refresh_current_target=True,
        refresh_token="synthetic-force-snapshot-seeded-crude",
    )
    check(
        "force_refresh_latest_available_snapshot_evidence_can_precede_provider_asof",
        {"WTI": "2026-09-01", "Brent": "2026-09-01"},
        {r.data_id: r.start_date for r in force_snapshot_seeded_crude.requests},
    )

    from core.market_data_bootstrap_requests import BootstrapHttpRequest
    from core.market_data_storage_contract import resolve_market_data_request_parquet_path
    from services.downloader.market_data_ledger import LedgerCommittedArtifact
    from services.market_data.provider_snapshot_repository import ReadyProviderSnapshotArchive
    from services.market_data.provider_snapshot_view import ProviderSnapshotView
    with TemporaryDirectory() as provider_latest_dir:
        provider_root = Path(provider_latest_dir)
        provider_manifest_fp = "c" * 64
        provider_requests = (
            BootstrapHttpRequest("CrudeOilPrices", "fixed_data_id_full_range", "WTI", "1900-01-01", "2026-09-04"),
            BootstrapHttpRequest("CrudeOilPrices", "fixed_data_id_full_range", "Brent", "1900-01-01", "2026-09-04"),
        )
        provider_frames = {
            provider_requests[0].request_id: pd.DataFrame({"date": ["2026-08-31", "2026-09-01"]}),
            provider_requests[1].request_id: pd.DataFrame({"date": ["2026-08-29", "2026-08-31"]}),
        }
        provider_artifacts = []
        for ordinal, request in enumerate(provider_requests):
            path = resolve_market_data_request_parquet_path(provider_root, provider_manifest_fp, request)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic")
            provider_artifacts.append(LedgerCommittedArtifact(
                workload_id="synthetic", request_id=request.request_id, ordinal=ordinal,
                dataset=request.dataset, bootstrap_mode=request.bootstrap_mode, data_id=request.data_id,
                start_date=request.start_date, end_date=request.end_date, row_count=len(provider_frames[request.request_id]),
                content_sha256="d" * 64, completed_at=None,
            ))
        provider_archive = ReadyProviderSnapshotArchive(
            path=provider_root / "provider_snapshot_manifest.json",
            payload={
                "snapshot_fingerprint": "e" * 64,
                "manifest_fingerprint": provider_manifest_fp,
                "as_of_date": "2026-09-04",
            },
            ledger_path=provider_root / "ledger.sqlite3",
            workload_id="synthetic",
            artifacts=tuple(provider_artifacts),
        )
        provider_view = ProviderSnapshotView(
            project_root=provider_root,
            archive=provider_archive,
            frame_reader=lambda path, columns: provider_frames[path.stem].loc[:, list(columns)] if columns else provider_frames[path.stem].copy(),
            hash_fn=lambda _path: "d" * 64,
        )
        provider_latest = provider_view.latest_data_dates("CrudeOilPrices")
        check("provider_snapshot_latest_available_reads_actual_dataset_latest", "2026-09-01", provider_latest["latest_data_date"])
        check("provider_snapshot_latest_available_reads_actual_lane_latest", {"WTI": "2026-09-01", "Brent": "2026-08-31"}, provider_latest["latest_data_date_by_data_id"])
    from core.market_data_instrument_universe import build_current_stock_etf_universe
    current_reference = build_current_stock_etf_universe(
        pd.DataFrame([
            {"stock_id": "2330", "type": "twse", "industry_category": "半導體"},
            {"stock_id": "6488", "type": "tpex", "industry_category": "半導體"},
            {"stock_id": "TAIEX", "type": "twse", "industry_category": "大盤"},
        ]),
        pd.DataFrame([{"date": "2026-09-01", "stock_id": "6488"}]),
        as_of_date="2026-09-07",
    )
    check("current_stockinfo_reference_is_independent_of_price_payload", ("2330",), current_reference)

    # Shared provider request identity remains process-local optimization only.
    # Round 8 no longer has a Legacy CSV producer; this block verifies the
    # request cache and executor accounting used by V2 provider work/probing.
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from unittest.mock import patch
    from config.downloader import (
        DOWNLOADER_CANONICAL_PRICE_BULK_CHUNK_MONTHS,
        DOWNLOADER_PRICE_HISTORY_START_DATE,
    )
    from services.downloader.finmind_http import FinMindUsage
    from services.downloader.finmind_shared_client import SharedFinMindRequestClient
    from services.downloader.trading_price_refresh import build_price_history_ranges


    full_price_ranges = build_price_history_ranges(
        start_date=DOWNLOADER_PRICE_HISTORY_START_DATE,
        end_date="2026-09-07",
        chunk_months=DOWNLOADER_CANONICAL_PRICE_BULK_CHUNK_MONTHS,
    )
    check(
        "canonical_price_history_starts_from_configured_boundary",
        DOWNLOADER_PRICE_HISTORY_START_DATE,
        full_price_ranges[0].start_date,
    )
    check(
        "canonical_price_history_ends_at_requested_target_date",
        "2026-09-07",
        full_price_ranges[-1].end_date,
    )

    class _SharedBaseClient:
        def __init__(self):
            self.data_request_count = 0
            self.usage_request_count = 0
            self.calls = []
        def get_usage(self):
            self.usage_request_count += 1
            return FinMindUsage(user_count=0, api_request_limit=6000)
        def get_data(self, **kwargs):
            self.data_request_count += 1
            self.calls.append(dict(kwargs))
            return pd.DataFrame({"date": ["2026-09-07"], "stock_id": ["2330"], "open": [1.0]})

    shared_base = _SharedBaseClient()
    shared = SharedFinMindRequestClient(shared_base)
    first = shared.get_data(dataset="Synthetic", start_date="2026-09-07", end_date="2026-09-07")
    second = shared.get_data(dataset="Synthetic", start_date="2026-09-07", end_date="2026-09-07")
    check("shared_finmind_identical_request_hits_provider_once", 1, shared_base.data_request_count)
    check("shared_finmind_identical_request_returns_same_payload", True, first.equals(second))
    seeded_base = _SharedBaseClient()
    seeded = SharedFinMindRequestClient(seeded_base)
    seeded.seed_data(dataset="SyntheticSeed", start_date="2026-09-07", end_date="2026-09-07", frame=first)
    seeded_result = seeded.get_data(dataset="SyntheticSeed", start_date="2026-09-07", end_date="2026-09-07")
    check("shared_finmind_seeded_exact_request_consumes_zero_provider_calls", 0, seeded_base.data_request_count)
    check("shared_finmind_seeded_exact_request_preserves_provider_payload", True, first.equals(seeded_result))

    from datetime import timezone
    from core.market_data_bootstrap_requests import BootstrapHttpRequest, BootstrapRequestManifest
    from core.market_data_execution_policy import get_market_data_execution_policy
    from core.market_data_storage_contract import MarketDataCommitReceipt
    from services.downloader.market_data_executor import MarketDataBootstrapExecutor
    from services.downloader.market_data_ledger import MarketDataJobLedger
    with TemporaryDirectory() as cache_executor_temp:
        executor_base = _SharedBaseClient()
        executor_shared = SharedFinMindRequestClient(executor_base)
        cached_request = BootstrapHttpRequest(
            "SyntheticExecutorCache", "synthetic", None, "2026-09-07", "2026-09-07"
        )
        executor_shared.seed_data(
            dataset=cached_request.dataset,
            start_date=cached_request.start_date,
            end_date=cached_request.end_date,
            frame=pd.DataFrame({"date": ["2026-09-07"], "value": [1]}),
        )
        cached_manifest = BootstrapRequestManifest(
            as_of_date="2026-09-07",
            full_range_start="2026-09-07",
            registry_fingerprint="1" * 64,
            manifest_fingerprint="2" * 64,
            historical_instrument_count=0,
            requests=(cached_request,),
        )
        cached_ledger = MarketDataJobLedger(Path(cache_executor_temp) / "ledger.sqlite3", workload_namespace="synthetic_cache")
        cached_executor = MarketDataBootstrapExecutor(
            ledger=cached_ledger,
            client=executor_shared,
            policy=get_market_data_execution_policy(),
            now_fn=lambda: datetime(2026, 9, 7, 10, 0, tzinfo=timezone.utc),
            sleep_fn=lambda _seconds: None,
            blocking_waits=False,
        )
        cached_summary = cached_executor.run(
            manifest=cached_manifest,
            sink=lambda _request, frame: MarketDataCommitReceipt(
                committed=True, row_count=len(frame), content_sha256="e" * 64
            ),
        )
    check("executor_cache_hit_consumes_zero_provider_data_calls", 0, executor_base.data_request_count)
    check("executor_cache_hit_does_not_increment_http_attempts", 0, cached_summary.http_attempts)
    check("executor_cache_hit_still_commits_logical_job", 1, cached_summary.done)
    with TemporaryDirectory() as force_executor_temp:
        force_base = _SharedBaseClient()
        force_shared = SharedFinMindRequestClient(force_base)
        force_shared.seed_data(
            dataset=cached_request.dataset,
            start_date=cached_request.start_date,
            end_date=cached_request.end_date,
            frame=pd.DataFrame({"date": ["2026-09-07"], "value": [1]}),
        )
        force_ledger = MarketDataJobLedger(Path(force_executor_temp) / "ledger.sqlite3", workload_namespace="synthetic_force")
        force_events = []
        force_executor = MarketDataBootstrapExecutor(
            ledger=force_ledger,
            client=force_shared,
            policy=get_market_data_execution_policy(),
            now_fn=lambda: datetime(2026, 9, 7, 10, 0, tzinfo=timezone.utc),
            sleep_fn=lambda _seconds: None,
            blocking_waits=False,
            progress_observer=force_events.append,
            force_uncached_data_requests=True,
        )
        force_summary = force_executor.run(
            manifest=cached_manifest,
            sink=lambda _request, frame: MarketDataCommitReceipt(
                committed=True, row_count=len(frame), content_sha256="f" * 64
            ),
        )
    check("executor_force_refresh_bypasses_seeded_shared_cache", 1, force_base.data_request_count)
    check("executor_force_refresh_records_real_http_attempt", 1, force_summary.http_attempts)
    check("executor_force_refresh_progress_marks_fresh_not_reuse", False, any(bool(event.get("recovered")) for event in force_events if event.get("phase") == "DONE"))

    # Repair windows are minimum re-query horizons.  A long scheduler outage
    # must not leave a silent hole between the Provider Snapshot and the recent
    # seven-day repair window.
    long_gap_provider = {**provider, "as_of_date": "2026-07-31"}
    long_gap_manifest = build_trading_sync_request_manifest(
        specs=specs,
        provider_snapshot=long_gap_provider,
        target_date="2026-09-07",
        previous_sync_date=None,
        policy=policy,
        selected_datasets={"TaiwanStockPriceAdj"},
        previous_ready_dates_by_dataset={"TaiwanStockPriceAdj": "2026-08-01"},
    )
    long_gap_dates = tuple(request.start_date for request in long_gap_manifest.requests)
    check("recent_repair_long_gap_starts_after_last_ready_date", "2026-08-02", min(long_gap_dates))
    check("recent_repair_long_gap_remains_contiguous_through_target", "2026-09-07", max(long_gap_dates))
    check("recent_repair_long_gap_has_no_silent_calendar_hole", 37, len(long_gap_manifest.requests))

    with TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        trading_root = resolve_trading_market_data_v2_root(root)
        state_path = resolve_trading_market_data_v2_state_path(root)
        check("trading_archive_is_under_trading_data_domain", True, str(trading_root).replace("\\", "/").endswith("data/trading/market_data_v2"))
        check("trading_state_is_under_trading_state_domain", True, str(state_path).replace("\\", "/").endswith("state/trading/market_data_v2/archive_state.json"))
        check("trading_overlay_does_not_share_neutral_bootstrap_root", False, "/data/market_data_v2/bootstrap/" in str(trading_root).replace("\\", "/"))

        class _NoCallClient:
            data_request_count = 0
            usage_request_count = 0

            def __getattr__(self, name):
                raise AssertionError(f"provider snapshot missing 時不應呼叫 FinMind client: {name}")

        no_provider = sync_market_data_v2_trading_archive(
            project_root=root,
            target_date="2026-09-07",
            token="",
            output_dir=root / "outputs",
            client=_NoCallClient(),
        )
        check("no_provider_snapshot_reports_not_bootstrapped", "NOT_BOOTSTRAPPED", no_provider["status"])
        check("no_provider_snapshot_consumes_zero_data_requests", 0, no_provider["request_count"])
        check("no_provider_snapshot_is_non_blocking", False, no_provider["execution_blocking"])

        provider_identity = {
            "schema_version": MARKET_DATA_PROVIDER_SNAPSHOT_SCHEMA_VERSION,
            "provider": MARKET_DATA_PROVIDER_NAME,
            "snapshot_role": MARKET_DATA_PROVIDER_SNAPSHOT_ROLE,
            "status": "READY",
            "as_of_date": "2026-09-04",
            "registry_fingerprint": registry_fp,
            "manifest_fingerprint": "b" * 64,
            "historical_instrument_count": 3210,
            "total_requests": 0,
            "total_rows": 0,
            "artifacts_fingerprint": "c" * 64,
            "datasets": [],
        }
        provider_payload = {
            **provider_identity,
            "snapshot_fingerprint": canonical_json_sha256(provider_identity),
            "finalized_at": "2026-09-07T00:00:00+00:00",
        }
        provider_path = resolve_market_data_provider_snapshot_path(root, "b" * 64)
        atomic_write_json(provider_path, provider_payload)

        class _QuotaFullClient:
            data_request_count = 0
            usage_request_count = 0

            def get_usage(self):
                self.usage_request_count += 1
                return FinMindUsage(user_count=1590, api_request_limit=1600)

            def get_data(self, **_kwargs):
                self.data_request_count += 1
                raise AssertionError("Trading V2 quota不足時不得等待後再發data request")

        class _NoCommitSink:
            def validate_activation_readiness(self):
                return None

            def recover_committed(self, _request):
                return None

            def __call__(self, _request, _frame):
                raise AssertionError("Trading V2 quota不足時不得進storage commit")

        quota_client = _QuotaFullClient()
        sleep_calls = []
        quota_deferred = sync_market_data_v2_trading_archive(
            project_root=root,
            target_date="2026-09-07",
            token="synthetic-token",
            output_dir=root / "outputs",
            client=quota_client,
            sink=_NoCommitSink(),
            sleep_fn=lambda seconds: sleep_calls.append(float(seconds)),
        )
        check("quota_wait_returns_stale_without_sleeping_workbench", "STALE", quota_deferred["status"])
        check("quota_wait_consumes_zero_data_requests", 0, quota_client.data_request_count)
        check("quota_wait_does_not_sleep_in_workbench_sidecar", [], sleep_calls)
        check("quota_wait_does_not_advance_done_jobs", 0, quota_deferred["done"])
        check("quota_wait_is_reported_as_incomplete_sidecar", True, "WAIT_QUOTA" in str(quota_deferred.get("error") or ""))
        check("trading_sync_exposes_last_observed_quota_used", 1590, quota_deferred.get("quota_user_count"))
        check("trading_sync_exposes_last_observed_quota_limit", 1600, quota_deferred.get("quota_limit"))
        from services.trading.market_data_v2_state import build_trading_market_data_v2_read_model
        quota_read_model = build_trading_market_data_v2_read_model(root)
        check("trading_v2_state_persists_last_observed_quota_used", 1590, quota_read_model.get("quota_user_count"))
        check("trading_v2_state_persists_last_observed_quota_limit", 1600, quota_read_model.get("quota_limit"))

    from core.market_data_scan_freshness import (
        SCAN_FRESHNESS_EXACT_TARGET,
        SCAN_FRESHNESS_LATEST_SYNCED,
        default_market_data_scan_freshness_mode,
    )
    from core.market_data_freshness_contract import (
        CADENCE_CURRENT_VINTAGE,
        CADENCE_EVENT_DRIVEN,
        CADENCE_PERIODIC,
        COMPLETENESS_EVENT_NO_ROW_VALID,
        EXPECTED_DATE_LATEST_AVAILABLE,
        EXPECTED_DATE_NONE,
        EXPECTED_DATE_PERIOD_DUE,
        EXPECTED_DATE_TRADING_TARGET,
        FRESHNESS_STATUSES,
        ROW_EXPECTATION_OPTIONAL,
        get_market_data_freshness_contracts,
        validate_market_data_freshness_contracts,
    )

    freshness_contracts = get_market_data_freshness_contracts(specs=specs)
    freshness_stats = validate_market_data_freshness_contracts(
        specs=specs,
        contracts=freshness_contracts,
    )
    by_dataset = {item.dataset: item for item in freshness_contracts}
    static_contracts = [item for item in freshness_contracts if item.cadence == CADENCE_CURRENT_VINTAGE]
    event_contracts = [item for item in freshness_contracts if item.cadence == CADENCE_EVENT_DRIVEN]
    periodic_contracts = [item for item in freshness_contracts if item.cadence == CADENCE_PERIODIC]
    check("freshness_contract_covers_all_included_datasets", len(specs), freshness_stats["contract_count"])
    check("freshness_contract_dataset_identity_matches_registry", {spec.dataset for spec in specs}, set(by_dataset))
    check("freshness_status_vocabulary_is_stable", {"READY", "DUE", "WAIT_PUBLISH", "WAIT_QUOTA", "STALE", "ERROR", "BLOCKED", "NOT_APPLICABLE"}, set(FRESHNESS_STATUSES))
    check("event_datasets_allow_legal_no_row_window", True, bool(event_contracts) and all(item.row_expectation == ROW_EXPECTATION_OPTIONAL and item.completeness_mode == COMPLETENESS_EVENT_NO_ROW_VALID and item.expected_date_mode == EXPECTED_DATE_NONE for item in event_contracts))
    check("static_datasets_use_current_vintage_semantics", True, bool(static_contracts) and all(item.expected_date_mode == EXPECTED_DATE_NONE for item in static_contracts))
    check("periodic_datasets_use_due_period_semantics", True, bool(periodic_contracts) and all(item.expected_date_mode == EXPECTED_DATE_PERIOD_DUE for item in periodic_contracts))
    check("publication_schedule_partition_is_complete", len(specs), freshness_stats["verified_schedule_count"] + freshness_stats["fallback_schedule_count"])
    check("provider_verified_publication_schedule_exists", True, freshness_stats["verified_schedule_count"] > 0)
    check("unknown_publication_times_use_conservative_fallback", True, freshness_stats["fallback_schedule_count"] > 0 and all(item.publication_schedule_source for item in freshness_contracts))
    check("documented_price_schedule_uses_grace", ("17:45", 0, True), (by_dataset["TaiwanStockPrice"].publication_first_check_time, by_dataset["TaiwanStockPrice"].publication_day_offset, by_dataset["TaiwanStockPrice"].publication_schedule_verified))
    check("documented_per_schedule_uses_grace", ("18:15", 0, True), (by_dataset["TaiwanStockPER"].publication_first_check_time, by_dataset["TaiwanStockPER"].publication_day_offset, by_dataset["TaiwanStockPER"].publication_schedule_verified))
    check("documented_day_trading_schedule_waits_for_close_values", ("21:45", 0, True), (by_dataset["TaiwanStockDayTrading"].publication_first_check_time, by_dataset["TaiwanStockDayTrading"].publication_day_offset, by_dataset["TaiwanStockDayTrading"].publication_schedule_verified))
    check("documented_large_trader_schedule_uses_derivatives_grace", ("16:45", 0, True), (by_dataset["TaiwanFuturesOpenInterestLargeTraders"].publication_first_check_time, by_dataset["TaiwanFuturesOpenInterestLargeTraders"].publication_day_offset, by_dataset["TaiwanFuturesOpenInterestLargeTraders"].publication_schedule_verified))
    check("undocumented_schedule_uses_next_day_fallback", ("01:45", 1, False), (by_dataset["TaiwanStockHoldingSharesPer"].publication_first_check_time, by_dataset["TaiwanStockHoldingSharesPer"].publication_day_offset, by_dataset["TaiwanStockHoldingSharesPer"].publication_schedule_verified))
    check(
        "market_value_default_scan_policy_accepts_latest_synced",
        SCAN_FRESHNESS_LATEST_SYNCED,
        default_market_data_scan_freshness_mode(by_dataset["TaiwanStockMarketValue"]),
    )
    check(
        "price_default_scan_policy_requires_exact_target",
        SCAN_FRESHNESS_EXACT_TARGET,
        default_market_data_scan_freshness_mode(by_dataset["TaiwanStockPrice"]),
    )

    from datetime import datetime
    from zoneinfo import ZoneInfo
    from core.market_data_due_planner import plan_market_data_due_datasets
    from core.market_data_trading_storage_contract import resolve_trading_market_data_v2_dataset_state_path
    from services.trading.market_data_dataset_state import (
        build_initial_market_data_dataset_state,
        build_market_data_dataset_state_read_model,
        load_market_data_dataset_state,
        record_market_data_sync_success,
        refresh_market_data_due_state,
        schedule_market_data_auto_update_outcomes,
        set_market_data_scan_freshness_mode,
    )

    # Data Ops exercises the real scheduler status parser with an absent-task
    # response. Its synthetic state must not query the host's Task Scheduler;
    # installed/enabled/drift/mutation behavior is covered below via its runner.
    with TemporaryDirectory() as state_temp_dir, patch(
        "services.trading.market_data_scheduler._default_powershell_runner",
        return_value=(0, '{"installed": false}', ""),
    ):
        state_root = Path(state_temp_dir)
        state_path = resolve_trading_market_data_v2_dataset_state_path(state_root)
        state_now = datetime(2026, 9, 8, 2, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        observations = {}
        for contract in freshness_contracts:
            if contract.cadence == CADENCE_EVENT_DRIVEN:
                observations[contract.dataset] = {
                    "row_count": 0,
                    "request_count": 1,
                    "target_covering_request_count": (
                        1 if contract.expected_date_mode == EXPECTED_DATE_TRADING_TARGET else 0
                    ),
                    "observed_min_date": None,
                    "observed_max_date": None,
                }
            elif contract.cadence == CADENCE_PERIODIC:
                observations[contract.dataset] = {
                    "row_count": 1,
                    "observed_min_date": "2026-06-30",
                    "observed_max_date": "2026-06-30",
                }
            elif contract.cadence == CADENCE_CURRENT_VINTAGE:
                observations[contract.dataset] = {
                    "row_count": 1,
                    "observed_min_date": None,
                    "observed_max_date": None,
                }
            else:
                observations[contract.dataset] = {
                    "row_count": 1,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
        observations["CrudeOilPrices"] = {
            "row_count": 10,
            "request_count": 2,
            "nonempty_request_count": 2,
            "target_covering_request_count": 2,
            "target_fresh_request_count": 0,
            "observed_min_date": "2026-08-25",
            "observed_max_date": "2026-09-01",
        }
        observations["GovernmentBondsYield"] = {
            "row_count": 120,
            "request_count": 12,
            "nonempty_request_count": 12,
            "target_covering_request_count": 12,
            "target_fresh_request_count": 0,
            "observed_min_date": "2026-08-25",
            "observed_max_date": "2026-09-05",
        }
        dataset_state = record_market_data_sync_success(
            state_root,
            target_date="2026-09-07",
            finished_at=state_now,
            observations=observations,
        )
        check("dataset_state_is_persisted_under_trading_state_domain", True, str(state_path).replace("\\", "/").endswith("state/trading/market_data_v2/dataset_state.json") and state_path.is_file())
        check("dataset_state_covers_all_freshness_contracts", len(freshness_contracts), len(dataset_state["datasets"]))
        check("periodic_refresh_can_be_ready_with_older_real_data_date", "READY", dataset_state["datasets"]["TaiwanStockFinancialStatements"]["status"])
        check("periodic_state_preserves_actual_latest_data_date", "2026-06-30", dataset_state["datasets"]["TaiwanStockFinancialStatements"]["latest_data_date"])
        check("event_no_row_window_can_be_ready", "READY", dataset_state["datasets"]["TaiwanStockDelisting"]["status"])
        check("latest_available_crude_oil_can_be_ready_behind_taiwan_target", ("READY", "2026-09-01"), (dataset_state["datasets"]["CrudeOilPrices"]["status"], dataset_state["datasets"]["CrudeOilPrices"]["latest_expected_date"]))
        check("latest_available_us_bonds_can_be_ready_behind_taiwan_target", ("READY", "2026-09-05"), (dataset_state["datasets"]["GovernmentBondsYield"]["status"], dataset_state["datasets"]["GovernmentBondsYield"]["latest_expected_date"]))
        same_target_plan = plan_market_data_due_datasets(
            target_date="2026-09-07",
            now=datetime(2026, 9, 8, 2, 1, tzinfo=ZoneInfo("Asia/Taipei")),
            state=dataset_state,
            contracts=freshness_contracts,
        )
        check("fully_ready_same_target_has_zero_due_datasets", (), same_target_plan.due_datasets)
        check("fully_ready_same_target_requires_zero_provider_requests", False, same_target_plan.provider_requests_required)
        price_contract = (by_dataset["TaiwanStockPrice"],)
        before_price = plan_market_data_due_datasets(
            target_date="2026-09-08",
            now=datetime(2026, 9, 8, 17, 30, tzinfo=ZoneInfo("Asia/Taipei")),
            state=dataset_state,
            contracts=price_contract,
        )
        after_price = plan_market_data_due_datasets(
            target_date="2026-09-08",
            now=datetime(2026, 9, 8, 17, 50, tzinfo=ZoneInfo("Asia/Taipei")),
            state=dataset_state,
            contracts=price_contract,
        )
        check("due_planner_waits_until_dataset_publication_window", (), before_price.due_datasets)
        check("due_planner_releases_dataset_after_publication_window", ("TaiwanStockPrice",), after_price.due_datasets)
        read_model = build_market_data_dataset_state_read_model(state_root)
        check("dataset_state_read_model_joins_dynamic_state_with_contract", (True, len(freshness_contracts)), (read_model["state_ready"], read_model["dataset_count"]))
        price_read_row = next(row for row in read_model["datasets"] if row["dataset"] == "TaiwanStockPrice")
        check("dataset_read_model_exposes_publication_source", True, bool(price_read_row.get("publication_schedule_source")))
        check("dataset_read_model_exposes_completeness_semantics", by_dataset["TaiwanStockPrice"].completeness_mode, price_read_row.get("completeness_mode"))
        check("dataset_read_model_exposes_primary_key_hint", by_dataset["TaiwanStockPrice"].primary_key_hint, price_read_row.get("primary_key_hint"))
        from services.trading.market_data_ops import build_market_data_ops_read_model
        ops_model = build_market_data_ops_read_model(state_root, now=state_now)
        check("data_ops_local_refresh_uses_zero_provider_calls", 0, ops_model.get("provider_calls"))
        utc_ops_model = build_market_data_ops_read_model(
            state_root,
            now=state_now.astimezone(ZoneInfo("UTC")),
        )
        check(
            "data_ops_read_model_normalizes_generated_at_to_publication_timezone",
            state_now.isoformat(),
            utc_ops_model.get("generated_at"),
        )
        check("data_ops_local_read_model_exposes_scheduler_status", True, bool(ops_model.get("scheduler_registration_status")))
        check("data_ops_read_model_covers_all_51_datasets", len(freshness_contracts), ops_model.get("dataset_count"))
        ops_price_row = next(row for row in ops_model["datasets"] if row["dataset"] == "TaiwanStockPrice")
        ops_event_row = next(row for row in ops_model["datasets"] if row["dataset"] == "TaiwanStockDelisting")
        ops_periodic_row = next(row for row in ops_model["datasets"] if row["dataset"] == "TaiwanStockFinancialStatements")
        check("data_ops_exposes_canonical_dataset_zh_name", "股價日成交資訊", ops_price_row.get("display_name_zh"))
        check("data_ops_ready_dataset_explains_missing_next_check", "READY · await new target", ops_price_row.get("next_check_display"))
        check("data_ops_event_dataset_explains_expected_semantics", "EVENT · when present", ops_event_row.get("expected_display"))
        check("data_ops_periodic_dataset_explains_expected_semantics", "PERIODIC · due window", ops_periodic_row.get("expected_display"))
        check("data_ops_event_no_row_is_explicit_not_dash", "NO ROW · valid", ops_event_row.get("latest_display"))
        with patch(
            "services.trading.market_data_ops.build_trading_market_data_v2_read_model",
            return_value={
                "quota_user_count": 804,
                "quota_limit": 6000,
                "quota_observed_at": state_now.isoformat(),
                "latest_auto_data_requests": 270,
                "latest_auto_usage_requests": 1,
            },
        ):
            quota_ops_model = build_market_data_ops_read_model(state_root, now=state_now)
        quota_activity = next(
            item for item in quota_ops_model["recent_activity"]
            if item.get("activity_type") == "quota"
        )
        check("data_ops_recent_activity_includes_quota_observation", ("CURRENT", "FinMind 配額用量"), (quota_activity.get("result"), quota_activity.get("display_name_zh")))
        check("data_ops_quota_activity_keeps_usage_detail", True, "quota=804/6000" in str(quota_activity.get("detail") or "") and "270/1" in str(quota_activity.get("detail") or ""))
        # AI: A lagging execution consumer must not pull the updater's target
        # backwards in the local Due/freshness view.
        with (
            patch("services.trading.market_data_v2_state.find_latest_ready_provider_snapshot", return_value=(Path("provider.json"), {"as_of_date": "2026-09-07"})),
            patch("services.trading.market_data_v2_state.load_trading_market_data_v2_state", return_value={"last_attempt_target_date": "2026-09-08"}),
            patch("services.trading.market_data_ops.load_trading_v2_consumer_state", return_value={"market_date": "2026-09-07"}),
            patch(
                "services.trading.market_data_ops.build_trading_data_readiness_from_evidence",
                return_value={
                    "strategy_id": "full_rule_based_no_dl",
                    "ready": False,
                    "status": "BLOCKED",
                    "required_v2_dataset_count": 0,
                    "ready_v2_dataset_count": 0,
                    "blocking_v2_dataset_count": 0,
                    "required_v2_datasets": [],
                    "blocking_dependencies": [],
                },
            ),
            patch("services.trading.market_data_ops.build_trading_market_data_v2_read_model", return_value={}),
            patch("services.trading.market_data_ops.plan_market_data_due_datasets", wraps=plan_market_data_due_datasets) as due_planner,
        ):
            advanced_ops = build_market_data_ops_read_model(state_root, now=datetime(2026, 9, 8, 17, 50, tzinfo=ZoneInfo("Asia/Taipei")))
        check("data_ops_preserves_execution_consumer_date", "2026-09-07", advanced_ops["trading_target_date"])
        check("data_ops_uses_shared_update_target_date", "2026-09-08", advanced_ops["update_target_date"])
        check("data_ops_due_plan_follows_update_target", "2026-09-08", due_planner.call_args.kwargs["target_date"])
        check("data_ops_price_becomes_due_at_new_update_target", True, next(row for row in advanced_ops["datasets"] if row["dataset"] == "TaiwanStockPrice")["due"])
        loaded_state = load_market_data_dataset_state(state_root, required=True)
        check("dataset_state_round_trip_preserves_fingerprint", dataset_state["state_fingerprint"], loaded_state["state_fingerprint"])

    with TemporaryDirectory() as lane_state_dir:
        lane_root = Path(lane_state_dir)
        lane_now = datetime(2026, 9, 10, 18, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        partial_lane = record_market_data_sync_success(
            lane_root,
            target_date="2026-09-10",
            finished_at=lane_now,
            attempted_datasets={"TaiwanStockTotalReturnIndex"},
            observations={
                "TaiwanStockTotalReturnIndex": {
                    "row_count": 20,
                    "request_count": 2,
                    "nonempty_request_count": 2,
                    "target_covering_request_count": 2,
                    "target_fresh_request_count": 1,
                    "observed_min_date": "2026-09-05",
                    "observed_max_date": "2026-09-10",
                }
            },
        )
        check("multi_lane_target_freshness_does_not_accept_one_fresh_lane", "WAIT_PUBLISH", partial_lane["datasets"]["TaiwanStockTotalReturnIndex"]["status"])
        check("multi_lane_partial_target_scope_preserves_request_coverage_while_freshness_waits", "READY", partial_lane["datasets"]["TaiwanStockTotalReturnIndex"]["coverage_status"])
        complete_lane = record_market_data_sync_success(
            lane_root,
            target_date="2026-09-10",
            finished_at=lane_now,
            attempted_datasets={"TaiwanStockTotalReturnIndex"},
            observations={
                "TaiwanStockTotalReturnIndex": {
                    "row_count": 20,
                    "request_count": 2,
                    "nonempty_request_count": 2,
                    "target_covering_request_count": 2,
                    "target_fresh_request_count": 2,
                    "observed_min_date": "2026-09-05",
                    "observed_max_date": "2026-09-10",
                }
            },
        )
        check("multi_lane_target_freshness_requires_every_target_lane", "READY", complete_lane["datasets"]["TaiwanStockTotalReturnIndex"]["status"])

    with TemporaryDirectory() as latest_lane_state_dir:
        latest_lane_root = Path(latest_lane_state_dir)
        latest_lane_state = record_market_data_sync_success(
            latest_lane_root,
            target_date="2026-09-10",
            finished_at=datetime(2026, 9, 11, 13, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            attempted_datasets={"CrudeOilPrices"},
            observations={
                "CrudeOilPrices": {
                    "row_count": 11,
                    "request_count": 2,
                    "nonempty_request_count": 2,
                    "observed_min_date": "2026-08-26",
                    "observed_max_date": "2026-09-01",
                    "observed_max_date_by_data_id": {"WTI": "2026-09-01", "Brent": "2026-08-31"},
                }
            },
        )
        crude_row = latest_lane_state["datasets"]["CrudeOilPrices"]
        check("latest_available_state_persists_dataset_latest_date", "2026-09-01", crude_row.get("latest_data_date"))
        check("latest_available_state_persists_per_data_id_latest_dates", {"WTI": "2026-09-01", "Brent": "2026-08-31"}, crude_row.get("latest_data_date_by_data_id"))
        check("latest_available_nonempty_all_lanes_is_ready_even_behind_taiwan_target", "READY", crude_row.get("status"))

    with TemporaryDirectory() as v2_state_dir:
        v2_root = Path(v2_state_dir)
        v2_path = resolve_trading_market_data_v2_dataset_state_path(v2_root)
        v2_state = build_initial_market_data_dataset_state(
            updated_at=datetime(2026, 9, 10, 18, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        )
        v2_rows = {key: dict(value) for key, value in v2_state["datasets"].items()}
        for row in v2_rows.values():
            # Validation-contract v2 predates the split exact-target horizon.
            row.pop("last_exact_ready_target_date", None)
            row["validation_contract_version"] = 2
            row["status"] = "READY"
            row["last_ready_target_date"] = "2026-09-10"
            row["schema_status"] = "READY"
            row["coverage_status"] = "READY"
        v2_core = {
            **{key: value for key, value in v2_state.items() if key not in {"state_fingerprint", "datasets"}},
            "datasets": v2_rows,
        }
        atomic_write_json(v2_path, {**v2_core, "state_fingerprint": canonical_json_sha256(v2_core)})
        migrated_v2 = load_market_data_dataset_state(v2_root, required=True)
        check("v2_single_lane_ready_evidence_upgrades_without_full_redownload", 3, migrated_v2["datasets"]["TaiwanStockPrice"]["validation_contract_version"])
        check("v2_multi_lane_ready_evidence_requires_targeted_revalidation", 2, migrated_v2["datasets"]["TaiwanStockTotalReturnIndex"]["validation_contract_version"])
        v2_due = plan_market_data_due_datasets(
            target_date="2026-09-10",
            now=datetime(2026, 9, 11, 13, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            state=migrated_v2,
            contracts=(by_dataset["TaiwanStockPrice"], by_dataset["TaiwanStockTotalReturnIndex"]),
        )
        check("v3_migration_requeries_only_ambiguous_multi_lane_row", ("TaiwanStockTotalReturnIndex",), v2_due.due_datasets)

    with TemporaryDirectory() as legacy_state_dir:
        legacy_root = Path(legacy_state_dir)
        legacy_path = resolve_trading_market_data_v2_dataset_state_path(legacy_root)
        legacy_state = build_initial_market_data_dataset_state(
            updated_at=datetime(2026, 9, 10, 18, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        )
        legacy_rows = {key: dict(value) for key, value in legacy_state["datasets"].items()}
        for row in legacy_rows.values():
            row.pop("validation_contract_version", None)
            row["status"] = "READY"
            row["last_ready_target_date"] = "2026-09-10"
            row["schema_status"] = "READY"
            row["coverage_status"] = "READY"
        legacy_core = {
            **{key: value for key, value in legacy_state.items() if key not in {"schema_version", "state_fingerprint", "datasets"}},
            "schema_version": 1,
            "datasets": legacy_rows,
        }
        atomic_write_json(legacy_path, {**legacy_core, "state_fingerprint": canonical_json_sha256(legacy_core)})
        migrated_state = load_market_data_dataset_state(legacy_root, required=True)
        check("legacy_dataset_state_migrates_without_authorizing_old_ready_date", 1, migrated_state["datasets"]["TaiwanStockPrice"]["validation_contract_version"])
        legacy_due = plan_market_data_due_datasets(
            target_date="2026-09-10",
            now=datetime(2026, 9, 11, 11, 51, tzinfo=ZoneInfo("Asia/Taipei")),
            state=migrated_state,
            contracts=(by_dataset["TaiwanStockPrice"],),
        )
        check("legacy_ready_date_requires_current_validation_before_reuse", ("TaiwanStockPrice",), legacy_due.due_datasets)
        projected_plan, projected_state = refresh_market_data_due_state(
            state_root,
            target_date="2026-09-08",
            now=datetime(2026, 9, 8, 17, 30, tzinfo=ZoneInfo("Asia/Taipei")),
        )
        price_projection = projected_state["datasets"]["TaiwanStockPrice"]
        check("local_due_projection_persists_wait_publish_status", "WAIT_PUBLISH", price_projection["status"])
        check("local_due_projection_persists_next_check_at", "2026-09-08T17:45:00+08:00", price_projection["next_check_at"])
        check("local_due_projection_needs_no_provider_before_publication", False, "TaiwanStockPrice" in projected_plan.due_datasets)
        contaminated_force_state = record_market_data_sync_success(
            state_root,
            target_date="2026-09-08",
            finished_at=datetime(2026, 9, 8, 17, 31, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockPrice": {
                    "row_count": 1,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
            },
            attempted_datasets={"TaiwanStockPrice"},
        )
        check("pre_fix_force_shape_can_carry_early_publication_retry_budget", 1, contaminated_force_state["datasets"]["TaiwanStockPrice"]["publication_retry_count"])
        _, repaired_before_publish = refresh_market_data_due_state(
            state_root,
            target_date="2026-09-08",
            now=datetime(2026, 9, 8, 17, 32, tzinfo=ZoneInfo("Asia/Taipei")),
        )
        repaired_price_state = repaired_before_publish["datasets"]["TaiwanStockPrice"]
        check("before_publication_projection_repairs_early_retry_budget", 0, repaired_price_state["publication_retry_count"])
        check("before_publication_projection_clears_stale_force_error", None, repaired_price_state["last_error"])
        force_observation_state = record_market_data_sync_success(
            state_root,
            target_date="2026-09-08",
            finished_at=datetime(2026, 9, 8, 17, 33, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockPrice": {
                    "row_count": 1,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
            },
            attempted_datasets={"TaiwanStockPrice"},
            count_publication_retry=False,
        )
        force_price_state = force_observation_state["datasets"]["TaiwanStockPrice"]
        check("manual_force_wait_publish_does_not_consume_publication_retry_budget", 0, force_price_state["publication_retry_count"])
        check("manual_force_wait_publish_preserves_scheduler_publication_window", "2026-09-08T17:45:00+08:00", force_price_state["next_check_at"])
        tampered_state = dict(force_observation_state)
        tampered_datasets = {key: dict(value) for key, value in force_observation_state["datasets"].items()}
        tampered_datasets["TaiwanStockPrice"]["status"] = "ERROR"
        tampered_state["datasets"] = tampered_datasets
        atomic_write_json(state_path, tampered_state)
        try:
            load_market_data_dataset_state(state_root, required=True)
        except ValueError:
            tamper_blocked = True
        else:
            tamper_blocked = False
        check("dataset_state_fingerprint_blocks_manual_tamper", True, tamper_blocked)

    # Readiness and provider scheduling are intentionally independent.  Exact
    # target-date feeds fail closed when the target row is missing; roll-forward
    # periodic/event feeds remain usable while preserving their later scheduled
    # provider check.
    from core.market_data_dataset_readiness import is_market_data_dataset_ready

    with TemporaryDirectory() as roll_forward_periodic_temp_dir:
        periodic_root = Path(roll_forward_periodic_temp_dir)
        periodic_state = record_market_data_sync_success(
            periodic_root,
            target_date="2026-09-07",
            finished_at=datetime(2026, 9, 8, 2, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockMonthRevenue": {
                    "row_count": 1,
                    "observed_min_date": "2026-09-01",
                    "observed_max_date": "2026-09-01",
                }
            },
            attempted_datasets={"TaiwanStockMonthRevenue"},
        )
        periodic_contract = by_dataset["TaiwanStockMonthRevenue"]
        periodic_before = plan_market_data_due_datasets(
            target_date="2026-09-08",
            now=datetime(2026, 9, 8, 23, 30, tzinfo=ZoneInfo("Asia/Taipei")),
            state=periodic_state,
            contracts=(periodic_contract,),
        ).decisions[0]
        check(
            "periodic_old_latest_waits_for_current_target_sync_confirmation",
            ("WAIT_PUBLISH", False, "2026-09-09T01:45:00+08:00"),
            (periodic_before.status, periodic_before.due, periodic_before.next_check_at),
        )
        periodic_early = record_market_data_sync_success(
            periodic_root,
            target_date="2026-09-08",
            finished_at=datetime(2026, 9, 8, 23, 31, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockMonthRevenue": {
                    "row_count": 1,
                    "observed_min_date": "2026-09-01",
                    "observed_max_date": "2026-09-01",
                }
            },
            attempted_datasets={"TaiwanStockMonthRevenue"},
            count_publication_retry=False,
        )
        periodic_early_row = periodic_early["datasets"]["TaiwanStockMonthRevenue"]
        check(
            "periodic_early_manual_probe_keeps_data_ready_and_future_check",
            ("READY", "2026-09-01", "2026-09-09T01:45:00+08:00"),
            (periodic_early_row["status"], periodic_early_row["latest_data_date"], periodic_early_row["next_check_at"]),
        )
        periodic_due = plan_market_data_due_datasets(
            target_date="2026-09-08",
            now=datetime(2026, 9, 9, 1, 46, tzinfo=ZoneInfo("Asia/Taipei")),
            state=periodic_early,
            contracts=(periodic_contract,),
        ).decisions[0]
        check(
            "periodic_ready_data_still_becomes_probe_due_at_expected_window",
            ("READY", True),
            (periodic_due.status, periodic_due.due),
        )
        periodic_post = record_market_data_sync_success(
            periodic_root,
            target_date="2026-09-08",
            finished_at=datetime(2026, 9, 9, 1, 46, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockMonthRevenue": {
                    "row_count": 1,
                    "observed_min_date": "2026-09-01",
                    "observed_max_date": "2026-09-01",
                }
            },
            attempted_datasets={"TaiwanStockMonthRevenue"},
        )
        periodic_post_decision = plan_market_data_due_datasets(
            target_date="2026-09-08",
            now=datetime(2026, 9, 9, 1, 47, tzinfo=ZoneInfo("Asia/Taipei")),
            state=periodic_post,
            contracts=(periodic_contract,),
        ).decisions[0]
        check(
            "periodic_post_window_no_change_satisfies_probe_without_staling_data",
            ("READY", False, None),
            (periodic_post_decision.status, periodic_post_decision.due, periodic_post_decision.next_check_at),
        )

    with TemporaryDirectory() as roll_forward_event_temp_dir:
        event_root = Path(roll_forward_event_temp_dir)
        event_state = record_market_data_sync_success(
            event_root,
            target_date="2026-09-07",
            finished_at=datetime(2026, 9, 7, 23, 50, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={"TaiwanStockDelisting": {"row_count": 0, "request_count": 1}},
            attempted_datasets={"TaiwanStockDelisting"},
        )
        event_early = record_market_data_sync_success(
            event_root,
            target_date="2026-09-08",
            finished_at=datetime(2026, 9, 8, 22, 30, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={"TaiwanStockDelisting": {"row_count": 0, "request_count": 1}},
            attempted_datasets={"TaiwanStockDelisting"},
            count_publication_retry=False,
        )
        event_row = event_early["datasets"]["TaiwanStockDelisting"]
        event_decision = plan_market_data_due_datasets(
            target_date="2026-09-08",
            now=datetime(2026, 9, 8, 22, 31, tzinfo=ZoneInfo("Asia/Taipei")),
            state=event_early,
            contracts=(by_dataset["TaiwanStockDelisting"],),
        ).decisions[0]
        check(
            "event_no_change_early_probe_stays_ready_but_keeps_scheduled_check",
            ("READY", None, "2026-09-08T23:45:00+08:00", False),
            (event_row["status"], event_row["latest_data_date"], event_decision.next_check_at, event_decision.due),
        )

    with TemporaryDirectory() as target_required_temp_dir:
        target_root = Path(target_required_temp_dir)
        target_state = record_market_data_sync_success(
            target_root,
            target_date="2026-09-07",
            finished_at=datetime(2026, 9, 7, 23, 50, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockMarketValue": {
                    "row_count": 1,
                    "request_count": 1,
                    "nonempty_request_count": 1,
                    "target_covering_request_count": 1,
                    "target_fresh_request_count": 1,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
            },
            attempted_datasets={"TaiwanStockMarketValue"},
        )
        target_early = record_market_data_sync_success(
            target_root,
            target_date="2026-09-08",
            finished_at=datetime(2026, 9, 8, 22, 30, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockMarketValue": {
                    "row_count": 1,
                    "request_count": 1,
                    "nonempty_request_count": 1,
                    "target_covering_request_count": 1,
                    "target_fresh_request_count": 0,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
            },
            attempted_datasets={"TaiwanStockMarketValue"},
            count_publication_retry=False,
        )
        target_row = target_early["datasets"]["TaiwanStockMarketValue"]
        check(
            "latest_synced_daily_default_allows_prior_valid_market_value",
            ("READY", "2026-09-08", "2026-09-08T23:45:00+08:00", True, "2026-09-07"),
            (
                target_row["status"],
                target_row["last_ready_target_date"],
                target_row["next_check_at"],
                is_market_data_dataset_ready(
                    target_row,
                    target_date="2026-09-08",
                    contract=by_dataset["TaiwanStockMarketValue"],
                ),
                target_row["last_exact_ready_target_date"],
            ),
        )
        exact_state = set_market_data_scan_freshness_mode(
            target_root,
            dataset="TaiwanStockMarketValue",
            mode=SCAN_FRESHNESS_EXACT_TARGET,
        )
        exact_row = exact_state["datasets"]["TaiwanStockMarketValue"]
        check(
            "user_can_require_exact_target_without_rewriting_exact_evidence",
            (SCAN_FRESHNESS_EXACT_TARGET, "2026-09-07", False),
            (
                exact_row["scan_freshness_mode"],
                exact_row["last_exact_ready_target_date"],
                is_market_data_dataset_ready(
                    exact_row,
                    target_date="2026-09-08",
                    contract=by_dataset["TaiwanStockMarketValue"],
                ),
            ),
        )
        restored_state = set_market_data_scan_freshness_mode(
            target_root,
            dataset="TaiwanStockMarketValue",
            mode=SCAN_FRESHNESS_LATEST_SYNCED,
        )
        check(
            "user_can_restore_latest_synced_daily_policy",
            True,
            is_market_data_dataset_ready(
                restored_state["datasets"]["TaiwanStockMarketValue"],
                target_date="2026-09-08",
                contract=by_dataset["TaiwanStockMarketValue"],
            ),
        )

    with TemporaryDirectory() as force_validation_temp_dir:
        force_validation_root = Path(force_validation_temp_dir)
        prior_ready_state = record_market_data_sync_success(
            force_validation_root,
            target_date="2026-09-07",
            finished_at=datetime(2026, 9, 7, 18, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockPrice": {
                    "row_count": 1,
                    "request_count": 1,
                    "nonempty_request_count": 1,
                    "target_covering_request_count": 1,
                    "target_fresh_request_count": 1,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
            },
            attempted_datasets={"TaiwanStockPrice"},
        )
        prior_price = prior_ready_state["datasets"]["TaiwanStockPrice"]
        check(
            "manual_force_validation_fixture_starts_current_and_ready",
            ("READY", "READY", "READY", "2026-09-07"),
            (prior_price["status"], prior_price["schema_status"], prior_price["coverage_status"], prior_price["last_ready_target_date"]),
        )
        refresh_market_data_due_state(
            force_validation_root,
            target_date="2026-09-08",
            now=datetime(2026, 9, 8, 17, 30, tzinfo=ZoneInfo("Asia/Taipei")),
        )
        manual_wait_state = record_market_data_sync_success(
            force_validation_root,
            target_date="2026-09-08",
            finished_at=datetime(2026, 9, 8, 17, 31, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockPrice": {
                    "row_count": 1,
                    "request_count": 1,
                    "nonempty_request_count": 1,
                    "target_covering_request_count": 1,
                    "target_fresh_request_count": 0,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
            },
            attempted_datasets={"TaiwanStockPrice"},
            count_publication_retry=False,
        )
        manual_wait_price = manual_wait_state["datasets"]["TaiwanStockPrice"]
        check("manual_force_wait_publish_preserves_current_schema_validation", "READY", manual_wait_price["schema_status"])
        check("manual_force_wait_publish_preserves_current_request_scope_validation", "READY", manual_wait_price["coverage_status"])
        check(
            "manual_force_wait_publish_does_not_authorize_new_target",
            ("WAIT_PUBLISH", "2026-09-07"),
            (manual_wait_price["status"], manual_wait_price["last_ready_target_date"]),
        )

    with TemporaryDirectory() as force_repair_temp_dir:
        from services.trading.market_data_dataset_state import publish_market_data_dataset_state

        force_repair_root = Path(force_repair_temp_dir)
        # This fixture specifically exercises the exact-target WAIT/repair
        # lifecycle. MarketValue now defaults to latest-synced, so keep this
        # regression isolated by opting it into exact-target semantics.
        set_market_data_scan_freshness_mode(
            force_repair_root,
            dataset="TaiwanStockMarketValue",
            mode=SCAN_FRESHNESS_EXACT_TARGET,
        )
        ready_market_value_state = record_market_data_sync_success(
            force_repair_root,
            target_date="2026-09-10",
            finished_at=datetime(2026, 9, 10, 23, 50, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockMarketValue": {
                    "row_count": 1,
                    "request_count": 1,
                    "nonempty_request_count": 1,
                    "target_covering_request_count": 1,
                    "target_fresh_request_count": 1,
                    "observed_min_date": "2026-09-10",
                    "observed_max_date": "2026-09-10",
                }
            },
            attempted_datasets={"TaiwanStockMarketValue"},
        )
        contaminated_rows = {
            key: dict(value) for key, value in ready_market_value_state["datasets"].items()
        }
        contaminated_market_value = contaminated_rows["TaiwanStockMarketValue"]
        contaminated_market_value.update({
            "status": "WAIT_PUBLISH",
            "last_attempt_at": "2026-09-11T19:20:00+08:00",
            "last_attempt_target_date": "2026-09-11",
            "last_success_at": "2026-09-11T19:20:00+08:00",
            "last_success_target_date": "2026-09-11",
            "latest_expected_date": "2026-09-11",
            "expected_publish_at": "2026-09-11T23:45:00+08:00",
            "next_check_at": "2026-09-11T23:45:00+08:00",
            "schema_status": "UNKNOWN",
            "coverage_status": "NOT_EVALUATED",
            "publication_retry_count": 0,
            "last_attempt_result": "SUCCESS",
            "last_error": "sync requests completed but canonical freshness/request-scope evidence is not yet present",
        })
        contaminated_state = publish_market_data_dataset_state(
            force_repair_root,
            {
                **{
                    key: value
                    for key, value in ready_market_value_state.items()
                    if key not in {"state_fingerprint", "datasets", "updated_at"}
                },
                "updated_at": "2026-09-11T19:20:00+08:00",
                "datasets": contaminated_rows,
            },
        )
        check(
            "legacy_manual_force_erasure_fixture_matches_user_state",
            ("WAIT_PUBLISH", "UNKNOWN", "NOT_EVALUATED", 0, "2026-09-10"),
            (
                contaminated_state["datasets"]["TaiwanStockMarketValue"]["status"],
                contaminated_state["datasets"]["TaiwanStockMarketValue"]["schema_status"],
                contaminated_state["datasets"]["TaiwanStockMarketValue"]["coverage_status"],
                contaminated_state["datasets"]["TaiwanStockMarketValue"]["publication_retry_count"],
                contaminated_state["datasets"]["TaiwanStockMarketValue"]["last_ready_target_date"],
            ),
        )
        _, locally_repaired_state = refresh_market_data_due_state(
            force_repair_root,
            target_date="2026-09-11",
            now=datetime(2026, 9, 11, 19, 40, tzinfo=ZoneInfo("Asia/Taipei")),
        )
        locally_repaired_market_value = locally_repaired_state["datasets"]["TaiwanStockMarketValue"]
        check(
            "local_due_projection_self_heals_legacy_manual_force_validation_erasure",
            ("WAIT_PUBLISH", "READY", "READY", "2026-09-10", "2026-09-11T23:45:00+08:00"),
            (
                locally_repaired_market_value["status"],
                locally_repaired_market_value["schema_status"],
                locally_repaired_market_value["coverage_status"],
                locally_repaired_market_value["last_ready_target_date"],
                locally_repaired_market_value["next_check_at"],
            ),
        )
        retry_contaminated_rows = {
            key: dict(value) for key, value in locally_repaired_state["datasets"].items()
        }
        retry_contaminated = retry_contaminated_rows["TaiwanStockMarketValue"]
        retry_contaminated.update({
            "status": "WAIT_PUBLISH",
            "last_attempt_at": "2026-09-11T22:33:00+08:00",
            "last_attempt_target_date": "2026-09-11",
            "last_success_at": "2026-09-11T22:33:00+08:00",
            "last_success_target_date": "2026-09-11",
            "schema_status": "UNKNOWN",
            "coverage_status": "NOT_EVALUATED",
            "publication_retry_count": 3,
            "last_attempt_result": "WAIT_PUBLISH",
            "next_check_at": "2026-09-11T23:33:00+08:00",
        })
        publish_market_data_dataset_state(
            force_repair_root,
            {
                **{
                    key: value
                    for key, value in locally_repaired_state.items()
                    if key not in {"state_fingerprint", "datasets", "updated_at"}
                },
                "updated_at": "2026-09-11T22:33:00+08:00",
                "datasets": retry_contaminated_rows,
            },
        )
        _, retry_repaired_state = refresh_market_data_due_state(
            force_repair_root,
            target_date="2026-09-11",
            now=datetime(2026, 9, 11, 22, 40, tzinfo=ZoneInfo("Asia/Taipei")),
        )
        retry_repaired_market_value = retry_repaired_state["datasets"]["TaiwanStockMarketValue"]
        check(
            "local_due_projection_repairs_zero_provider_retry_validation_erasure",
            ("WAIT_PUBLISH", "READY", "READY", 3, "2026-09-10"),
            (
                retry_repaired_market_value["status"],
                retry_repaired_market_value["schema_status"],
                retry_repaired_market_value["coverage_status"],
                retry_repaired_market_value["publication_retry_count"],
                retry_repaired_market_value["last_ready_target_date"],
            ),
        )

        from services.trading.market_data_auto_update import _dataset_readiness_summary
        repaired_summary = _dataset_readiness_summary(retry_repaired_state, target_date="2026-09-11")
        market_value_pending = next(
            row for row in repaired_summary["archive_incomplete_datasets"]
            if row["dataset"] == "TaiwanStockMarketValue"
        )
        check(
            "pending_summary_exposes_operator_name_and_timestamps",
            (
                "台灣股價市值表",
                "2026-09-11T22:33:00+08:00",
                "2026-09-11T23:45:00+08:00",
                "2026-09-11T23:33:00+08:00",
            ),
            (
                market_value_pending["display_name_zh"],
                market_value_pending["last_success_at"],
                market_value_pending["expected_publish_at"],
                market_value_pending["next_check_at"],
            ),
        )

        repaired_rows = {
            key: dict(value) for key, value in locally_repaired_state["datasets"].items()
        }
        repaired_rows["TaiwanStockMarketValue"]["schema_status"] = "UNKNOWN"
        repaired_rows["TaiwanStockMarketValue"]["coverage_status"] = "NOT_EVALUATED"
        publish_market_data_dataset_state(
            force_repair_root,
            {
                **{
                    key: value
                    for key, value in locally_repaired_state.items()
                    if key not in {"state_fingerprint", "datasets", "updated_at"}
                },
                "updated_at": "2026-09-11T19:41:00+08:00",
                "datasets": repaired_rows,
            },
        )
        manual_repaired_state = record_market_data_sync_success(
            force_repair_root,
            target_date="2026-09-11",
            finished_at=datetime(2026, 9, 11, 19, 42, tzinfo=ZoneInfo("Asia/Taipei")),
            observations={
                "TaiwanStockMarketValue": {
                    "row_count": 0,
                    "request_count": 1,
                    "nonempty_request_count": 0,
                    "target_covering_request_count": 1,
                    "target_fresh_request_count": 0,
                    "observed_min_date": None,
                    "observed_max_date": None,
                }
            },
            attempted_datasets={"TaiwanStockMarketValue"},
            count_publication_retry=False,
        )
        manual_repaired_market_value = manual_repaired_state["datasets"]["TaiwanStockMarketValue"]
        check(
            "manual_force_can_self_heal_already_erased_validation_without_authorizing_target",
            ("WAIT_PUBLISH", "READY", "READY", 0, "2026-09-10"),
            (
                manual_repaired_market_value["status"],
                manual_repaired_market_value["schema_status"],
                manual_repaired_market_value["coverage_status"],
                manual_repaired_market_value["publication_retry_count"],
                manual_repaired_market_value["last_ready_target_date"],
            ),
        )

    with TemporaryDirectory() as partial_temp_dir:
        partial_state = record_market_data_sync_success(
            Path(partial_temp_dir),
            target_date="2026-09-07",
            finished_at=state_now,
            observations={
                "TaiwanStockPrice": {
                    "row_count": 1,
                    "observed_min_date": "2026-09-07",
                    "observed_max_date": "2026-09-07",
                }
            },
            attempted_datasets={"TaiwanStockPrice"},
        )
        check("partial_batch_only_advances_attempted_dataset", "READY", partial_state["datasets"]["TaiwanStockPrice"]["status"])
        check("partial_batch_does_not_advance_unattempted_dataset", "NOT_APPLICABLE", partial_state["datasets"]["TaiwanStockPER"]["status"])

    missing_obs = {dataset: dict(values) for dataset, values in observations.items()}
    missing_obs["TaiwanStockPrice"] = {"row_count": 1, "observed_min_date": "2026-09-06", "observed_max_date": "2026-09-06"}
    with TemporaryDirectory() as stale_temp_dir:
        stale_state = record_market_data_sync_success(
            Path(stale_temp_dir),
            target_date="2026-09-07",
            finished_at=state_now,
            observations=missing_obs,
        )
        check("required_daily_missing_target_evidence_waits_publish", "WAIT_PUBLISH", stale_state["datasets"]["TaiwanStockPrice"]["status"])
        check("required_daily_missing_target_does_not_advance_ready_target", None, stale_state["datasets"]["TaiwanStockPrice"]["last_ready_target_date"])
        from core.market_data_auto_update_policy import get_market_data_auto_update_policy
        auto_policy = get_market_data_auto_update_policy()
        retry_state = schedule_market_data_auto_update_outcomes(
            Path(stale_temp_dir),
            target_date="2026-09-07",
            now=state_now,
            publication_retry_minutes=auto_policy.publication_retry_minutes,
            max_publication_retries=auto_policy.max_publication_retries,
            quota_defer_minutes=auto_policy.quota_defer_minutes,
            error_defer_minutes=auto_policy.error_defer_minutes,
            wait_publish_datasets={"TaiwanStockPrice"},
        )
        check("publication_retry_uses_first_backoff_after_first_stale_attempt", "2026-09-08T02:15:00+08:00", retry_state["datasets"]["TaiwanStockPrice"]["next_check_at"])
        before_retry = plan_market_data_due_datasets(
            target_date="2026-09-07",
            now=datetime(2026, 9, 8, 2, 10, tzinfo=ZoneInfo("Asia/Taipei")),
            state=retry_state,
            contracts=(by_dataset["TaiwanStockPrice"],),
        )
        after_retry = plan_market_data_due_datasets(
            target_date="2026-09-07",
            now=datetime(2026, 9, 8, 2, 16, tzinfo=ZoneInfo("Asia/Taipei")),
            state=retry_state,
            contracts=(by_dataset["TaiwanStockPrice"],),
        )
        check("publication_retry_backoff_suppresses_early_provider_call", (), before_retry.due_datasets)
        check("publication_retry_becomes_due_after_next_check", ("TaiwanStockPrice",), after_retry.due_datasets)

    from services.trading.market_data_auto_update import run_trading_market_data_auto_update
    with TemporaryDirectory() as auto_no_due_dir:
        auto_root = Path(auto_no_due_dir)
        record_market_data_sync_success(
            auto_root,
            target_date="2026-09-07",
            finished_at=state_now,
            observations=observations,
        )
        class _AutoNoCallClient:
            data_request_count = 0
            usage_request_count = 0
            def __getattr__(self, name):
                raise AssertionError(f"NO_DUE 不得呼叫 provider: {name}")
        auto_no_due = run_trading_market_data_auto_update(
            project_root=auto_root,
            target_date="2026-09-07",
            client=_AutoNoCallClient(),
            now_fn=lambda: datetime(2026, 9, 8, 2, 5, tzinfo=ZoneInfo("Asia/Taipei")),
        )
        check("auto_updater_no_due_consumes_zero_data_requests", 0, auto_no_due["data_requests"])
        check("auto_updater_no_due_consumes_zero_usage_requests", 0, auto_no_due["usage_requests"])
        check("auto_updater_no_due_reports_provider_not_required", False, auto_no_due["provider_requests_required"])

        class _AutoQuotaRefreshClient:
            data_request_count = 0
            usage_request_count = 0

            def get_usage(self):
                self.usage_request_count += 1
                return FinMindUsage(user_count=7, api_request_limit=6000)

            def get_data(self, **_kwargs):
                raise AssertionError("quota-only refresh 不得呼叫 data endpoint")

        quota_client = _AutoQuotaRefreshClient()
        quota_events = []
        auto_quota_refresh = run_trading_market_data_auto_update(
            project_root=auto_root,
            target_date="2026-09-07",
            client=quota_client,
            now_fn=lambda: datetime(2026, 9, 8, 2, 5, tzinfo=ZoneInfo("Asia/Taipei")),
            refresh_provider_quota=True,
            progress_fn=quota_events.append,
        )
        check("manual_quota_refresh_no_due_keeps_zero_data_requests", 0, auto_quota_refresh["data_requests"])
        check("manual_quota_refresh_no_due_uses_one_usage_request", 1, auto_quota_refresh["usage_requests"])
        check("manual_quota_refresh_returns_current_provider_usage", (7, 6000), (auto_quota_refresh.get("quota_user_count"), auto_quota_refresh.get("quota_limit")))
        check("manual_quota_refresh_emits_canonical_console_event", "QUOTA_OBSERVATION", quota_events[-1].get("kind"))
        force_calls = []
        all_names = tuple(sorted(spec.dataset for spec in get_market_dataset_specs(included_only=True)))

        def _force_sync_stub(**kwargs):
            force_calls.append(dict(kwargs))
            record_market_data_sync_success(
                auto_root,
                target_date="2026-09-07",
                finished_at=datetime(2026, 9, 8, 2, 5, tzinfo=ZoneInfo("Asia/Taipei")),
                observations={
                    "TaiwanStockPrice": {
                        "row_count": 1,
                        "observed_min_date": "2026-09-06",
                        "observed_max_date": "2026-09-06",
                    }
                },
                attempted_datasets={"TaiwanStockPrice"},
                count_publication_retry=False,
            )
            return {
                "status": "DONE",
                "target_date": "2026-09-07",
                "batch_fingerprint": "a" * 64,
                "refresh_token": kwargs.get("refresh_token"),
                "request_count": 51,
                "done": 51,
                "blocked": 0,
                "completed_datasets": all_names,
                "incomplete_datasets": (),
                "process_data_requests": 51,
                "process_usage_requests": 1,
                "verification": {},
            }

        with patch(
            "services.trading.market_data_auto_update.sync_market_data_v2_due_datasets",
            side_effect=_force_sync_stub,
        ), patch(
            "services.trading.market_data_auto_update.schedule_market_data_auto_update_outcomes",
            side_effect=AssertionError("manual force refresh must not schedule automatic publication backoff"),
        ) as force_schedule:
            force_result = run_trading_market_data_auto_update(
                project_root=auto_root,
                target_date="2026-09-07",
                client=_AutoNoCallClient(),
                now_fn=lambda: datetime(2026, 9, 8, 2, 5, tzinfo=ZoneInfo("Asia/Taipei")),
                force_refresh_current_target=True,
            )
        check("auto_force_refresh_does_not_exit_on_no_due_state", 1, len(force_calls))
        check("auto_force_refresh_selects_all_archive_datasets", set(all_names), set(force_calls[0]["due_datasets"]))
        check("auto_force_refresh_passes_non_reuse_contract", True, bool(force_calls[0]["force_refresh_current_target"]) and bool(force_calls[0]["refresh_token"]))
        check("auto_force_refresh_result_is_labeled", True, bool(force_result.get("force_refresh")))
        check("auto_force_refresh_does_not_reschedule_automatic_publication_retry", 0, force_schedule.call_count)
        force_price_after = load_market_data_dataset_state(auto_root, required=True)["datasets"]["TaiwanStockPrice"]
        check("auto_force_refresh_keeps_publication_retry_budget_unconsumed", 0, force_price_after["publication_retry_count"])

    with TemporaryDirectory() as auto_retry_dir:
        from services.trading.market_data_dataset_state import publish_market_data_dataset_state

        retry_root = Path(auto_retry_dir)
        retry_base = record_market_data_sync_success(
            retry_root,
            target_date="2026-09-07",
            finished_at=datetime(2026, 9, 7, 18, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            observations=observations,
        )
        retry_rows = {key: dict(value) for key, value in retry_base["datasets"].items()}
        retry_price = retry_rows["TaiwanStockPrice"]
        retry_price.update({
            "status": "WAIT_PUBLISH",
            "last_attempt_at": "2026-09-08T17:46:00+08:00",
            "last_attempt_target_date": "2026-09-08",
            "last_success_at": "2026-09-08T17:46:00+08:00",
            "last_success_target_date": "2026-09-08",
            "latest_expected_date": "2026-09-08",
            "expected_publish_at": "2026-09-08T17:45:00+08:00",
            "next_check_at": "2026-09-08T18:01:00+08:00",
            "schema_status": "READY",
            "coverage_status": "READY",
            "publication_retry_count": 1,
            "last_attempt_result": "WAIT_PUBLISH",
            "last_error": "provider target-date freshness evidence not yet present",
        })
        publish_market_data_dataset_state(
            retry_root,
            {
                **{
                    key: value
                    for key, value in retry_base.items()
                    if key not in {"state_fingerprint", "datasets", "updated_at"}
                },
                "updated_at": "2026-09-08T17:46:00+08:00",
                "datasets": retry_rows,
            },
        )
        retry_calls = []

        def _retry_sync_stub(**kwargs):
            retry_calls.append(dict(kwargs))
            record_market_data_sync_success(
                retry_root,
                target_date="2026-09-08",
                finished_at=datetime(2026, 9, 8, 18, 2, tzinfo=ZoneInfo("Asia/Taipei")),
                observations={
                    "TaiwanStockPrice": {
                        "row_count": 1,
                        "request_count": 1,
                        "nonempty_request_count": 1,
                        "target_covering_request_count": 1,
                        "target_fresh_request_count": 0,
                        "observed_min_date": "2026-09-07",
                        "observed_max_date": "2026-09-07",
                    }
                },
                attempted_datasets={"TaiwanStockPrice"},
            )
            return {
                "status": "DONE",
                "target_date": "2026-09-08",
                "batch_fingerprint": "b" * 64,
                "refresh_token": kwargs.get("refresh_token"),
                "request_count": 1,
                "done": 1,
                "blocked": 0,
                "completed_datasets": ("TaiwanStockPrice",),
                "incomplete_datasets": (),
                "process_data_requests": 1,
                "process_usage_requests": 1,
                "verification": {},
            }

        with patch(
            "services.trading.market_data_auto_update.sync_market_data_v2_due_datasets",
            side_effect=_retry_sync_stub,
        ):
            retry_result = run_trading_market_data_auto_update(
                project_root=retry_root,
                target_date="2026-09-08",
                client=_AutoNoCallClient(),
                now_fn=lambda: datetime(2026, 9, 8, 18, 2, tzinfo=ZoneInfo("Asia/Taipei")),
            )
        check("auto_publication_retry_executes_due_dataset_once", 1, len(retry_calls))
        check("auto_publication_retry_keeps_normal_request_geometry", False, retry_calls[0]["force_refresh_current_target"])
        check("auto_publication_retry_gets_nonreuse_refresh_token", True, str(retry_calls[0]["refresh_token"]).startswith("publication-retry:"))
        check("auto_publication_retry_is_reported_explicitly", ("TaiwanStockPrice",), retry_result.get("publication_retry_datasets"))
        retry_price_after = load_market_data_dataset_state(retry_root, required=True)["datasets"]["TaiwanStockPrice"]
        check("auto_publication_retry_preserves_schema_validation_while_freshness_waits", "READY", retry_price_after["schema_status"])
        check("auto_publication_retry_preserves_request_coverage_while_freshness_waits", "READY", retry_price_after["coverage_status"])
        check("auto_publication_retry_does_not_advance_last_ready_target", "2026-09-07", retry_price_after["last_ready_target_date"])

    from unittest.mock import patch

    # Default scheduler mode must discover a newer execution target without
    # turning every 15-minute wake-up into a provider request.  Explicit
    # --target-date remains the deterministic test/recovery override above.
    from core.market_data_auto_update_policy import get_market_data_auto_update_policy
    from services.trading.market_data_market_date_discovery import (
        DISCOVERY_RESULT_NEW_DATE,
        DISCOVERY_RESULT_NO_NEW_DATE,
        load_market_date_discovery_state,
        plan_market_date_discovery,
        record_market_date_probe_result,
    )
    discovery_policy = get_market_data_auto_update_policy()
    with TemporaryDirectory() as discovery_dir:
        discovery_root = Path(discovery_dir)
        before_window = plan_market_date_discovery(
            discovery_root,
            current_market_date="2026-09-07",
            now=datetime(2026, 9, 8, 4, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            policy=discovery_policy,
        )
        check("market_date_discovery_before_price_publication_is_local_only_not_due", False, before_window["due"])
        check("market_date_discovery_first_probe_is_price_publication_window", "2026-09-08T17:45:00+08:00", before_window["next_probe_at"])
        due_window = plan_market_date_discovery(
            discovery_root,
            current_market_date="2026-09-07",
            now=datetime(2026, 9, 8, 17, 46, tzinfo=ZoneInfo("Asia/Taipei")),
            policy=discovery_policy,
        )
        check("market_date_discovery_becomes_due_after_price_publication_window", True, due_window["due"])
        deferred = record_market_date_probe_result(
            discovery_root,
            current_market_date="2026-09-07",
            observed_market_date="2026-09-07",
            now=datetime(2026, 9, 8, 17, 46, tzinfo=ZoneInfo("Asia/Taipei")),
            policy=discovery_policy,
            result=DISCOVERY_RESULT_NO_NEW_DATE,
        )
        check("market_date_discovery_no_new_date_uses_bounded_first_retry", "2026-09-08T18:01:00+08:00", deferred["next_probe_at"])
        check("market_date_discovery_state_is_persisted_and_fingerprinted", "NO_NEW_DATE", load_market_date_discovery_state(discovery_root, required=True)["last_probe_result"])

    with TemporaryDirectory() as stale_discovery_dir:
        stale_root = Path(stale_discovery_dir)
        stale_now = datetime(2026, 9, 11, 11, 51, tzinfo=ZoneInfo("Asia/Taipei"))
        stale_plan = plan_market_date_discovery(
            stale_root,
            current_market_date="2026-09-04",
            now=stale_now,
            policy=discovery_policy,
        )
        check("market_date_discovery_stale_target_is_due_immediately", True, stale_plan["due"])
        check("market_date_discovery_stale_target_does_not_wait_for_same_day_close", stale_now.isoformat(), stale_plan["next_probe_at"])
        advanced = record_market_date_probe_result(
            stale_root,
            current_market_date="2026-09-10",
            observed_market_date="2026-09-10",
            now=stale_now,
            policy=discovery_policy,
            result=DISCOVERY_RESULT_NEW_DATE,
        )
        check("market_date_discovery_morning_catchup_rechecks_same_day_after_publication", "2026-09-11T17:45:00+08:00", advanced["next_probe_at"])

    from services.downloader.trading_price_refresh import probe_latest_adjusted_price_market_date
    class _ExactDateDiscoveryClient:
        def __init__(self):
            self.calls = []
        def get_data(self, *, dataset, data_id=None, start_date=None, end_date=None):
            self.calls.append((dataset, data_id, start_date, end_date))
            if start_date == end_date == "2026-09-10":
                return pd.DataFrame([{
                    "date": "2026-09-10", "stock_id": "2330",
                    "open": 2450.0, "max": 2460.0, "min": 2440.0, "close": 2450.0,
                    "Trading_Volume": 1000,
                }])
            return pd.DataFrame()
    exact_client = _ExactDateDiscoveryClient()
    exact_probe = probe_latest_adjusted_price_market_date(
        client=exact_client,
        now=datetime(2026, 9, 11, 11, 51, tzinfo=ZoneInfo("Asia/Taipei")),
        current_market_date="2026-09-04",
    )
    check("market_date_discovery_exact_date_probe_finds_20260910", "2026-09-10", exact_probe.market_date)
    check(
        "market_date_discovery_never_uses_long_range_for_latest_day",
        [("TaiwanStockPriceAdj", None, "2026-09-10", "2026-09-10")],
        exact_client.calls,
    )

    with TemporaryDirectory() as scheduler_local_dir:
        scheduler_root = Path(scheduler_local_dir)
        record_market_data_sync_success(
            scheduler_root,
            target_date="2026-09-07",
            finished_at=state_now,
            observations=observations,
        )
        class _SchedulerNoCallClient:
            data_request_count = 0
            usage_request_count = 0
            def __getattr__(self, name):
                raise AssertionError(f"discovery 尚未 due 時不得呼叫 provider: {name}")
        with patch(
            "services.trading.market_data_v2_state.find_latest_ready_provider_snapshot",
            return_value=(Path("provider_snapshot_manifest.json"), {"as_of_date": "2026-09-07"}),
        ):
            scheduler_local = run_trading_market_data_auto_update(
                project_root=scheduler_root,
                client=_SchedulerNoCallClient(),
                now_fn=lambda: datetime(2026, 9, 8, 4, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            )
        check("default_auto_worker_pre_discovery_window_consumes_zero_data_requests", 0, scheduler_local["data_requests"])
        check("default_auto_worker_pre_discovery_window_consumes_zero_usage_requests", 0, scheduler_local["usage_requests"])
        check("default_auto_worker_exposes_next_market_date_probe", "2026-09-08T17:45:00+08:00", scheduler_local["market_date_discovery_next_check_at"])

    with TemporaryDirectory() as discovery_new_day_dir:
        discovery_root = Path(discovery_new_day_dir)
        # Pre-seed dataset state at the new target so this regression isolates
        # market-date discovery + canonical execution refresh from V2 due work.
        record_market_data_sync_success(
            discovery_root,
            target_date="2026-09-08",
            finished_at=state_now,
            observations={
                dataset: {
                    **dict(values),
                    "observed_min_date": (
                        "2026-09-08"
                        if by_dataset[dataset].expected_date_mode not in {"none", "period_due"}
                        else values.get("observed_min_date")
                    ),
                    "observed_max_date": (
                        "2026-09-08"
                        if by_dataset[dataset].expected_date_mode not in {"none", "period_due"}
                        else values.get("observed_max_date")
                    ),
                }
                for dataset, values in observations.items()
            },
        )
        class _DiscoveryBaseClient:
            def __init__(self):
                self.data_request_count = 0
                self.usage_request_count = 0
        discovery_base = _DiscoveryBaseClient()
        def _fake_probe(*, client, now, current_market_date=None):
            client.base_client.data_request_count += 1
            from services.downloader.trading_price_refresh import PriceRange, TradingPriceProbe
            return TradingPriceProbe(
                candidate_date="2026-09-08",
                market_date="2026-09-08",
                current_range=PriceRange("2026-07-01", "2026-09-08"),
                current_frame=pd.DataFrame(),
            )
        with (
            patch(
                "services.trading.market_data_v2_state.find_latest_ready_provider_snapshot",
                return_value=(Path("provider_snapshot_manifest.json"), {"as_of_date": "2026-09-07"}),
            ),
            patch(
                "services.trading.market_data_auto_update.probe_latest_adjusted_price_market_date",
                side_effect=_fake_probe,
            ),
        ):
            discovery_new_day = run_trading_market_data_auto_update(
                project_root=discovery_root,
                client=discovery_base,
                now_fn=lambda: datetime(2026, 9, 8, 17, 46, tzinfo=ZoneInfo("Asia/Taipei")),
            )
        check("default_auto_worker_discovers_new_completed_trading_day", "2026-09-08", discovery_new_day["target_date"])
        check("default_auto_worker_new_day_probe_costs_one_data_request_in_isolation", 1, discovery_new_day["data_requests"])
        check("default_auto_worker_new_day_advances_only_v2_target", True, discovery_new_day["v2_target_advanced"])
        discovery_state = load_market_date_discovery_state(discovery_root, required=True)
        check("market_date_discovery_persists_new_v2_target_without_legacy_refresh", "2026-09-08", discovery_state["current_market_date"])

    with TemporaryDirectory() as auto_quota_dir:
        auto_root = Path(auto_quota_dir)
        provider_path = resolve_market_data_provider_snapshot_path(auto_root, "b" * 64)
        atomic_write_json(provider_path, provider_payload)
        quota_client = _QuotaFullClient()
        auto_sleep_calls = []
        auto_quota = run_trading_market_data_auto_update(
            project_root=auto_root,
            target_date="2026-09-07",
            client=quota_client,
            sink=_NoCommitSink(),
            now_fn=lambda: datetime(2026, 9, 8, 2, 0, tzinfo=ZoneInfo("Asia/Taipei")),
            sleep_fn=lambda seconds: auto_sleep_calls.append(float(seconds)),
        )
        quota_state = load_market_data_dataset_state(auto_root, required=True)
        check("auto_updater_quota_defer_uses_one_usage_probe", 1, quota_client.usage_request_count)
        check("auto_updater_quota_defer_consumes_zero_data_requests", 0, quota_client.data_request_count)
        check("auto_updater_quota_defer_never_sleeps_scheduler_worker", [], auto_sleep_calls)
        check("auto_updater_quota_defer_persists_wait_quota", "WAIT_QUOTA", quota_state["datasets"]["TaiwanStockPrice"]["status"])
        check("auto_updater_quota_defer_schedules_next_check", "2026-09-08T02:15:00+08:00", quota_state["datasets"]["TaiwanStockPrice"]["next_check_at"])

    with TemporaryDirectory() as auto_success_dir:
        auto_root = Path(auto_success_dir)
        provider_path = resolve_market_data_provider_snapshot_path(auto_root, "b" * 64)
        atomic_write_json(provider_path, provider_payload)
        ready_state = record_market_data_sync_success(
            auto_root,
            target_date="2026-09-07",
            finished_at=state_now,
            observations=observations,
        )
        from services.trading.market_data_dataset_state import publish_market_data_dataset_state
        reset_datasets = {key: dict(value) for key, value in ready_state["datasets"].items()}
        reset_row = reset_datasets["TaiwanStockTradingDate"]
        reset_row.update({
            "status": "NOT_APPLICABLE",
            "last_attempt_at": None,
            "last_attempt_target_date": None,
            "last_success_at": None,
            "last_success_target_date": None,
            "last_ready_at": None,
            "last_ready_target_date": None,
            "latest_data_date": None,
            "next_check_at": None,
        })
        publish_market_data_dataset_state(
            auto_root,
            {
                **{key: value for key, value in ready_state.items() if key not in {"state_fingerprint", "datasets", "updated_at"}},
                "updated_at": state_now.isoformat(),
                "datasets": reset_datasets,
            },
        )
        from services.downloader.market_data_executor import MarketDataCommitReceipt
        class _AutoSuccessClient:
            def __init__(self):
                self.data_request_count = 0
                self.usage_request_count = 0
            def get_usage(self):
                self.usage_request_count += 1
                return FinMindUsage(user_count=0, api_request_limit=1600)
            def get_data(self, **_kwargs):
                self.data_request_count += 1
                return pd.DataFrame({"date": ["2026-09-07"]})
        class _AutoSuccessSink:
            def __init__(self):
                self.calls = 0
            def validate_activation_readiness(self):
                return None
            def recover_committed(self, _request):
                return None
            def __call__(self, _request, frame):
                self.calls += 1
                return MarketDataCommitReceipt(committed=True, row_count=len(frame), content_sha256="d" * 64)
            def dataset_observations(self):
                return {
                    "TaiwanStockTradingDate": {
                        "request_count": self.calls,
                        "nonempty_request_count": self.calls,
                        "row_count": self.calls,
                        "observed_min_date": "2026-09-07",
                        "observed_max_date": "2026-09-07",
                    }
                }
        success_client = _AutoSuccessClient()
        success_result = run_trading_market_data_auto_update(
            project_root=auto_root,
            target_date="2026-09-07",
            client=success_client,
            sink=_AutoSuccessSink(),
            now_fn=lambda: datetime(2026, 9, 7, 18, 20, tzinfo=ZoneInfo("Asia/Taipei")),
        )
        success_state = load_market_data_dataset_state(auto_root, required=True)
        check("auto_updater_executes_only_single_due_dataset", ("TaiwanStockTradingDate",), success_result["due_datasets"])
        check("auto_updater_single_due_dataset_uses_one_data_request", 1, success_client.data_request_count)
        check("auto_updater_single_due_dataset_uses_one_usage_request", 1, success_client.usage_request_count)
        check("auto_updater_success_advances_dataset_ready", "READY", success_state["datasets"]["TaiwanStockTradingDate"]["status"])
        check("auto_updater_all_ready_rolls_archive_synced", "SYNCED", success_result["archive_status"])

    from services.trading.market_data_scheduler import (
        SCHEDULER_STATUS_DRIFTED_ENABLED,
        SCHEDULER_STATUS_INSTALLED_DISABLED,
        SCHEDULER_STATUS_INSTALLED_ENABLED,
        SCHEDULER_STATUS_NOT_INSTALLED,
        SCHEDULER_STATUS_UNSUPPORTED,
        build_market_data_scheduler_spec,
        get_market_data_scheduler_status,
        install_or_update_market_data_scheduler,
        remove_market_data_scheduler,
        set_market_data_scheduler_enabled,
    )
    scheduler_python = Path.cwd() / ".venv" / "Scripts" / "python.exe"
    scheduler_spec = build_market_data_scheduler_spec(Path.cwd(), python_executable=str(scheduler_python))
    check("scheduler_spec_targets_canonical_one_shot_app", "apps/market_data_auto_update.py", scheduler_spec["app_path"])
    check("scheduler_spec_uses_windowless_python_launcher", "pythonw.exe", Path(str(scheduler_spec["execute"])).name.lower())
    check("scheduler_spec_avoids_powershell_runtime_launcher", False, "powershell" in str(scheduler_spec["execute"]).lower())
    check("scheduler_spec_runs_worker_quietly", True, "--quiet" in str(scheduler_spec["arguments"]).split())
    unsupported_scheduler = get_market_data_scheduler_status(Path.cwd(), platform_name="posix")
    check("scheduler_non_windows_status_is_local_unsupported", SCHEDULER_STATUS_UNSUPPORTED, unsupported_scheduler["status"])

    fake_task = {"installed": False}
    def _fake_scheduler_runner(script, env):
        if "Register-ScheduledTask" in script:
            fake_task.clear()
            fake_task.update({
                "installed": True,
                "state": "Ready",
                "enabled": True,
                "execute": env["MQP_TASK_EXECUTE"],
                "arguments": env["MQP_TASK_ARGUMENTS"],
                "working_directory": env["MQP_WORKING_DIRECTORY"],
                "interval_minutes": int(env["MQP_WAKE_MINUTES"]),
                "logon_trigger": True,
                "next_run_at": "2026-09-08T08:15:00+08:00",
                "last_run_at": None,
                "last_task_result": 0,
                "missed_runs": 0,
            })
            return 0, "", ""
        if "Disable-ScheduledTask" in script:
            fake_task["enabled"] = False
            fake_task["state"] = "Disabled"
            return 0, "", ""
        if "Enable-ScheduledTask" in script:
            fake_task["enabled"] = True
            fake_task["state"] = "Ready"
            return 0, "", ""
        if "Unregister-ScheduledTask" in script:
            fake_task.clear()
            fake_task["installed"] = False
            return 0, "", ""
        if "ConvertTo-Json" in script:
            import json as _json
            return 0, _json.dumps(fake_task), ""
        raise AssertionError("unexpected scheduler PowerShell script")

    scheduler_missing = get_market_data_scheduler_status(
        Path.cwd(), python_executable=str(scheduler_python), runner=_fake_scheduler_runner, platform_name="nt"
    )
    check("scheduler_status_reports_not_installed_without_mutation", SCHEDULER_STATUS_NOT_INSTALLED, scheduler_missing["status"])
    scheduler_installed = install_or_update_market_data_scheduler(
        Path.cwd(), python_executable=str(scheduler_python), runner=_fake_scheduler_runner, platform_name="nt"
    )
    check("scheduler_install_registers_enabled_canonical_task", SCHEDULER_STATUS_INSTALLED_ENABLED, scheduler_installed["status"])
    check("scheduler_install_has_logon_trigger", True, scheduler_installed["logon_trigger"])
    check("scheduler_install_uses_configured_wake_interval", scheduler_spec["wake_minutes"], scheduler_installed["wake_minutes"])
    fake_task["execute"] = "powershell.exe"
    legacy_launcher_drift = get_market_data_scheduler_status(
        Path.cwd(), python_executable=str(scheduler_python), runner=_fake_scheduler_runner, platform_name="nt"
    )
    check("scheduler_status_marks_legacy_powershell_launcher_as_drift", SCHEDULER_STATUS_DRIFTED_ENABLED, legacy_launcher_drift["status"])
    check("scheduler_legacy_launcher_drift_identifies_execute", True, "execute" in legacy_launcher_drift["drift_reasons"])
    fake_task["execute"] = scheduler_spec["execute"]
    fake_task["interval_minutes"] = int(scheduler_spec["wake_minutes"]) + 1
    scheduler_drifted = get_market_data_scheduler_status(
        Path.cwd(), python_executable=str(scheduler_python), runner=_fake_scheduler_runner, platform_name="nt"
    )
    check("scheduler_status_detects_registration_drift", SCHEDULER_STATUS_DRIFTED_ENABLED, scheduler_drifted["status"])
    fake_task["interval_minutes"] = int(scheduler_spec["wake_minutes"])
    scheduler_disabled = set_market_data_scheduler_enabled(
        Path.cwd(), enabled=False, python_executable=str(scheduler_python), runner=_fake_scheduler_runner, platform_name="nt"
    )
    check("scheduler_can_be_disabled_without_deleting_task", SCHEDULER_STATUS_INSTALLED_DISABLED, scheduler_disabled["status"])
    scheduler_reenabled = set_market_data_scheduler_enabled(
        Path.cwd(), enabled=True, python_executable=str(scheduler_python), runner=_fake_scheduler_runner, platform_name="nt"
    )
    check("scheduler_can_be_reenabled", SCHEDULER_STATUS_INSTALLED_ENABLED, scheduler_reenabled["status"])
    scheduler_removed = remove_market_data_scheduler(
        Path.cwd(), python_executable=str(scheduler_python), runner=_fake_scheduler_runner, platform_name="nt"
    )
    check("scheduler_remove_only_removes_os_registration", SCHEDULER_STATUS_NOT_INSTALLED, scheduler_removed["status"])

    from core.trading_data_dependencies import (
        TradingDataDependencySpec,
        get_trading_data_dependency_spec,
        validate_trading_data_dependency_registry,
    )
    from services.trading import data_readiness as trading_data_readiness
    from core.market_data_dataset_readiness import (
        MARKET_DATA_DATASET_VALIDATION_CONTRACT_VERSION,
        market_data_contract_requires_target_freshness,
    )
    from services.trading.market_data_dataset_state import (
        VALIDATION_STATUS_NOT_EVALUATED,
        VALIDATION_STATUS_READY,
    )
    dependency_stats = validate_trading_data_dependency_registry()
    current_dependency = get_trading_data_dependency_spec("full_rule_based_no_dl")
    check("trading_dependency_registry_has_current_strategy", 1, dependency_stats["strategy_count"])
    check("current_rule_based_strategy_is_v2_only", 6, len(current_dependency.required_v2_datasets))
    check("current_rule_based_strategy_requires_six_v2_datasets", 6, len(current_dependency.required_v2_datasets))
    current_dataset_state = {
        "datasets": {
            dataset: {
                "status": "READY",
                "last_ready_target_date": "2026-09-07",
                "latest_data_date": "2026-09-07",
                "schema_status": VALIDATION_STATUS_READY,
                "coverage_status": VALIDATION_STATUS_READY,
                "validation_contract_version": MARKET_DATA_DATASET_VALIDATION_CONTRACT_VERSION,
            }
            for dataset in current_dependency.required_v2_datasets
        }
    }
    for dataset, row in current_dataset_state["datasets"].items():
        if market_data_contract_requires_target_freshness(by_dataset[dataset], row):
            row["last_exact_ready_target_date"] = "2026-09-07"
    current_ready = trading_data_readiness.build_trading_data_readiness_from_evidence(
        strategy_id="full_rule_based_no_dl",
        target_date="2026-09-07",
        consumer_state_ready=True,
        dataset_state=current_dataset_state,
    )
    check("current_rule_based_strategy_is_ready_from_required_v2_evidence", True, current_ready["ready"])
    current_consumer_blocked = trading_data_readiness.build_trading_data_readiness_from_evidence(
        strategy_id="full_rule_based_no_dl",
        target_date="2026-09-07",
        consumer_state_ready=False,
        consumer_state_reason="synthetic missing consumer state",
        dataset_state=current_dataset_state,
    )
    check("current_rule_based_strategy_requires_v2_consumer_state", False, current_consumer_blocked["ready"])
    current_blocked = trading_data_readiness.build_trading_data_readiness_from_evidence(
        strategy_id="full_rule_based_no_dl",
        target_date="2026-09-07",
        consumer_state_ready=True,
        dataset_state=None,
    )
    check("current_rule_based_strategy_fails_closed_without_required_v2_evidence", False, current_blocked["ready"])

    future_dependency = TradingDataDependencySpec(
        strategy_id="synthetic_v2_strategy",
        required_v2_datasets=("TaiwanStockPER",),
    )
    synthetic_v2_state = {
        "datasets": {
            "TaiwanStockPER": {
                "status": "READY",
                "last_ready_target_date": "2026-09-07",
                "last_exact_ready_target_date": "2026-09-07",
                "last_attempt_target_date": "2026-09-07",
                "latest_data_date": "2026-09-07",
                "schema_status": VALIDATION_STATUS_READY,
                "coverage_status": VALIDATION_STATUS_NOT_EVALUATED,
                "validation_contract_version": MARKET_DATA_DATASET_VALIDATION_CONTRACT_VERSION,
            }
        }
    }
    from unittest.mock import patch as _patch
    with _patch.object(trading_data_readiness, "get_trading_data_dependency_spec", return_value=future_dependency):
        future_blocked = trading_data_readiness.build_trading_data_readiness_from_evidence(
            strategy_id="synthetic_v2_strategy",
            target_date="2026-09-07",
            consumer_state_ready=True,
            dataset_state=synthetic_v2_state,
        )
        check("future_v2_dependency_fails_closed_when_completeness_not_evaluated", False, future_blocked["ready"])
        synthetic_v2_state["datasets"]["TaiwanStockPER"]["coverage_status"] = VALIDATION_STATUS_READY
        future_ready = trading_data_readiness.build_trading_data_readiness_from_evidence(
            strategy_id="synthetic_v2_strategy",
            target_date="2026-09-07",
            consumer_state_ready=True,
            dataset_state=synthetic_v2_state,
        )
        check("future_v2_dependency_ready_only_after_fresh_schema_coverage_evidence", True, future_ready["ready"])
        synthetic_v2_state["datasets"]["TaiwanStockPER"]["status"] = "ERROR"
        future_error = trading_data_readiness.build_trading_data_readiness_from_evidence(
            strategy_id="synthetic_v2_strategy",
            target_date="2026-09-07",
            consumer_state_ready=True,
            dataset_state=synthetic_v2_state,
        )
        check(
            "future_v2_dependency_keeps_validated_target_usable_on_later_worker_error",
            True,
            future_error["ready"],
        )

    from datetime import timedelta
    from services.trading.market_data_auto_update import _auto_update_lock
    with TemporaryDirectory() as live_worker_dir:
        live_root = Path(live_worker_dir)
        lock_now = datetime(2026, 9, 8, 18, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        with _auto_update_lock(live_root, now=lock_now, lease_minutes=1) as first_owner:
            with _auto_update_lock(live_root, now=lock_now + timedelta(minutes=2), lease_minutes=1) as late_contender:
                check("auto_update_live_worker_cannot_be_replaced_after_lease_expiry", (True, False), (first_owner, late_contender))
        with _auto_update_lock(live_root, now=lock_now + timedelta(minutes=2), lease_minutes=1) as next_owner:
            check("auto_update_finished_worker_releases_process_lock", True, next_owner)

    with TemporaryDirectory() as orphan_lease_dir:
        orphan_root = Path(orphan_lease_dir)
        orphan_now = datetime(2026, 9, 8, 18, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        from core.market_data_trading_storage_contract import resolve_trading_market_data_v2_auto_update_lock_path
        orphan_path = resolve_trading_market_data_v2_auto_update_lock_path(orphan_root)
        orphan_path.parent.mkdir(parents=True, exist_ok=True)
        orphan_path.write_text(
            '{"owner":"dead-worker","acquired_at":"2026-09-08T17:59:00+08:00","lease_until":"2026-09-08T18:30:00+08:00"}',
            encoding="utf-8",
        )
        with _auto_update_lock(orphan_root, now=orphan_now, lease_minutes=1) as recovered_owner:
            check("auto_update_orphan_lease_does_not_false_busy_when_process_mutex_is_free", True, recovered_owner)

    project_root = Path(__file__).resolve().parents[2]
    workflow_source = (project_root / "services" / "trading" / "daily_workflow.py").read_text(encoding="utf-8")
    update_source = (project_root / "services" / "trading" / "market_data_update.py").read_text(encoding="utf-8")
    downloader_source = (project_root / "services" / "downloader" / "main.py").read_text(encoding="utf-8")
    downloader_menu_source = (project_root / "services" / "downloader" / "menu_contract.py").read_text(encoding="utf-8")
    scanner_source = (project_root / "services" / "trading" / "scanner_state.py").read_text(encoding="utf-8")
    readiness_source = (project_root / "services" / "trading" / "data_readiness.py").read_text(encoding="utf-8")
    operations_source = (project_root / "services" / "trading" / "operations_status.py").read_text(encoding="utf-8")
    data_ops_source = (project_root / "services" / "trading" / "market_data_ops.py").read_text(encoding="utf-8")
    auto_update_source = (project_root / "services" / "trading" / "market_data_auto_update.py").read_text(encoding="utf-8")
    v2_sync_source = (project_root / "services" / "downloader" / "market_data_trading_sync.py").read_text(encoding="utf-8")
    daily_console_source = (project_root / "services" / "downloader" / "daily_console_progress.py").read_text(encoding="utf-8")
    data_ops_panel_source = (project_root / "services" / "workbench_ui" / "data_ops_panel.py").read_text(encoding="utf-8")
    state_source = (project_root / "services" / "trading" / "market_data_v2_state.py").read_text(encoding="utf-8")
    from services.trading import market_data_update as market_data_update_module

    v2_pos = update_source.find("run_trading_market_data_auto_update(")
    consumer_pos = update_source.find("promote_trading_v2_consumer_state_if_ready(")
    check("canonical_update_owner_runs_v2_then_consumer_state", True, 0 <= v2_pos < consumer_pos)
    check("canonical_update_reuses_promotion_owner_for_same_target_revision", True, "promote_trading_v2_consumer_state_if_ready" in update_source and "publish_trading_v2_consumer_state(" not in update_source)
    check("canonical_update_owner_has_no_legacy_materialization_or_snapshot_stage", False, any(token in update_source for token in ("materialize_trading_v2_compatibility_dataset", "publish_trading_market_data_snapshot", "run_trading_dataset_update(")))
    executor_source = (project_root / "services" / "downloader" / "market_data_executor.py").read_text(encoding="utf-8")
    price_refresh_source = (project_root / "services" / "downloader" / "trading_price_refresh.py").read_text(encoding="utf-8")
    check("canonical_update_passes_provider_client_only_to_v2_updater", True, "client=provider_client" in update_source and "legacy_stage_data_requests" not in update_source)
    check("canonical_full_update_requests_fresh_quota_observation", True, "refresh_provider_quota=True" in update_source)
    check("canonical_full_update_busy_fails_closed_before_consumer_publication", True, 'v2_status == "BUSY"' in update_source and "本次沒有送出 provider request" in update_source)

    # AI: Regression: an archive BLOCKED by one of 51 datasets must not be
    # confused with the six-dataset execution gate, while a missing required
    # dataset must never be presented as a current-target READY scan.
    from types import SimpleNamespace
    from core.market_data_dataset_readiness import MARKET_DATA_DATASET_VALIDATION_CONTRACT_VERSION
    from core.trading_data_dependencies import get_trading_data_dependency_spec
    from core.trading_policy import get_trading_strategy_profile

    regression_target, regression_fallback = "2026-10-08", "2026-10-06"
    required_v2 = get_trading_data_dependency_spec(get_trading_strategy_profile().strategy_id).required_v2_datasets

    def _regression_dataset_state(*, marketvalue_blocked):
        rows = {}
        for dataset in required_v2:
            ready_through = (
                regression_fallback
                if dataset == "TaiwanStockMarketValue" and marketvalue_blocked
                else regression_target
            )
            rows[dataset] = {
                "status": "READY" if ready_through == regression_target else "WAIT_PUBLISH",
                "last_ready_target_date": ready_through,
                "last_exact_ready_target_date": ready_through if dataset != "TaiwanStockMarketValue" else regression_fallback,
                "latest_data_date": regression_fallback if dataset == "TaiwanStockMarketValue" else ready_through,
                "validation_contract_version": MARKET_DATA_DATASET_VALIDATION_CONTRACT_VERSION,
                "schema_status": "READY",
                "coverage_status": "READY",
            }
        return {"datasets": rows}

    def _regression_consumer(date_text):
        return {
            "market_date": date_text,
            "source": "v2",
            "state_fingerprint": "synthetic-consumer",
            "source_view_fingerprint": "synthetic-view",
            "current_execution_pool_tickers": ["2330"],
            "current_execution_pool_ticker_count": 1,
            "required_position_tickers": [],
            "required_reentry_tickers": [],
            "training_tickers": ["2330"],
            "training_ticker_count": 1,
        }

    blocked_archive = {
        "status": "BLOCKED",
        "target_date": regression_target,
        "data_requests": 2,
        "usage_requests": 1,
        "incomplete_datasets": ["TaiwanOptionVix"],
        "archive_incomplete_datasets": [
            {"dataset": "TaiwanOptionVix", "status": "BLOCKED", "last_error": "fixture provider error"}
        ],
    }
    for marketvalue_blocked in (False, True):
        fallback_date = regression_fallback if marketvalue_blocked else regression_target
        fake_archive = dict(blocked_archive)
        fake_archive["trading_blocking_datasets"] = (
            ["TaiwanStockMarketValue"] if marketvalue_blocked else []
        )
        fake_view = SimpleNamespace(
            training_horizon=lambda **_kwargs: SimpleNamespace(training_through_date=fallback_date)
        )
        with (
            patch("services.trading.market_data_auto_update.run_trading_market_data_auto_update", return_value=fake_archive),
            patch.object(market_data_update_module.TradingMarketDataV2View, "open", return_value=fake_view),
            patch.object(market_data_update_module, "load_market_data_dataset_state", return_value=_regression_dataset_state(marketvalue_blocked=marketvalue_blocked)),
            patch.object(market_data_update_module, "promote_trading_v2_consumer_state_if_ready", return_value={"promoted": False, "reason": "ALREADY_FINALIZED", "market_date": fallback_date}) as promotion_call,
            patch.object(market_data_update_module, "load_trading_v2_consumer_state", return_value=_regression_consumer(fallback_date)) as load_consumer,
        ):
            regression_result = market_data_update_module.run_trading_market_data_update(project_root=project_root)
        expected_status = "PARTIAL" if marketvalue_blocked else "READY"
        label = "marketvalue_incomplete" if marketvalue_blocked else "unrelated_archive_dataset_blocked"
        check(f"full_update_{label}_uses_required_dataset_gate", expected_status, regression_result["status"])
        check(f"full_update_{label}_keeps_safe_consumer_date", fallback_date, regression_result["market_date"])
        check(f"full_update_{label}_preserves_archive_status", "BLOCKED", regression_result["archive_status"])
        check(f"full_update_{label}_delegates_to_promotion_owner", fallback_date, promotion_call.call_args.kwargs["target_date"])
        check(f"full_update_{label}_verifies_consumer_lineage", True, load_consumer.call_args.kwargs["verify_current_view"])
        check(
            f"full_update_{label}_does_not_invent_target_readiness",
            ["TaiwanStockMarketValue"] if marketvalue_blocked else [],
            regression_result["trading_target_blocking_datasets"],
        )

    with (
        patch("services.trading.market_data_auto_update.run_trading_market_data_auto_update", return_value={**blocked_archive, "status": "BUSY"}),
        patch.object(market_data_update_module, "promote_trading_v2_consumer_state_if_ready") as busy_promotion,
    ):
        try:
            market_data_update_module.run_trading_market_data_update(project_root=project_root)
        except RuntimeError as exc:
            busy_rejected = "worker" in str(exc)
        else:
            busy_rejected = False
        check("full_update_busy_fails_closed_without_promotion", True, busy_rejected and busy_promotion.call_count == 0)
    check(
        "canonical_full_update_force_probes_all_included_v2_datasets",
        True,
        "force_refresh_current_target=True" in update_source,
    )
    check("executor_does_not_count_cache_hit_as_http_attempt", True, "will_issue_data_request" in executor_source and "if will_issue:" in executor_source)
    check(
        "canonical_price_refresh_consumes_provider_adjusted_price_without_local_reconstruction",
        True,
        "request_finmind_data_with_retry" in price_refresh_source
        and "dataset=rt.FINMIND_PRICE_DATASET" in price_refresh_source
        and "normalize_adjusted_price_frame" in price_refresh_source,
    )
    check(
        "market_data_update_is_explicit_data_ops_not_hidden_in_trading_daily_scanner",
        True,
        "run_trading_market_data_update" not in workflow_source
        and "from services.trading.market_data_update import run_trading_market_data_update" in data_ops_panel_source
        and callable(market_data_update_module.run_trading_market_data_update),
    )
    check("smart_downloader_uses_v2_daily_updater_as_option1_owner", True, "from services.trading.market_data_auto_update import run_trading_market_data_auto_update" in downloader_source and "force_market_date_discovery=True" in downloader_source)
    check("smart_downloader_option1_does_not_call_legacy_provider_update", False, "return _run_trading_dataset_update()" in downloader_source)
    from services.downloader.menu_contract import (
        ACTION_DAILY_UPDATE,
        ACTION_EXIT,
        SMART_DOWNLOADER_MENU_OPTIONS,
        parse_daily_update_mode,
        parse_smart_downloader_menu_choice,
        prompt_daily_update_mode,
    )
    check("smart_downloader_menu_option1_maps_to_daily_update_action", ACTION_DAILY_UPDATE, parse_smart_downloader_menu_choice("1"))
    check("smart_downloader_menu_option0_maps_to_exit_action", ACTION_EXIT, parse_smart_downloader_menu_choice("0"))
    check("smart_downloader_menu_contract_keeps_unique_keys", len(SMART_DOWNLOADER_MENU_OPTIONS), len({item.key for item in SMART_DOWNLOADER_MENU_OPTIONS}))
    check("smart_downloader_enter_mode_is_due_only", (False, False), (parse_daily_update_mode("").force_refresh_current_target, parse_daily_update_mode("").return_to_menu))
    check("smart_downloader_r_mode_is_force_refresh", (True, False), (parse_daily_update_mode("R").force_refresh_current_target, parse_daily_update_mode("R").return_to_menu))
    check("smart_downloader_zero_mode_returns_to_menu", (False, True), (parse_daily_update_mode("0").force_refresh_current_target, parse_daily_update_mode("0").return_to_menu))
    menu_output = []
    prompted_selection = prompt_daily_update_mode(input_fn=lambda _prompt: "r", output_fn=menu_output.append)
    check("smart_downloader_daily_prompt_uses_lightweight_menu_contract", (True, False), (prompted_selection.force_refresh_current_target, prompted_selection.return_to_menu))
    check("smart_downloader_daily_prompt_exposes_enter_r_zero_contract", True, any("[Enter]" in line for line in menu_output) and any("[R]" in line for line in menu_output) and any("[0]" in line for line in menu_output))
    check("smart_downloader_runtime_consumes_lightweight_daily_prompt_contract", True, "selection = prompt_daily_update_mode()" in downloader_source and "force_refresh = bool(selection.force_refresh_current_target)" in downloader_source)
    check("smart_downloader_runtime_passes_force_refresh_contract", True, "force_refresh_current_target=force_refresh" in downloader_source)
    check("smart_downloader_option1_passes_progress_and_quota_observers", True, "progress_fn=_progress" in downloader_source and "quota_wait_fn=_quota_wait" in downloader_source)
    check("smart_downloader_top_menu_is_declarative_contract_driven", True, "SMART_DOWNLOADER_MENU_OPTIONS" in downloader_source and "parse_smart_downloader_menu_choice" in downloader_source and "expected_actions" in downloader_source)
    check("smart_downloader_daily_progress_displays_request_date_scope", True, "request_scope" in daily_console_source and "date=STATIC" in daily_console_source and "date={start_date}~{end_date}" in daily_console_source)
    check("smart_downloader_daily_summary_separates_exact_request_types", True, "Exact-date total" in downloader_source and "Data-id exact" in downloader_source and "Unique exact dates" in downloader_source)
    check("smart_downloader_does_not_render_false_stockinfo_match_diff_completeness", False, "Instrument reference    : " in downloader_source or "REFERENCE_DIFF" in downloader_source)
    check("smart_downloader_labels_instrument_completeness_unverified_without_authoritative_universe", True, "Instrument completeness" in downloader_source and "authoritative dataset-specific expected universe" in downloader_source)
    integrity_source = (project_root / "services" / "downloader" / "market_data_integrity_audit.py").read_text(encoding="utf-8")
    check("smart_downloader_displays_execution_pool_funnel", True, all(token in downloader_source for token in ("Trading execution pool", "PIT market members", "Final execution pool")))
    check("smart_downloader_does_not_report_missing_stockinfo_as_zero_broad_reference", True, "StockInfo in fresh batch" in downloader_source and "NOT_IN_BATCH" in downloader_source)
    check("smart_downloader_displays_execution_pool_at_common_ready_horizon", True, "Trading safe horizon" in downloader_source and "safe_date = min(target_date, str(horizon.training_through_date))" in downloader_source)
    check("smart_downloader_labels_target_freshness_without_claiming_archive_completeness", True, "Target freshness READY" in downloader_source and "Archive datasets READY" not in downloader_source)
    check("smart_downloader_pending_table_labels_provider_attempt_as_last_check", True, "最後檢查時間" in downloader_source and 'row.get("last_attempt_at")' in downloader_source)
    check("smart_downloader_labels_market_date_target_advance_without_claiming_completed_day", True, "V2 target 推進" in downloader_source and "新 completed day" not in downloader_source)
    check("smart_downloader_displays_dynamic_request_window_policy_source", True, "Window start policy" in downloader_source and "request_date_start_sources" in auto_update_source and '"request_mode"' in v2_sync_source)
    check("smart_downloader_uses_shared_console_color_contract", True, "console_color_enabled" in downloader_source and "C_GREEN" in downloader_source and "C_YELLOW" in downloader_source and "C_RED" in downloader_source)
    check("canonical_consumer_market_date_is_capped_by_common_ready_horizon", True, "return min(target_date, ready_through)" in update_source)
    check("smart_downloader_exposes_local_only_full_database_integrity_audit", True, "Full Database Integrity Audit" in downloader_menu_source and "run_market_data_v2_full_integrity_audit" in downloader_source)
    check("full_integrity_audit_does_not_claim_absolute_instrument_completeness", True, '"absolute_instrument_completeness": "UNVERIFIED"' in integrity_source and "no_authoritative_dataset_specific_expected_universe" in integrity_source)
    check("full_integrity_audit_adds_date_semantic_and_natural_key_layers", True, all(token in integrity_source for token in ("semantic_integrity", "evaluate_date_semantics", "_natural_key_issue_counts")))
    check("full_integrity_audit_has_no_provider_client_dependency", False, "FinMindHttpClient" in integrity_source or "request_finmind" in integrity_source)
    check("v2_auto_updater_does_not_import_legacy_trading_update_owner", False, "services.trading.market_data_update" in auto_update_source)
    check("v2_auto_updater_does_not_read_legacy_trading_snapshot_for_target", False, "load_trading_market_data_snapshot" in auto_update_source)
    check("v2_auto_updater_resolves_target_from_provider_and_v2_operational_state", True, "resolve_trading_market_data_update_target_date as _resolve_target_date" in auto_update_source and "find_latest_ready_provider_snapshot" in state_source and "load_market_date_discovery_state" in state_source)
    check("v2_failure_state_remains_owned_by_v2_sync_path", True, "publish_trading_market_data_v2_state(" in v2_sync_source and '"last_error": error' in v2_sync_source)
    check("workbench_exposes_v2_archive_status", True, "V2 Archive" in data_ops_panel_source)
    data_ops_refresh_body = data_ops_panel_source.split("def refresh_local_status", 1)[1].split("def ", 1)[0]
    check("workbench_data_ops_render_never_reconciles_on_tk_thread", False, "reconcile_trading_v2_consumer_state_from_local_evidence" in data_ops_refresh_body)
    check("workbench_data_ops_read_model_never_runs_on_tk_refresh_body", False, "build_market_data_ops_read_model" in data_ops_refresh_body)
    check("workbench_data_ops_read_model_uses_background_status_worker", True, 'target=self._refresh_local_status_worker' in data_ops_panel_source and 'self._status_refresh_results.put' in data_ops_panel_source)
    check("workbench_data_ops_local_reconcile_uses_background_action_thread", True, 'def _start_initial_reconcile' in data_ops_panel_source and 'self._start_action("reconcile")' in data_ops_panel_source and 'if action == "reconcile"' in data_ops_panel_source and 'command=lambda: self._start_action("reconcile")' in data_ops_panel_source)
    check("workbench_data_ops_busy_result_is_warning_not_success", True, 'canonical_status == "BUSY"' in data_ops_panel_source and "本次未執行更新" in data_ops_panel_source)
    check(
        "workbench_dataset_table_labels_provider_attempt_as_last_check",
        True,
        "Last Check" in data_ops_panel_source
        and 'row.get("last_attempt_at")' in data_ops_panel_source
        and "Last Success" not in data_ops_panel_source,
    )
    check("scanner_snapshot_exposes_sidecar_without_replacing_market_ready", True, "market_data_v2_archive_status" in scanner_source and '"market_data_ready": market_ready' in scanner_source)
    check("scanner_runtime_uses_canonical_trading_data_readiness_gate", True, "assert_trading_data_readiness" in scanner_source and "build_trading_data_readiness_for_consumer_evidence" in scanner_source)
    check("operations_status_uses_strategy_data_readiness_not_aggregate_v2_synced", True, "trading_data_ready" in operations_source and "overall_v2_ready" not in operations_source)
    check("data_ops_reads_canonical_trading_data_readiness_without_provider_call", True, "build_trading_data_readiness" in data_ops_source and '"provider_calls": 0' in data_ops_source)
    check("readiness_gate_requires_schema_and_coverage_for_v2_dependencies", True, "schema_status" in readiness_source and "coverage_status" in readiness_source and "VALIDATION_STATUS_NOT_EVALUATED" not in readiness_source)

    from services.workbench_ui.data_ops_panel import _last_v2_ready_detail
    check(
        "v2_last_ready_uses_pinned_historical_dataset_count",
        "last 38/38 READY",
        _last_v2_ready_detail({
            "v2_latest_sync_target_date": "2026-10-01",
            "v2_latest_sync_dataset_count": 38,
            "dataset_count": 51,
            "ready_count": 12,
        }),
    )
    check(
        "v2_last_ready_legacy_record_does_not_invent_dataset_count",
        "last READY (count unavailable)",
        _last_v2_ready_detail({"v2_latest_sync_target_date": "2026-09-01", "dataset_count": 51}),
    )
    check(
        "v2_last_ready_absent_target_is_not_falsely_ready",
        "no historical READY target",
        _last_v2_ready_detail({"dataset_count": 51, "ready_count": 51}),
    )
    from .checks import raises_expected
    check(
        "v2_last_ready_rejects_nonpositive_historical_count",
        True,
        raises_expected(ValueError, lambda: _last_v2_ready_detail({
            "v2_latest_sync_target_date": "2026-09-01", "v2_latest_sync_dataset_count": 0,
        })),
    )

    summary.update({
        "checks": len(results),
        "trading_request_count": manifest_a.total_requests,
        "freshness_contract_count": freshness_stats["contract_count"],
        "verified_schedule_count": freshness_stats["verified_schedule_count"],
        "fallback_schedule_count": freshness_stats["fallback_schedule_count"],
    })
    return results, summary


def validate_market_data_v2_research_candidate_contract_case(_base_params):
    """Round-9 Research V2 stays pinned, PIT-audited and explicitly NOT_READY."""

    from datetime import date, datetime, timedelta, timezone
    from pathlib import Path
    import sqlite3
    from tempfile import TemporaryDirectory

    from config.market_data import ACTIVE_RESEARCH_DATA_GENERATION, RESEARCH_DATA_GENERATION_V1, RESEARCH_REQUIRED_CUTOFF
    from core.file_integrity import atomic_write_json, canonical_json_sha256, compute_file_sha256, load_json_strict
    from core.market_data_bootstrap_requests import BootstrapHttpRequest, BootstrapRequestManifest, build_registry_fingerprint
    from core.market_data_dataset_registry import (
        BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE,
        BOOTSTRAP_SINGLE_FULL_RANGE,
        BOOTSTRAP_SINGLE_NO_DATES,
        get_market_dataset_specs,
    )
    from core.market_data_provider_snapshot import ProviderArtifactEvidence, build_provider_snapshot_payload
    from core.market_data_research_storage_contract import (
        resolve_research_v2_candidate_manifest_path,
        resolve_research_v2_daily_universe_path,
    )
    from core.market_data_research_v2 import (
        RESEARCH_V2_CANDIDATE_STATUS_NOT_READY,
        RESEARCH_V2_DATASET_STATUS_CURRENT_VINTAGE_BLOCKED,
        validate_research_v2_candidate_contract,
    )
    from core.market_data_storage_contract import (
        resolve_market_data_provider_snapshot_path,
        resolve_market_data_request_parquet_path,
        resolve_market_data_daily_pit_universe_path,
    )
    from core.market_data_pit_universe import build_daily_pit_market_universe
    from services.downloader.market_data_ledger import MarketDataJobLedger
    from services.research.market_data_v2 import (
        ResearchV2ProviderView,
        build_research_v2_candidate,
        load_research_v2_candidate,
    )
    from services.market_data.provider_snapshot_repository import load_ready_provider_snapshot_archive

    case_id = "MARKET_DATA_V2_RESEARCH_CANDIDATE"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)
    stats = validate_research_v2_candidate_contract()
    check("research_v2_registry_assesses_all_51_datasets", 51, stats["dataset_count"])
    check("research_v2_exact_candidate_count_is_registry_driven", 4, stats["exact_candidate_count"])
    check("research_v2_review_required_datasets_remain_unpromoted", 46, stats["review_required_count"])
    check("research_v2_current_vintage_adjusted_price_is_blocked", 1, stats["current_vintage_blocked_count"])

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        research_cutoff_date = date.fromisoformat(RESEARCH_REQUIRED_CUTOFF)
        before_cutoff = (research_cutoff_date - timedelta(days=1)).isoformat()
        research_cutoff = research_cutoff_date.isoformat()
        after_cutoff = (research_cutoff_date + timedelta(days=1)).isoformat()
        provider_as_of = (research_cutoff_date + timedelta(days=190)).isoformat()
        primitive_universe = build_daily_pit_market_universe(
            pd.DataFrame({
                "date": [before_cutoff, research_cutoff],
                "stock_id": ["2330", "2330"],
            }),
            historical_instruments=("2330",),
            transition_excluded_through={"2330": before_cutoff},
            trading_dates=(before_cutoff, research_cutoff),
            provider_as_of_date=research_cutoff,
        )
        check("canonical_daily_pit_universe_primitive_requires_date_specific_market_state",
            [(research_cutoff, "2330")],
            list(primitive_universe[["date", "stock_id"]].itertuples(index=False, name=None)),
        )
        manifest_fingerprint = "7" * 64
        registry_fingerprint = build_registry_fingerprint(get_market_dataset_specs(included_only=True))
        requests = (
            BootstrapHttpRequest("TaiwanStockTradingDate", BOOTSTRAP_SINGLE_NO_DATES, None, None, None),
            BootstrapHttpRequest("TaiwanStockInfo", BOOTSTRAP_SINGLE_NO_DATES, None, None, None),
            BootstrapHttpRequest("TaiwanStockDelisting", BOOTSTRAP_SINGLE_FULL_RANGE, None, "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPrice", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPrice", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "2330", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceAdj", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPER", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceLimit", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceLimit", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "2330", "1900-01-01", provider_as_of),
        )
        manifest = BootstrapRequestManifest(
            as_of_date=provider_as_of,
            full_range_start="1900-01-01",
            registry_fingerprint=registry_fingerprint,
            manifest_fingerprint=manifest_fingerprint,
            historical_instrument_count=2,
            requests=requests,
        )
        frame_by_request = {
            requests[0].request_id: pd.DataFrame({"date": [before_cutoff, research_cutoff, after_cutoff]}),
            requests[1].request_id: pd.DataFrame([
                {"date": provider_as_of, "stock_id": "0050", "type": "twse", "industry_category": "ETF"},
                {"date": before_cutoff, "stock_id": "2330", "type": "emerging", "industry_category": "半導體業"},
                {"date": provider_as_of, "stock_id": "2330", "type": "twse", "industry_category": "半導體業"},
            ]),
            requests[2].request_id: pd.DataFrame(columns=["date", "stock_id"]),
            requests[3].request_id: pd.DataFrame({"date": [before_cutoff, research_cutoff, after_cutoff], "stock_id": ["0050"] * 3, "Trading_Volume": [1000.0, 1100.0, 1200.0]}),
            requests[4].request_id: pd.DataFrame({"date": [before_cutoff, research_cutoff, after_cutoff], "stock_id": ["2330"] * 3, "Trading_Volume": [2000.0, 2100.0, 2200.0]}),
            requests[5].request_id: pd.DataFrame({"date": [before_cutoff], "stock_id": ["0050"], "open": [99.0], "max": [101.0], "min": [98.0], "close": [100.0]}),
            requests[6].request_id: pd.DataFrame({"date": [before_cutoff, research_cutoff, after_cutoff], "stock_id": ["0050"] * 3, "PER": [20.0, 21.0, 22.0]}),
            requests[7].request_id: pd.DataFrame({"date": [before_cutoff], "stock_id": ["0050"]}),
            requests[8].request_id: pd.DataFrame({"date": [before_cutoff, research_cutoff, after_cutoff], "stock_id": ["2330"] * 3}),
        }

        provider_payload, frame_reader = _publish_ready_provider_snapshot_fixture(
            root=root,
            manifest=manifest,
            manifest_fingerprint=manifest_fingerprint,
            frame_by_request=frame_by_request,
            owner_id="synthetic",
            started_at=datetime(2026, 9, 4, tzinfo=timezone.utc),
            finalized_at="2026-09-04T00:00:00+00:00",
            missing_columns_message="synthetic frame missing columns",
        )

        archive = load_ready_provider_snapshot_archive(root)
        check("research_provider_view_reuses_neutral_ready_snapshot", provider_payload["snapshot_fingerprint"], archive.snapshot_fingerprint)
        view = ResearchV2ProviderView(project_root=root, archive=archive, frame_reader=frame_reader)
        adjusted_blocked = raises_expected(RuntimeError, lambda: next(view.iter_dataset_frames("TaiwanStockPriceAdj", columns=("date", "stock_id"))))
        check("current_vintage_adjusted_price_cannot_enter_exact_pit_audit", True, adjusted_blocked)
        adjusted_contract_audit_blocked = raises_expected(RuntimeError, lambda: next(view.iter_dataset_contract_audit_frames("TaiwanStockPriceAdj", columns=("date",))))
        check("current_vintage_adjusted_price_cannot_enter_review_contract_audit", True, adjusted_contract_audit_blocked)
        per_exact_blocked = raises_expected(RuntimeError, lambda: next(view.iter_dataset_frames("TaiwanStockPER", columns=("date",))))
        check("review_required_per_cannot_enter_exact_pit_reader", True, per_exact_blocked)
        per_audit_frame = next(view.iter_dataset_contract_audit_frames("TaiwanStockPER", columns=("date",)))
        check("review_required_per_can_enter_contract_audit_reader_only", 3, len(per_audit_frame))

        candidate = build_research_v2_candidate(
            root,
            frame_reader=frame_reader,
            now=datetime(2026, 9, 4, 8, 0, tzinfo=timezone.utc),
        )
        check("research_v2_candidate_never_promotes_itself", RESEARCH_V2_CANDIDATE_STATUS_NOT_READY, candidate["status"])
        check("research_v2_candidate_has_no_frozen_cutoff", None, candidate["frozen_cutoff"])
        check("research_v2_candidate_has_no_research_common_complete_cutoff", None, candidate["research_common_complete_cutoff"])
        check("research_v2_candidate_keeps_active_research_v1", RESEARCH_DATA_GENERATION_V1, candidate["active_research_generation"])
        check("research_v2_candidate_build_consumes_zero_provider_calls", 0, candidate["provider_calls"])
        check("research_v2_candidate_records_fixed_required_cutoff", research_cutoff, candidate["required_cutoff"])
        check("exact_candidate_ceiling_retreats_before_incomplete_required_cutoff", before_cutoff, candidate["exact_candidate_ceiling_date"])
        check("daily_universe_is_price_presence_based_market_state_guarded_and_cutoff_capped", 3, candidate["daily_universe_row_count"])
        check(
            "research_v2_candidate_records_neutral_daily_pit_universe_provenance",
            64,
            len(str(candidate.get("neutral_daily_pit_universe_identity_fingerprint") or "")),
        )
        check("research_v2_candidate_pins_market_state_guard_identity", 64, len(str(candidate.get("historical_market_state_guard_fingerprint") or "")))
        check("research_v2_transition_guard_detects_one_future_board_transition", 1, int(candidate.get("historical_market_state_transition_count") or 0))
        blockers = {str(item.get("code")) for item in candidate["blockers"]}
        check("research_v2_candidate_pins_authorized_required_dataset_scope", True, bool(candidate.get("research_scope_contract_fingerprint")) and bool(candidate.get("required_dataset_scope")))
        adjusted_scope = next(row for row in candidate["research_scope_contracts"] if row["dataset"] == "TaiwanStockPriceAdj")
        check("research_v2_candidate_keeps_raw_adjusted_price_levels_fail_closed_in_scope_contract", False, any(rule["direct_scientific_use_authorized"] for rule in adjusted_scope["field_authorizations"]))
        check("research_v2_candidate_keeps_scientific_common_complete_blocked", True, "RESEARCH_REQUIRED_SCOPE_COMMON_COMPLETE_NOT_READY" in blockers)
        check("research_v2_candidate_keeps_archive_wide_mechanical_audit_diagnostic_only", False, any(code.startswith("MECHANICAL_") for code in blockers))
        check("research_v2_candidate_blocks_incomplete_required_cutoff_exact_coverage", True, "RESEARCH_REQUIRED_CUTOFF_EXACT_COVERAGE_NOT_READY" in blockers)
        check("research_v2_candidate_preserves_configured_active_generation", ACTIVE_RESEARCH_DATA_GENERATION, candidate["active_research_generation"])

        neutral_universe_path = resolve_market_data_daily_pit_universe_path(
            root, provider_payload["snapshot_fingerprint"]
        )
        check(
            "neutral_daily_pit_universe_is_market_data_v2_derived_artifact",
            True,
            neutral_universe_path.is_file()
            and "data/market_data_v2/derived/daily_pit_market_universe" in neutral_universe_path.as_posix(),
        )
        neutral_conn = sqlite3.connect(neutral_universe_path)
        try:
            neutral_universe_rows = int(neutral_conn.execute("SELECT COUNT(*) FROM daily_universe").fetchone()[0])
            neutral_max_universe_date = neutral_conn.execute("SELECT MAX(date) FROM daily_universe").fetchone()[0]
        finally:
            neutral_conn.close()
        check("neutral_daily_pit_universe_keeps_full_provider_snapshot_horizon", 5, neutral_universe_rows)
        check("neutral_daily_pit_universe_is_not_research_cutoff_capped", after_cutoff, neutral_max_universe_date)

        universe_path = resolve_research_v2_daily_universe_path(root, provider_payload["snapshot_fingerprint"])
        manifest_path = resolve_research_v2_candidate_manifest_path(root, provider_payload["snapshot_fingerprint"])
        check("research_v2_daily_universe_is_research_domain_artifact", True, universe_path.is_file() and "data/research/market_data_v2" in universe_path.as_posix())
        check("research_v2_candidate_manifest_is_persisted", True, manifest_path.is_file())
        conn = sqlite3.connect(universe_path)
        try:
            universe_rows = int(conn.execute("SELECT COUNT(*) FROM daily_universe").fetchone()[0])
            max_universe_date = conn.execute("SELECT MAX(date) FROM daily_universe").fetchone()[0]
            pre_transition_2330_count = int(conn.execute(
                "SELECT COUNT(*) FROM daily_universe WHERE date = ? AND stock_id = ?",
                (before_cutoff, "2330"),
            ).fetchone()[0])
            post_transition_2330_count = int(conn.execute(
                "SELECT COUNT(*) FROM daily_universe WHERE date = ? AND stock_id = ?",
                (research_cutoff, "2330"),
            ).fetchone()[0])
            last_coverage = conn.execute("SELECT date, missing_price_limit_count, exact_complete FROM exact_coverage ORDER BY date DESC LIMIT 1").fetchone()
        finally:
            conn.close()
        check("research_v2_daily_universe_sqlite_preserves_only_date_eligible_membership_rows", 3, universe_rows)
        check("research_v2_daily_universe_excludes_provider_rows_after_research_cutoff", research_cutoff, max_universe_date)
        check("future_twse_transition_does_not_authorize_prior_emerging_row", 0, pre_transition_2330_count)
        check("twse_transition_allows_rows_strictly_after_final_emerging_date", 1, post_transition_2330_count)
        check("research_v2_exact_coverage_records_required_cutoff_missing_member", (research_cutoff, 1, 0), tuple(last_coverage))

        loaded = load_research_v2_candidate(root, required=True)
        check("research_v2_candidate_fingerprint_roundtrips", candidate["candidate_fingerprint"], loaded["candidate_fingerprint"])
        original_neutral_universe_bytes = neutral_universe_path.read_bytes()
        neutral_universe_path.write_bytes(original_neutral_universe_bytes + b"\n")
        neutral_tamper_blocked = False
        try:
            load_research_v2_candidate(root, required=True)
        except ValueError as exc:
            neutral_tamper_blocked = "physical hash drift" in str(exc)
        check("research_v2_candidate_rejects_neutral_daily_pit_universe_tamper", True, neutral_tamper_blocked)
        neutral_universe_path.write_bytes(original_neutral_universe_bytes)

        original_universe_bytes = universe_path.read_bytes()
        universe_path.write_bytes(original_universe_bytes + b"\n")
        tamper_blocked = False
        try:
            load_research_v2_candidate(root, required=True)
        except ValueError as exc:
            tamper_blocked = "SHA256 drift" in str(exc)
        check("research_v2_candidate_rejects_daily_universe_file_tamper", True, tamper_blocked)
        universe_path.write_bytes(original_universe_bytes)
        persisted = load_json_strict(manifest_path)
        check("research_v2_candidate_paths_are_project_relative", False, str(persisted["provider_snapshot_path"]).startswith(str(root)))

        service_source = (Path(__file__).resolve().parents[2] / "services" / "research" / "market_data_v2.py").read_text(encoding="utf-8")
        check("research_v2_builder_never_reads_trading_v2_overlay", False, "data/trading/market_data_v2" in service_source or "services.trading.market_data_v2_state" in service_source)

    summary.update(
        {
            "checks": len(results),
            "dataset_count": stats["dataset_count"],
            "exact_candidate_count": stats["exact_candidate_count"],
            "review_required_count": stats["review_required_count"],
        }
    )
    return results, summary


def validate_market_data_v2_research_pit_review_contract_case(_base_params):
    """Round-10 PIT review classification and mechanical common-tail contract."""

    from core.market_data_dataset_registry import (
        PIT_CURRENT_VINTAGE,
        PIT_EXACT_CANDIDATE,
        PIT_REVIEW_REQUIRED,
        get_market_dataset_specs,
    )
    from core.market_data_freshness_contract import (
        CADENCE_CALENDAR_DAILY,
        CADENCE_CURRENT_VINTAGE,
        CADENCE_EVENT_DRIVEN,
        CADENCE_PERIODIC,
        CADENCE_TRADING_DAILY,
        get_market_data_freshness_contracts,
    )
    from core.market_data_research_pit_contract import (
        AUDIT_MODE_CALENDAR_DAILY_DATE_PRESENCE,
        AUDIT_MODE_CURRENT_VINTAGE_BLOCKED,
        AUDIT_MODE_EVENT_INFORMATION_TIME,
        AUDIT_MODE_EXACT_CANDIDATE,
        AUDIT_MODE_PERIODIC_PUBLICATION,
        AUDIT_MODE_STATIC_CURRENT_VINTAGE,
        AUDIT_MODE_TRADING_DAILY_DATE_PRESENCE,
        DATE_AUDIT_STATUS_NO_ARTIFACTS,
        DATE_AUDIT_STATUS_READY,
        PIT_REVIEW_STATUS_CURRENT_VINTAGE_BLOCKED,
        ResearchV2DatasetDateAudit,
        build_research_v2_pit_review_contracts,
        research_v2_pit_review_contract_fingerprint,
        summarize_mechanical_common_complete_tail,
        validate_research_v2_pit_review_contracts,
    )

    case_id = "MARKET_DATA_V2_RESEARCH_PIT_REVIEW"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    specs = tuple(get_market_dataset_specs(included_only=True))
    freshness = {row.dataset: row for row in get_market_data_freshness_contracts()}
    contracts = build_research_v2_pit_review_contracts()
    contract_by_dataset = {row.dataset: row for row in contracts}
    stats = validate_research_v2_pit_review_contracts(contracts)

    check("pit_review_contract_covers_every_included_dataset", len(specs), len(contracts))
    check("pit_review_contract_dataset_identity_is_unique", len(contracts), len(contract_by_dataset))
    check("pit_review_never_auto_authorizes_model_input", 0, sum(row.scientific_input_authorized for row in contracts))
    check("pit_review_contract_fingerprint_is_deterministic", research_v2_pit_review_contract_fingerprint(contracts), research_v2_pit_review_contract_fingerprint())

    expected_modes = {}
    for spec in specs:
        cadence = freshness[spec.dataset].cadence
        if spec.pit_class == PIT_CURRENT_VINTAGE:
            expected = AUDIT_MODE_CURRENT_VINTAGE_BLOCKED
        elif spec.pit_class == PIT_EXACT_CANDIDATE:
            expected = AUDIT_MODE_EXACT_CANDIDATE
        elif spec.pit_class == PIT_REVIEW_REQUIRED and cadence == CADENCE_TRADING_DAILY:
            expected = AUDIT_MODE_TRADING_DAILY_DATE_PRESENCE
        elif spec.pit_class == PIT_REVIEW_REQUIRED and cadence == CADENCE_CALENDAR_DAILY:
            expected = AUDIT_MODE_CALENDAR_DAILY_DATE_PRESENCE
        elif spec.pit_class == PIT_REVIEW_REQUIRED and cadence == CADENCE_EVENT_DRIVEN:
            expected = AUDIT_MODE_EVENT_INFORMATION_TIME
        elif spec.pit_class == PIT_REVIEW_REQUIRED and cadence == CADENCE_PERIODIC:
            expected = AUDIT_MODE_PERIODIC_PUBLICATION
        elif spec.pit_class == PIT_REVIEW_REQUIRED and cadence == CADENCE_CURRENT_VINTAGE:
            expected = AUDIT_MODE_STATIC_CURRENT_VINTAGE
        else:
            expected = "UNEXPECTED"
        expected_modes[spec.dataset] = expected
    actual_modes = {row.dataset: row.audit_mode for row in contracts}
    check("pit_review_classification_is_registry_and_cadence_driven", expected_modes, actual_modes)

    adjusted = contract_by_dataset["TaiwanStockPriceAdj"]
    check("adjusted_price_remains_current_vintage_hard_block", PIT_REVIEW_STATUS_CURRENT_VINTAGE_BLOCKED, adjusted.review_status)
    review_daily_expected = sum(
        spec.pit_class == PIT_REVIEW_REQUIRED and freshness[spec.dataset].cadence in {CADENCE_TRADING_DAILY, CADENCE_CALENDAR_DAILY}
        for spec in specs
    )
    check("only_review_daily_classes_get_automatic_date_presence_audit", review_daily_expected, stats["automatic_date_audit_count"])

    audits = (
        ResearchV2DatasetDateAudit("A", AUDIT_MODE_TRADING_DAILY_DATE_PRESENCE, DATE_AUDIT_STATUS_READY, 3, "2026-09-01", "2026-09-03", "synthetic"),
        ResearchV2DatasetDateAudit("B", AUDIT_MODE_TRADING_DAILY_DATE_PRESENCE, DATE_AUDIT_STATUS_READY, 2, "2026-09-01", "2026-09-02", "synthetic"),
    )
    mechanical = summarize_mechanical_common_complete_tail(
        trading_dates=("2026-09-01", "2026-09-02", "2026-09-03"),
        exact_complete_dates=("2026-09-01", "2026-09-02", "2026-09-03"),
        dataset_audits=audits,
        observed_dates_by_dataset={
            "A": ("2026-09-01", "2026-09-02", "2026-09-03"),
            "B": ("2026-09-01", "2026-09-02"),
        },
        participating_datasets=("A", "B"),
    )
    check("mechanical_common_tail_retreats_to_latest_shared_date", "2026-09-02", mechanical.common_complete_ceiling_date)
    check("mechanical_common_tail_keeps_contiguous_start", "2026-09-01", mechanical.common_complete_tail_start)
    check("mechanical_common_tail_reports_two_shared_dates", 2, mechanical.common_complete_tail_date_count)
    check("mechanical_common_tail_is_complete_only_when_all_participants_audited", True, mechanical.audit_complete)

    incomplete = summarize_mechanical_common_complete_tail(
        trading_dates=("2026-09-01", "2026-09-02"),
        exact_complete_dates=("2026-09-01", "2026-09-02"),
        dataset_audits=(
            ResearchV2DatasetDateAudit("A", AUDIT_MODE_TRADING_DAILY_DATE_PRESENCE, DATE_AUDIT_STATUS_READY, 2, "2026-09-01", "2026-09-02", "synthetic"),
            ResearchV2DatasetDateAudit("B", AUDIT_MODE_TRADING_DAILY_DATE_PRESENCE, DATE_AUDIT_STATUS_NO_ARTIFACTS, 0, None, None, "synthetic"),
        ),
        observed_dates_by_dataset={"A": ("2026-09-01", "2026-09-02"), "B": ()},
        participating_datasets=("A", "B"),
    )
    check("missing_dataset_audit_clears_mechanical_ceiling", None, incomplete.common_complete_ceiling_date)
    check("missing_dataset_audit_marks_mechanical_audit_incomplete", False, incomplete.audit_complete)

    import sqlite3
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import pandas as pd
    from services.research.market_data_v2 import _build_review_date_audits, _init_universe_db

    class _SyntheticArchive:
        as_of_date = "2026-09-03"

    class _SyntheticReviewView:
        archive = _SyntheticArchive()

        @staticmethod
        def dataset_artifacts(_dataset):
            return (object(),)

        @staticmethod
        def iter_dataset_contract_audit_frames(_dataset, *, columns=None):
            del columns
            yield pd.DataFrame({"date": ["2026-09-01", "2026-09-02", "2026-09-03"]})

    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "review.sqlite3"
        conn = sqlite3.connect(db_path)
        try:
            _init_universe_db(conn)
            for date_value in ("2026-09-01", "2026-09-02", "2026-09-03"):
                conn.execute("INSERT INTO trading_dates(date) VALUES (?)", (date_value,))
                conn.execute(
                    "INSERT INTO exact_coverage(date, universe_count, price_limit_count, missing_price_limit_count, extra_price_limit_count, exact_complete) VALUES (?, ?, ?, ?, ?, ?)",
                    (date_value, 1, 1, 0, 0, 1),
                )
            service_audits, service_summary = _build_review_date_audits(
                conn,
                _SyntheticReviewView(),
                trading_dates={"2026-09-01", "2026-09-02", "2026-09-03"},
                research_cutoff="2026-09-03",
            )
            persisted_audits = int(conn.execute("SELECT COUNT(*) FROM dataset_date_audit").fetchone()[0])
            persisted_common_dates = int(conn.execute("SELECT COUNT(*) FROM mechanical_common_complete").fetchone()[0])
        finally:
            conn.close()
    check("service_persists_one_review_audit_row_per_dataset", len(contracts), persisted_audits)
    check("service_success_path_audits_all_contract_rows", len(contracts), len(service_audits))
    check("service_success_path_establishes_mechanical_ceiling", "2026-09-03", service_summary.common_complete_ceiling_date)
    check("service_success_path_persists_common_complete_dates", 3, persisted_common_dates)

    summary.update({
        "checks": len(results),
        "dataset_count": stats["dataset_count"],
        "automatic_date_audit_count": stats["automatic_date_audit_count"],
        "mode_counts": stats["mode_counts"],
    })
    return results, summary


def validate_market_data_v2_research_required_cutoff_isolation_contract_case(_base_params):
    """Round-11 pins Research V2 scientific evidence to the fixed Research horizon."""

    import sqlite3
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import pandas as pd

    from config.market_data import RESEARCH_DATA_GENERATION_V1, RESEARCH_DATA_GENERATION_V2, RESEARCH_REQUIRED_CUTOFF
    from core.market_data_contract import get_research_data_generation
    from core.market_data_research_v2 import (
        RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS,
        RESEARCH_V2_CANDIDATE_SCHEMA_VERSION,
        validate_research_v2_required_cutoff,
    )
    from services.research.market_data_v2 import _build_review_date_audits, _init_universe_db

    case_id = "MARKET_DATA_V2_RESEARCH_REQUIRED_CUTOFF_ISOLATION"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    v1 = get_research_data_generation(RESEARCH_DATA_GENERATION_V1)
    v2 = get_research_data_generation(RESEARCH_DATA_GENERATION_V2)
    check("research_v1_cutoff_uses_required_cutoff_ssot", RESEARCH_REQUIRED_CUTOFF, v1.cutoff)
    check("research_v1_required_cutoff_uses_ssot", RESEARCH_REQUIRED_CUTOFF, v1.required_cutoff)
    check("research_v2_required_cutoff_uses_same_ssot", RESEARCH_REQUIRED_CUTOFF, v2.required_cutoff)
    check("research_v2_remains_unfrozen_before_promotion", None, v2.cutoff)
    check("research_v2_candidate_schema_still_carries_cutoff_identity", True, RESEARCH_V2_CANDIDATE_SCHEMA_VERSION >= 3)
    check("required_cutoff_participates_in_candidate_identity", True, "required_cutoff" in RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS)
    check("provider_snapshot_may_extend_beyond_research_horizon",
        "2030-01-15",
        validate_research_v2_required_cutoff(provider_as_of_date="2030-02-01", required_cutoff="2030-01-15"),
    )
    provider_too_early_blocked = raises_expected(ValueError, lambda: validate_research_v2_required_cutoff(provider_as_of_date="2030-01-14", required_cutoff="2030-01-15"))
    check("provider_snapshot_before_required_cutoff_fails_closed", True, provider_too_early_blocked)

    class _SyntheticArchive:
        as_of_date = "2030-02-01"

    class _SyntheticReviewView:
        archive = _SyntheticArchive()

        @staticmethod
        def dataset_artifacts(_dataset):
            return (object(),)

        @staticmethod
        def iter_dataset_contract_audit_frames(_dataset, *, columns=None):
            del columns
            yield pd.DataFrame({"date": ["2030-01-15", "2030-01-16"]})

    with TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "round11_cutoff.sqlite3"
        conn = sqlite3.connect(db_path)
        try:
            _init_universe_db(conn)
            conn.execute("INSERT INTO trading_dates(date) VALUES (?)", ("2030-01-15",))
            conn.execute(
                "INSERT INTO exact_coverage(date, universe_count, price_limit_count, missing_price_limit_count, extra_price_limit_count, exact_complete) VALUES (?, ?, ?, ?, ?, ?)",
                ("2030-01-15", 1, 1, 0, 0, 1),
            )
            audits, mechanical = _build_review_date_audits(
                conn,
                _SyntheticReviewView(),
                trading_dates={"2030-01-15"},
                research_cutoff="2030-01-15",
            )
            max_presence_date = conn.execute("SELECT MAX(date) FROM dataset_date_presence").fetchone()[0]
        finally:
            conn.close()
    check("review_date_presence_excludes_provider_rows_after_research_cutoff", "2030-01-15", max_presence_date)
    check("mechanical_common_complete_cannot_extend_past_research_cutoff", "2030-01-15", mechanical.common_complete_ceiling_date)
    check("round11_review_audit_still_covers_full_registry", 51, len(audits))

    summary.update({"checks": len(results), "required_cutoff": v2.required_cutoff})
    return results, summary



def validate_market_data_v2_research_non_daily_pit_legality_contract_case(_base_params):
    """Round-12 closes non-daily information-time/revision legality without authorizing model inputs."""

    from core.market_data_freshness_contract import (
        CADENCE_CURRENT_VINTAGE,
        CADENCE_EVENT_DRIVEN,
        CADENCE_PERIODIC,
    )
    from core.market_data_research_pit_contract import (
        AUDIT_MODE_CURRENT_VINTAGE_BLOCKED,
        PIT_LEGALITY_STATUS_CURRENT_VINTAGE_BLOCKED,
        PIT_LEGALITY_STATUS_EVENT_ANCHOR_READY,
        PIT_LEGALITY_STATUS_HISTORICAL_VINTAGE_BLOCKED,
        RESEARCH_PIT_REVIEW_SCHEMA_VERSION,
        build_research_v2_pit_review_contracts,
        research_v2_pit_review_contract_fingerprint,
        validate_research_v2_pit_review_contracts,
    )
    from core.market_data_research_v2 import (
        RESEARCH_V2_CANDIDATE_SCHEMA_VERSION,
        RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS,
    )
    from core.market_data_research_scope import (
        SCOPE_STATUS_OPTIONAL_NOT_SELECTED,
        build_research_v2_dataset_scope_contracts,
    )

    case_id = "MARKET_DATA_V2_RESEARCH_NON_DAILY_PIT_LEGALITY"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    contracts = build_research_v2_pit_review_contracts()
    by_dataset = {row.dataset: row for row in contracts}
    stats = validate_research_v2_pit_review_contracts(contracts)
    non_daily = [
        row for row in contracts
        if row.audit_mode in {
            "event_information_time_review",
            "periodic_publication_revision_review",
            "static_current_vintage_review",
        }
    ]
    events = [row for row in non_daily if row.cadence == CADENCE_EVENT_DRIVEN]
    blocked_vintage = [
        row for row in non_daily if row.cadence in {CADENCE_PERIODIC, CADENCE_CURRENT_VINTAGE}
    ]

    check("round12_pit_contract_schema_is_versioned", True, RESEARCH_PIT_REVIEW_SCHEMA_VERSION >= 2)
    check("round12_non_daily_policy_covers_registry_derived_review_datasets", len(non_daily), stats["non_daily_policy_count"])
    check("round12_event_information_time_anchor_count_is_registry_driven", len(events), stats["event_information_time_anchor_ready_count"])
    check("round12_periodic_static_historical_vintage_block_count_is_registry_driven", len(blocked_vintage), stats["historical_publication_vintage_blocked_count"])
    check("event_contracts_are_anchor_ready_not_model_authorized", True, bool(events) and all(row.pit_legality_status == PIT_LEGALITY_STATUS_EVENT_ANCHOR_READY and row.information_time_anchor_ready and row.field_scope_required and not row.scientific_input_authorized for row in events))
    check("periodic_static_contracts_fail_closed_without_historical_vintage", True, bool(blocked_vintage) and all(row.pit_legality_status == PIT_LEGALITY_STATUS_HISTORICAL_VINTAGE_BLOCKED and not row.information_time_anchor_ready and row.field_scope_required and not row.scientific_input_authorized for row in blocked_vintage))

    dividend = by_dataset["TaiwanStockDividend"]
    check("dividend_uses_intrinsic_announcement_timestamp_anchor", ("AnnouncementDate", "AnnouncementTime"), dividend.information_time_columns)
    check("dividend_disallows_same_day_assumption", "next_taiwan_trading_session_after_announcement_timestamp", dividend.information_time_rule)
    disposition = by_dataset["TaiwanStockDispositionSecuritiesPeriod"]
    check("disposition_uses_documented_announcement_date_anchor", ("date",), disposition.information_time_columns)
    check("disposition_missing_intraday_time_uses_next_session", "next_taiwan_trading_session_after_announcement_date", disposition.information_time_rule)

    month_revenue = by_dataset["TaiwanStockMonthRevenue"]
    check("month_revenue_historical_create_time_gap_stays_blocked", PIT_LEGALITY_STATUS_HISTORICAL_VINTAGE_BLOCKED, month_revenue.pit_legality_status)
    check("month_revenue_evidence_records_provider_schema_transition", True, "2026-04-21" in month_revenue.evidence_source)
    static_rows = [row for row in non_daily if row.cadence == CADENCE_CURRENT_VINTAGE]
    check("all_registry_static_current_vintage_review_datasets_fail_closed", True, bool(static_rows) and all(row.pit_legality_status == PIT_LEGALITY_STATUS_HISTORICAL_VINTAGE_BLOCKED for row in static_rows))

    adjusted = by_dataset["TaiwanStockPriceAdj"]
    check("adjusted_price_retains_separate_current_vintage_hard_block", PIT_LEGALITY_STATUS_CURRENT_VINTAGE_BLOCKED, adjusted.pit_legality_status)
    check("round12_never_auto_authorizes_any_model_input", 0, sum(row.scientific_input_authorized for row in contracts))
    check("round14_demotes_archive_wide_pit_matrix_from_foundation_identity", True, RESEARCH_V2_CANDIDATE_SCHEMA_VERSION >= 6 and "pit_review_contract_fingerprint" not in RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS and "research_scope_contract_fingerprint" in RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS)
    check("pit_contract_fingerprint_is_deterministic_after_legality_extension", research_v2_pit_review_contract_fingerprint(contracts), research_v2_pit_review_contract_fingerprint())

    scope_rows = build_research_v2_dataset_scope_contracts()
    scope_by_dataset = {row.dataset: row for row in scope_rows}
    optional_events = [row for row in events if not scope_by_dataset[row.dataset].required_for_generation]
    optional_blocked = [row for row in blocked_vintage if not scope_by_dataset[row.dataset].required_for_generation]
    check("round12_event_anchor_evidence_remains_available_after_scope_selection", len(events), stats["event_information_time_anchor_ready_count"])
    check("round12_historical_vintage_blocks_remain_preserved_after_scope_selection", len(blocked_vintage), stats["historical_publication_vintage_blocked_count"])
    check("round14_optional_non_daily_review_datasets_are_not_auto_selected", True, all(scope_by_dataset[row.dataset].scope_status == SCOPE_STATUS_OPTIONAL_NOT_SELECTED for row in optional_events + optional_blocked))

    summary.update({
        "checks": len(results),
        "non_daily_policy_count": stats["non_daily_policy_count"],
        "event_anchor_ready_count": stats["event_information_time_anchor_ready_count"],
        "historical_vintage_blocked_count": stats["historical_publication_vintage_blocked_count"],
    })
    return results, summary



def validate_market_data_v2_research_scope_field_authorization_contract_case(_base_params):
    """Round-14 freezes the narrow foundation scope and fail-closed field authorization."""

    from core.market_data_adjusted_price_invariance import (
        PRICE_REPRESENTATION_STATUS_BLOCKED,
        PRICE_REPRESENTATION_STATUS_DEFERRED,
        PRICE_REPRESENTATION_STATUS_INVARIANT,
        PROVIDER_PRICE_FIELDS,
        PROVIDER_VOLUME_FIELD,
        get_adjusted_price_representation_contract,
    )
    from core.market_data_dataset_registry import get_market_dataset_specs
    from core.market_data_research_pit_contract import validate_research_v2_pit_review_contracts
    from core.market_data_research_scope import (
        FIELD_USE_DIRECT_INPUT,
        FIELD_USE_TRANSFORM_SOURCE_ONLY,
        RESEARCH_V2_ADJUSTED_PRICE_DATASET,
        RESEARCH_V2_COMMON_COMPLETE_DATASETS,
        RESEARCH_V2_RAW_VOLUME_DATASET,
        RESEARCH_V2_REQUIRED_DATASETS,
        RESEARCH_V2_SCOPE_SCHEMA_VERSION,
        SCOPE_STATUS_OPTIONAL_NOT_SELECTED,
        build_research_v2_dataset_scope_contracts,
        research_v2_dataset_scope_contract_fingerprint,
        research_v2_dataset_scope_contract_payloads,
        validate_research_v2_dataset_scope_contracts,
    )
    from core.market_data_research_v2 import (
        RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS,
        RESEARCH_V2_CANDIDATE_SCHEMA_VERSION,
    )
    from services.research.market_data_v2 import _build_candidate_blockers

    case_id = "MARKET_DATA_V2_RESEARCH_SCOPE_FIELD_AUTHORIZATION"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    rows = build_research_v2_dataset_scope_contracts()
    stats = validate_research_v2_dataset_scope_contracts(rows)
    by_dataset = {row.dataset: row for row in rows}
    registry_count = len(tuple(get_market_dataset_specs(included_only=True)))
    check("round14_scope_contract_is_versioned", True, RESEARCH_V2_SCOPE_SCHEMA_VERSION >= 1)
    check("scope_covers_current_included_registry", registry_count, stats["dataset_count"])
    check("required_dataset_scope_is_explicit", set(RESEARCH_V2_REQUIRED_DATASETS), {row.dataset for row in rows if row.required_for_generation})
    check("optional_count_is_registry_driven", registry_count - len(RESEARCH_V2_REQUIRED_DATASETS), stats["optional_not_selected_count"])
    check("common_complete_scope_is_explicit", set(RESEARCH_V2_COMMON_COMPLETE_DATASETS), {row.dataset for row in rows if row.contributes_to_common_complete})
    check("delisting_event_is_not_daily_common_complete_denominator", False, by_dataset["TaiwanStockDelisting"].contributes_to_common_complete)
    check("required_scope_authorization_is_complete", True, stats["required_scope_authorization_complete"])
    check("scope_fingerprint_is_deterministic", research_v2_dataset_scope_contract_fingerprint(rows), research_v2_dataset_scope_contract_fingerprint())
    from dataclasses import replace
    optional_index = next(index for index, row in enumerate(rows) if not row.required_for_generation)
    optional_mutated = list(rows)
    optional_mutated[optional_index] = replace(optional_mutated[optional_index], pit_contract_status="SYNTHETIC_OPTIONAL_DIAGNOSTIC_CHANGE")
    check("optional_pit_diagnostic_does_not_pollute_foundation_fingerprint", research_v2_dataset_scope_contract_fingerprint(rows), research_v2_dataset_scope_contract_fingerprint(optional_mutated))
    check("scope_payload_normalizes_tuple_fields_to_json_lists", True, isinstance(research_v2_dataset_scope_contract_payloads(rows)[0]["evidence_fields"], list))

    raw = by_dataset[RESEARCH_V2_RAW_VOLUME_DATASET]
    raw_direct = [rule for rule in raw.field_authorizations if rule.direct_scientific_use_authorized]
    raw_direct_fields = {field for rule in raw_direct for field in rule.fields}
    check("raw_daily_price_authorizes_only_share_volume_directly", {PROVIDER_VOLUME_FIELD}, raw_direct_fields)
    check("raw_daily_volume_has_next_session_availability", "next_taiwan_trading_session_after_market_date", raw_direct[0].availability_rule)
    check("raw_ohlc_remains_prohibited_as_model_price_input", set(), set(PROVIDER_PRICE_FIELDS).intersection(raw_direct_fields))
    check("raw_volume_rule_is_direct_input", FIELD_USE_DIRECT_INPUT, raw_direct[0].use_mode)

    adjusted = by_dataset[RESEARCH_V2_ADJUSTED_PRICE_DATASET]
    adjusted_rules = list(adjusted.field_authorizations)
    adjusted_direct_fields = {field for rule in adjusted_rules if rule.direct_scientific_use_authorized for field in rule.fields}
    adjusted_transform_fields = {field for rule in adjusted_rules if rule.use_mode == FIELD_USE_TRANSFORM_SOURCE_ONLY for field in rule.fields}
    representation = get_adjusted_price_representation_contract()
    invariant_ids = {rule.representation_id for rule in representation.rules if rule.status == PRICE_REPRESENTATION_STATUS_INVARIANT}
    blocked_ids = {rule.representation_id for rule in representation.rules if rule.status == PRICE_REPRESENTATION_STATUS_BLOCKED}
    deferred_ids = {rule.representation_id for rule in representation.rules if rule.status == PRICE_REPRESENTATION_STATUS_DEFERRED}
    check("adjusted_price_ohlc_are_transform_source_only", set(PROVIDER_PRICE_FIELDS), adjusted_transform_fields)
    check("adjusted_price_has_no_direct_raw_fields", set(), adjusted_direct_fields)
    check("adjusted_price_volume_is_not_authorized", False, any(PROVIDER_VOLUME_FIELD in rule.fields for rule in adjusted_rules))
    check("adjusted_price_authorizes_exact_round13_invariant_representation_set", invariant_ids, set(adjusted.authorized_representation_ids))
    check("blocked_absolute_representation_is_not_authorized", set(), blocked_ids.intersection(adjusted.authorized_representation_ids))
    check("deferred_adjusted_volume_representation_is_not_authorized", set(), deferred_ids.intersection(adjusted.authorized_representation_ids))

    optional_dividend = by_dataset["TaiwanStockDividend"]
    optional_revenue = by_dataset["TaiwanStockMonthRevenue"]
    check("event_archive_dataset_is_optional_until_experiment_selects_it", SCOPE_STATUS_OPTIONAL_NOT_SELECTED, optional_dividend.scope_status)
    check("periodic_archive_dataset_is_optional_until_experiment_selects_it", SCOPE_STATUS_OPTIONAL_NOT_SELECTED, optional_revenue.scope_status)
    check("optional_datasets_receive_no_implicit_fields", True, not optional_dividend.evidence_fields and not optional_dividend.field_authorizations and not optional_revenue.evidence_fields and not optional_revenue.field_authorizations)

    check("candidate_schema_pins_scope_contract", True, RESEARCH_V2_CANDIDATE_SCHEMA_VERSION >= 6 and "research_scope_contract_fingerprint" in RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS)
    check("candidate_schema_pins_required_dataset_list", True, "required_dataset_scope" in RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS)
    pit_stats = validate_research_v2_pit_review_contracts()
    blockers = _build_candidate_blockers(
        {"latest_exact_complete_date": "2030-01-15"},
        required_cutoff="2030-01-15",
        scope_stats=stats,
    )
    blocker_codes = {str(row.get("code")) for row in blockers}
    check("archive_wide_pit_review_no_longer_blocks_unselected_datasets", False, "DATASET_SPECIFIC_PIT_REVIEW_REQUIRED" in blocker_codes)
    check("archive_wide_mechanical_diagnostic_no_longer_blocks_foundation", False, any(code.startswith("MECHANICAL_") for code in blocker_codes))
    check("scope_authorization_blocker_is_cleared", False, "REQUIRED_SCOPE_AUTHORIZATION_INCOMPLETE" in blocker_codes)
    check("round15_common_complete_gate_remains", True, "RESEARCH_COMMON_COMPLETE_NOT_AUTHORIZED" in blocker_codes)

    summary.update({
        "checks": len(results),
        "required_dataset_count": stats["required_dataset_count"],
        "optional_not_selected_count": stats["optional_not_selected_count"],
        "contract_fingerprint": stats["contract_fingerprint"],
    })
    return results, summary


def validate_market_data_v2_research_required_common_complete_freeze_contract_case(_base_params):
    """Round-15 proves field-aware required-scope completeness and immutable freeze-candidate semantics."""

    from datetime import date, datetime, timedelta, timezone
    from pathlib import Path
    import sqlite3
    from tempfile import TemporaryDirectory

    from config.market_data import (
        ACTIVE_RESEARCH_DATA_GENERATION,
        RESEARCH_DATA_GENERATION_V1,
        RESEARCH_DATA_GENERATION_V2,
        RESEARCH_REQUIRED_CUTOFF,
    )
    from core.file_integrity import atomic_write_json, canonical_json_sha256, compute_file_sha256, load_json_strict
    from core.market_data_bootstrap_requests import BootstrapHttpRequest, BootstrapRequestManifest, build_registry_fingerprint
    from core.market_data_contract import RESEARCH_STATUS_AUTHORIZED_NOT_READY, get_research_data_generation
    from core.market_data_dataset_registry import (
        BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE,
        BOOTSTRAP_SINGLE_FULL_RANGE,
        BOOTSTRAP_SINGLE_NO_DATES,
        get_market_dataset_specs,
    )
    from core.market_data_provider_snapshot import ProviderArtifactEvidence, build_provider_snapshot_payload
    from core.market_data_research_freeze import (
        RESEARCH_V2_FREEZE_CANDIDATE_STATUS_READY,
        RESEARCH_V2_REQUIRED_COMMON_COMPLETE_SCHEMA_VERSION,
        build_research_v2_required_common_complete,
    )
    from core.market_data_research_scope import (
        RESEARCH_V2_COMMON_COMPLETE_DATASETS,
        RESEARCH_V2_REQUIRED_DATASETS,
        validate_research_v2_dataset_scope_contracts,
    )
    from core.market_data_research_storage_contract import (
        resolve_research_v2_candidate_manifest_path,
        resolve_research_v2_daily_universe_path,
        resolve_research_v2_freeze_candidate_manifest_path,
        resolve_research_v2_frozen_daily_universe_path,
        resolve_research_v2_frozen_source_candidate_manifest_path,
    )
    from core.market_data_storage_contract import (
        resolve_market_data_provider_snapshot_path,
        resolve_market_data_request_parquet_path,
    )
    from services.downloader.market_data_ledger import MarketDataJobLedger
    from services.research.market_data_v2 import (
        ResearchV2ProviderView,
        build_research_v2_candidate,
        build_research_v2_freeze_candidate,
        load_research_v2_candidate,
        load_research_v2_freeze_candidate,
    )
    from services.market_data.provider_snapshot_repository import load_ready_provider_snapshot_archive

    case_id = "MARKET_DATA_V2_RESEARCH_REQUIRED_COMMON_COMPLETE_FREEZE"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    scope_stats = validate_research_v2_dataset_scope_contracts()
    synthetic_dates = ("2030-01-13", "2030-01-14", "2030-01-15")
    complete_map = {dataset: synthetic_dates for dataset in RESEARCH_V2_COMMON_COMPLETE_DATASETS}
    common_dates, complete_summary = build_research_v2_required_common_complete(
        trading_dates=synthetic_dates,
        complete_dates_by_dataset=complete_map,
        required_cutoff="2030-01-15",
        research_scope_contract_fingerprint=str(scope_stats["contract_fingerprint"]),
    )
    check("round15_required_common_complete_contract_is_versioned", True, RESEARCH_V2_REQUIRED_COMMON_COMPLETE_SCHEMA_VERSION >= 1)
    check("required_common_complete_uses_exact_round14_participant_scope", set(RESEARCH_V2_COMMON_COMPLETE_DATASETS), set(complete_summary.participating_datasets))
    check("required_common_complete_reaches_fixed_cutoff_only_when_all_participants_complete", "2030-01-15", complete_summary.common_complete_cutoff)
    check("required_common_complete_preserves_contiguous_tail_start", "2030-01-13", complete_summary.common_complete_tail_start)
    check("required_common_complete_date_set_is_deterministic", synthetic_dates, common_dates)
    incomplete_map = dict(complete_map)
    incomplete_map["TaiwanStockPriceAdj"] = synthetic_dates[:-1]
    _incomplete_dates, incomplete_summary = build_research_v2_required_common_complete(
        trading_dates=synthetic_dates,
        complete_dates_by_dataset=incomplete_map,
        required_cutoff="2030-01-15",
        research_scope_contract_fingerprint=str(scope_stats["contract_fingerprint"]),
    )
    check("missing_adjusted_price_operand_at_cutoff_fail_closes_freeze_readiness", None, incomplete_summary.common_complete_cutoff)
    extra_optional_map = {**complete_map, "TaiwanStockDividend": synthetic_dates}
    _optional_dates, optional_summary = build_research_v2_required_common_complete(
        trading_dates=synthetic_dates,
        complete_dates_by_dataset=extra_optional_map,
        required_cutoff="2030-01-15",
        research_scope_contract_fingerprint=str(scope_stats["contract_fingerprint"]),
    )
    check("optional_archive_dates_do_not_pollute_required_common_complete_identity", complete_summary.coverage_fingerprint, optional_summary.coverage_fingerprint)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cutoff_date = date.fromisoformat(RESEARCH_REQUIRED_CUTOFF)
        d1 = (cutoff_date - timedelta(days=4)).isoformat()
        d2 = (cutoff_date - timedelta(days=3)).isoformat()
        cutoff = cutoff_date.isoformat()
        provider_as_of = (cutoff_date + timedelta(days=190)).isoformat()
        dates = [d1, d2, cutoff]
        manifest_fingerprint = "8" * 64
        registry_fingerprint = build_registry_fingerprint(get_market_dataset_specs(included_only=True))
        requests = (
            BootstrapHttpRequest("TaiwanStockTradingDate", BOOTSTRAP_SINGLE_NO_DATES, None, None, None),
            BootstrapHttpRequest("TaiwanStockDelisting", BOOTSTRAP_SINGLE_FULL_RANGE, None, "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPrice", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPrice", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "2330", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceLimit", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceLimit", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "2330", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceAdj", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceAdj", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "2330", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockInfo", BOOTSTRAP_SINGLE_NO_DATES, None, None, None),
        )
        manifest = BootstrapRequestManifest(
            as_of_date=provider_as_of,
            full_range_start="1900-01-01",
            registry_fingerprint=registry_fingerprint,
            manifest_fingerprint=manifest_fingerprint,
            historical_instrument_count=2,
            requests=requests,
        )
        frame_by_request = {
            requests[0].request_id: pd.DataFrame({"date": dates}),
            requests[1].request_id: pd.DataFrame(columns=["date", "stock_id"]),
            requests[2].request_id: pd.DataFrame({"date": dates, "stock_id": ["0050"] * 3, "Trading_Volume": [1000.0, 1100.0, 1200.0]}),
            requests[3].request_id: pd.DataFrame({"date": dates, "stock_id": ["2330"] * 3, "Trading_Volume": [2000.0, 2100.0, 2200.0]}),
            requests[4].request_id: pd.DataFrame({"date": dates, "stock_id": ["0050"] * 3}),
            requests[5].request_id: pd.DataFrame({"date": dates, "stock_id": ["2330"] * 3}),
            requests[6].request_id: pd.DataFrame({
                "date": dates,
                "stock_id": ["0050"] * 3,
                "open": [100.0, 101.0, 102.0],
                "max": [102.0, 103.0, 104.0],
                "min": [99.0, 100.0, 101.0],
                "close": [101.0, 102.0, 103.0],
            }),
            requests[7].request_id: pd.DataFrame({
                "date": dates,
                "stock_id": ["2330"] * 3,
                "open": [500.0, 501.0, 502.0],
                "max": [502.0, 503.0, 504.0],
                "min": [499.0, 500.0, 501.0],
                "close": [501.0, 502.0, 503.0],
            }),
            requests[8].request_id: pd.DataFrame([
                {"date": provider_as_of, "stock_id": "0050", "type": "twse", "industry_category": "ETF"},
                {"date": provider_as_of, "stock_id": "2330", "type": "twse", "industry_category": "半導體業"},
            ]),
        }

        legacy_dir = root / "data" / "tw_stock_data_vip"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        for stock_id, adj_index, volume_index in (("0050", 6, 2), ("2330", 7, 3)):
            adjusted = frame_by_request[requests[adj_index].request_id]
            volume = frame_by_request[requests[volume_index].request_id]["Trading_Volume"].tolist()
            pd.DataFrame({
                "Date": adjusted["date"],
                "Open": adjusted["open"],
                "High": adjusted["max"],
                "Low": adjusted["min"],
                "Close": adjusted["close"],
                "Volume": volume,
            }).to_csv(legacy_dir / f"{stock_id}.csv", index=False)

        provider_payload, frame_reader = _publish_ready_provider_snapshot_fixture(
            root=root,
            manifest=manifest,
            manifest_fingerprint=manifest_fingerprint,
            frame_by_request=frame_by_request,
            owner_id="synthetic-round15",
            started_at=datetime(2026, 9, 8, tzinfo=timezone.utc),
            finalized_at="2026-09-08T00:00:00+00:00",
            missing_columns_message="synthetic round15 frame missing columns",
        )

        archive = load_ready_provider_snapshot_archive(root)
        view = ResearchV2ProviderView(project_root=root, archive=archive, frame_reader=frame_reader)
        adjusted_scope_frame = next(view.iter_dataset_scope_frames("TaiwanStockPriceAdj", columns=("date", "stock_id", "open", "max", "min", "close")))
        check("scope_reader_allows_only_authorized_adjusted_price_operands", 3, len(adjusted_scope_frame))
        adjusted_volume_blocked = raises_expected(RuntimeError, lambda: next(view.iter_dataset_scope_frames("TaiwanStockPriceAdj", columns=("date", "stock_id", "Trading_Volume"))))
        check("scope_reader_rejects_unlisted_adjusted_volume_field", True, adjusted_volume_blocked)

        candidate = build_research_v2_candidate(
            root,
            frame_reader=frame_reader,
            now=datetime(2026, 9, 8, 8, 0, tzinfo=timezone.utc),
        )
        check("candidate_computes_true_required_scope_common_complete_cutoff", cutoff, candidate["research_common_complete_cutoff"])
        check("candidate_common_complete_tail_starts_at_first_fully_usable_synthetic_date", d1, candidate["required_common_complete_start_date"])
        check("candidate_required_common_complete_tail_count_matches_calendar", 3, candidate["required_common_complete_tail_date_count"])
        check("candidate_has_no_foundation_blockers_when_required_scope_is_complete", [], candidate["blockers"])
        check("candidate_remains_unfrozen_even_after_common_complete_proof", None, candidate["frozen_cutoff"])
        check("candidate_never_authorizes_promotion", False, candidate["promotion_authorized"])
        check("candidate_keeps_active_research_v1", RESEARCH_DATA_GENERATION_V1, candidate["active_research_generation"])
        check("candidate_required_scope_coverage_is_persisted_and_fingerprinted", True, int(candidate["required_scope_coverage_row_count"]) == 3 and len(str(candidate["required_scope_coverage_fingerprint"])) == 64)
        check("candidate_required_common_complete_fingerprint_is_scientific_identity", str(candidate["required_common_complete"]["coverage_fingerprint"]), candidate["required_common_complete_fingerprint"])
        check("candidate_required_source_projection_is_self_fingerprinted", candidate["required_source_projection_fingerprint"], canonical_json_sha256(candidate["required_source_projection"]))
        check("candidate_pins_ready_adjusted_price_revision_proof", "REVISION_EQUIVALENCE_PROVEN", candidate["adjusted_price_revision_proof"]["status"])
        check("candidate_adjusted_price_revision_proof_identity_roundtrips", candidate["adjusted_price_revision_proof_fingerprint"], candidate["adjusted_price_revision_proof"]["proof_fingerprint"])

        universe_path = resolve_research_v2_daily_universe_path(root, provider_payload["snapshot_fingerprint"])
        conn = sqlite3.connect(universe_path)
        try:
            last_required = conn.execute(
                "SELECT date, missing_raw_volume_count, missing_price_limit_count, missing_adjusted_price_operand_count, required_complete "
                "FROM required_scope_coverage ORDER BY date DESC LIMIT 1"
            ).fetchone()
            common_cutoff = conn.execute("SELECT MAX(date) FROM required_common_complete").fetchone()[0]
            transient_tables = {
                str(row[0])
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                if str(row[0]) in {"raw_volume_field_evidence", "price_limit_evidence", "adjusted_price_operand_evidence", "delisting_event_evidence"}
            }
        finally:
            conn.close()
        check("required_scope_coverage_cutoff_row_is_field_complete", (cutoff, 0, 0, 0, 1), tuple(last_required))
        check("required_common_complete_sqlite_ceiling_equals_fixed_cutoff", cutoff, common_cutoff)
        check("row_level_transient_completeness_evidence_is_not_duplicated_in_persistent_sqlite", set(), transient_tables)

        loaded_candidate = load_research_v2_candidate(root, required=True)
        check("round15_candidate_identity_roundtrips", candidate["candidate_fingerprint"], loaded_candidate["candidate_fingerprint"])
        candidate_manifest_path = resolve_research_v2_candidate_manifest_path(root, provider_payload["snapshot_fingerprint"])
        check("candidate_manifest_remains_candidate_namespace_before_promotion", True, candidate_manifest_path.is_file() and "/candidates/" in candidate_manifest_path.as_posix())

        freeze = build_research_v2_freeze_candidate(
            root,
            frame_reader=frame_reader,
            now=datetime(2026, 9, 8, 8, 5, tzinfo=timezone.utc),
        )
        check("freeze_candidate_is_ready_artifact_not_active_generation", RESEARCH_V2_FREEZE_CANDIDATE_STATUS_READY, freeze["status"])
        check("freeze_candidate_pins_fixed_frozen_cutoff", cutoff, freeze["frozen_cutoff"])
        check("freeze_candidate_keeps_promotion_unauthorized", False, freeze["promotion_authorized"])
        check("freeze_candidate_does_not_claim_active_generation_changed", False, freeze["active_research_generation_changed"])
        check("freeze_candidate_pins_source_candidate_identity", candidate["candidate_fingerprint"], freeze["candidate_fingerprint"])
        check("freeze_candidate_pins_required_common_complete_identity", candidate["required_common_complete_fingerprint"], freeze["required_common_complete_fingerprint"])
        check("freeze_candidate_pins_required_source_projection_identity", candidate["required_source_projection_fingerprint"], freeze["required_source_projection_fingerprint"])
        check("freeze_candidate_pins_adjusted_price_revision_proof_identity", candidate["adjusted_price_revision_proof_fingerprint"], freeze["adjusted_price_revision_proof_fingerprint"])
        check("freeze_candidate_requires_exact_round14_required_scope", set(RESEARCH_V2_REQUIRED_DATASETS), set(freeze["required_dataset_scope"]))
        check("freeze_candidate_requires_exact_round14_common_complete_scope", set(RESEARCH_V2_COMMON_COMPLETE_DATASETS), set(freeze["common_complete_dataset_scope"]))
        freeze_manifest = resolve_research_v2_freeze_candidate_manifest_path(root, freeze["freeze_candidate_fingerprint"])
        check("freeze_candidate_is_stored_under_fingerprint_namespace", True, freeze_manifest.is_file() and f"/freeze_candidates/{freeze['freeze_candidate_fingerprint']}/" in freeze_manifest.as_posix())
        check("freeze_candidate_build_consumes_zero_provider_calls", 0, freeze["provider_calls"])

        reused = build_research_v2_freeze_candidate(
            root,
            frame_reader=frame_reader,
            now=datetime(2026, 9, 8, 9, 0, tzinfo=timezone.utc),
        )
        check("freeze_candidate_rebuild_reuses_same_immutable_identity", freeze["freeze_candidate_fingerprint"], reused["freeze_candidate_fingerprint"])
        check("freeze_candidate_rebuild_reports_reuse", True, reused["reused"])
        loaded_freeze = load_research_v2_freeze_candidate(
            root,
            freeze_candidate_fingerprint=freeze["freeze_candidate_fingerprint"],
            required=True,
        )
        check("freeze_candidate_loader_roundtrips_identity", freeze["freeze_candidate_fingerprint"], loaded_freeze["freeze_candidate_fingerprint"])
        frozen_universe = resolve_research_v2_frozen_daily_universe_path(root, freeze["freeze_candidate_fingerprint"])
        frozen_candidate_manifest = resolve_research_v2_frozen_source_candidate_manifest_path(root, freeze["freeze_candidate_fingerprint"])
        check("freeze_candidate_owns_fingerprint_addressed_daily_universe_copy", True, frozen_universe.is_file() and compute_file_sha256(frozen_universe) == freeze["daily_universe_file_sha256"])
        check("freeze_candidate_owns_fingerprint_addressed_source_manifest_copy", True, frozen_candidate_manifest.is_file() and compute_file_sha256(frozen_candidate_manifest) == freeze["candidate_manifest_sha256"])
        original_universe_bytes = universe_path.read_bytes()
        original_candidate_manifest_bytes = candidate_manifest_path.read_bytes()
        universe_path.write_bytes(original_universe_bytes + b"candidate-slot-drift")
        candidate_manifest_path.write_bytes(original_candidate_manifest_bytes + b"\n")
        frozen_after_source_drift = load_research_v2_freeze_candidate(
            root,
            freeze_candidate_fingerprint=freeze["freeze_candidate_fingerprint"],
            required=True,
        )
        check("freeze_loader_is_independent_of_mutable_candidate_physical_slot", freeze["freeze_candidate_fingerprint"], frozen_after_source_drift["freeze_candidate_fingerprint"])
        universe_path.write_bytes(original_universe_bytes)
        candidate_manifest_path.write_bytes(original_candidate_manifest_bytes)

        v2_generation = get_research_data_generation(RESEARCH_DATA_GENERATION_V2)
        check("round15_does_not_change_configured_v2_status", RESEARCH_STATUS_AUTHORIZED_NOT_READY, v2_generation.status)
        check("round15_does_not_change_configured_v2_cutoff", None, v2_generation.cutoff)
        check("round15_does_not_change_active_research_generation", RESEARCH_DATA_GENERATION_V1, ACTIVE_RESEARCH_DATA_GENERATION)

        persisted_freeze = load_json_strict(freeze_manifest)
        check("freeze_candidate_manifest_paths_are_project_relative", False, str(persisted_freeze["candidate_manifest_path"]).startswith(str(root)))

    summary.update(
        {
            "checks": len(results),
            "required_dataset_count": len(RESEARCH_V2_REQUIRED_DATASETS),
            "common_complete_dataset_count": len(RESEARCH_V2_COMMON_COMPLETE_DATASETS),
            "scope_contract_fingerprint": scope_stats["contract_fingerprint"],
        }
    )
    return results, summary


def validate_market_data_v2_research_promotion_consumer_integration_contract_case(_base_params):
    """Round-16 proves explicit promotion, immutable materialization and active consumer routing."""

    from datetime import date, datetime, timedelta, timezone
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from config.market_data import ACTIVE_RESEARCH_DATA_GENERATION, RESEARCH_DATA_GENERATION_V1, RESEARCH_DATA_GENERATION_V2, RESEARCH_REQUIRED_CUTOFF
    from core.dataset_profiles import get_dataset_dir
    from core.file_integrity import atomic_write_json, compute_file_sha256
    from core.market_data_bootstrap_requests import BootstrapHttpRequest, BootstrapRequestManifest, build_registry_fingerprint
    from core.market_data_dataset_registry import BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, BOOTSTRAP_SINGLE_FULL_RANGE, BOOTSTRAP_SINGLE_NO_DATES, get_market_dataset_specs
    from core.market_data_research_promotion import (
        build_effective_market_data_contract_snapshot,
        get_effective_research_data_generation,
    )
    from core.market_data_provider_snapshot import ProviderArtifactEvidence, build_provider_snapshot_payload
    from core.market_data_research_storage_contract import resolve_active_research_generation_path, resolve_research_v2_promotion_manifest_path
    from core.market_data_storage_contract import resolve_market_data_provider_snapshot_path, resolve_market_data_request_parquet_path
    from core.runtime_domains import (
        assert_runtime_write_path_is_not_research_dataset,
        build_runtime_domain_contract_snapshot,
    )
    from services.downloader.market_data_ledger import MarketDataJobLedger
    from services.market_data.provider_snapshot_repository import load_ready_provider_snapshot_archive
    from services.research.market_data_generation import (
        load_active_research_v2_read_view,
        promote_research_v2,
        validate_research_v2_compatibility_materialization,
    )
    from services.research.market_data_v2 import build_research_v2_candidate, build_research_v2_freeze_candidate

    case_id = "MARKET_DATA_V2_RESEARCH_PROMOTION_CONSUMER_INTEGRATION"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        cutoff_date = date.fromisoformat(RESEARCH_REQUIRED_CUTOFF)
        dates = [
            (cutoff_date - timedelta(days=4)).isoformat(),
            (cutoff_date - timedelta(days=3)).isoformat(),
            cutoff_date.isoformat(),
        ]
        cutoff = dates[-1]
        after_cutoff = (cutoff_date + timedelta(days=1)).isoformat()
        provider_dates = [*dates, after_cutoff]
        provider_as_of = (cutoff_date + timedelta(days=190)).isoformat()
        manifest_fingerprint = "9" * 64
        registry_fingerprint = build_registry_fingerprint(get_market_dataset_specs(included_only=True))
        requests = (
            BootstrapHttpRequest("TaiwanStockTradingDate", BOOTSTRAP_SINGLE_NO_DATES, None, None, None),
            BootstrapHttpRequest("TaiwanStockDelisting", BOOTSTRAP_SINGLE_FULL_RANGE, None, "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPrice", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceLimit", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockPriceAdj", BOOTSTRAP_PER_INSTRUMENT_FULL_RANGE, "0050", "1900-01-01", provider_as_of),
            BootstrapHttpRequest("TaiwanStockInfo", BOOTSTRAP_SINGLE_NO_DATES, None, None, None),
        )
        manifest = BootstrapRequestManifest(
            as_of_date=provider_as_of,
            full_range_start="1900-01-01",
            registry_fingerprint=registry_fingerprint,
            manifest_fingerprint=manifest_fingerprint,
            historical_instrument_count=1,
            requests=requests,
        )
        frame_by_request = {
            requests[0].request_id: pd.DataFrame({"date": dates}),
            requests[1].request_id: pd.DataFrame(columns=["date", "stock_id"]),
            requests[2].request_id: pd.DataFrame({
                "date": provider_dates,
                "stock_id": ["0050"] * 4,
                "Trading_Volume": [1000.0, 1100.0, 1200.0, 9999.0],
            }),
            requests[3].request_id: pd.DataFrame({"date": dates, "stock_id": ["0050"] * 3}),
            requests[4].request_id: pd.DataFrame({
                "date": provider_dates,
                "stock_id": ["0050"] * 4,
                "open": [100.0, 101.0, 102.0, 999.0],
                "max": [102.0, 103.0, 104.0, 1000.0],
                "min": [99.0, 100.0, 101.0, 998.0],
                "close": [101.0, 102.0, 103.0, 999.5],
            }),
            requests[5].request_id: pd.DataFrame([
                {"date": provider_as_of, "stock_id": "0050", "type": "twse", "industry_category": "ETF"},
            ]),
        }
        legacy_dir = root / "data" / "tw_stock_data_vip"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        adjusted = frame_by_request[requests[4].request_id]
        pd.DataFrame({
            "Date": adjusted.iloc[:3]["date"],
            "Open": adjusted.iloc[:3]["open"],
            "High": adjusted.iloc[:3]["max"],
            "Low": adjusted.iloc[:3]["min"],
            "Close": adjusted.iloc[:3]["close"],
            "Volume": frame_by_request[requests[2].request_id].iloc[:3]["Trading_Volume"].tolist(),
        }).to_csv(legacy_dir / "0050.csv", index=False)

        provider_payload, frame_reader = _publish_ready_provider_snapshot_fixture(
            root=root,
            manifest=manifest,
            manifest_fingerprint=manifest_fingerprint,
            frame_by_request=frame_by_request,
            owner_id="synthetic-round16",
            started_at=datetime(2026, 9, 8, tzinfo=timezone.utc),
            finalized_at="2026-09-08T00:00:00+00:00",
            missing_columns_message="synthetic round16 frame missing columns",
        )

        load_ready_provider_snapshot_archive(root)
        before = get_effective_research_data_generation(root)
        check("promotion_starts_from_safe_v1_fallback", RESEARCH_DATA_GENERATION_V1, before.generation_id)
        check("static_config_remains_safe_v1_fallback", RESEARCH_DATA_GENERATION_V1, ACTIVE_RESEARCH_DATA_GENERATION)
        check("full_dataset_before_promotion_uses_legacy_v1_path", str((root / "data" / "tw_stock_data_vip").resolve()), str(Path(get_dataset_dir(root, "full")).resolve()))

        candidate = build_research_v2_candidate(root, frame_reader=frame_reader, now=datetime(2026, 9, 8, 8, 0, tzinfo=timezone.utc))
        freeze = build_research_v2_freeze_candidate(root, frame_reader=frame_reader, now=datetime(2026, 9, 8, 8, 5, tzinfo=timezone.utc))
        check("promotion_fixture_candidate_reaches_fixed_common_complete_cutoff", cutoff, candidate["research_common_complete_cutoff"])
        check("promotion_consumes_ready_freeze_candidate", cutoff, freeze["frozen_cutoff"])

        permission_blocked = raises_expected(PermissionError, lambda: promote_research_v2(
                root,
                freeze_candidate_fingerprint=freeze["freeze_candidate_fingerprint"],
                explicit_authorization=False,
                frame_reader=frame_reader,
            ))
        check("promotion_requires_explicit_authorization", True, permission_blocked)
        check("rejected_promotion_does_not_publish_active_pointer", False, resolve_active_research_generation_path(root).exists())

        promoted = promote_research_v2(
            root,
            freeze_candidate_fingerprint=freeze["freeze_candidate_fingerprint"],
            explicit_authorization=True,
            frame_reader=frame_reader,
            now=datetime(2026, 9, 8, 8, 10, tzinfo=timezone.utc),
        )
        materialization = dict(promoted["materialization"])
        check("explicit_promotion_publishes_v2", RESEARCH_DATA_GENERATION_V2, promoted["generation_id"])
        check("promotion_pins_fixed_cutoff", cutoff, promoted["frozen_cutoff"])
        check("promotion_and_materialization_make_zero_provider_calls", 0, int(promoted["provider_calls"]) + int(materialization["provider_calls"]))
        check("compatibility_materialization_has_one_ticker_file", 1, materialization["csv_file_count"])
        check("compatibility_materialization_has_three_eligible_rows", 3, materialization["row_count"])

        promoted_dir = Path(get_dataset_dir(root, "full")).resolve()
        csv_path = promoted_dir / "0050.csv"
        csv_frame = pd.read_csv(csv_path)
        check("legacy_compatibility_schema_is_exact_six_column_ohlcv", ["Date", "Open", "High", "Low", "Close", "Volume"], list(csv_frame.columns))
        check("compatibility_ohlc_comes_from_canonical_price_adj", [100.0, 101.0, 102.0], csv_frame["Open"].tolist())
        check("compatibility_volume_comes_from_raw_price", [1000, 1100, 1200], csv_frame["Volume"].tolist())
        check("full_consumer_routes_to_promoted_immutable_materialization", True, "/materializations/" in promoted_dir.as_posix())
        check("reduced_fixture_is_not_redirected_by_research_promotion", str((root / "data" / "tw_stock_data_vip_reduced").resolve()), str(Path(get_dataset_dir(root, "reduced")).resolve()))

        active = get_effective_research_data_generation(root)
        check("effective_active_generation_switches_only_after_pointer", RESEARCH_DATA_GENERATION_V2, active.generation_id)
        check("effective_active_contract_is_frozen", cutoff, active.cutoff)
        contract_snapshot = build_effective_market_data_contract_snapshot(root)
        check("market_data_contract_snapshot_reports_effective_v2", RESEARCH_DATA_GENERATION_V2, contract_snapshot["active_research_generation"]["generation_id"])
        runtime = build_runtime_domain_contract_snapshot(root)
        check("runtime_domain_reports_research_v2", RESEARCH_DATA_GENERATION_V2, runtime["research"]["market_data_generation"])
        check("runtime_domain_routes_research_data_dir_to_materialization", promoted_dir, Path(runtime["research"]["data_dir"]).resolve())
        check("runtime_domain_keeps_trading_root_separate", True, Path(runtime["trading"]["data_dir"]).resolve() != promoted_dir)
        legacy_write_blocked = False
        promoted_write_blocked = False
        try:
            assert_runtime_write_path_is_not_research_dataset(root, legacy_dir / "0050.csv")
        except RuntimeError:
            legacy_write_blocked = True
        try:
            assert_runtime_write_path_is_not_research_dataset(root, promoted_dir / "0050.csv")
        except RuntimeError:
            promoted_write_blocked = True
        check("promotion_keeps_legacy_v1_research_root_write_protected", True, legacy_write_blocked)
        check("promotion_keeps_v2_materialization_root_write_protected", True, promoted_write_blocked)

        from filters.breakout_quality.source_inventory import build_source_data_inventory
        source_inventory = build_source_data_inventory(root, "full")
        source_lineage = dict(source_inventory.get("research_market_data_lineage") or {})
        check("full_research_source_inventory_pins_v2_generation", RESEARCH_DATA_GENERATION_V2, source_lineage.get("generation_id"))
        check("full_research_source_inventory_pins_promotion_identity", promoted["promotion_fingerprint"], source_lineage.get("promotion_fingerprint"))
        check("full_research_source_inventory_pins_materialization_identity", materialization["materialization_fingerprint"], source_lineage.get("materialization_fingerprint"))

        read_view = load_active_research_v2_read_view(root, frame_reader=frame_reader)
        check("active_v2_read_view_pins_frozen_cutoff", cutoff, read_view.frozen_cutoff)
        check("active_v2_read_view_uses_exact_daily_universe", ("0050",), read_view.eligible_stock_ids(cutoff))
        post_cutoff_blocked = raises_expected(ValueError, lambda: read_view.eligible_stock_ids((cutoff_date + timedelta(days=1)).isoformat()))
        check("active_v2_read_view_rejects_post_cutoff_queries", True, post_cutoff_blocked)
        scoped_dates = []
        for frame in read_view.iter_dataset_scope_frames(
            "TaiwanStockPrice", columns=("date", "stock_id", "Trading_Volume")
        ):
            scoped_dates.extend(frame["date"].astype(str).tolist())
        check("active_scope_reader_filters_provider_rows_after_frozen_cutoff", dates, scoped_dates)
        scoped_without_date_rows = sum(
            len(frame)
            for frame in read_view.iter_dataset_scope_frames(
                "TaiwanStockPrice", columns=("stock_id", "Trading_Volume")
            )
        )
        check("active_scope_reader_enforces_cutoff_even_when_consumer_omits_date", 3, scoped_without_date_rows)

        promotion_manifest = resolve_research_v2_promotion_manifest_path(root, promoted["promotion_fingerprint"])
        check("promotion_manifest_is_immutable_fingerprint_addressed", True, promotion_manifest.is_file() and f"/promotions/{promoted['promotion_fingerprint']}/" in promotion_manifest.as_posix())
        check("active_pointer_is_small_separate_state", True, resolve_active_research_generation_path(root).is_file() and resolve_active_research_generation_path(root) != promotion_manifest)

        reused = promote_research_v2(
            root,
            freeze_candidate_fingerprint=freeze["freeze_candidate_fingerprint"],
            explicit_authorization=True,
            frame_reader=frame_reader,
        )
        check("same_promotion_identity_reuses_existing_activation", True, reused["reused"])
        check("same_promotion_identity_keeps_same_fingerprint", promoted["promotion_fingerprint"], reused["promotion_fingerprint"])

        resolve_active_research_generation_path(root).unlink()
        pointer_loss_fail_closed = raises_expected(RuntimeError, lambda: get_effective_research_data_generation(root))
        check("published_promotion_with_missing_pointer_fails_closed_instead_of_silent_v1_rollback", True, pointer_loss_fail_closed)
        recovered = promote_research_v2(
            root,
            freeze_candidate_fingerprint=freeze["freeze_candidate_fingerprint"],
            explicit_authorization=True,
            frame_reader=frame_reader,
            now=datetime(2026, 9, 8, 8, 20, tzinfo=timezone.utc),
        )
        check("explicit_same_freeze_promotion_recovers_missing_active_pointer", True, recovered.get("recovered_pointer"))
        check("pointer_recovery_restores_v2_without_new_scientific_identity", promoted["promotion_fingerprint"], recovered["promotion_fingerprint"])

        candidate_after_promotion_blocked = raises_expected(RuntimeError, lambda: build_research_v2_candidate(root, frame_reader=frame_reader))
        check("active_v2_blocks_new_candidate_build_on_same_research_generation", True, candidate_after_promotion_blocked)

        deep = validate_research_v2_compatibility_materialization(
            root,
            materialization_fingerprint=materialization["materialization_fingerprint"],
            deep=True,
        )
        check("deep_materialization_validation_roundtrips_inventory", materialization["dataset_inventory_sha256"], deep["dataset_inventory_sha256"])
        original = csv_path.read_bytes()
        csv_path.write_bytes(original + b"\n")
        active_routing_tamper_blocked = raises_expected(ValueError, lambda: get_dataset_dir(root, "full"))
        check("normal_active_routing_detects_materialized_csv_tamper", True, active_routing_tamper_blocked)
        tamper_blocked = raises_expected(ValueError, lambda: validate_research_v2_compatibility_materialization(
                root,
                materialization_fingerprint=materialization["materialization_fingerprint"],
                deep=True,
            ))
        check("deep_validation_detects_materialized_csv_tamper", True, tamper_blocked)
        csv_path.write_bytes(original)
        check("active_routing_recovers_after_exact_materialized_bytes_are_restored", promoted_dir, Path(get_dataset_dir(root, "full")).resolve())

    summary.update({"checks": len(results), "promotion_is_explicit": True, "active_generation": RESEARCH_DATA_GENERATION_V2})
    return results, summary


def validate_market_data_rounds_1_16_repair2_research_pit_projection_contract_case(_base_params):
    """Repair-2 proves post-cutoff PriceAdj equivalence and required-source identity isolation."""

    from pathlib import Path
    import sqlite3
    from tempfile import TemporaryDirectory

    from core.file_integrity import canonical_json_sha256
    from core.market_data_adjusted_price_revision_proof import (
        ADJUSTED_PRICE_PROVIDER_CORRECTION_DATE,
        ADJUSTED_PRICE_REVISION_STATUS_BLOCKED,
        ADJUSTED_PRICE_REVISION_STATUS_READY,
    )
    from core.market_data_provider_snapshot import provider_snapshot_identity_from_payload
    from core.market_data_research_freeze import RESEARCH_V2_FREEZE_CANDIDATE_IDENTITY_FIELDS
    from core.market_data_research_materialization import RESEARCH_V2_COMPAT_MATERIALIZATION_IDENTITY_FIELDS
    from core.market_data_research_promotion import RESEARCH_V2_PROMOTION_IDENTITY_FIELDS
    from core.market_data_research_v2 import RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS
    from services.market_data.provider_snapshot_repository import validate_provider_snapshot_payload
    from services.research.adjusted_price_revision_proof import build_adjusted_price_revision_proof

    case_id = "MARKET_DATA_ROUNDS_1_16_REPAIR2"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    identity_sets = (
        set(RESEARCH_V2_CANDIDATE_IDENTITY_FIELDS),
        set(RESEARCH_V2_FREEZE_CANDIDATE_IDENTITY_FIELDS),
        set(RESEARCH_V2_COMPAT_MATERIALIZATION_IDENTITY_FIELDS),
        set(RESEARCH_V2_PROMOTION_IDENTITY_FIELDS),
    )
    check("required_source_projection_propagates_across_candidate_freeze_materialization_promotion", True, all("required_source_projection_fingerprint" in fields for fields in identity_sets))
    check("adjusted_revision_proof_propagates_across_candidate_freeze_materialization_promotion", True, all("adjusted_price_revision_proof_fingerprint" in fields for fields in identity_sets))
    check("full_provider_snapshot_is_provenance_not_foundation_identity", True, all("provider_snapshot_fingerprint" not in fields for fields in identity_sets))
    check("post_cutoff_provider_rebuild_date_is_explicit", "2026-09-01", ADJUSTED_PRICE_PROVIDER_CORRECTION_DATE)

    synthetic_identity = {
        "schema_version": 1,
        "provider": "FinMind",
        "snapshot_role": "neutral_provider_bootstrap",
        "status": "READY",
        "as_of_date": "2030-01-15",
        "registry_fingerprint": "1" * 64,
        "manifest_fingerprint": "2" * 64,
        "historical_instrument_count": 0,
        "total_requests": 0,
        "total_rows": 0,
        "artifacts_fingerprint": canonical_json_sha256([]),
        "datasets": [],
    }
    synthetic_snapshot = {
        **synthetic_identity,
        "snapshot_fingerprint": canonical_json_sha256(synthetic_identity),
        "finalized_at": "2030-01-16T00:00:00+00:00",
    }
    validated_snapshot = validate_provider_snapshot_payload(synthetic_snapshot)
    check("historical_provider_snapshot_validates_from_persisted_self_identity", synthetic_snapshot["snapshot_fingerprint"], validated_snapshot["snapshot_fingerprint"])
    check("provider_snapshot_self_identity_preserves_registry_provenance_without_current_registry_dependency", "1" * 64, provider_snapshot_identity_from_payload(validated_snapshot)["registry_fingerprint"])

    class _ProviderView:
        def __init__(self, frame):
            self.frame = frame

        def iter_dataset_scope_frames(self, _dataset, *, columns=None, data_id=None):
            frame = self.frame.copy()
            if data_id is not None:
                frame = frame.loc[frame["stock_id"].astype(str) == str(data_id)]
            if columns:
                frame = frame.loc[:, list(columns)]
            if not frame.empty:
                yield frame.reset_index(drop=True)

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        legacy_dir = root / "data" / "tw_stock_data_vip"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        legacy = pd.DataFrame({
            "Date": ["2030-01-14", "2030-01-15"],
            "Open": [100.0, 110.0], "High": [102.0, 112.0], "Low": [99.0, 109.0], "Close": [101.0, 111.0],
            "Volume": [1000.0, 1100.0],
        })
        legacy.to_csv(legacy_dir / "0050.csv", index=False)
        universe_path = root / "daily_universe.sqlite3"
        conn = sqlite3.connect(universe_path)
        try:
            conn.execute("CREATE TABLE daily_universe(date TEXT NOT NULL, stock_id TEXT NOT NULL)")
            conn.executemany("INSERT INTO daily_universe(date, stock_id) VALUES (?, ?)", [("2030-01-14", "0050"), ("2030-01-15", "0050")])
            conn.commit()
        finally:
            conn.close()

        scalar_current = pd.DataFrame({
            "date": ["2030-01-14", "2030-01-15"], "stock_id": ["0050", "0050"],
            "open": [50.0, 55.0], "max": [51.0, 56.0], "min": [49.5, 54.5], "close": [50.5, 55.5],
        })
        ready = build_adjusted_price_revision_proof(root, provider_view=_ProviderView(scalar_current), daily_universe_path=universe_path, required_cutoff="2030-01-15")
        check("uniform_per_instrument_scalar_revision_is_proven_equivalent", ADJUSTED_PRICE_REVISION_STATUS_READY, ready["status"])
        check("ready_revision_proof_is_content_addressed", 64, len(str(ready["proof_fingerprint"])))

        non_scalar = scalar_current.copy()
        non_scalar.loc[1, "close"] = 55.0
        blocked = build_adjusted_price_revision_proof(root, provider_view=_ProviderView(non_scalar), daily_universe_path=universe_path, required_cutoff="2030-01-15")
        check("non_uniform_historical_rebuild_fails_closed", ADJUSTED_PRICE_REVISION_STATUS_BLOCKED, blocked["status"])
        check("non_uniform_revision_has_distinct_proof_identity", True, blocked["proof_fingerprint"] != ready["proof_fingerprint"])

    summary.update({"checks": len(results), "repair_contract": "research_pit_required_source_projection_v1"})
    return results, summary


def validate_market_data_v2_research_promotion_readiness_contract_case(_base_params):
    """Pre-promotion validation must be explicit, local-only and mutation-free."""

    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch

    from core.file_integrity import canonical_json_sha256
    from core.market_data_adjusted_price_revision_proof import ADJUSTED_PRICE_REVISION_STATUS_READY
    from core.market_data_research_materialization import (
        build_research_v2_compatibility_materialization_identity_payload,
    )
    from core.market_data_research_storage_contract import resolve_research_v2_materialization_dir
    from services.research.market_data_generation import validate_research_v2_promotion_readiness

    case_id = "MARKET_DATA_V2_RESEARCH_PROMOTION_READINESS"
    results, summary, check, check_true = bind_synthetic_case(case_id, "market_data", training_performed=False)

    h = lambda ch: ch * 64
    freeze_fp = h("a")
    common_fp = h("b")
    universe_sha = h("c")
    proof_fp = h("d")
    freeze = {
        "schema_version": 3,
        "generation_id": "research_v2",
        "status": "FREEZE_CANDIDATE_READY",
        "required_cutoff": "2026-03-02",
        "frozen_cutoff": "2026-03-02",
        "freeze_candidate_fingerprint": freeze_fp,
        "candidate_fingerprint": h("e"),
        "required_source_projection_fingerprint": h("f"),
        "daily_universe_file_sha256": universe_sha,
        "research_scope_contract_fingerprint": h("1"),
        "adjusted_price_representation_contract_fingerprint": h("2"),
        "adjusted_price_revision_proof_fingerprint": proof_fp,
        "required_common_complete_fingerprint": common_fp,
        "required_common_complete_start_date": "2003-01-02",
        "required_common_complete_tail_date_count": 5800,
        "provider_as_of_date": "2026-09-01",
        "provider_snapshot_fingerprint": h("3"),
        "promotion_authorized": False,
        "active_research_generation_changed": False,
        "required_common_complete": {
            "required_cutoff_complete": True,
            "common_complete_cutoff": "2026-03-02",
            "coverage_fingerprint": common_fp,
        },
    }
    proof = {
        "status": ADJUSTED_PRICE_REVISION_STATUS_READY,
        "required_cutoff": "2026-03-02",
        "daily_universe_file_sha256": universe_sha,
        "required_stock_count": 2,
        "proven_stock_count": 2,
        "required_stock_day_count": 4,
        "proven_stock_day_count": 4,
        "missing_legacy_stock_count": 0,
        "missing_legacy_stock_day_count": 0,
        "missing_current_stock_day_count": 0,
        "non_scalar_mismatch_count": 0,
    }
    expected_materialization_fp = canonical_json_sha256(
        build_research_v2_compatibility_materialization_identity_payload(freeze)
    )

    with TemporaryDirectory(prefix="research_v2_promotion_readiness_") as tmp:
        root = Path(tmp)
        with (
            patch("services.research.market_data_generation.load_research_v2_freeze_candidate", return_value=dict(freeze)),
            patch("services.research.market_data_generation.load_adjusted_price_revision_proof", return_value=dict(proof)),
            patch("services.research.market_data_generation.load_active_research_v2_promotion", return_value=None),
            patch("services.research.market_data_generation.discover_published_research_v2_promotion_fingerprints", return_value=()),
        ):
            ready = validate_research_v2_promotion_readiness(
                root, freeze_candidate_fingerprint=freeze_fp
            )
        check("precheck_reports_ready_without_promotion", "READY_FOR_PROMOTION", ready["status"])
        check("precheck_derives_exact_materialization_identity", expected_materialization_fp, ready["materialization_fingerprint"])
        check("precheck_does_not_materialize", "NOT_BUILT", ready["materialization_status"])
        check("precheck_performs_zero_provider_calls", 0, ready["provider_calls"])
        check("precheck_reports_no_mutation", False, ready["mutation_performed"])
        check("precheck_does_not_create_project_files", [], sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()))
        check("precheck_surfaces_adjusted_price_stock_equivalence", (2, 2), (ready["adjusted_price_proven_stock_count"], ready["adjusted_price_required_stock_count"]))
        check("precheck_surfaces_adjusted_price_stock_day_equivalence", (4, 4), (ready["adjusted_price_proven_stock_day_count"], ready["adjusted_price_required_stock_day_count"]))
        check("precheck_surfaces_zero_adjusted_price_gaps", (0, 0, 0, 0), (
            ready["adjusted_price_missing_legacy_stock_count"],
            ready["adjusted_price_missing_legacy_stock_day_count"],
            ready["adjusted_price_missing_current_stock_day_count"],
            ready["adjusted_price_non_scalar_mismatch_count"],
        ))

        active = SimpleNamespace(freeze_candidate_fingerprint=freeze_fp)
        active_pointer = root / "active_research_generation.json"
        active_pointer.write_text("{}", encoding="utf-8")
        with (
            patch("services.research.market_data_generation.load_research_v2_freeze_candidate", return_value=dict(freeze)),
            patch("services.research.market_data_generation.load_adjusted_price_revision_proof", return_value=dict(proof)),
            patch("services.research.market_data_generation.resolve_active_research_generation_path", return_value=active_pointer),
            patch("services.research.market_data_generation.load_active_research_v2_promotion", return_value=active),
            patch("services.research.market_data_generation.discover_published_research_v2_promotion_fingerprints", return_value=()),
        ):
            already = validate_research_v2_promotion_readiness(root, freeze_candidate_fingerprint=freeze_fp)
        active_pointer.unlink()
        check("precheck_same_active_candidate_is_idempotent", "ALREADY_ACTIVE", already["status"])

        published_fp = h("7")
        published_manifest = root / "published_promotion_manifest.json"
        published_manifest.write_text("{}", encoding="utf-8")
        published_promotion = SimpleNamespace(freeze_candidate_fingerprint=freeze_fp)
        with (
            patch("services.research.market_data_generation.load_research_v2_freeze_candidate", return_value=dict(freeze)),
            patch("services.research.market_data_generation.load_adjusted_price_revision_proof", return_value=dict(proof)),
            patch("services.research.market_data_generation.discover_published_research_v2_promotion_fingerprints", return_value=(published_fp,)),
            patch("services.research.market_data_generation.resolve_research_v2_promotion_manifest_path", return_value=published_manifest),
            patch("services.research.market_data_generation.load_research_v2_promotion_artifact", return_value=published_promotion),
        ):
            recovery = validate_research_v2_promotion_readiness(root, freeze_candidate_fingerprint=freeze_fp)
        published_manifest.unlink()
        check("precheck_complete_same_candidate_publication_requires_pointer_recovery", "POINTER_RECOVERY_REQUIRED", recovery["status"])

        with (
            patch("services.research.market_data_generation.load_research_v2_freeze_candidate", return_value=dict(freeze)),
            patch("services.research.market_data_generation.load_adjusted_price_revision_proof", return_value=dict(proof)),
            patch("services.research.market_data_generation.load_active_research_v2_promotion", return_value=None),
            patch("services.research.market_data_generation.discover_published_research_v2_promotion_fingerprints", return_value=(h("9"),)),
        ):
            incomplete = validate_research_v2_promotion_readiness(root, freeze_candidate_fingerprint=freeze_fp)
        check("precheck_single_incomplete_publication_preserves_safe_recovery_path", "PROMOTION_RECOVERY_CHECK_REQUIRED", incomplete["status"])

        with (
            patch("services.research.market_data_generation.load_research_v2_freeze_candidate", return_value=dict(freeze)),
            patch("services.research.market_data_generation.load_adjusted_price_revision_proof", return_value=dict(proof)),
            patch("services.research.market_data_generation.discover_published_research_v2_promotion_fingerprints", return_value=(h("8"), h("9"))),
        ):
            multiple_incomplete = validate_research_v2_promotion_readiness(root, freeze_candidate_fingerprint=freeze_fp)
        check("precheck_multiple_incomplete_publications_require_manual_audit", "MANUAL_AUDIT_REQUIRED", multiple_incomplete["status"])

        blocked_proof = dict(proof)
        blocked_proof["status"] = "REVISION_EQUIVALENCE_NOT_PROVEN"
        proof_rejected = False
        with (
            patch("services.research.market_data_generation.load_research_v2_freeze_candidate", return_value=dict(freeze)),
            patch("services.research.market_data_generation.load_adjusted_price_revision_proof", return_value=blocked_proof),
        ):
            try:
                validate_research_v2_promotion_readiness(root, freeze_candidate_fingerprint=freeze_fp)
            except ValueError:
                proof_rejected = True
        check("precheck_rejects_non_ready_adjusted_price_proof", True, proof_rejected)

        materialization_dir = resolve_research_v2_materialization_dir(root, expected_materialization_fp)
        materialization_dir.mkdir(parents=True, exist_ok=True)
        collision_rejected = False
        with (
            patch("services.research.market_data_generation.load_research_v2_freeze_candidate", return_value=dict(freeze)),
            patch("services.research.market_data_generation.load_adjusted_price_revision_proof", return_value=dict(proof)),
        ):
            try:
                validate_research_v2_promotion_readiness(root, freeze_candidate_fingerprint=freeze_fp)
            except ValueError:
                collision_rejected = True
        check("precheck_rejects_materialization_path_without_manifest", True, collision_rejected)

    from unittest.mock import Mock
    from apps import research as research_app

    promoted = Mock()
    ready_cli_payload = {"status": "READY_FOR_PROMOTION"}
    with (
        patch.object(research_app, "_resolve_market_data_freeze_candidate", return_value=freeze_fp),
        patch.object(research_app, "_validate_market_data_freeze_candidate", return_value=ready_cli_payload),
        patch.object(research_app, "_promote_market_data_freeze_candidate", promoted),
    ):
        cli_status = research_app._run_market_data_cli(["precheck", freeze_fp])
    check("cli_precheck_returns_success_without_promotion", 0, cli_status)
    check("cli_precheck_never_calls_promotion", 0, promoted.call_count)

    promoted.reset_mock()
    blocked_cli = False
    with (
        patch.object(research_app, "_resolve_market_data_freeze_candidate", return_value=freeze_fp),
        patch.object(research_app, "_validate_market_data_freeze_candidate", return_value={"status": "MANUAL_AUDIT_REQUIRED"}),
        patch.object(research_app, "_promote_market_data_freeze_candidate", promoted),
    ):
        try:
            research_app._run_market_data_cli(["promote", freeze_fp])
        except RuntimeError:
            blocked_cli = True
    check("cli_promotion_cannot_bypass_failed_precheck", True, blocked_cli)
    check("blocked_cli_promotion_never_calls_promotion_service", 0, promoted.call_count)

    summary.update({"checks": len(results), "provider_calls": 0})
    return results, summary

def validate_market_data_rounds_1_16_repair1_contract_case(_base_params):
    """Audit Repair 1 keeps date identity and historical eligibility fail closed."""

    from datetime import timedelta
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from core.market_data_contract import (
        ADJUSTED_PRICE_NO_PRICE_DAY_POLICY,
        RESEARCH_DAILY_BAR_CLOCK,
        get_market_price_source_contract,
    )
    from core.market_data_instrument_universe import (
        build_historical_market_state_guard,
        historical_market_state_guard_fingerprint,
        is_historical_market_state_eligible,
    )
    from core.trading_market_clock import trading_daily_bar_complete_time

    case_id = "MARKET_DATA_ROUNDS_1_16_REPAIR1"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    # Trading cache identity moved to the V2 consumer/dataset state in Round 8;
    # the retired Legacy universe cache must not participate in this repair contract.
    from services.trading.market_data_consumer import TRADING_V2_CONSUMER_STATE_RELATIVE_PATH
    check(
        "trading_market_data_runtime_state_is_v2_namespaced",
        True,
        str(TRADING_V2_CONSUMER_STATE_RELATIVE_PATH).replace("\\", "/").startswith("state/trading/market_data_v2/"),
    )

    from core.market_data_contract import FINMIND_ADJUSTED_PRICE_DATASET
    from core.market_data_dataset_registry import get_market_dataset_spec
    from core.market_data_freshness_contract import build_market_data_freshness_contract

    publish_time = trading_daily_bar_complete_time()
    freshness = build_market_data_freshness_contract(get_market_dataset_spec(FINMIND_ADJUSTED_PRICE_DATASET))
    expected_publish_time = tuple(
        int(part) for part in str(freshness.publication_first_check_time).split(":", 1)
    )
    check("daily_completion_uses_provider_verified_publication_policy", expected_publish_time, publish_time)

    stock_info = pd.DataFrame(
        [
            {"stock_id": "9999", "type": "emerging", "industry_category": "其他", "date": "2025-01-02"},
            {"stock_id": "9999", "type": "twse", "industry_category": "其他", "date": "2026-09-08"},
            {"stock_id": "2330", "type": "twse", "industry_category": "半導體業", "date": "2026-09-08"},
            {"stock_id": "8888", "type": "emerging", "industry_category": "其他", "date": "2024-06-30"},
        ]
    )
    guard = build_historical_market_state_guard(
        stock_info, historical_instruments=("9999", "2330", "8888")
    )
    guard_fp = historical_market_state_guard_fingerprint(guard)
    run_bound_checks(
        check,
        (
            ('transition_guard_covers_listed_and_delisting_only_archive_members', {'8888': '2024-06-30', '9999': '2025-01-02'}, guard,),
            ('transition_guard_identity_is_content_addressed', 64, len(guard_fp),),
            ('future_board_transition_cannot_authorize_earlier_emerging_sample', False, is_historical_market_state_eligible(stock_id='9999', date_value='2024-12-31', transition_excluded_through=guard),),
            ('post_transition_date_can_be_eligible', True, is_historical_market_state_eligible(stock_id='9999', date_value='2025-01-03', transition_excluded_through=guard),),
        ),
    )

    price_contract = get_market_price_source_contract()
    check("research_bar_clock_semantics_are_explicit", RESEARCH_DAILY_BAR_CLOCK, price_contract.research_daily_bar_clock)
    check("no_price_day_policy_preserves_existing_provider_calendar_row_semantics",
        ADJUSTED_PRICE_NO_PRICE_DAY_POLICY,
        price_contract.adjusted_price_no_price_day_policy,
    )

    summary.update({"checks": len(results), "repair_contract": "market_date_and_historical_market_state_v1"})
    return results, summary

def validate_market_data_rounds_1_16_repair3_lifecycle_integrity_contract_case(_base_params):
    """Repair-3 generic lifecycle invariants: durable activation, immutable roots and content integrity."""

    from pathlib import Path
    from tempfile import TemporaryDirectory

    from config.market_data import RESEARCH_DATA_GENERATION_V1
    from core.file_integrity import (
        canonical_json_sha256, compute_file_sha256, is_sha256_hex, require_sha256_hex,
    )
    from core.market_data_storage_contract import resolve_market_data_bootstrap_archive_dir
    from core.market_data_trading_storage_contract import resolve_trading_market_data_v2_batch_dir
    from core.market_data_research_storage_contract import resolve_research_v2_candidate_dir
    from core.market_data_research_freeze import build_research_v2_required_common_complete
    from core.market_data_research_materialization import _require_hex64 as require_materialization_sha
    from core.market_data_research_promotion import _require_hex64 as require_promotion_sha
    from services.market_data.provider_snapshot_repository import find_ready_provider_snapshot_by_fingerprint
    from core.market_data_provider_snapshot import ProviderArtifactEvidence, build_provider_snapshot_payload
    from services.downloader.market_data_ledger import MarketDataJobLedger
    from types import SimpleNamespace
    from core.market_data_research_materialization import validate_research_v2_materialization_file_integrity
    from core.market_data_research_promotion import (
        discover_published_research_v2_promotion_fingerprints,
        get_effective_research_data_generation,
    )
    from core.market_data_research_storage_contract import (
        RESEARCH_MARKET_DATA_V2_PROMOTIONS_DIRNAME,
        RESEARCH_MARKET_DATA_V2_RELATIVE_ROOT,
        resolve_research_v2_compatibility_dataset_dir,
    )
    from core.runtime_domains import assert_runtime_write_path_is_not_research_dataset

    case_id = "MARKET_DATA_ROUNDS_1_16_REPAIR3"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    # Market Data SHA256 validity is owned once by file_integrity. Existing
    # domain entrypoints preserve their paths and diagnostic wording.
    valid_upper = "ABCDEF09" * 8
    valid_lower = valid_upper.lower()
    check("shared_sha256_normalizes_case_whitespace", valid_lower,
          require_sha256_hex(f" {valid_upper} ", field="snapshot"))
    malformed_tokens = (
        ("empty", ""),
        ("short", "0" * 63),
        ("long", "0" * 65),
        ("non_hex_ascii", "g" * 64),
        ("non_hex_fullwidth", "０" * 64),
        ("path_separator", "0" * 63 + "/"),
    )
    for label, bad in malformed_tokens:
        check(f"shared_sha256_rejects_invalid_{label}", False, is_sha256_hex(bad))
        check(f"shared_sha256_validation_fails_closed_{label}", True,
              raises_expected(ValueError, lambda value=bad: require_sha256_hex(value, field="snapshot")))
    check("shared_sha256_accepts_lower_digest", True, is_sha256_hex(valid_lower))
    check("materialization_sha_uses_shared_canonical_digest", valid_lower,
          require_materialization_sha(f" {valid_upper} ", field="freeze_candidate_fingerprint"))
    check("promotion_sha_uses_shared_canonical_digest", valid_lower,
          require_promotion_sha(f" {valid_upper} ", field="freeze_candidate_fingerprint"))

    def _error_text(probe):
        try:
            probe()
        except ValueError as exc:
            return str(exc)
        return "(not rejected)"

    check("materialization_sha_preserves_domain_error", "freeze_candidate_fingerprint 必須是 64-char SHA256",
          _error_text(lambda: require_materialization_sha("x" * 64, field="freeze_candidate_fingerprint")))
    check("promotion_sha_preserves_domain_error", "freeze_candidate_fingerprint 必須是 64-char SHA256",
          _error_text(lambda: require_promotion_sha("x" * 64, field="freeze_candidate_fingerprint")))

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        legacy_full = root / "data" / "tw_stock_data_vip"
        legacy_reduced = root / "data" / "tw_stock_data_vip_reduced"
        v2_root = root / RESEARCH_MARKET_DATA_V2_RELATIVE_ROOT
        trading_root = root / "data" / "trading" / "tw_stock_data_vip"
        for path in (legacy_full, legacy_reduced, v2_root, trading_root):
            path.mkdir(parents=True, exist_ok=True)

        check("bootstrap_path_uses_lower_canonical_digest", root / "data" / "market_data_v2" / "bootstrap" / valid_lower,
              resolve_market_data_bootstrap_archive_dir(root, valid_upper))
        check("trading_batch_path_uses_lower_canonical_digest", root / "data" / "trading" / "market_data_v2" / "batches" / valid_lower,
              resolve_trading_market_data_v2_batch_dir(root, valid_upper))
        check("research_candidate_path_uses_lower_canonical_digest", v2_root / "candidates" / valid_lower,
              resolve_research_v2_candidate_dir(root, valid_upper))
        check("bootstrap_rejects_nonhex_digest", True,
              raises_expected(ValueError, lambda: resolve_market_data_bootstrap_archive_dir(root, "z" * 64)))
        check("trading_batch_rejects_nonhex_digest", True,
              raises_expected(ValueError, lambda: resolve_trading_market_data_v2_batch_dir(root, "z" * 64)))
        check("research_candidate_rejects_nonhex_digest", True,
              raises_expected(ValueError, lambda: resolve_research_v2_candidate_dir(root, "z" * 64)))
        check("research_freeze_rejects_nonhex_scope_digest", True,
              raises_expected(ValueError, lambda: build_research_v2_required_common_complete(
                  trading_dates=("2026-03-02",), complete_dates_by_dataset={},
                  required_cutoff="2026-03-02", research_scope_contract_fingerprint="z" * 64,
              )))
        check("provider_snapshot_lookup_rejects_nonhex_digest", True,
              raises_expected(ValueError, lambda: find_ready_provider_snapshot_by_fingerprint(root, "z" * 64)))

        request_id = "a" * 64
        snapshot_manifest = SimpleNamespace(
            requests=(SimpleNamespace(request_id=request_id),), total_requests=1,
            as_of_date="2026-03-02", registry_fingerprint="b" * 64,
            manifest_fingerprint="c" * 64, historical_instrument_count=1,
        )
        valid_artifact = ProviderArtifactEvidence(
            request_id=request_id, dataset="TaiwanStockTradingDate", row_count=1,
            content_sha256=valid_lower,
        )
        snapshot = build_provider_snapshot_payload(
            manifest=snapshot_manifest, artifacts=(valid_artifact,), finalized_at="2026-03-02T00:00:00+00:00",
        )
        check("provider_snapshot_canonical_identity_matches_unchanged_hash",
              canonical_json_sha256({key: value for key, value in snapshot.items()
                                     if key not in {"snapshot_fingerprint", "finalized_at"}}),
              snapshot["snapshot_fingerprint"])
        check("provider_snapshot_rejects_nonhex_content_digest", True,
              raises_expected(ValueError, lambda: build_provider_snapshot_payload(
                  manifest=snapshot_manifest,
                  artifacts=(ProviderArtifactEvidence(
                      request_id=request_id, dataset="TaiwanStockTradingDate", row_count=1,
                      content_sha256="z" * 64,
                  ),),
                  finalized_at="2026-03-02T00:00:00+00:00",
              )))

        ledger = MarketDataJobLedger(root / "state" / "synthetic_sha256.sqlite3")
        check("market_data_ledger_accepts_valid_unregistered_fingerprint", None,
              ledger.find_unique_workload_id_by_manifest_fingerprint(valid_upper))
        check("market_data_ledger_rejects_nonhex_manifest_fingerprint", True,
              raises_expected(ValueError, lambda: ledger.find_unique_workload_id_by_manifest_fingerprint("z" * 64)))
        ledger_artifact_row = {
            "workload_id": "synthetic", "request_id": request_id, "ordinal": 0,
            "dataset": "TaiwanStockTradingDate", "bootstrap_mode": "single_full_range",
            "data_id": None, "start_date": None, "end_date": None,
            "row_count": 1, "content_sha256": valid_upper, "completed_at": None,
        }
        check("market_data_ledger_content_sha_normalization", valid_lower,
              MarketDataJobLedger._committed_artifacts_from_rows((ledger_artifact_row,))[0].content_sha256)
        check("market_data_ledger_rejects_nonhex_content_digest", True,
              raises_expected(ValueError, lambda: MarketDataJobLedger._committed_artifacts_from_rows((
                  {**ledger_artifact_row, "content_sha256": "z" * 64},
              ))))

        blocked = []
        for path in (legacy_full / "x.csv", legacy_reduced / "x.csv", v2_root / "x.bin"):
            try:
                assert_runtime_write_path_is_not_research_dataset(root, path)
            except RuntimeError:
                blocked.append(path)
        check("write_guard_protects_all_legacy_and_v2_research_roots_independent_of_active_generation", 3, len(blocked))
        trading_allowed = True
        try:
            assert_runtime_write_path_is_not_research_dataset(root, trading_root / "x.csv")
        except RuntimeError:
            trading_allowed = False
        check("write_guard_still_allows_trading_namespace", True, trading_allowed)

        promotions_root = root / RESEARCH_MARKET_DATA_V2_RELATIVE_ROOT / RESEARCH_MARKET_DATA_V2_PROMOTIONS_DIRNAME
        promotions_root.mkdir(parents=True, exist_ok=True)
        (promotions_root / ".staged-crash.tmp").mkdir()
        check("hidden_stage_directory_is_not_published_promotion_truth", (), discover_published_research_v2_promotion_fingerprints(root))
        check("stage_only_state_preserves_never_promoted_v1_fallback", RESEARCH_DATA_GENERATION_V1, get_effective_research_data_generation(root).generation_id)

        published_fp = "a" * 64
        (promotions_root / published_fp).mkdir()
        check("final_fingerprint_directory_is_durable_promotion_state_evidence", (published_fp,), discover_published_research_v2_promotion_fingerprints(root))
        missing_pointer_blocked = raises_expected(RuntimeError, lambda: get_effective_research_data_generation(root))
        check("published_promotion_without_pointer_fails_closed", True, missing_pointer_blocked)
        (promotions_root / published_fp).rmdir()

        materialization_fp = "b" * 64
        dataset_dir = resolve_research_v2_compatibility_dataset_dir(root, materialization_fp)
        dataset_dir.mkdir(parents=True, exist_ok=True)
        csv_path = dataset_dir / "0050.csv"
        original = b"Date,Close\n2026-03-02,100\n"
        csv_path.write_bytes(original)
        files = [{
            "ticker": "0050",
            "relative_path": "0050.csv",
            "row_count": 1,
            "size_bytes": len(original),
            "content_sha256": compute_file_sha256(csv_path),
        }]
        payload = {"files": files, "dataset_inventory_sha256": canonical_json_sha256(files)}
        validated_dir = validate_research_v2_materialization_file_integrity(
            root, materialization_fingerprint=materialization_fp, payload=payload
        )
        check("content_addressed_materialization_integrity_accepts_exact_bytes", dataset_dir, validated_dir)
        tampered = original.replace(b",100\n", b",999\n")
        check("same_length_tamper_fixture_preserves_size", len(original), len(tampered))
        csv_path.write_bytes(tampered)
        content_tamper_blocked = raises_expected(ValueError, lambda: validate_research_v2_materialization_file_integrity(
                root, materialization_fingerprint=materialization_fp, payload=payload
            ))
        check("content_addressed_integrity_rejects_same_size_byte_tamper", True, content_tamper_blocked)

    summary.update({"checks": len(results), "repair_round": 3})
    return results, summary



def validate_market_data_rounds_1_16_repair4_downstream_generation_identity_contract_case(_base_params):
    """Repair-4 generic downstream identity invariants across Optimizer, Compare and BQ."""

    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest.mock import patch

    from config.market_data import RESEARCH_DATA_GENERATION_V2, RESEARCH_REQUIRED_CUTOFF
    from core.dataset_profiles import (
        build_dataset_generation_identity,
        get_dataset_generation_namespace,
    )
    from core.market_data_contract import ResearchDataGenerationContract
    from core.walk_forward_policy import (
        build_optimizer_effective_policy_fingerprint,
        build_optimizer_runtime_policy,
        load_walk_forward_policy,
    )
    from filters.breakout_quality.paths import (
        resolve_existing_filter_artifact_paths,
        resolve_filter_model_dir,
        resolve_filter_output_dir,
    )
    from services.optimizer.application import _build_optimizer_study_db_file_path
    from services.research.strategy_compare_reuse import (
        _find_reusable_baseline_source,
        _find_reusable_pair,
        _find_reusable_pair_with_archived_source,
        _legacy_pair_score_projection_matches_current,
        _pair_cache_fingerprint_from_payload,
        _research_dataset_generation_identity_matches_current,
        _resolve_completed_pair_continuous_score_binding,
    )
    from core.strategy_comparison import StrategyComparisonArm
    from filters.breakout_quality.ranking_score_store import (
        SCORE_SOURCE_CONTINUOUS_RANKER_OOS,
        SCORE_SOURCE_SELECTION_POINT_IN_TIME,
    )
    from filters.breakout_quality.strategy_compare_sources import (
        OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF,
    )
    from filters.breakout_quality.strategy_rule_policies import (
        ALL_RULE_FILTERS_OFF_OVERRIDES,
    )

    case_id = "MARKET_DATA_ROUNDS_1_16_REPAIR4"
    results, summary, check, check_true = bind_synthetic_case(case_id, 'market_data', training_performed=False)

    active = ResearchDataGenerationContract(
        generation_id=RESEARCH_DATA_GENERATION_V2,
        status="active_frozen",
        lifecycle="immutable",
        cutoff_mode="fixed",
        cutoff=RESEARCH_REQUIRED_CUTOFF,
        required_cutoff=RESEARCH_REQUIRED_CUTOFF,
        universe_mode="daily_pit_eligibility",
    )

    def promoted(materialization_char: str):
        materialization_fp = materialization_char * 64
        promotion_fp = ("a" if materialization_char != "a" else "b") * 64
        payload = {
            "required_source_projection_fingerprint": "c" * 64,
            "adjusted_price_revision_proof_fingerprint": "d" * 64,
        }
        return SimpleNamespace(
            promotion_fingerprint=promotion_fp,
            materialization_fingerprint=materialization_fp,
            frozen_cutoff=RESEARCH_REQUIRED_CUTOFF,
            payload=payload,
        )

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with patch(
            "core.market_data_research_promotion.get_effective_research_data_generation",
            return_value=active,
        ), patch(
            "core.market_data_research_promotion.load_active_research_v2_promotion",
            return_value=promoted("1"),
        ):
            identity_a = build_dataset_generation_identity(root, "full")
            namespace_a = get_dataset_generation_namespace(root, "full")

        with patch(
            "core.market_data_research_promotion.get_effective_research_data_generation",
            return_value=active,
        ), patch(
            "core.market_data_research_promotion.load_active_research_v2_promotion",
            return_value=promoted("2"),
        ):
            identity_b = build_dataset_generation_identity(root, "full")
            namespace_b = get_dataset_generation_namespace(root, "full")

        check("canonical_v2_generation_identity_changes_with_materialized_truth", False, identity_a["identity_fingerprint"] == identity_b["identity_fingerprint"])
        check("canonical_v2_generation_namespace_changes_with_materialized_truth", False, namespace_a == namespace_b)
        check("canonical_generation_namespace_uses_complete_sha_identity", 64, len(str(namespace_a).split("research_v2_", 1)[1]))

        base_policy = load_walk_forward_policy(Path(__file__).resolve().parents[2])
        runtime_policy = build_optimizer_runtime_policy(
            base_policy, "study", latest_data_date=RESEARCH_REQUIRED_CUTOFF, study_scope="full"
        )
        legacy_fp = build_optimizer_effective_policy_fingerprint(runtime_policy)["fingerprint_sha256"]
        runtime_a = dict(runtime_policy)
        runtime_a["research_dataset_generation_identity"] = identity_a
        runtime_b = dict(runtime_policy)
        runtime_b["research_dataset_generation_identity"] = identity_b
        fp_a = build_optimizer_effective_policy_fingerprint(runtime_a)["fingerprint_sha256"]
        fp_b = build_optimizer_effective_policy_fingerprint(runtime_b)["fingerprint_sha256"]
        check("optimizer_v2_policy_identity_differs_from_legacy_v1", False, fp_a == legacy_fp)
        check("optimizer_different_v2_generations_cannot_share_policy_fingerprint", False, fp_a == fp_b)

        legacy_db = _build_optimizer_study_db_file_path(
            output_dir=str(root / "outputs" / "ml_optimizer"), dataset_profile_key="full", study_scope="full"
        )
        v2_db = _build_optimizer_study_db_file_path(
            output_dir=str(root / "outputs" / "ml_optimizer"),
            dataset_profile_key="full",
            study_scope="full",
            dataset_generation_namespace=namespace_a,
        )
        check("optimizer_v1_study_db_path_remains_legacy_compatible", "optimizer_study_full_full.db", Path(legacy_db).name)
        check("optimizer_v2_study_db_is_generation_scoped", True, namespace_a in Path(v2_db).name)

        settings_payload = {
            "dataset": "full",
            "param_policy": "base-finalist-best",
            "max_positions": 10,
            "rotation": "off",
            "parameter_sources": {
                "p": {
                    "path_template": "x",
                    "identity_manifest_path": None,
                    "trained_with_dl_id": None,
                }
            },
            "dl_sources": {},
        }
        off_arm = {
            "arm_id": "off", "param_source": "p", "param_policy": "base-finalist-best",
            "rule_policy": "all_off", "dl_enabled": False, "dl_id": None, "dl_runtime_mode": None,
        }
        on_arm = dict(off_arm, arm_id="on")
        common = dict(
            settings_payload=settings_payload,
            artifact_identities={},
            comparison_period={"start": "2021-01-01", "end": RESEARCH_REQUIRED_CUTOFF},
            off_arm_payload=off_arm,
            on_arm_payload=on_arm,
            engine_schema_version=1,
            parameter_evaluation_sha256="e" * 64,
        )
        compare_legacy = _pair_cache_fingerprint_from_payload(**common)
        compare_a = _pair_cache_fingerprint_from_payload(**common, dataset_generation_identity=identity_a)
        compare_b = _pair_cache_fingerprint_from_payload(**common, dataset_generation_identity=identity_b)
        check("strategy_compare_v2_pair_cache_cannot_reuse_legacy_v1_identity", False, compare_a == compare_legacy)
        check("strategy_compare_different_v2_generations_cannot_share_pair_cache", False, compare_a == compare_b)

        legacy_generation_status = {}
        v2_generation_status = {"research_dataset_generation_identity": identity_a}
        run_bound_checks(
            check,
            (
                ('strategy_compare_legacy_generation_missing_on_both_sides_remains_reusable', True, _research_dataset_generation_identity_matches_current(status=legacy_generation_status, run_payload={}),),
                ('strategy_compare_v2_rejects_legacy_completed_result_without_generation_identity', False, _research_dataset_generation_identity_matches_current(status=v2_generation_status, run_payload={}),),
                ('strategy_compare_legacy_current_rejects_generation_scoped_completed_result', False, _research_dataset_generation_identity_matches_current(status=legacy_generation_status, run_payload={'research_dataset_generation_identity': identity_a}),),
                ('strategy_compare_same_v2_generation_result_is_reusable', True, _research_dataset_generation_identity_matches_current(status=v2_generation_status, run_payload={'research_dataset_generation_identity': identity_a}),),
                ('strategy_compare_different_v2_generation_result_is_not_reusable', False, _research_dataset_generation_identity_matches_current(status=v2_generation_status, run_payload={'research_dataset_generation_identity': identity_b}),),
            ),
        )

        off_arm_obj = StrategyComparisonArm(
            arm_id="off", enabled=True, name="OFF", description="synthetic",
            param_source="p", param_policy="base-finalist-best", rule_policy="all_off",
            dl_enabled=False, dl_id=None, dl_runtime_mode=None,
        )
        on_arm_obj = StrategyComparisonArm(
            arm_id="on", enabled=True, name="ON", description="synthetic",
            param_source="p", param_policy="base-finalist-best", rule_policy="all_off",
            dl_enabled=True, dl_id="dl", dl_runtime_mode="filter",
        )
        period = {"start": "2021-01-01", "end": RESEARCH_REQUIRED_CUTOFF}
        param_sha = "f" * 64
        baseline_root = root / "baseline_reuse_generation_guard"
        baseline_run = baseline_root / "outputs" / "strategy_compare" / "runs" / "legacy_run"
        baseline_pair = baseline_run / "pairs" / "baseline"
        baseline_pair.mkdir(parents=True)
        baseline_metadata = {
            "dataset": "full",
            "params_file_sha256": param_sha,
            "requested_param_policy": "base-finalist-best",
            "param_evaluation_mode": "rolling",
            "optional_entry_filter_policy": OPTIONAL_ENTRY_FILTER_POLICY_ALL_OFF,
            "shared_param_overrides": dict(ALL_RULE_FILTERS_OFF_OVERRIDES),
            "max_positions": 10,
            "enable_rotation": False,
            "comparison_period": period,
        }
        baseline_pair_payload = {
            "no_filter": {"total_return_pct": 1.0}, "metadata": baseline_metadata,
        }
        (baseline_pair / "strategy_comparison.json").write_text(
            __import__("json").dumps(baseline_pair_payload),
            encoding="utf-8",
        )
        for name in (
            "strategy_comparison.md", "yearly_returns_comparison.csv",
            "no_filter_equity.csv", "no_filter_trades.csv",
            "no_filter_daily_capacity.csv", "no_filter_orderable_candidates.csv",
        ):
            (baseline_pair / name).write_text("synthetic\n", encoding="utf-8")
        baseline_settings = SimpleNamespace(
            preparation=SimpleNamespace(reuse_completed_results=True),
            output_root="outputs/strategy_compare", reuse_output_roots=(),
            dataset="full", param_policy="base-finalist-best",
            max_positions=10, rotation="off",
            parameter_sources={"p": SimpleNamespace(canonical_evaluation_mode="rolling")},
        )
        baseline_status = {"market_execution_inputs": {"synthetic_execution_contract": "P1P2P3-v1"},
            "resolved_arm_parameter_identities": {"off": {"sha256": param_sha}},
            "comparison_period": period,
        }
        baseline_run_payload = {"market_execution_inputs": {"synthetic_execution_contract": "P1P2P3-v1"},
            "status": "COMPLETED", "pairs": {baseline_pair.name: baseline_pair_payload},
        }
        (baseline_run / "strategy_comparison.json").write_text(
            __import__("json").dumps(baseline_run_payload), encoding="utf-8"
        )
        legacy_baseline = _find_reusable_baseline_source(
            root=baseline_root, settings=baseline_settings,
            status=baseline_status, off_arm=off_arm_obj,
        )
        check("strategy_compare_legacy_shared_baseline_reuse_remains_compatible",
            baseline_pair, legacy_baseline,
        )
        v2_baseline_status = {
            **baseline_status, "research_dataset_generation_identity": identity_a,
        }
        check("strategy_compare_v2_shared_baseline_cannot_reuse_legacy_v1_pair",
            None,
            _find_reusable_baseline_source(
                root=baseline_root, settings=baseline_settings,
                status=v2_baseline_status, off_arm=off_arm_obj,
            ),
        )
        (baseline_run / "strategy_comparison.json").write_text(
            __import__("json").dumps({
                **baseline_run_payload,
                "research_dataset_generation_identity": identity_a,
            }),
            encoding="utf-8",
        )
        check("strategy_compare_same_v2_generation_shared_baseline_reuse_is_allowed",
            baseline_pair,
            _find_reusable_baseline_source(
                root=baseline_root, settings=baseline_settings,
                status=v2_baseline_status, off_arm=off_arm_obj,
            ),
        )
        different_v2_status = {
            **baseline_status, "research_dataset_generation_identity": identity_b,
        }
        check("strategy_compare_different_v2_generation_shared_baseline_reuse_is_blocked",
            None,
            _find_reusable_baseline_source(
                root=baseline_root, settings=baseline_settings,
                status=different_v2_status, off_arm=off_arm_obj,
            ),
        )

        # All completed-result fallback consumers must short-circuit on generation
        # mismatch before score equivalence or archived provenance can authorize reuse.
        with patch(
            "services.research.strategy_compare_reuse._settings_core_matches_archived_pair",
            side_effect=AssertionError("generation guard did not short-circuit legacy projection"),
        ):
            legacy_projection_allowed = _legacy_pair_score_projection_matches_current(
                root=root, settings=baseline_settings, status=v2_generation_status,
                run_payload={}, pair_dir=root, off_arm=off_arm_obj, on_arm=on_arm_obj,
                stored_settings={}, stored_off={}, stored_on={}, pair_metadata={},
            )
        check("strategy_compare_legacy_projection_fallback_rejects_cross_generation_before_score_equivalence",
            False, legacy_projection_allowed,
        )

        archived_root = root / "archived_pair_generation_guard"
        archived_run = archived_root / "outputs" / "strategy_compare" / "runs" / "legacy_run"
        archived_run.mkdir(parents=True)
        (archived_run / "strategy_comparison.json").write_text(
            __import__("json").dumps({"market_execution_inputs": {"synthetic_execution_contract": "P1P2P3-v1"}, "status": "COMPLETED"}), encoding="utf-8"
        )
        archived_settings = SimpleNamespace(
            preparation=SimpleNamespace(reuse_completed_results=True),
            output_root="outputs/strategy_compare", reuse_output_roots=(),
            dl_sources={"dl": SimpleNamespace(score_source=SCORE_SOURCE_SELECTION_POINT_IN_TIME)},
        )
        archived_status = {"market_execution_inputs": {"synthetic_execution_contract": "P1P2P3-v1"},
            "dl_sources": {"dl": {"ready": False}},
            "resolved_arm_parameter_identities": {"on": {"sha256": param_sha}},
            "comparison_period": period,
            "research_dataset_generation_identity": identity_a,
        }
        with patch(
            "services.research.strategy_compare_reuse._settings_core_matches_archived_pair",
            side_effect=AssertionError("generation guard did not short-circuit archived fallback"),
        ):
            archived_reuse = _find_reusable_pair_with_archived_source(
                root=archived_root, settings=archived_settings, status=archived_status,
                off_arm=off_arm_obj, on_arm=on_arm_obj,
            )
        check("strategy_compare_archived_completed_pair_fallback_rejects_cross_generation_first",
            None, archived_reuse,
        )

        normal_pair_settings = SimpleNamespace(
            preparation=SimpleNamespace(reuse_completed_results=True),
            output_root="outputs/strategy_compare", reuse_output_roots=(),
            dl_sources={"dl": SimpleNamespace(score_source=SCORE_SOURCE_SELECTION_POINT_IN_TIME)},
        )
        normal_pair_run = root / "normal_pair_generation_guard" / "outputs" / "strategy_compare" / "runs" / "legacy_run"
        normal_pair_run.mkdir(parents=True)
        (normal_pair_run / "strategy_comparison.json").write_text(
            __import__("json").dumps({"market_execution_inputs": {"synthetic_execution_contract": "P1P2P3-v1"},
                "status": "COMPLETED",
                "settings": {"arms": {"off": off_arm_obj.as_dict(), "on": on_arm_obj.as_dict()}},
                "pairs": {},
            }),
            encoding="utf-8",
        )
        normal_pair_settings.output_root = "outputs/strategy_compare"
        normal_pair_root = root / "normal_pair_generation_guard"
        with patch(
            "services.research.strategy_compare_reuse._current_pair_cache_fingerprint",
            return_value="expected",
        ), patch(
            "services.research.strategy_compare_reuse._stored_pair_group_id",
            side_effect=AssertionError("generation guard did not short-circuit normal pair reuse"),
        ), patch(
            "services.research.strategy_compare_reuse._find_reusable_pair_with_archived_source",
            return_value=None,
        ):
            normal_pair_reuse = _find_reusable_pair(
                root=normal_pair_root, settings=normal_pair_settings,
                status=v2_generation_status, off_arm=off_arm_obj, on_arm=on_arm_obj,
            )
        check("strategy_compare_normal_pair_scan_rejects_cross_generation_before_fallback_logic",
            None, normal_pair_reuse,
        )

        frozen_score_run = root / "frozen_score_generation_guard"
        frozen_score_run.mkdir(parents=True)
        (frozen_score_run / "strategy_comparison.json").write_text(
            __import__("json").dumps({"market_execution_inputs": {"synthetic_execution_contract": "P1P2P3-v1"}, "status": "COMPLETED"}), encoding="utf-8"
        )
        continuous_source = SimpleNamespace(
            score_source=SCORE_SOURCE_CONTINUOUS_RANKER_OOS,
            as_dict=lambda: {
                "filter_id": "f", "model_architecture": "a",
                "experiment_profile": "p", "threshold": None,
                "score_source": SCORE_SOURCE_CONTINUOUS_RANKER_OOS,
            },
        )
        frozen_settings = SimpleNamespace(dl_sources={"dl": continuous_source})
        frozen_diagnostics = []
        with patch(
            "services.research.strategy_compare_reuse._continuous_score_provenance_entries",
            return_value=({
                "source_run_dir": frozen_score_run,
                "source_group_id": "legacy",
            },),
        ):
            frozen_binding = _resolve_completed_pair_continuous_score_binding(
                root=root, settings=frozen_settings,
                status={
                    "research_dataset_generation_identity": identity_a,
                    "dl_sources": {"dl": {"files": {}}},
                    "comparison_period": period,
                },
                replay_cache={}, dl_id="dl", diagnostics=frozen_diagnostics,
            )
        check("strategy_compare_frozen_score_recovery_rejects_cross_generation_completed_pair",
            None, frozen_binding,
        )
        check("strategy_compare_frozen_score_recovery_reports_generation_mismatch",
            True, "COMPLETED_PAIR_DATASET_GENERATION_MISMATCH" in frozen_diagnostics,
        )

        legacy_model = resolve_filter_model_dir(root, "breakout_quality_v1", "inception_time_v1", "unique_group_sampling")
        legacy_output = resolve_filter_output_dir(root, "breakout_quality_v1")
        check("breakout_quality_v1_model_path_remains_legacy_namespace", False, "research_generations" in legacy_model.parts)
        check("breakout_quality_v1_output_path_remains_legacy_namespace", False, "research_generations" in legacy_output.parts)

        with patch("filters.breakout_quality.paths._research_generation_namespace", return_value=namespace_a):
            v2_model_a = resolve_filter_model_dir(root, "breakout_quality_v1", "inception_time_v1", "unique_group_sampling")
            v2_output_a = resolve_filter_output_dir(root, "breakout_quality_v1")
            legacy_manifest = legacy_model / "manifest.json"
            legacy_manifest.parent.mkdir(parents=True, exist_ok=True)
            legacy_manifest.write_text("{}", encoding="utf-8")
            existing_v2 = resolve_existing_filter_artifact_paths(
                root, "breakout_quality_v1", "inception_time_v1", "unique_group_sampling"
            )
        with patch("filters.breakout_quality.paths._research_generation_namespace", return_value=namespace_b):
            v2_model_b = resolve_filter_model_dir(root, "breakout_quality_v1", "inception_time_v1", "unique_group_sampling")

        check("breakout_quality_v2_model_artifact_is_generation_scoped", True, namespace_a in v2_model_a.parts)
        check("breakout_quality_v2_dataset_output_is_generation_scoped", True, namespace_a in v2_output_a.parts)
        check("breakout_quality_different_v2_generations_have_distinct_paths", False, v2_model_a == v2_model_b)
        check("breakout_quality_v2_never_falls_back_to_v1_artifact_path", v2_model_a, existing_v2.model_dir)

    summary.update({"checks": len(results), "repair_round": 4})
    return results, summary



def validate_market_data_v2_trading_historical_latest_view_contract_case(_base_params):
    """Round-4 Trading V2 read seam keeps history PIT-local and overlay/latest semantics deterministic."""

    from pathlib import Path

    import pandas as pd

    from core.market_data_trading_view import (
        TRADING_V2_CURRENT_EXECUTION_POOL_IS_TRAINING_SOURCE,
        TRADING_V2_HISTORICAL_MEMBERSHIP_SOURCE,
        TRADING_V2_VIEW_ROLE,
        merge_market_data_v2_fragments,
        resolve_trading_v2_training_horizon,
        trading_v2_view_contract_fingerprint,
        trading_v2_view_contract_payload,
    )

    case_id = "MARKET_DATA_V2_TRADING_HISTORICAL_LATEST_VIEW"
    results, summary, check, check_true = bind_synthetic_case(
        case_id, "market_data", training_performed=False
    )

    contract = trading_v2_view_contract_payload()
    check("trading_v2_view_role_is_latest_operational_view", "latest_operational_view", TRADING_V2_VIEW_ROLE)
    check(
        "historical_membership_source_is_neutral_daily_pit_ssot",
        "neutral_daily_pit_market_universe",
        TRADING_V2_HISTORICAL_MEMBERSHIP_SOURCE,
    )
    check(
        "current_execution_pool_is_never_historical_training_source",
        False,
        TRADING_V2_CURRENT_EXECUTION_POOL_IS_TRAINING_SOURCE,
    )
    check(
        "view_contract_explicitly_preserves_current_execution_authority",
        False,
        bool(contract.get("execution_authority_changes_in_this_contract")),
    )
    check("trading_v2_view_contract_has_content_identity", 64, len(trading_v2_view_contract_fingerprint()))

    horizon = resolve_trading_v2_training_horizon(
        provider_as_of_date="2026-03-02",
        required_datasets=("Price", "PriceAdj", "MarketValue"),
        dataset_state={
            "Price": {"last_ready_target_date": "2026-03-05"},
            "PriceAdj": {"last_ready_target_date": "2026-03-04"},
            "MarketValue": {"last_ready_target_date": "2026-03-06"},
        },
    )
    check("training_horizon_is_common_minimum_ready_date", "2026-03-04", horizon.training_through_date)
    check(
        "training_horizon_preserves_dataset_specific_ready_evidence",
        {"Price": "2026-03-05", "PriceAdj": "2026-03-04", "MarketValue": "2026-03-06"},
        dict(horizon.dataset_ready_through),
    )

    baseline_only = resolve_trading_v2_training_horizon(
        provider_as_of_date="2026-03-02",
        required_datasets=("PriceAdj", "NewFeature"),
        dataset_state={"PriceAdj": {"last_ready_target_date": "2026-03-05"}},
    )
    check(
        "provider_snapshot_is_minimum_complete_baseline_for_missing_operational_state",
        "2026-03-02",
        baseline_only.dataset_ready_through["NewFeature"],
    )
    stale_state = resolve_trading_v2_training_horizon(
        provider_as_of_date="2026-03-02",
        required_datasets=("PriceAdj",),
        dataset_state={"PriceAdj": {"last_ready_target_date": "2026-02-27"}},
    )
    check(
        "stale_operational_state_cannot_move_complete_provider_snapshot_backward",
        "2026-03-02",
        stale_state.training_through_date,
    )
    finalized_horizon = resolve_trading_v2_training_horizon(
        provider_as_of_date="2026-03-02",
        required_datasets=("Price", "PriceAdj", "MarketValue"),
        dataset_state={
            "Price": {"last_ready_target_date": "2026-03-06"},
            "PriceAdj": {"last_ready_target_date": "2026-03-06"},
            "MarketValue": {"last_ready_target_date": "2026-03-06"},
        },
        maximum_training_date="2026-03-04",
    )
    check(
        "finalized_consumer_horizon_caps_later_dataset_state_without_lookahead",
        {"Price": "2026-03-04", "PriceAdj": "2026-03-04", "MarketValue": "2026-03-04"},
        dict(finalized_horizon.dataset_ready_through),
    )

    base = pd.DataFrame(
        {
            "date": ["2026-03-01", "2026-03-02"],
            "stock_id": ["2330", "2330"],
            "close": [100.0, 101.0],
        }
    )
    overlay = pd.DataFrame(
        {
            "date": ["2026-03-02", "2026-03-03"],
            "stock_id": ["2330", "2330"],
            "close": [111.0, 112.0],
        }
    )
    merged = merge_market_data_v2_fragments(
        (base, overlay), primary_key=("date", "stock_id")
    )
    row_by_date = dict(zip(merged["date"].tolist(), merged["close"].tolist()))
    check("later_verified_overlay_restates_same_primary_key", 111.0, row_by_date["2026-03-02"])
    check("provider_history_not_touched_by_overlay_is_preserved", 100.0, row_by_date["2026-03-01"])
    check("new_overlay_date_extends_latest_view", 112.0, row_by_date["2026-03-03"])

    project_root = Path(__file__).resolve().parents[2]
    service_source = (project_root / "services" / "trading" / "market_data_v2_view.py").read_text(encoding="utf-8")
    check(
        "trading_v2_read_seam_reads_neutral_daily_pit_artifact",
        True,
        "read_market_data_v2_daily_pit_members" in service_source,
    )
    check(
        "trading_v2_read_seam_does_not_import_legacy_current_universe_owner",
        False,
        "services.downloader.universe" in service_source,
    )
    check(
        "trading_v2_read_seam_does_not_call_execution_pool_screening",
        False,
        "screen_daily_trading_execution_pool" in service_source,
    )
    check(
        "trading_v2_read_seam_supports_finalized_target_overlay_cutoff",
        True,
        "open_as_of_target" in service_source and "_overlay_target_date_cutoff" in service_source,
    )

    from core.file_integrity import canonical_json_sha256
    from core.market_data_trading_sync import TRADING_SYNC_VALIDATION_CONTRACT_VERSION
    from core.market_data_trading_storage_contract import (
        TRADING_MARKET_DATA_V2_SCHEMA_VERSION,
        validate_trading_sync_batch_manifest_payload,
        validate_trading_sync_batch_manifest_payload_for_read,
    )
    def _legacy_batch_payload(version: int) -> dict[str, object]:
        identity = {
            "schema_version": TRADING_MARKET_DATA_V2_SCHEMA_VERSION,
            "role": "trading_market_data_v2_archive_sync_batch",
            "status": "READY",
            "target_date": "2026-03-02",
            "base_as_of_date": "2026-03-02",
            "previous_sync_date": None,
            "base_provider_snapshot_fingerprint": "a" * 64,
            "base_provider_manifest_fingerprint": "b" * 64,
            "registry_fingerprint": "c" * 64,
            "batch_fingerprint": "d" * 64,
            "validation_contract_version": int(version),
            "request_count": 1,
            "request_ids": ["e" * 64],
        }
        return {**identity, "identity_fingerprint": canonical_json_sha256(identity)}

    for legacy_version in (1, 2):
        legacy_payload = _legacy_batch_payload(legacy_version)
        try:
            validate_trading_sync_batch_manifest_payload(legacy_payload)
        except ValueError:
            strict_accepts_legacy = False
        else:
            strict_accepts_legacy = True
        check(
            f"current_producer_validator_rejects_legacy_v{legacy_version}_batch",
            False,
            strict_accepts_legacy,
        )
        check(
            f"read_validator_accepts_immutable_legacy_v{legacy_version}_batch",
            legacy_payload,
            validate_trading_sync_batch_manifest_payload_for_read(legacy_payload),
        )

    pre_versioned_payload = _legacy_batch_payload(1)
    pre_versioned_payload.pop("validation_contract_version")
    pre_versioned_identity = {
        key: value for key, value in pre_versioned_payload.items() if key != "identity_fingerprint"
    }
    pre_versioned_payload["identity_fingerprint"] = canonical_json_sha256(pre_versioned_identity)
    try:
        validate_trading_sync_batch_manifest_payload(pre_versioned_payload)
    except ValueError:
        strict_accepts_pre_versioned = False
    else:
        strict_accepts_pre_versioned = True
    check(
        "current_producer_validator_rejects_pre_versioned_batch",
        False,
        strict_accepts_pre_versioned,
    )
    check(
        "read_validator_accepts_fingerprinted_pre_versioned_batch",
        pre_versioned_payload,
        validate_trading_sync_batch_manifest_payload_for_read(pre_versioned_payload),
    )

    downgraded_current_payload = _legacy_batch_payload(TRADING_SYNC_VALIDATION_CONTRACT_VERSION)
    downgraded_current_payload.pop("validation_contract_version")
    try:
        validate_trading_sync_batch_manifest_payload_for_read(downgraded_current_payload)
    except ValueError:
        downgraded_current_rejected = True
    else:
        downgraded_current_rejected = False
    check(
        "read_validator_rejects_version_field_deletion_without_matching_fingerprint",
        True,
        downgraded_current_rejected,
    )

    from types import SimpleNamespace
    from core.market_data_bootstrap_requests import BootstrapHttpRequest
    from services.downloader.market_data_integrity_audit import _verify_overlay_metadata

    pre_versioned_request = BootstrapHttpRequest(
        "TaiwanStockPriceAdj",
        "trading_recent_repair",
        None,
        "2026-03-02",
        "2026-03-02",
    )
    pre_versioned_metadata = {
        "batch_fingerprint": pre_versioned_payload["batch_fingerprint"],
        "registry_fingerprint": pre_versioned_payload["registry_fingerprint"],
        "base_provider_snapshot_fingerprint": pre_versioned_payload["base_provider_snapshot_fingerprint"],
        "base_provider_manifest_fingerprint": pre_versioned_payload["base_provider_manifest_fingerprint"],
        "request_id": pre_versioned_request.request_id,
        "dataset": pre_versioned_request.dataset,
        "bootstrap_mode": pre_versioned_request.bootstrap_mode,
        "data_id": pre_versioned_request.data_id,
        "start_date": pre_versioned_request.start_date,
        "end_date": pre_versioned_request.end_date,
    }
    pre_versioned_ledger_item = SimpleNamespace(to_request=lambda: pre_versioned_request)
    try:
        _verify_overlay_metadata(
            inspection=SimpleNamespace(metadata=pre_versioned_metadata),
            payload=pre_versioned_payload,
            ledger_item=pre_versioned_ledger_item,
        )
    except ValueError:
        audit_accepts_pre_versioned_metadata = False
    else:
        audit_accepts_pre_versioned_metadata = True
    check(
        "integrity_audit_accepts_matching_pre_versioned_artifact_metadata",
        True,
        audit_accepts_pre_versioned_metadata,
    )

    unexpected_versioned_metadata = dict(pre_versioned_metadata)
    unexpected_versioned_metadata["validation_contract_version"] = TRADING_SYNC_VALIDATION_CONTRACT_VERSION
    try:
        _verify_overlay_metadata(
            inspection=SimpleNamespace(metadata=unexpected_versioned_metadata),
            payload=pre_versioned_payload,
            ledger_item=pre_versioned_ledger_item,
        )
    except ValueError:
        audit_rejects_pre_versioned_metadata_drift = True
    else:
        audit_rejects_pre_versioned_metadata_drift = False
    check(
        "integrity_audit_rejects_versioned_metadata_under_pre_versioned_manifest",
        True,
        audit_rejects_pre_versioned_metadata_drift,
    )

    legacy_payload = _legacy_batch_payload(1)
    tampered_legacy = dict(legacy_payload)
    tampered_legacy["request_count"] = 2
    try:
        validate_trading_sync_batch_manifest_payload_for_read(tampered_legacy)
    except ValueError:
        tampered_rejected = True
    else:
        tampered_rejected = False
    check("read_validator_still_rejects_tampered_legacy_batch", True, tampered_rejected)
    for unsupported_version in (0, TRADING_SYNC_VALIDATION_CONTRACT_VERSION + 1):
        unsupported_payload = _legacy_batch_payload(unsupported_version)
        try:
            validate_trading_sync_batch_manifest_payload_for_read(unsupported_payload)
        except ValueError:
            unsupported_rejected = True
        else:
            unsupported_rejected = False
        check(
            f"read_validator_rejects_unsupported_contract_v{unsupported_version}",
            True,
            unsupported_rejected,
        )

    # Exercise the actual read seam over one immutable Provider Snapshot plus one
    # completed Trading overlay.  This covers read-only ledger validation and
    # ensures incomplete/raw batch files are not the source of latest truth.
    from datetime import datetime, timedelta, timezone
    from tempfile import TemporaryDirectory

    from core.file_integrity import atomic_write_json, canonical_json_sha256, compute_file_sha256
    from core.market_data_bootstrap_requests import BootstrapHttpRequest, BootstrapRequestManifest
    from core.market_data_trading_storage_contract import (
        build_trading_sync_batch_manifest_payload,
        resolve_trading_market_data_v2_batch_manifest_path,
        resolve_trading_market_data_v2_ledger_path,
        resolve_trading_market_data_v2_request_path,
    )
    from core.market_data_trading_sync import (
        TRADING_SYNC_VALIDATION_CONTRACT_VERSION,
        TradingSyncRequestManifest,
    )
    from services.downloader.market_data_ledger import MarketDataJobLedger
    from services.trading.market_data_v2_view import TradingMarketDataV2View

    with TemporaryDirectory(prefix="market_data_v2_trading_view_") as temp_dir:
        root = Path(temp_dir)
        provider_request = BootstrapHttpRequest(
            "TaiwanStockPriceAdj",
            "per_instrument_full_range",
            "2330",
            "2026-03-01",
            "2026-03-02",
        )
        provider_raw_request = BootstrapHttpRequest(
            "TaiwanStockPrice",
            "per_instrument_full_range",
            "2330",
            "2026-03-01",
            "2026-03-02",
        )
        registry_fp = canonical_json_sha256({"registry": "round4-synthetic"})
        provider_manifest_fp = canonical_json_sha256({
            "provider_requests": [provider_request.request_id, provider_raw_request.request_id]
        })
        provider_manifest = BootstrapRequestManifest(
            as_of_date="2026-03-02",
            full_range_start="2026-03-01",
            registry_fingerprint=registry_fp,
            manifest_fingerprint=provider_manifest_fp,
            historical_instrument_count=1,
            requests=(provider_request, provider_raw_request),
        )
        provider_frames = {
            provider_request.request_id: pd.DataFrame({
                "date": ["2026-03-01", "2026-03-02"],
                "stock_id": ["2330", "2330"],
                "open": [100.0, 101.0],
                "max": [102.0, 103.0],
                "min": [99.0, 100.0],
                "close": [101.0, 102.0],
            }),
            provider_raw_request.request_id: pd.DataFrame({
                "date": ["2026-03-01", "2026-03-02"],
                "stock_id": ["2330", "2330"],
                "Trading_Volume": [1000000, 1100000],
            }),
        }
        provider_payload, _unused_reader = _publish_ready_provider_snapshot_fixture(
            root=root,
            manifest=provider_manifest,
            manifest_fingerprint=provider_manifest_fp,
            frame_by_request=provider_frames,
            owner_id="round4-provider",
            started_at=datetime(2026, 3, 2, tzinfo=timezone.utc),
            finalized_at="2026-03-02T00:00:05+00:00",
            missing_columns_message="synthetic provider columns missing",
        )

        overlay_request = BootstrapHttpRequest(
            "TaiwanStockPriceAdj",
            "trading_recent_repair",
            None,
            "2026-03-02",
            "2026-03-02",
        )
        batch_fp = canonical_json_sha256({"overlay_request": overlay_request.request_id})
        trading_manifest = TradingSyncRequestManifest(
            as_of_date="2026-03-02",
            full_range_start="2026-03-02",
            registry_fingerprint=registry_fp,
            manifest_fingerprint=batch_fp,
            historical_instrument_count=1,
            requests=(overlay_request,),
            base_provider_snapshot_fingerprint=str(provider_payload["snapshot_fingerprint"]),
            base_provider_manifest_fingerprint=provider_manifest_fp,
            base_as_of_date="2026-03-02",
            previous_sync_date=None,
            validation_contract_version=TRADING_SYNC_VALIDATION_CONTRACT_VERSION,
        )
        atomic_write_json(
            resolve_trading_market_data_v2_batch_manifest_path(root, batch_fp),
            build_trading_sync_batch_manifest_payload(trading_manifest),
        )
        overlay_ledger = MarketDataJobLedger(
            resolve_trading_market_data_v2_ledger_path(root, batch_fp),
            workload_namespace="market_data_v2_trading_sync",
        )
        now = datetime(2026, 3, 2, 0, 1, tzinfo=timezone.utc)
        workload_id = overlay_ledger.seed_manifest(trading_manifest, now=now)
        job = overlay_ledger.claim_next_job(
            workload_id,
            owner_id="round4-overlay",
            now=now,
            lease_until=now + timedelta(minutes=5),
        )
        if job is None:
            raise AssertionError("synthetic Trading overlay job was not claimable")
        overlay_path = resolve_trading_market_data_v2_request_path(root, batch_fp, overlay_request)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        overlay_path.write_bytes(b"round4-overlay\n")
        overlay_ledger.mark_done(
            workload_id,
            overlay_request.request_id,
            row_count=1,
            content_sha256=compute_file_sha256(overlay_path),
            now=now + timedelta(seconds=1),
        )
        overlay_ledger.set_workload_status(
            workload_id, status="DONE", now=now + timedelta(seconds=2)
        )
        frames = {
            **provider_frames,
            overlay_request.request_id: pd.DataFrame({
                "date": ["2026-03-02"],
                "stock_id": ["2330"],
                "open": [110.0],
                "max": [112.0],
                "min": [109.0],
                "close": [111.0],
            }),
        }

        def frame_reader(path, columns=None):
            frame = frames[path.stem].copy()
            if columns:
                frame = frame.loc[:, list(columns)]
            return frame

        view = TradingMarketDataV2View.open(root, frame_reader=frame_reader)
        latest = view.read_dataset_frame(
            "TaiwanStockPriceAdj", columns=("date", "stock_id", "close")
        )
        check(
            "actual_trading_v2_view_composes_provider_and_verified_overlay",
            [
                {"date": "2026-03-01", "stock_id": "2330", "close": 101.0},
                {"date": "2026-03-02", "stock_id": "2330", "close": 111.0},
            ],
            latest.to_dict("records"),
        )
        identity = view.view_identity(required_datasets=("TaiwanStockPriceAdj",))
        check(
            "actual_view_identity_pins_overlay_and_rejects_execution_pool_as_history",
            (False, [batch_fp]),
            (
                bool(identity["current_execution_pool_used_for_historical_membership"]),
                list(identity["overlay_batch_fingerprints"]),
            ),
        )

        # Regression: Due/Auto Sync records READY per dataset, not per whole
        # multi-dataset batch. If PriceAdj completes but an unrelated dataset is
        # still waiting for quota, Trading/Accounting must see the committed
        # PriceAdj rows immediately. A dataset with even one unfinished request
        # must remain invisible.
        partial_price = BootstrapHttpRequest(
            "TaiwanStockPriceAdj",
            "trading_recent_repair",
            None,
            "2026-03-03",
            "2026-03-03",
        )
        partial_raw_price = BootstrapHttpRequest(
            "TaiwanStockPrice",
            "trading_recent_repair",
            None,
            "2026-03-03",
            "2026-03-03",
        )
        partial_unrelated = BootstrapHttpRequest(
            "TaiwanStockPER",
            "trading_recent_repair",
            None,
            "2026-03-03",
            "2026-03-03",
        )
        partial_batch_fp = canonical_json_sha256(
            {
                "partial_batch": [
                    partial_price.request_id,
                    partial_raw_price.request_id,
                    partial_unrelated.request_id,
                ]
            }
        )
        partial_manifest = TradingSyncRequestManifest(
            as_of_date="2026-03-03",
            full_range_start="2026-03-03",
            registry_fingerprint=registry_fp,
            manifest_fingerprint=partial_batch_fp,
            historical_instrument_count=1,
            requests=(partial_price, partial_raw_price, partial_unrelated),
            base_provider_snapshot_fingerprint=str(provider_payload["snapshot_fingerprint"]),
            base_provider_manifest_fingerprint=provider_manifest_fp,
            base_as_of_date="2026-03-02",
            previous_sync_date="2026-03-02",
            validation_contract_version=TRADING_SYNC_VALIDATION_CONTRACT_VERSION,
        )
        atomic_write_json(
            resolve_trading_market_data_v2_batch_manifest_path(root, partial_batch_fp),
            build_trading_sync_batch_manifest_payload(partial_manifest),
        )
        partial_ledger = MarketDataJobLedger(
            resolve_trading_market_data_v2_ledger_path(root, partial_batch_fp),
            workload_namespace="market_data_v2_trading_auto_due",
        )
        partial_workload = partial_ledger.seed_manifest(partial_manifest, now=now)
        partial_job = partial_ledger.claim_next_job(
            partial_workload,
            owner_id="round4-partial-overlay",
            now=now,
            lease_until=now + timedelta(minutes=5),
        )
        if partial_job is None or partial_job.request_id != partial_price.request_id:
            raise AssertionError("synthetic partial Trading overlay first job identity drift")
        partial_path = resolve_trading_market_data_v2_request_path(
            root, partial_batch_fp, partial_price
        )
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        partial_path.write_bytes(b"round4-partial-price-overlay\n")
        partial_ledger.mark_done(
            partial_workload,
            partial_price.request_id,
            row_count=1,
            content_sha256=compute_file_sha256(partial_path),
            now=now + timedelta(seconds=3),
        )
        partial_raw_job = partial_ledger.claim_next_job(
            partial_workload,
            owner_id="round4-partial-overlay",
            now=now + timedelta(seconds=4),
            lease_until=now + timedelta(minutes=5),
        )
        if partial_raw_job is None or partial_raw_job.request_id != partial_raw_price.request_id:
            raise AssertionError("synthetic partial Trading raw-price job identity drift")
        partial_raw_path = resolve_trading_market_data_v2_request_path(
            root, partial_batch_fp, partial_raw_price
        )
        partial_raw_path.parent.mkdir(parents=True, exist_ok=True)
        partial_raw_path.write_bytes(b"round4-partial-raw-price-overlay\n")
        partial_ledger.mark_done(
            partial_workload,
            partial_raw_price.request_id,
            row_count=1,
            content_sha256=compute_file_sha256(partial_raw_path),
            now=now + timedelta(seconds=5),
        )
        partial_ledger.set_workload_status(
            partial_workload, status="WAIT_QUOTA", now=now + timedelta(seconds=6)
        )
        frames[partial_price.request_id] = pd.DataFrame({
            "date": ["2026-03-03"],
            "stock_id": ["2330"],
            "open": [120.0],
            "max": [122.0],
            "min": [119.0],
            "close": [121.0],
        })
        frames[partial_raw_price.request_id] = pd.DataFrame({
            "date": ["2026-03-03"],
            "stock_id": ["2330"],
            "Trading_Volume": [1234567],
        })
        partial_view = TradingMarketDataV2View.open(root, frame_reader=frame_reader)
        partial_latest = partial_view.read_dataset_frame(
            "TaiwanStockPriceAdj", columns=("date", "stock_id", "close")
        )
        check(
            "dataset_complete_overlay_is_visible_before_unrelated_batch_datasets_finish",
            {"date": "2026-03-03", "stock_id": "2330", "close": 121.0},
            partial_latest.sort_values("date", kind="stable").iloc[-1].to_dict(),
        )
        check_true(
            "dataset_complete_partial_batch_enters_required_dataset_identity",
            partial_batch_fp
            in partial_view.overlay_batch_fingerprints_for_datasets(("TaiwanStockPriceAdj",)),
        )
        check_true(
            "unfinished_sibling_dataset_stays_out_of_partial_batch_identity",
            partial_batch_fp
            not in partial_view.overlay_batch_fingerprints_for_datasets(("TaiwanStockPER",)),
        )
        check_true(
            "second_complete_dataset_in_partial_batch_is_visible",
            partial_batch_fp
            in partial_view.overlay_batch_fingerprints_for_datasets(("TaiwanStockPrice",)),
        )
        from services.trading.market_data_consumer import build_trading_v2_ohlcv_frame

        partial_ohlcv = build_trading_v2_ohlcv_frame(
            partial_view, ticker="2330", through_date="2026-03-03"
        )
        check_true(
            "single_stock_ohlcv_uses_complete_price_and_priceadj_from_partial_batch",
            not partial_ohlcv.empty
            and str(partial_ohlcv["Date"].iloc[-1]) == "2026-03-03",
        )

        split_price_a = BootstrapHttpRequest(
            "TaiwanStockPriceAdj",
            "trading_recent_repair",
            "2330",
            "2026-03-04",
            "2026-03-04",
        )
        split_price_b = BootstrapHttpRequest(
            "TaiwanStockPriceAdj",
            "trading_recent_repair",
            "2317",
            "2026-03-04",
            "2026-03-04",
        )
        split_batch_fp = canonical_json_sha256(
            {"split_dataset_batch": [split_price_a.request_id, split_price_b.request_id]}
        )
        split_manifest = TradingSyncRequestManifest(
            as_of_date="2026-03-04",
            full_range_start="2026-03-04",
            registry_fingerprint=registry_fp,
            manifest_fingerprint=split_batch_fp,
            historical_instrument_count=2,
            requests=(split_price_a, split_price_b),
            base_provider_snapshot_fingerprint=str(provider_payload["snapshot_fingerprint"]),
            base_provider_manifest_fingerprint=provider_manifest_fp,
            base_as_of_date="2026-03-02",
            previous_sync_date="2026-03-03",
            validation_contract_version=TRADING_SYNC_VALIDATION_CONTRACT_VERSION,
        )
        atomic_write_json(
            resolve_trading_market_data_v2_batch_manifest_path(root, split_batch_fp),
            build_trading_sync_batch_manifest_payload(split_manifest),
        )
        split_ledger = MarketDataJobLedger(
            resolve_trading_market_data_v2_ledger_path(root, split_batch_fp),
            workload_namespace="market_data_v2_trading_auto_due",
        )
        split_workload = split_ledger.seed_manifest(split_manifest, now=now)
        split_job = split_ledger.claim_next_job(
            split_workload,
            owner_id="round4-split-overlay",
            now=now,
            lease_until=now + timedelta(minutes=5),
        )
        if split_job is None or split_job.request_id != split_price_a.request_id:
            raise AssertionError("synthetic split Trading overlay first job identity drift")
        split_path = resolve_trading_market_data_v2_request_path(
            root, split_batch_fp, split_price_a
        )
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_bytes(b"round4-split-price-overlay\n")
        split_ledger.mark_done(
            split_workload,
            split_price_a.request_id,
            row_count=1,
            content_sha256=compute_file_sha256(split_path),
            now=now + timedelta(seconds=5),
        )
        split_ledger.set_workload_status(
            split_workload, status="WAIT_QUOTA", now=now + timedelta(seconds=6)
        )
        frames[split_price_a.request_id] = pd.DataFrame({
            "date": ["2026-03-04"],
            "stock_id": ["2330"],
            "open": [130.0],
            "max": [132.0],
            "min": [129.0],
            "close": [131.0],
        })
        split_view = TradingMarketDataV2View.open(root, frame_reader=frame_reader)
        split_latest = split_view.read_dataset_frame(
            "TaiwanStockPriceAdj", columns=("date", "stock_id", "close"), data_id="2330"
        )
        check(
            "partially_completed_dataset_never_leaks_single_done_request",
            "2026-03-03",
            str(split_latest.sort_values("date", kind="stable").iloc[-1]["date"]),
        )
        check_true(
            "partial_dataset_batch_stays_out_of_dataset_identity",
            split_batch_fp
            not in split_view.overlay_batch_fingerprints_for_datasets(("TaiwanStockPriceAdj",)),
        )

    summary.update(
        {
            "checks": len(results),
            "training_through_date": horizon.training_through_date,
            "contract_fingerprint": trading_v2_view_contract_fingerprint(),
        }
    )
    return results, summary


def validate_market_data_v2_trading_direct_consumer_cutover_contract_case(_base_params):
    """Live Trading is V2-only and legacy execution artifacts/APIs are retired."""

    from pathlib import Path
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace

    import pandas as pd

    from core.market_data_pool_contract import screen_daily_trading_execution_pool
    from core.trading_data_dependencies import get_trading_data_dependency_spec
    from services.trading.market_data_consumer import (
        build_trading_v2_ohlcv_frame,
        build_trading_v2_ohlcv_frames,
        load_trading_v2_consumer_state,
        publish_trading_v2_consumer_state,
        resolve_trading_v2_current_execution_pool,
    )
    from services.trading.market_data_consumer_promotion import (
        promote_trading_v2_consumer_state_if_ready,
        reconcile_trading_v2_consumer_state_from_local_evidence,
    )

    case_id = "MARKET_DATA_V2_TRADING_DIRECT_CONSUMER_CUTOVER"
    results, summary, check, check_true = bind_synthetic_case(
        case_id, "market_data", training_performed=False
    )

    required = {
        "TaiwanStockPriceAdj",
        "TaiwanStockPrice",
        "TaiwanStockMarketValue",
        "TaiwanStockTradingDate",
        "TaiwanStockInfo",
        "TaiwanStockDelisting",
    }
    spec = get_trading_data_dependency_spec("full_rule_based_no_dl")
    check("rule_based_execution_requires_v2_price_volume_pool_contract", required, set(spec.required_v2_datasets))

    class _FakeTradingV2View:
        def __init__(self):
            self.archive = SimpleNamespace(
                snapshot_fingerprint="provider-snapshot-fp",
                as_of_date="2026-03-02",
            )

        def training_horizon(self, *, required_datasets, maximum_training_date=None):
            return SimpleNamespace(training_through_date="2026-09-09")

        def daily_pit_market_members(self, market_date):
            assert market_date == "2026-09-09"
            return ("0050", "2330", "2317")

        def view_identity(self, *, required_datasets, maximum_training_date=None):
            return {
                "view_fingerprint": "verified-v2-view-fp",
                "overlay_batch_fingerprints": ["batch-a", "batch-b"],
            }

        def read_dataset_frame_many_data_ids(self, dataset, *, data_ids, columns=None, start_date=None, end_date=None):
            frames = [
                self.read_dataset_frame(
                    dataset,
                    columns=columns,
                    data_id=str(data_id),
                    start_date=start_date,
                    end_date=end_date,
                )
                for data_id in data_ids
            ]
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(columns or ()))

        def read_dataset_frame(self, dataset, *, columns=None, data_id=None, start_date=None, end_date=None):
            if dataset == "TaiwanStockInfo":
                frame = pd.DataFrame({
                    "date": ["2026-09-09"] * 3,
                    "stock_id": ["0050", "2330", "2317"],
                    "type": ["twse", "twse", "twse"],
                    "industry_category": ["ETF", "半導體業", "電子業"],
                })
            elif dataset == "TaiwanStockMarketValue":
                # MarketValue is daily upstream but defaults to latest_synced for
                # Scan readiness because the provider publishes it very late.
                # A finalized 09-09 Scanner may therefore legitimately use the
                # latest provider-synchronized 09-08 market-cap snapshot.
                frame = pd.DataFrame({
                    "date": ["2026-09-08", "2026-09-08"],
                    "stock_id": ["2330", "2317"],
                    "market_value": [20_000_000_000, 1],
                })
            elif dataset == "TaiwanStockPriceAdj" and data_id is None:
                frame = pd.DataFrame({
                    "date": ["2026-09-09"] * 3,
                    "stock_id": ["0050", "2330", "2317"],
                    "Trading_Volume": [2_000_000, 2_000_000, 1],
                })
            elif dataset == "TaiwanStockPriceAdj":
                frame = pd.DataFrame({
                    "date": ["2026-09-08", "2026-09-09"],
                    "stock_id": [str(data_id), str(data_id)],
                    "open": [100.0, 101.0],
                    "max": [102.0, 103.0],
                    "min": [99.0, 100.0],
                    "close": [101.0, 102.0],
                })
            elif dataset == "TaiwanStockPrice":
                frame = pd.DataFrame({
                    "date": ["2026-09-08", "2026-09-09"],
                    "stock_id": [str(data_id), str(data_id)],
                    "Trading_Volume": [1111, 2222],
                })
            else:
                frame = pd.DataFrame(columns=list(columns or ()))
            if columns:
                missing = [column for column in columns if column not in frame.columns]
                if missing:
                    raise ValueError(f"synthetic V2 view missing columns: {missing}")
                frame = frame.loc[:, list(columns)]
            return frame.reset_index(drop=True)

    fake = _FakeTradingV2View()
    frame = build_trading_v2_ohlcv_frame(fake, ticker="2330", through_date="2026-09-09")
    check("direct_v2_ohlcv_frame_keeps_legacy_strategy_shape", ["Date", "Open", "High", "Low", "Close", "Volume"], list(frame.columns))
    check("direct_v2_ohlcv_frame_uses_raw_price_volume", [1111, 2222], frame["Volume"].tolist())
    bulk_frames = build_trading_v2_ohlcv_frames(
        fake,
        tickers=("2330", "2317"),
        through_date="2026-09-09",
    )
    check("bulk_v2_ohlcv_preparation_preserves_requested_membership", ["2317", "2330"], sorted(bulk_frames))
    check("bulk_v2_ohlcv_preparation_matches_single_ticker_semantics", frame.to_dict(orient="records"), bulk_frames["2330"].to_dict(orient="records"))

    class _SparseLatestSyncedMarketValueView:
        def __init__(self):
            self.archive = SimpleNamespace(
                snapshot_fingerprint="provider-snapshot-fp",
                as_of_date="2026-03-02",
            )
            self.backfill_requests = []

        def daily_pit_market_members(self, market_date):
            assert market_date == "2026-09-09"
            return ("2330", "6550")

        def read_dataset_frame_many_data_ids(self, dataset, *, data_ids, columns=None, start_date=None, end_date=None):
            self.backfill_requests.append(tuple(sorted(str(item) for item in data_ids)))
            frame = pd.DataFrame({
                "date": ["2026-09-08"],
                "stock_id": ["6550"],
                "market_value": [30_000_000_000],
            })
            if columns:
                frame = frame.loc[:, list(columns)]
            return frame.reset_index(drop=True)

        def read_dataset_frame(self, dataset, *, columns=None, data_id=None, start_date=None, end_date=None):
            if dataset == "TaiwanStockInfo":
                frame = pd.DataFrame({
                    "date": ["2026-09-09", "2026-09-09"],
                    "stock_id": ["2330", "6550"],
                    "type": ["twse", "twse"],
                    "industry_category": ["半導體業", "生技醫療業"],
                })
            elif dataset == "TaiwanStockDelisting":
                frame = pd.DataFrame(columns=["date", "stock_id"])
            elif dataset == "TaiwanStockPriceAdj":
                frame = pd.DataFrame({
                    "date": ["2026-09-09", "2026-09-09"],
                    "stock_id": ["2330", "6550"],
                    "Trading_Volume": [2_000_000, 2_000_000],
                })
            elif dataset == "TaiwanStockMarketValue":
                # Provider's 09-09 MarketValue snapshot has an unusable zero for
                # 6550. latest_synced must treat that the same as a missing row
                # and carry the latest earlier positive synchronized value.
                frame = pd.DataFrame({
                    "date": ["2026-09-09", "2026-09-09"],
                    "stock_id": ["2330", "6550"],
                    "market_value": [1_000_000_000_000, 0],
                })
            else:
                frame = pd.DataFrame(columns=list(columns or ()))
            if columns:
                missing = [column for column in columns if column not in frame.columns]
                if missing:
                    raise ValueError(f"synthetic sparse V2 view missing columns: {missing}")
                frame = frame.loc[:, list(columns)]
            return frame.reset_index(drop=True)

    from unittest.mock import patch
    with TemporaryDirectory(prefix="market_value_latest_synced_sparse_") as sparse_temp_dir:
        sparse_root = Path(sparse_temp_dir)
        sparse_view = _SparseLatestSyncedMarketValueView()
        with patch(
            "services.trading.market_data_consumer.load_market_data_dataset_state",
            return_value={
                "datasets": {
                    "TaiwanStockMarketValue": {
                        "latest_data_date": "2026-09-09",
                        "scan_freshness_mode": "latest_synced",
                    }
                }
            },
        ):
            sparse_pool, sparse_stats = resolve_trading_v2_current_execution_pool(
                sparse_view,
                market_date="2026-09-09",
                project_root=sparse_root,
            )
        check(
            "latest_synced_market_value_carries_prior_row_per_required_stock",
            ["2330", "6550"],
            sparse_pool,
        )
        check(
            "latest_synced_market_value_backfills_only_missing_high_volume_stock",
            [("6550",)],
            sparse_view.backfill_requests,
        )
        check(
            "latest_synced_market_value_sparse_snapshot_remains_complete_for_execution_pool",
            2,
            sparse_stats["market_value_usable_count"],
        )

    execution_pool_with_missing_cap, missing_cap_stats = screen_daily_trading_execution_pool(
        (
            {"stock_id": "2330", "is_etf": False},
            {"stock_id": "6661", "is_etf": False},
            {"stock_id": "0050", "is_etf": True},
        ),
        price_rows=pd.DataFrame({
            "stock_id": ["2330", "6661", "0050"],
            "trading_volume": [2_000_000, 2_000_000, 2_000_000],
        }),
        market_value_rows=pd.DataFrame({
            "stock_id": ["2330"],
            "market_value": [1_000_000_000_000],
        }),
        min_volume=1_000_000,
        min_market_cap=10_000_000_000,
    )
    check(
        "execution_pool_missing_market_value_fails_closed_per_stock_not_whole_pool",
        ["2330", "0050"],
        execution_pool_with_missing_cap,
    )
    check(
        "execution_pool_counts_high_volume_stock_with_unavailable_market_value",
        1,
        missing_cap_stats["market_cap_missing_stock_count"],
    )

    with TemporaryDirectory(prefix="round8_v2_consumer_") as temp_dir:
        root = Path(temp_dir)
        first = publish_trading_v2_consumer_state(
            root, expected_state_fingerprint=None,
            market_date="2026-09-09",
            required_position_tickers=("9999",),
            retained_training_tickers=("2454",),
            view=fake,
        )
        check("consumer_state_current_execution_pool_is_v2_derived", ["0050", "2330"], first["current_execution_pool_tickers"])
        pool_stats = dict(first["current_execution_pool_stats"])
        check("consumer_state_pool_funnel_broad_reference_count", 3, pool_stats["stockinfo_broad_reference_count"])
        check("consumer_state_pool_funnel_pit_member_count", 3, pool_stats["listed_count"])
        check("consumer_state_pool_funnel_exact_price_count", 3, pool_stats["listed_with_exact_price_count"])
        check("consumer_state_pool_funnel_high_volume_count", 2, pool_stats["high_volume_count"])
        check("consumer_state_pool_funnel_etf_pass_count", 1, pool_stats["high_volume_etf_count"])
        check("consumer_state_pool_funnel_stock_cap_pass_count", 1, pool_stats["market_cap_pass_stock_count"])
        check("consumer_state_pool_accepts_latest_synced_prior_day_market_value", 2, pool_stats["market_value_usable_count"])
        check("consumer_state_pool_funnel_final_count", 2, pool_stats["qualified_count"])
        check("consumer_state_training_membership_preserves_positions_and_history", ["0050", "2330", "2454", "9999"], first["training_tickers"])
        check("consumer_state_has_zero_provider_calls", 0, first["provider_calls"])
        second = publish_trading_v2_consumer_state(
            root, expected_state_fingerprint=first["state_fingerprint"],
            market_date="2026-09-09",
            required_position_tickers=(),
            retained_training_tickers=(),
            view=fake,
        )
        loaded = load_trading_v2_consumer_state(root, required=True, verify_current_view=False)
        with patch(
            "services.trading.market_data_consumer.TradingMarketDataV2View.open_pinned",
            return_value=fake,
        ) as open_finalized:
            verified = load_trading_v2_consumer_state(root, required=True, verify_current_view=True)
        check("consumer_state_carries_prior_training_membership_without_csv_membership_read", ["0050", "2330", "2454", "9999"], second["training_tickers"])
        check("consumer_state_roundtrip_fingerprint_is_stable", second["state_fingerprint"], loaded["state_fingerprint"])
        check("consumer_state_verify_reopens_finalized_target_view", "2026-09-09", open_finalized.call_args.kwargs["target_date"])
        check("consumer_state_verify_reopens_exact_pinned_overlay_set", ("batch-a", "batch-b"), tuple(open_finalized.call_args.kwargs["overlay_batch_fingerprints"]))
        check("consumer_state_verify_reopens_pinned_provider_snapshot", "provider-snapshot-fp", open_finalized.call_args.kwargs["provider_snapshot_fingerprint"])
        check(
            "consumer_state_verify_freezes_pinned_view_to_required_dataset_scope",
            tuple(second["required_v2_datasets"]),
            tuple(open_finalized.call_args.kwargs["overlay_dataset_scope"]),
        )
        check("consumer_state_finalized_target_identity_verifies", second["state_fingerprint"], verified["state_fingerprint"])

        with (
            patch(
                "services.trading.market_data_consumer_promotion.resolve_trading_market_data_update_target_date",
                return_value="2026-09-15",
            ),
            patch(
                "services.trading.market_data_consumer_promotion.promote_trading_v2_consumer_state_if_ready",
                return_value={
                    "promoted": True,
                    "reason": "PROMOTED",
                    "market_date": "2026-09-15",
                },
            ) as promote_local,
        ):
            reconciled = reconcile_trading_v2_consumer_state_from_local_evidence(root)
        check("local_refresh_reconcile_uses_candidate_scan_target", "2026-09-15", reconciled["target_date"])
        check("local_refresh_reconcile_promotes_ready_consumer", True, reconciled["promoted"])
        check("local_refresh_reconcile_has_zero_provider_calls", 0, reconciled.get("provider_calls", 0))
        check("local_refresh_reconcile_delegates_once", 1, promote_local.call_count)

    class _SameTargetRevisionView:
        def __init__(self, relevant_batches):
            self.archive = SimpleNamespace(snapshot_fingerprint="provider-snapshot-fp")
            self._relevant_batches = tuple(relevant_batches)

        def overlay_batch_fingerprints_for_datasets(self, datasets):
            assert "TaiwanStockPriceAdj" in set(datasets)
            return self._relevant_batches

    prior_same_target = {
        "state_fingerprint": "c" * 64,
        "market_date": "2026-09-30",
        "provider_snapshot_fingerprint": "provider-snapshot-fp",
        "required_v2_datasets": ["TaiwanStockPriceAdj", "TaiwanStockPrice"],
        "source_overlay_batch_fingerprints": ["batch-old"],
        "source_view_fingerprint": "old-view",
    }
    ready_evidence = {"ready": True, "blocking_dependencies": []}
    with TemporaryDirectory(prefix="same_target_consumer_revision_") as revision_temp_dir:
        revision_root = Path(revision_temp_dir)
        unchanged_view = _SameTargetRevisionView(("batch-old",))
        with (
            patch("services.trading.market_data_consumer_promotion.find_latest_ready_provider_snapshot", return_value=object()),
            patch("services.trading.market_data_consumer_promotion.load_trading_v2_consumer_state", return_value=prior_same_target),
            patch("services.trading.market_data_consumer_promotion.TradingMarketDataV2View.open_as_of_target", return_value=unchanged_view),
            patch("services.trading.market_data_consumer_promotion.build_trading_data_readiness_from_evidence", return_value=ready_evidence),
            patch("services.trading.market_data_consumer_promotion.publish_trading_v2_consumer_state") as publish_unchanged,
        ):
            unchanged_result = promote_trading_v2_consumer_state_if_ready(
                revision_root, target_date="2026-09-30"
            )
        check("same_target_consumer_without_new_required_batch_remains_finalized", "ALREADY_FINALIZED", unchanged_result["reason"])
        check("same_target_consumer_without_new_required_batch_does_not_republish", 0, publish_unchanged.call_count)

        revised_view = _SameTargetRevisionView(("batch-old", "batch-required-revision"))
        published_revision = {
            "market_date": "2026-09-30",
            "state_fingerprint": "new-consumer-state",
            "source_view_fingerprint": "new-view",
        }
        with (
            patch("services.trading.market_data_consumer_promotion.find_latest_ready_provider_snapshot", return_value=object()),
            patch("services.trading.market_data_consumer_promotion.load_trading_v2_consumer_state", return_value=prior_same_target),
            patch("services.trading.market_data_consumer_promotion.TradingMarketDataV2View.open_as_of_target", return_value=revised_view),
            patch("services.trading.market_data_consumer_promotion.build_trading_data_readiness_from_evidence", return_value=ready_evidence),
            patch("services.trading.market_data_consumer_promotion.load_trading_account_state", return_value={"positions": {}}),
            patch("services.trading.market_data_consumer_promotion.resolve_trading_live_reentry_required_tickers", return_value=[]),
            patch("services.trading.market_data_consumer_promotion.publish_trading_v2_consumer_state", return_value=published_revision) as publish_revision,
        ):
            revised_result = promote_trading_v2_consumer_state_if_ready(
                revision_root, target_date="2026-09-30"
            )
        check("same_target_required_dataset_revision_republishes_consumer", True, revised_result["promoted"])
        check("same_target_required_dataset_revision_has_explicit_reason", "REFRESHED_SAME_TARGET", revised_result["reason"])
        check("same_target_required_dataset_revision_reuses_current_asof_view", revised_view, publish_revision.call_args.kwargs["view"])
        check("same_target_required_dataset_revision_publishes_once", 1, publish_revision.call_count)

    repo = Path(__file__).resolve().parents[2]
    sources = {
        "params": (repo / "services/trading/strategy_param_training.py").read_text(encoding="utf-8"),
        "scanner_state": (repo / "services/trading/scanner_state.py").read_text(encoding="utf-8"),
        "daily": (repo / "services/trading/daily_workflow.py").read_text(encoding="utf-8"),
        "position": (repo / "services/trading/position_market_context.py").read_text(encoding="utf-8"),
        "allocator": (repo / "services/trading/order_planning.py").read_text(encoding="utf-8"),
        "data_ops": (repo / "services/trading/market_data_ops.py").read_text(encoding="utf-8"),
        "v2_view": (repo / "services/trading/market_data_v2_view.py").read_text(encoding="utf-8"),
        "v2_consumer": (repo / "services/trading/market_data_consumer.py").read_text(encoding="utf-8"),
        "optimizer_raw_cache": (repo / "services/optimizer/raw_cache.py").read_text(encoding="utf-8"),
    }
    check_true("params_inject_v2_optimizer_loader", "raw_data_loader=load_trading_v2_optimizer_raw_data" in sources["params"])
    check_true("trading_optimizer_loader_uses_bulk_v2_frames", "build_trading_v2_ohlcv_frames(" in sources["v2_consumer"] and "load_trading_v2_sanitized_ohlcv_frame(" not in sources["v2_consumer"].split("def load_trading_v2_optimizer_raw_data", 1)[1])
    check_true("trading_optimizer_loader_reuses_shared_optimizer_raw_cache", "load_or_build_optimizer_persisted_raw_cache(" in sources["v2_consumer"] and "def load_or_build_optimizer_persisted_raw_cache(" in sources["optimizer_raw_cache"])
    check_true("scanner_runtime_uses_v2_consumer_state", "load_trading_v2_consumer_state" in sources["scanner_state"])
    check_true("trading_daily_scanner_passes_v2_prepared_frames", "prepared_frames=prepared_frames" in sources["daily"])
    check_true("trading_daily_scanner_uses_bulk_v2_ohlcv_preparation", "build_trading_v2_ohlcv_frames" in sources["daily"])
    check_true("reuse_params_skips_redundant_full_view_reaudit", "verify_consumer_view=False" in sources["params"])
    check("position_context_has_no_legacy_csv_read", False, "pd.read_csv" in sources["position"] or "discover_unique_csv_map" in sources["position"])
    check("allocator_has_no_legacy_csv_read", False, "pd.read_csv" in sources["allocator"] or "discover_unique_csv_map" in sources["allocator"])
    check_true("workbench_data_ops_uses_v2_consumer_state", "load_trading_v2_consumer_state" in sources["data_ops"])
    check_true("partial_overlay_read_preserves_full_manifest_job_identity_validation", "ledger.list_jobs(workload_id)" in sources["v2_view"] and "Trading V2 batch ledger request identity drift" in sources["v2_view"])
    check_true("partial_overlay_read_caches_no_visible_dataset_result_by_ledger_signature", "_TRADING_OVERLAY_BATCH_CACHE[cache_key] = (signature, batch)" in sources["v2_view"] and "signature = _overlay_batch_stat_signature(manifest_path, ledger_path)" in sources["v2_view"] and "if batch is None" not in sources["v2_view"].split("cached = _TRADING_OVERLAY_BATCH_CACHE.get(cache_key)", 1)[1].split("return batch", 1)[0])
    check("legacy_trading_market_data_state_module_is_retired", False, (repo / "services/trading/market_data_state.py").exists())
    check("legacy_trading_compatibility_module_is_retired", False, (repo / "services/trading/market_data_compatibility.py").exists())
    check("legacy_direct_provider_application_module_is_retired", False, (repo / "services/downloader/application.py").exists())
    smart_downloader_source = (repo / "apps/smart_downloader.py").read_text(encoding="utf-8")
    validator_tool_source = (repo / "tools/validate/external_tool_checks.py").read_text(encoding="utf-8")
    check("smart_downloader_has_no_retired_per_ticker_download_api", False, "smart_download_vip_data" in smart_downloader_source)
    check("real_case_validator_has_no_retired_legacy_downloader_adapter", False, "run_downloader_tool_check" in validator_tool_source)
    update_source = (repo / "services/trading/market_data_update.py").read_text(encoding="utf-8")
    readiness_source = (repo / "services/trading/data_readiness.py").read_text(encoding="utf-8")
    binding_source = (repo / "services/trading/strategy_param_state.py").read_text(encoding="utf-8")
    check("v2_only_update_does_not_materialize_legacy_artifacts", False, any(token in update_source for token in ("market_data_compatibility", "market_data_state", "tw_stock_data_vip")))
    check("v2_only_readiness_does_not_import_legacy_snapshot", False, "market_data_state" in readiness_source or "execution_market_data_required" in readiness_source)
    check_true("param_binding_schema_uses_explicit_v2_lineage_names", "market_data_consumer_state_sha256" in binding_source and "market_data_source_view_fingerprint" in binding_source)
    check("param_binding_schema_has_no_legacy_lineage_field_names", False, "market_data_snapshot_sha256" in binding_source or "dataset_content_sha256" in binding_source)
    check_true("candidate_schema_uses_explicit_v2_lineage_names", "market_data_consumer_state_sha256" in sources["scanner_state"] and "market_data_source_view_fingerprint" in sources["scanner_state"])
    check("candidate_schema_has_no_legacy_lineage_field_names", False, "market_data_snapshot_sha256" in sources["scanner_state"] or "dataset_content_sha256" in sources["scanner_state"])

    summary.update({
        "checks": len(results),
        "required_v2_dataset_count": len(spec.required_v2_datasets),
        "provider_calls": 0,
    })
    return results, summary
