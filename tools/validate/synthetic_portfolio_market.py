"""Explicit execution evidence adapter for complete-grid legacy fixtures.

Importing this adapter is a test's declaration that its constructed quote dates
are its synthetic market calendar. Missing-session/prefix tests must supply a
separate calendar and call the production owner directly. No production module
imports this adapter, and no eligibility/outcome function is mocked.
"""
from functools import wraps
from contextlib import contextmanager
import inspect
from unittest.mock import patch

import pandas as pd

from core.portfolio_fast_access import get_fast_dates
from core.portfolio_market_context import portfolio_market_context
from .synthetic_market_evidence_fixtures import make_synthetic_premarket_evidence


def declare_synthetic_frame_market(frames, *, calendar=None):
    """Bind complete-grid fixture declarations before standalone preparation.

    Only tests with explicitly complete constructed grids use this adapter.
    A missing-session test must pass its independent declared calendar.
    """
    if calendar is None:
        calendar = sorted({pd.Timestamp(day) for frame in frames.values()
                           for day in (frame['Date'] if 'Date' in frame else frame.index)})
    dates = tuple(pd.Timestamp(day).normalize() for day in calendar)
    evidence = make_synthetic_premarket_evidence(frames)
    for ticker, frame in frames.items():
        frame.attrs.update(ticker=str(ticker), exchange_calendar=dates, premarket_evidence=evidence)
    return dates, evidence


@contextmanager
def synthetic_frame_market_readers(frames, *, calendar=None):
    """Supply only external storage evidence for disposable CSV fixtures."""
    from core.file_integrity import canonical_json_sha256
    from core.market_data_premarket_policy import PremarketEvidenceContext
    from types import SimpleNamespace
    dates, evidence = declare_synthetic_frame_market(frames, calendar=calendar)
    strings = [day.strftime('%Y-%m-%d') for day in dates]
    proof = {'source_dataset': 'synthetic_declared_market_calendar',
             'calendar_sha256': canonical_json_sha256(strings), 'synthetic': True}
    context = PremarketEvidenceContext.from_payload(evidence)
    with patch('services.market_data.research_execution_context.load_research_exchange_calendar', return_value=(strings, proof)), \
         patch('services.market_data.research_execution_context.load_premarket_evidence_context', return_value=context), \
         patch('core.market_data_premarket_policy.load_premarket_evidence_context', return_value=context), \
         patch('services.market_data.provider_snapshot_repository.load_ready_provider_snapshot_archive',
               return_value=SimpleNamespace(snapshot_fingerprint='synthetic-declared-calendar')), \
         patch('services.breakout_quality.trade_count_source.load_verified_exchange_calendar', return_value=pd.DatetimeIndex(dates)), \
         portfolio_market_context(dates, context):
        yield dates, context


def with_synthetic_portfolio_market(function):
    signature = inspect.signature(function)

    @wraps(function)
    def supplied(*args, **kwargs):
        arguments = signature.bind_partial(*args, **kwargs).arguments
        market = arguments["all_dfs_fast"]
        dates = tuple(sorted({day for data in market.values() for day in get_fast_dates(data)}))
        evidence = make_synthetic_premarket_evidence(market)
        if function.__name__ == "run_portfolio_timeline":
            kwargs.setdefault("trading_calendar", dates)
            kwargs.setdefault("premarket_evidence_context", evidence)
        with portfolio_market_context(dates, evidence):
            return function(*args, **kwargs)

    return supplied
