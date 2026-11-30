"""Explicit execution evidence adapter for complete-grid legacy fixtures.

Importing this adapter is a test's declaration that its constructed quote dates
are its synthetic market calendar. Missing-session/prefix tests must supply a
separate calendar and call the production owner directly. No production module
imports this adapter, and no eligibility/outcome function is mocked.
"""
from functools import wraps
import inspect

from core.portfolio_fast_access import get_fast_dates
from core.portfolio_market_context import portfolio_market_context
from .synthetic_premarket_evidence_cases import make_synthetic_premarket_evidence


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
