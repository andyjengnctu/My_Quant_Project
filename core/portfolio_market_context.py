"""Run-scoped exchange calendar for the common portfolio decision boundary.

Market identity, announcement evidence and outcomes belong to the neutral
market-data policy. This adapter only carries the caller's exchange calendar
and resolves a stock's completed information row without reading today's row.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

import pandas as pd


_ACTIVE_MARKET = ContextVar('portfolio_market_context', default=None)


@contextmanager
def portfolio_market_context(trading_dates, evidence_context=None):
    dates = tuple(pd.Timestamp(d).normalize() for d in trading_dates)
    if not dates or dates != tuple(sorted(set(dates))):
        raise ValueError('Portfolio requires an ordered unique exchange calendar')
    token = _ACTIVE_MARKET.set((dates, {d: i for i, d in enumerate(dates)}, evidence_context))
    try:
        yield
    finally:
        _ACTIVE_MARKET.reset(token)


def bind_portfolio_market_context(function):
    @wraps(function)
    def bound(*args, **kwargs):
        dates = kwargs.get('trading_calendar')
        if dates is None:
            dates = args[2] if len(args) > 2 else kwargs['sorted_dates']
        evidence = kwargs.get('premarket_evidence_context')
        if evidence is None:
            from core.market_data_premarket_policy import load_premarket_evidence_context
            evidence = load_premarket_evidence_context(Path(__file__).resolve().parents[1])
        with portfolio_market_context(dates, evidence):
            return function(*args, **kwargs)
    return bound


def current_market_context():
    state = _ACTIVE_MARKET.get()
    if state is None:
        from core.market_data_premarket_policy import MarketEvidenceBlocked
        raise MarketEvidenceBlocked('BLOCKED: portfolio exchange-calendar context is missing')
    return state


def previous_market_session(today):
    dates, positions, _ = current_market_context()
    pos = positions.get(pd.Timestamp(today).normalize())
    if pos is None:
        raise ValueError('Execution date is not in the exchange calendar')
    return dates[pos - 1] if pos > 0 else None


def resolve_portfolio_evidence(data):
    explicit = (data.get('premarket_evidence') if isinstance(data, dict)
                else getattr(data, 'attrs', {}).get('premarket_evidence'))
    return explicit if explicit is not None else current_market_context()[2]


def portfolio_entry_is_eligible(ticker, today, data):
    from core.market_data_premarket_policy import require_premarket_eligibility
    prior = previous_market_session(today)
    if prior is None:
        return False
    return require_premarket_eligibility(
        stock_id=str(ticker), information_date=prior, execution_date=today,
        trading_dates=current_market_context()[0], context=resolve_portfolio_evidence(data),
        # AI註: the caller's canonical market-loader pool already applies its
        # original ETF inclusion rules; P1 adds historical market identity.
        original_etf_allowed=True,
    )


def portfolio_session_outcome(ticker, today, data):
    from core.market_data_premarket_policy import require_session_outcome
    return require_session_outcome(
        stock_id=str(ticker), session=today, frame=data,
        context=resolve_portfolio_evidence(data),
    )
