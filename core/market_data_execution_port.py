"""Dependency-inverted access to the sole Research execution-data service.

Filters request verified execution metadata through this port; only a Service
composition root binds its provider. Pure price-model paths never request it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from core.market_data_premarket_policy import MarketEvidenceBlocked


@dataclass(frozen=True)
class MarketDataExecutionPort:
    calendar_loader: Callable
    identity_resolver: Callable


_RUNTIME_PORT: MarketDataExecutionPort | None = None


def bind_market_data_execution_port(*, calendar_loader: Callable, identity_resolver: Callable) -> None:
    """AI: Bind one provider; a second owner cannot silently replace it."""
    global _RUNTIME_PORT
    if not callable(calendar_loader) or not callable(identity_resolver):
        raise TypeError("Market execution port requires service-owned callables")
    current = _RUNTIME_PORT
    if current is not None:
        if current.calendar_loader is not calendar_loader or current.identity_resolver is not identity_resolver:
            raise RuntimeError("Market execution port already has a different provider")
        return
    _RUNTIME_PORT = MarketDataExecutionPort(calendar_loader, identity_resolver)


def _require_port() -> MarketDataExecutionPort:
    if _RUNTIME_PORT is None:
        raise MarketEvidenceBlocked("BLOCKED: verified market execution service is not bound")
    return _RUNTIME_PORT


def load_research_exchange_calendar(project_root=None):
    return _require_port().calendar_loader(project_root)


def research_market_execution_identity(project_root=None, *, stock_ids=None):
    resolver = _require_port().identity_resolver
    return (resolver(project_root) if stock_ids is None
            else resolver(project_root, stock_ids=stock_ids))
