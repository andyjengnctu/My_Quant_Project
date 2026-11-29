"""Frozen parameter/indicator lineage for one Portfolio signal lifecycle.

Prepared price/indicator arrays and PIT history indexes cover the replay date
range. Sharing those sources keeps the *definition* fixed while consumers read
the current day's values. Never copy the large arrays into each signal/trade.
"""

from dataclasses import dataclass
from collections.abc import Mapping
from functools import cached_property
from typing import Any


@dataclass(frozen=True)
class PortfolioOriginContext:
    params: Any
    all_dfs_fast: Any = None
    all_pit_stats_index: Any = None
    declared_params_signature: str = ""

    @cached_property
    def params_signature(self) -> str:
        # Prepared Params are immutable for the replay lifetime. Compute this
        # only when attribution is consumed, once per shared origin context.
        if self.declared_params_signature:
            return self.declared_params_signature
        from core.portfolio_param_runtime import build_portfolio_params_signature

        return build_portfolio_params_signature(self.params)

    @cached_property
    def runtime_context(self) -> dict:
        """Compatibility view for existing in-memory context consumers."""
        return {
            "all_dfs_fast": self.all_dfs_fast,
            "all_pit_stats_index": self.all_pit_stats_index,
        }


def get_portfolio_origin_context(state) -> PortfolioOriginContext | None:
    if isinstance(state, Mapping):
        context = state.get("_origin_context")
        if isinstance(context, PortfolioOriginContext):
            return context
    return None


def resolve_portfolio_origin_market_data(state, fallback):
    context = get_portfolio_origin_context(state)
    if context is not None and context.all_dfs_fast is not None:
        return context.all_dfs_fast
    return fallback


def resolve_portfolio_origin_pit_stats(state, fallback):
    context = get_portfolio_origin_context(state)
    if context is not None and context.all_pit_stats_index is not None:
        return context.all_pit_stats_index
    return fallback
