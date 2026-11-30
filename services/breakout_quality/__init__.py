"""Canonical Breakout Quality application services.

CLI modules under ``tools/`` are compatibility/front-end wrappers only.
"""

# AI: Bind execution-data capabilities at the Service composition boundary.
# Importing the adapter performs no provider IO and leaves price FIT independent.
from services.market_data import research_execution_context as _market_execution_adapter
