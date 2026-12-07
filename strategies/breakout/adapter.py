"""breakout 策略參數轉接層。"""

from core.strategy_params import V16StrategyParams


def build_breakout_strategy_params(**overrides):
    return V16StrategyParams(**overrides)
