import numpy as np

from backtest.soft_factor import SoftFactorConfig


def test_soft_factor_config_keeps_rv_dollar_neutral():
    config = SoftFactorConfig(hard_dollar_neutral=True, factor_penalty=0.002)
    assert config.hard_dollar_neutral
    assert config.factor_penalty > 0
    assert config.covariance_shrinkage == 0.50


def test_cost_gate_is_positive_and_finite():
    config = SoftFactorConfig(cost_gate_multiple=1.5)
    assert np.isfinite(config.cost_gate_multiple)
    assert config.cost_gate_multiple > 0
