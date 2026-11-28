import numpy as np

from backtest.soft_factor import SoftFactorConfig, incremental_trade_gate


def test_soft_factor_config_keeps_rv_dollar_neutral():
    config = SoftFactorConfig(hard_dollar_neutral=True, factor_penalty=0.002)
    assert config.hard_dollar_neutral
    assert config.factor_penalty > 0
    assert config.covariance_shrinkage == 0.50


def test_cost_gate_is_positive_and_finite():
    config = SoftFactorConfig(cost_gate_multiple=1.5)
    assert np.isfinite(config.cost_gate_multiple)
    assert config.cost_gate_multiple > 0


def test_gate_uses_incremental_alpha_not_total_target_alpha():
    config = SoftFactorConfig(
        risk_aversion=0, factor_penalty=0, cost_gate_multiple=1.0
    )
    alpha = np.array([0.10, 0.08])
    old = np.array([0.50, -0.50])
    new = np.array([0.51, -0.51])
    result = incremental_trade_gate(
        alpha, old, new, np.eye(2), np.eye(2), config,
        transition_cost=0.001, previous_exit_cost=0.01, target_exit_cost=0.01,
    )
    assert result["delta_expected_alpha"] < 0.001
    assert not result["admitted"]


def test_gate_allows_risk_reducing_exit_when_incremental_alpha_is_positive():
    config = SoftFactorConfig(
        risk_aversion=5, factor_penalty=0, cost_gate_multiple=1.0
    )
    alpha = np.array([-0.10, 0.10])
    old = np.array([0.50, -0.50])
    new = np.zeros(2)
    result = incremental_trade_gate(
        alpha, old, new, np.eye(2), np.eye(2), config,
        transition_cost=0.001, previous_exit_cost=0.001, target_exit_cost=0.0,
    )
    assert result["incremental_risk_buffer"] == 0
    assert result["admitted"]
