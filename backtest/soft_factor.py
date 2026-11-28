"""Cost-aware cross-asset optimizer with soft macro-factor penalties.

Dollar neutrality can remain hard for relative-value sleeves.  Other macro
exposures enter the objective quadratically instead of being projected out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, minimize

from backtest.cross_asset import CrossAssetResult
from portfolio.optimizer import PortfolioCosts, estimate_costs


@dataclass(frozen=True)
class SoftFactorConfig:
    rebalance_every: int = 5
    covariance_window: int = 126
    covariance_shrinkage: float = 0.50
    max_gross: float = 1.0
    max_name: float = 0.15
    max_turnover: float = 0.25
    max_participation: float = 0.001
    risk_aversion: float = 5.0
    factor_penalty: float = 0.002
    net_cap: float = 0.35
    hard_dollar_neutral: bool = True
    cost_gate_multiple: float = 1.5
    nav: float = 100_000.0
    tolerance: float = 1e-5
    max_iterations: int = 500


def incremental_trade_gate(
    alpha: np.ndarray,
    previous: np.ndarray,
    target: np.ndarray,
    covariance: np.ndarray,
    loadings: np.ndarray,
    config: SoftFactorConfig,
    transition_cost: float,
    previous_exit_cost: float,
    target_exit_cost: float,
) -> dict[str, float | bool]:
    """Evaluate only the incremental economics of replacing old weights."""
    delta_alpha = float(alpha @ (target - previous))
    delta_variance = float(target @ covariance @ target - previous @ covariance @ previous)
    old_factor, new_factor = loadings.T @ previous, loadings.T @ target
    delta_factor_penalty = config.factor_penalty * (
        float(new_factor @ new_factor) - float(old_factor @ old_factor)
    )
    risk_buffer = (
        config.risk_aversion * max(delta_variance, 0.0)
        + max(delta_factor_penalty, 0.0)
    )
    roundtrip = transition_cost + max(target_exit_cost - previous_exit_cost, 0.0)
    threshold = config.cost_gate_multiple * roundtrip + risk_buffer
    admitted = True if config.cost_gate_multiple <= 0 else delta_alpha > threshold
    return {
        "admitted": bool(admitted),
        "delta_expected_alpha": delta_alpha,
        "incremental_roundtrip_cost": float(roundtrip),
        "incremental_risk_buffer": float(risk_buffer),
        "threshold": float(threshold),
    }


def run_soft_factor_backtest(
    expected_return: pd.DataFrame,
    returns: pd.DataFrame,
    adv: pd.DataFrame,
    eligibility: pd.DataFrame,
    factor_loadings: pd.DataFrame,
    *,
    config: SoftFactorConfig,
    costs: PortfolioCosts,
) -> CrossAssetResult:
    columns = returns.columns
    if not all(x.index.equals(returns.index) and x.columns.equals(columns)
               for x in (expected_return, adv, eligibility)):
        raise ValueError("wide inputs must align")
    if not factor_loadings.index.equals(columns):
        raise ValueError("factor loadings must align")
    active = pd.Series(0.0, index=columns)
    pending_cost = pending_turnover = 0.0
    records, weights, rebalances = [], [], []
    last_session = None
    for offset, session in enumerate(returns.index):
        realized = returns.loc[session]
        if (active.ne(0) & realized.isna()).any():
            return CrossAssetResult(pd.DataFrame(records).set_index("session"), pd.DataFrame(weights),
                                    pd.DataFrame(rebalances), "INVALID", "MISSING_HELD_RETURN")
        gross_return = float((active * realized.fillna(0)).sum())
        days = 1 if last_session is None else max(1, (session - last_session).days)
        borrow = float(active.clip(upper=0).abs().sum()) * costs.borrow_annual * days / 365
        net_return = gross_return - pending_cost - borrow
        records.append({"session": session, "gross_return": gross_return,
                        "transaction_cost": pending_cost, "borrow_cost": borrow,
                        "net_return": net_return, "gross": float(active.abs().sum()),
                        "net": float(active.sum()), "turnover": pending_turnover})
        weights.append(active.rename(session))
        denominator = 1 + net_return
        if denominator <= 0:
            return CrossAssetResult(pd.DataFrame(records).set_index("session"), pd.DataFrame(weights),
                                    pd.DataFrame(rebalances), "INVALID", "NONPOSITIVE_NAV")
        active = active.mul(1 + realized.fillna(0)).div(denominator)
        pending_cost = pending_turnover = 0.0

        if offset % config.rebalance_every != 0 or offset < config.covariance_window:
            last_session = session
            continue
        usable = (eligibility.loc[session].astype(bool)
                  & expected_return.loc[session].notna() & adv.loc[session].gt(0))
        names = columns[usable]
        if len(names) < 8:
            last_session = session
            continue
        # The frozen ETF panel is complete after eligibility. Positions outside
        # the current set are liquidated only when their data remain tradable.
        if active.drop(names).abs().sum() > config.tolerance:
            return CrossAssetResult(pd.DataFrame(records).set_index("session"), pd.DataFrame(weights),
                                    pd.DataFrame(rebalances), "INVALID", "INELIGIBLE_HELD_ASSET")
        history = returns.loc[:session, names].tail(config.covariance_window)
        covariance = history.cov().to_numpy(dtype=float) * config.rebalance_every
        diagonal = np.diag(np.diag(covariance))
        covariance = ((1 - config.covariance_shrinkage) * covariance
                      + config.covariance_shrinkage * diagonal)
        alpha = expected_return.loc[session, names].to_numpy(dtype=float)
        loadings = factor_loadings.loc[names].to_numpy(dtype=float)
        previous = active.loc[names].to_numpy(dtype=float)
        liquidity = adv.loc[session, names].to_numpy(dtype=float)
        capacity = liquidity * config.max_participation / config.nav
        daily_vol = np.sqrt(np.maximum(np.diag(covariance) / config.rebalance_every, 0))

        base = previous.copy()
        if config.hard_dollar_neutral:
            base -= base.mean()
        max_abs = np.abs(base).max()
        if max_abs > config.max_name:
            base *= config.max_name / max_abs
        if np.abs(base).sum() > config.max_gross:
            base *= config.max_gross / np.abs(base).sum()

        def projected_cost(candidate):
            return estimate_costs(previous, candidate, daily_vol, liquidity, config.nav, costs)

        def components(candidate):
            factor = loadings.T @ candidate
            cost = projected_cost(candidate)
            return {
                "alpha": float(alpha @ candidate),
                "variance": float(candidate @ covariance @ candidate),
                "factor_penalty": float(config.factor_penalty * (factor @ factor)),
                "cost": float(cost["total"]),
            }

        def objective(candidate):
            value = components(candidate)
            return -(value["alpha"] - config.risk_aversion * value["variance"]
                     - value["factor_penalty"] - value["cost"])

        constraints = [
            {"type": "ineq", "fun": lambda w: config.max_gross - np.abs(w).sum()},
            {"type": "ineq", "fun": lambda w: config.max_turnover - np.abs(w - previous).sum()},
            {"type": "ineq", "fun": lambda w: capacity - np.abs(w - previous)},
        ]
        if config.hard_dollar_neutral:
            constraints.append({"type": "eq", "fun": lambda w: w.sum()})
        else:
            constraints.extend([
                {"type": "ineq", "fun": lambda w: config.net_cap - w.sum()},
                {"type": "ineq", "fun": lambda w: config.net_cap + w.sum()},
            ])
        result = minimize(
            objective, base, method="SLSQP",
            bounds=Bounds(np.full(len(names), -config.max_name),
                          np.full(len(names), config.max_name)),
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": config.max_iterations, "disp": False},
        )
        target_inside = np.asarray(result.x, dtype=float)
        feasible = (
            np.isfinite(target_inside).all()
            and np.abs(target_inside).sum() <= config.max_gross + config.tolerance
            and np.abs(target_inside - previous).sum() <= config.max_turnover + config.tolerance
            and (np.abs(target_inside - previous) <= capacity + config.tolerance).all()
            and (abs(target_inside.sum()) <= config.tolerance if config.hard_dollar_neutral
                 else abs(target_inside.sum()) <= config.net_cap + config.tolerance)
        )
        if not feasible:
            return CrossAssetResult(pd.DataFrame(records).set_index("session"), pd.DataFrame(weights),
                                    pd.DataFrame(rebalances), "INVALID", "SOFT_OPTIMIZER_INFEASIBLE")

        target_cost = projected_cost(target_inside)
        expected_alpha = float(alpha @ target_inside)
        # Compare the new portfolio with the actual old portfolio. Include the
        # current transition plus only the additional future liquidation cost
        # created by the new target; do not charge the old position twice.
        zero = np.zeros(len(names))
        target_exit = estimate_costs(
            target_inside, zero, daily_vol, liquidity, config.nav, costs
        )["transaction"]
        previous_exit = estimate_costs(
            previous, zero, daily_vol, liquidity, config.nav, costs
        )["transaction"]
        gate_result = incremental_trade_gate(
            alpha, previous, target_inside, covariance, loadings, config,
            target_cost["transaction"], previous_exit, target_exit,
        )
        admitted = bool(gate_result["admitted"])
        if not admitted:
            target_inside = base
            target_cost = projected_cost(target_inside)
        target = pd.Series(0.0, index=columns)
        target.loc[names] = target_inside
        pending_cost = target_cost["transaction"]
        pending_turnover = float((target - active).abs().sum())
        active = target
        factor = factor_loadings.T @ target
        values = components(target_inside)
        rebalances.append({
            "session": session, "eligible_assets": len(names),
            "gross": float(target.abs().sum()), "net": float(target.sum()),
            "turnover": pending_turnover, "expected_alpha": values["alpha"],
            "variance": values["variance"], "factor_penalty": values["factor_penalty"],
            "delta_expected_alpha": gate_result["delta_expected_alpha"],
            "incremental_roundtrip_cost": gate_result["incremental_roundtrip_cost"],
            "incremental_risk_buffer": gate_result["incremental_risk_buffer"],
            "cost_gate": gate_result["threshold"], "trade_admitted": bool(admitted),
            "max_factor_exposure": float(factor.abs().max()),
            **{f"exposure_{name}": float(value) for name, value in factor.items()},
        })
        last_session = session
    return CrossAssetResult(pd.DataFrame(records).set_index("session"), pd.DataFrame(weights),
                            pd.DataFrame(rebalances).set_index("session"), "COMPLETED", "OK")
