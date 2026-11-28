"""Stat-Arb v13 soft-penalty revision with trend/RV separation and cost gate."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.soft_factor import SoftFactorConfig, run_soft_factor_backtest
from portfolio.optimizer import PortfolioCosts
from scripts.evaluate_cross_asset_v12 import (
    TRAIN, VALIDATION, build_family_scores, calibrate, factor_loadings, load_data,
    run_one, segment_metrics,
)
from scripts.evaluate_equity_v7 import sha256

PROTOCOL = Path("docs/STAT_ARB_PROTOCOL_V13_SOFT.md")
COSTS = PortfolioCosts(
    commission_bps=0, half_spread_bps=1, slippage_bps=1,
    impact_coefficient=0.10, borrow_annual=0.01, calendar_days=7,
)


def equal_risk_blend(trend_daily: pd.DataFrame, rv_daily: pd.DataFrame) -> pd.DataFrame:
    returns = pd.concat({"trend": trend_daily.net_return, "rv": rv_daily.net_return}, axis=1)
    vol = returns.rolling(126, min_periods=60).std().shift(1)
    inverse = (1 / vol.where(vol.gt(0))).replace([np.inf, -np.inf], np.nan)
    total = inverse.sum(axis=1, min_count=1)
    weights = inverse.div(total.where(total.gt(0)), axis=0).fillna(0.0)
    weights.loc[total.isna() | total.eq(0)] = 0.5
    frame = pd.DataFrame(index=returns.index)
    frame["net_return"] = (returns * weights).sum(axis=1)
    frame["gross_return"] = frame.net_return
    frame["transaction_cost"] = 0.0
    frame["borrow_cost"] = 0.0
    frame["gross"] = 1.0
    frame["net"] = 0.0
    frame["turnover"] = weights.diff().abs().sum(axis=1).fillna(0)
    return frame


def metrics(daily, start, end):
    from backtest.engine import performance_metrics
    block = daily.loc[start:end]
    values = performance_metrics(block.net_return)
    values["annual_turnover"] = float(block.turnover.sum() / (len(block) / 252))
    return values


def main(source: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(source, VALIDATION[1])
    families = build_family_scores(data)
    artifacts = {name: calibrate(score, data["returns"]) for name, score in families.items()}
    pd.DataFrame([{"family": name, **value} for name, value in artifacts.items()]).to_csv(
        output / "train_family_calibration.csv", index=False
    )
    expected = {
        name: families[name] * artifact["slope"]
        for name, artifact in artifacts.items() if artifact["status"] == "ADMITTED"
    }
    trend, rv = expected["trend"], expected["kalman_relative_value"]
    loadings = factor_loadings()

    from backtest.cross_asset import CrossAssetConfig
    exact_config = CrossAssetConfig(rebalance_every=5, covariance_shrinkage=0.50)
    controls = {
        "S0_exact_neutral_trend": run_one(trend, data, loadings, exact_config, COSTS),
        "S0_exact_neutral_rv": run_one(rv, data, loadings, exact_config, COSTS),
    }
    base_rv = SoftFactorConfig(
        hard_dollar_neutral=True, factor_penalty=0.002,
        covariance_shrinkage=0.0, cost_gate_multiple=0.0,
    )
    configs = {
        "S1_soft_factor_rv": base_rv,
        "S3_cost_gate_rv": replace(base_rv, cost_gate_multiple=1.5),
        "S4_shrunk_cost_gate_rv": replace(
            base_rv, cost_gate_multiple=1.5, covariance_shrinkage=0.50
        ),
        "S2_directional_trend": SoftFactorConfig(
            hard_dollar_neutral=False, net_cap=0.35, factor_penalty=0.002,
            covariance_shrinkage=0.50, cost_gate_multiple=1.5,
        ),
    }
    runs = dict(controls)
    for name, config in configs.items():
        score = trend if name == "S2_directional_trend" else rv
        runs[name] = run_soft_factor_backtest(
            score, data["returns"], data["adv"], data["eligibility"] & score.notna(),
            loadings, config=config, costs=COSTS,
        )
    rows = []
    for name, run in runs.items():
        if run.status != "COMPLETED":
            rows.append({"experiment": name, "period": "all", "status": run.status,
                         "reason": run.reason})
            continue
        run.daily.to_csv(output / f"{name}_daily.csv")
        run.rebalances.to_csv(output / f"{name}_rebalances.csv")
        for period, bounds in (("train", TRAIN), ("development", VALIDATION)):
            result = segment_metrics(run, *bounds)
            rebalances = run.rebalances.loc[bounds[0]:bounds[1]]
            result["trade_admission_rate"] = (
                float(rebalances.trade_admitted.mean())
                if "trade_admitted" in rebalances else 1.0
            )
            rows.append({"experiment": name, "period": period, **result})

    if runs["S2_directional_trend"].status == runs["S4_shrunk_cost_gate_rv"].status == "COMPLETED":
        blend = equal_risk_blend(
            runs["S2_directional_trend"].daily, runs["S4_shrunk_cost_gate_rv"].daily
        )
        blend.to_csv(output / "S5_portfolio_level_blend_daily.csv")
        for period, bounds in (("train", TRAIN), ("development", VALIDATION)):
            rows.append({"experiment": "S5_portfolio_level_blend", "period": period,
                         "status": "COMPLETED", **metrics(blend, *bounds)})

    evaluation = pd.DataFrame(rows)
    evaluation.to_csv(output / "evaluation.csv", index=False)
    development = evaluation.loc[
        evaluation.period.eq("development") & evaluation.status.eq("COMPLETED")
    ].set_index("experiment")
    decision = {
        "status": "V13_SOFT_PENALTY_REJECTED",
        "test_2021_2024_loaded": False,
        "orders_allowed": False,
        "best_development_sharpe_experiment": str(development.sharpe.idxmax()),
        "best_development_sharpe": float(development.sharpe.max()),
        "rv_profitable_after_soft_penalty": bool(
            development.loc["S4_shrunk_cost_gate_rv", "cagr"] > 0
        ),
    }
    (output / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    manifest = {
        "protocol_sha256": sha256(PROTOCOL), "source_sha256": sha256(source),
        "costs": asdict(COSTS),
        "configs": {name: asdict(value) for name, value in configs.items()},
        "test_2021_2024_loaded": False,
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(evaluation.to_string(index=False))
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/stat_arb_v13_soft"))
    args = parser.parse_args()
    main(args.source, args.output)
