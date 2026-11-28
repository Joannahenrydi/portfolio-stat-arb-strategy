# Stat-Arb v13 — Soft-Penalty Revision

## Decision

`V13_SOFT_PENALTY_REJECTED — ALPHA DOES NOT CLEAR COST GATE`

The 2021–2024 test was not loaded. This revision preserves the historical v13 and evaluates a new
soft-penalty ablation against the v12 exact-neutral controls.

## Development results

| Experiment | Net CAGR | Net Sharpe | Gross Sharpe | Max DD | Trade admission |
|---|---:|---:|---:|---:|---:|
| Exact-neutral trend control | -0.74% | -0.715 | -0.399 | -4.28% | 100% |
| Exact-neutral Kalman RV | -0.02% | -0.141 | +0.283 | -0.47% | 100% |
| Soft-factor Kalman RV | -0.70% | -0.652 | -0.354 | -4.56% | 100% |
| Soft RV + cost gate | 0.00% | n/a | n/a | 0.00% | **0%** |
| Soft RV + cost gate + shrinkage | 0.00% | n/a | n/a | 0.00% | **0%** |
| Separate directional trend | +0.51% | +0.159 | +0.308 | -8.10% | 39.8% |

## Findings

Exact neutrality was not the only problem. Relaxing macro-factor neutrality increased exposure and
turnover, but made Kalman RV worse before costs as well as after costs. The signal's small positive
development gross Sharpe under exact neutrality did not survive the soft optimizer.

The cost gate rejected every proposed RV trade. That is the correct economic outcome: the
train-calibrated expected edge never exceeded 1.5 times modeled round-trip cost. Covariance
shrinkage cannot create an edge that is smaller than execution friction.

The gate was re-audited to compare `alpha @ (new_weight - old_weight)`, not total target alpha.
It also charges only incremental transition/liquidation cost and adds a buffer only when variance
or factor risk increases. The corrected implementation still admitted zero RV trades.

Separating trend from RV was still necessary and informative. Directional trend recovered positive
development performance after the incremental cost-gate correction, but net Sharpe was only 0.159
and CAGR only 0.51%. Combining it with an all-cash RV
sleeve adds no diversification value.

The next Stat-Arb version should not tune the factor penalty or weaken the cost gate to force
trades. It needs a new residual-information source with materially larger expected return per unit
turnover. `orders_allowed` remains false.
