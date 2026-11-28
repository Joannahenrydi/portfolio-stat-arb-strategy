# Stat-Arb v13 Soft-Penalty Revision

This revision does not overwrite the historical v13 trend experiment. It tests the specific claim
that exact macro-factor neutrality destroyed useful alpha in v12.

## Frozen ablation ladder

- `S0`: original exact-neutral trend and Kalman-RV controls.
- `S1`: Kalman RV with hard dollar neutrality but quadratic penalties for equity, duration,
  credit, commodity and USD exposures.
- `S2`: trend in a separate optimizer with a 35% net cap and soft macro penalties.
- `S3`: S1 plus a no-trade gate requiring incremental alpha relative to the old portfolio to exceed
  1.5 times incremental round-trip transaction cost plus any increase in variance/factor risk.
- `S4`: S3 plus 50% diagonal covariance shrinkage.
- `S5`: portfolio-level inverse-volatility combination of the separately optimized trend and RV
  sleeves. It is diagnostic and does not retroactively merge their optimizers.

All experiments retain 100% gross, 15% name, 25% turnover, 0.10% ADV participation, 1 bp
half-spread, 1 bp slippage, square-root impact 0.10 and 1% annual borrow. Signals are calibrated on
train only. The 2021–2024 test is not loaded.

Parameters are initial research values, not optimized values. No result authorizes orders.
