# Equity Stat-Arb v14 — Fundamental Surprise + Residual Momentum

## Objective

Test one new information source rather than another OHLCV combination. The candidate combines
point-in-time quarterly fundamental change with 126-to-21-session industry-residual momentum.
The 50/50 blend is fixed and is not optimized.

## Data gate

Backtesting is blocked until all of the following exist with historical point-in-time semantics:

- daily historical large-cap membership keyed by stable entity identifier;
- 10-Q/10-Q/A accession number and exact EDGAR acceptance timestamp;
- as-filed quarterly revenue, operating income and operating cash flow;
- amendments preserved as new events rather than rewriting prior history;
- adjusted prices, unadjusted liquidity and delisting/identity continuity;
- historical borrow availability and annualized borrow cost.

The SEC submissions and XBRL APIs are the primary public source. A filing becomes usable only on
the trading session after its acceptance timestamp. Companyfacts `filed` dates alone are not
sufficient for this protocol.

## Signal

For each filing event, calculate revenue-growth acceleration, year-over-year operating-margin
change and year-over-year operating-cash-flow/revenue change. Winsorize and z-score each component
within industry. At least two components must be present.

Residual momentum is the stock's log return from t-126 to t-21 minus the contemporaneous industry
peer mean, standardized within industry. The frozen score is:

`0.5 * FundamentalSurprise + 0.5 * ResidualMomentum`.

## Portfolio

- Within each industry, long the top 20% and short the bottom 20%.
- Rebalance every 21 sessions.
- Dollar and industry neutral; rebalance beta exposure within ±0.05.
- Maximum absolute name weight 1%; gross exposure at most 100%.
- Model spread, slippage, impact, borrow and dividend compensation.
- A trade is admitted only when incremental expected return relative to the existing portfolio
  exceeds incremental round-trip cost plus incremental variance buffer.

No result may be reported until the data gate passes and a train/development/future-test split is
committed. `orders_allowed=false`.
