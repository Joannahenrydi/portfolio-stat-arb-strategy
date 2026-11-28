"""Point-in-time quarterly fundamental surprise and residual-momentum signals."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_EVENT_COLUMNS = {
    "entity_id", "symbol", "sector", "accepted_at", "accession_id", "form",
    "is_amendment", "fiscal_year", "fiscal_quarter", "period_end",
    "revenue", "operating_income", "operating_cash_flow",
}


def quarterly_surprise_events(events: pd.DataFrame) -> pd.DataFrame:
    """Compute each filing's surprise using only filings accepted earlier in time.

    Amendments replace the same fiscal-quarter state only when the amendment is
    accepted. They never rewrite signals before that timestamp.
    """
    missing = sorted(REQUIRED_EVENT_COLUMNS - set(events.columns))
    if missing:
        raise ValueError(f"fundamental events missing columns: {','.join(missing)}")
    source = events.copy()
    source["accepted_at"] = pd.to_datetime(source.accepted_at, utc=True, errors="coerce")
    source["period_end"] = pd.to_datetime(source.period_end, errors="coerce")
    source = source.dropna(subset=["entity_id", "accepted_at", "period_end"])
    source = source.loc[source.form.astype(str).str.upper().isin({"10-Q", "10-Q/A"})]
    source = source.sort_values(["entity_id", "accepted_at", "accession_id"])
    rows = []
    for entity_id, filings in source.groupby("entity_id", sort=True):
        state: dict[int, dict] = {}
        for row in filings.to_dict("records"):
            quarter = int(row["fiscal_quarter"])
            year = int(row["fiscal_year"])
            if quarter not in (1, 2, 3, 4):
                continue
            key = year * 4 + quarter - 1
            revenue = float(row["revenue"]) if pd.notna(row["revenue"]) else np.nan
            op_income = (
                float(row["operating_income"]) if pd.notna(row["operating_income"]) else np.nan
            )
            cash_flow = (
                float(row["operating_cash_flow"])
                if pd.notna(row["operating_cash_flow"]) else np.nan
            )
            prior_year, prior_quarter, prior_quarter_year = (
                state.get(key - 4), state.get(key - 1), state.get(key - 5)
            )
            growth = (
                revenue / prior_year["revenue"] - 1
                if prior_year and np.isfinite(revenue) and prior_year["revenue"] > 0 else np.nan
            )
            prior_growth = (
                prior_quarter["revenue"] / prior_quarter_year["revenue"] - 1
                if prior_quarter and prior_quarter_year
                and prior_quarter_year["revenue"] > 0 else np.nan
            )
            margin = op_income / revenue if np.isfinite(revenue) and revenue != 0 else np.nan
            old_margin = (
                prior_year["operating_income"] / prior_year["revenue"]
                if prior_year and prior_year["revenue"] != 0 else np.nan
            )
            cash_quality = cash_flow / revenue if np.isfinite(revenue) and revenue != 0 else np.nan
            old_cash_quality = (
                prior_year["operating_cash_flow"] / prior_year["revenue"]
                if prior_year and prior_year["revenue"] != 0 else np.nan
            )
            rows.append({
                **row,
                "revenue_growth_acceleration": growth - prior_growth,
                "operating_margin_change": margin - old_margin,
                "cash_flow_quality_change": cash_quality - old_cash_quality,
            })
            state[key] = {
                "revenue": revenue,
                "operating_income": op_income,
                "operating_cash_flow": cash_flow,
                "accepted_at": row["accepted_at"],
            }
    return pd.DataFrame(rows)


def next_tradable_session(events: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Conservatively make a filing usable on the next session after acceptance."""
    output = events.copy()
    normalized = output.accepted_at.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    positions = sessions.searchsorted(normalized.to_numpy(dtype="datetime64[ns]"), side="right")
    valid = positions < len(sessions)
    output = output.loc[valid].copy()
    output["available_session"] = sessions[positions[valid]].to_numpy()
    return output


def _industry_z(values: pd.Series) -> pd.Series:
    if values.notna().sum() < 5:
        return pd.Series(np.nan, index=values.index)
    clipped = values.clip(values.quantile(.01), values.quantile(.99))
    scale = clipped.std(ddof=1)
    return (clipped - clipped.mean()) / scale if scale > 0 else values * np.nan


def build_fundamental_score(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy()
    components = (
        "revenue_growth_acceleration", "operating_margin_change", "cash_flow_quality_change"
    )
    ranks = []
    for component in components:
        name = f"z_{component}"
        frame[name] = frame.groupby(["available_session", "sector"])[component].transform(
            _industry_z
        )
        ranks.append(name)
    frame["fundamental_surprise"] = frame[ranks].mean(axis=1).where(
        frame[ranks].notna().sum(axis=1).ge(2)
    )
    return frame


def residual_momentum(
    adjusted_close: pd.DataFrame,
    sectors: pd.Series,
    eligibility: pd.DataFrame,
) -> pd.DataFrame:
    raw = np.log(adjusted_close.shift(21)).sub(np.log(adjusted_close.shift(126)))
    peer = pd.DataFrame(index=raw.index, columns=raw.columns, dtype=float)
    for sector in sectors.dropna().unique():
        names = sectors.index[sectors.eq(sector)]
        group = raw.loc[:, names].where(eligibility.loc[:, names])
        peer.loc[:, names] = group.sub(group.mean(axis=1), axis=0)
    stacked = peer.where(eligibility).stack().rename("value").reset_index()
    stacked.columns = ["date", "symbol", "value"]
    stacked["sector"] = stacked.symbol.map(sectors)
    stacked["residual_momentum"] = stacked.groupby(["date", "sector"])["value"].transform(
        _industry_z
    )
    return stacked.pivot(index="date", columns="symbol", values="residual_momentum").reindex(
        index=adjusted_close.index, columns=adjusted_close.columns
    )


def combine_scores(fundamental: pd.DataFrame, momentum: pd.DataFrame) -> pd.DataFrame:
    if not fundamental.index.equals(momentum.index) or not fundamental.columns.equals(momentum.columns):
        raise ValueError("fundamental and momentum panels must align")
    return (0.5 * fundamental + 0.5 * momentum).where(
        fundamental.notna() & momentum.notna()
    )
