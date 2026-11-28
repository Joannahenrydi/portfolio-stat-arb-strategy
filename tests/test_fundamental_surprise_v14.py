import numpy as np
import pandas as pd

from features.fundamental_surprise_v14 import quarterly_surprise_events
from portfolio.fundamental_long_short_v14 import incremental_admission, industry_tail_signal


def _events():
    rows = []
    for quarter_index in range(9):
        year, quarter = 2020 + quarter_index // 4, quarter_index % 4 + 1
        rows.append({
            "entity_id": "A", "symbol": "AAA", "sector": "Tech",
            "accepted_at": f"{year}-{quarter * 2 + 1:02d}-15T20:30:00Z",
            "accession_id": str(quarter_index), "form": "10-Q", "is_amendment": False,
            "fiscal_year": year, "fiscal_quarter": quarter,
            "period_end": f"{year}-{quarter * 2 + 1:02d}-01",
            "revenue": 100 + 10 * quarter_index,
            "operating_income": 10 + 2 * quarter_index,
            "operating_cash_flow": 12 + 2 * quarter_index,
        })
    return pd.DataFrame(rows)


def test_fundamental_change_uses_only_prior_accepted_quarters():
    result = quarterly_surprise_events(_events())
    assert result.revenue_growth_acceleration.notna().any()
    first_valid = result.revenue_growth_acceleration.first_valid_index()
    assert first_valid >= 5


def test_amendment_is_a_new_event_not_a_backfill():
    events = _events()
    amendment = events.iloc[-1].copy()
    amendment["accepted_at"] = "2022-12-20T20:30:00Z"
    amendment["accession_id"] = "8A"
    amendment["form"] = "10-Q/A"
    amendment["is_amendment"] = True
    amendment["revenue"] *= 1.2
    result = quarterly_surprise_events(pd.concat([events, amendment.to_frame().T], ignore_index=True))
    assert len(result) == len(events) + 1
    assert result.accepted_at.is_monotonic_increasing


def test_tail_selection_is_industry_local():
    names = [f"A{i}" for i in range(10)] + [f"B{i}" for i in range(10)]
    score = pd.Series(np.arange(20), index=names, dtype=float)
    sectors = pd.Series(["A"] * 10 + ["B"] * 10, index=names)
    selected = industry_tail_signal(score, sectors, pd.Series(True, index=names))
    assert selected.notna().sum() == 8
    assert selected.loc[["A0", "A1", "A8", "A9"]].notna().all()


def test_incremental_gate_does_not_use_total_existing_alpha():
    index = ["A", "B"]
    alpha = pd.Series([.10, .08], index=index)
    old = pd.Series([.50, -.50], index=index)
    new = pd.Series([.51, -.51], index=index)
    result = incremental_admission(alpha, old, new, .001, .01, .01, .02, .02,
                                   risk_aversion=0, cost_multiple=1)
    assert not result["admitted"]
