"""Tail selection and incremental trade admission for equity v14."""

from __future__ import annotations

import numpy as np
import pandas as pd


def industry_tail_signal(
    score: pd.Series, sectors: pd.Series, eligibility: pd.Series, tail: float = 0.20
) -> pd.Series:
    if not 0 < tail < 0.5:
        raise ValueError("tail must lie between zero and one half")
    output = pd.Series(np.nan, index=score.index, dtype=float)
    usable = eligibility.astype(bool) & score.notna() & sectors.notna()
    for _, names in sectors.loc[usable].groupby(sectors.loc[usable]).groups.items():
        values = score.loc[names]
        if len(values) < 10:
            continue
        count = max(1, int(np.floor(len(values) * tail)))
        lower = values.sort_values(kind="mergesort").head(count).index
        upper = values.sort_values(kind="mergesort").tail(count).index
        output.loc[lower] = values.loc[lower]
        output.loc[upper] = values.loc[upper]
    return output


def incremental_admission(
    expected_return: pd.Series,
    old: pd.Series,
    new: pd.Series,
    transition_cost: float,
    old_exit_cost: float,
    new_exit_cost: float,
    old_variance: float,
    new_variance: float,
    risk_aversion: float = 5.0,
    cost_multiple: float = 1.5,
) -> dict[str, float | bool]:
    aligned = [series.reindex(expected_return.index) for series in (old, new)]
    delta_alpha = float(expected_return @ (aligned[1] - aligned[0]))
    incremental_cost = transition_cost + max(new_exit_cost - old_exit_cost, 0.0)
    risk_buffer = risk_aversion * max(new_variance - old_variance, 0.0)
    threshold = cost_multiple * incremental_cost + risk_buffer
    return {
        "delta_expected_return": delta_alpha,
        "incremental_roundtrip_cost": incremental_cost,
        "risk_buffer": risk_buffer,
        "threshold": threshold,
        "admitted": bool(delta_alpha > threshold),
    }
