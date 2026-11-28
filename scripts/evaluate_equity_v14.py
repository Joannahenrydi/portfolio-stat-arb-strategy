"""Fail-closed data gate and signal builder for equity Stat-Arb v14."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from features.fundamental_surprise_v14 import REQUIRED_EVENT_COLUMNS

REQUIRED_PROCESSED = {
    "fundamental_events.parquet": REQUIRED_EVENT_COLUMNS,
    "sp500_membership_daily.parquet": {"date", "entity_id", "symbol", "sector"},
    "borrow_cost_daily.parquet": {"date", "symbol", "borrow_annual", "available"},
}
REQUIRED_PRICE = ("bars_all.csv", "bars_raw.csv", "market_calendar.csv")


def inspect_data_gate(price_source: Path, processed: Path) -> dict:
    checks = {}
    for filename in REQUIRED_PRICE:
        checks[f"price_{filename}"] = (price_source / filename).exists()
    schemas = {}
    for filename, columns in REQUIRED_PROCESSED.items():
        path = processed / filename
        checks[f"processed_{filename}"] = path.exists()
        if path.exists():
            frame = pd.read_parquet(path)
            missing = sorted(columns - set(frame.columns))
            schemas[filename] = {"rows": len(frame), "missing_columns": missing}
            checks[f"schema_{filename}"] = not missing
    accepted_exact = False
    amendment_history = False
    if (processed / "fundamental_events.parquet").exists():
        events = pd.read_parquet(processed / "fundamental_events.parquet")
        accepted = pd.to_datetime(events.get("accepted_at"), utc=True, errors="coerce")
        accepted_exact = bool(accepted.notna().all() and (accepted.dt.hour.ne(0) | accepted.dt.minute.ne(0)).any())
        amendment_history = bool(events.get("is_amendment", pd.Series(dtype=bool)).fillna(False).any())
    checks["exact_acceptance_timestamp"] = accepted_exact
    checks["amendment_history_present"] = amendment_history
    passed = bool(all(checks.values()))
    return {
        "status": "V14_DATA_READY" if passed else "V14_BLOCKED_DATA_GATE",
        "checks": checks,
        "schemas": schemas,
        "orders_allowed": False,
    }


def main(price_source: Path, processed: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    decision = inspect_data_gate(price_source, processed)
    (output / "DATA_GATE.json").write_text(json.dumps(decision, indent=2) + "\n")
    if decision["status"] != "V14_DATA_READY":
        report = "# Equity Stat-Arb v14 — Data Gate\n\n"
        report += "`V14_BLOCKED_DATA_GATE`\n\n"
        report += "No backtest was run. Required PIT fundamental events, exact EDGAR acceptance "
        report += "timestamps, amendment history, daily historical membership and borrow-cost "
        report += "data are not all present. The strategy code and protocol are frozen, but no "
        report += "profitability claim is made.\n"
        (output / "REPORT.md").write_text(report)
        print(json.dumps(decision, indent=2))
        return
    raise RuntimeError(
        "V14_DATA_READY: freeze a separate backtest authorization before opening any evaluation window"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--price-source", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/equity_v14"))
    args = parser.parse_args()
    main(args.price_source, args.processed, args.output)
