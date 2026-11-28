"""Collect immutable SEC submissions and companyfacts snapshots for v14.

Requires SEC_USER_AGENT with an organization/application and contact address.
The collector preserves raw JSON; normalization and the v14 data gate are separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

import pandas as pd

BASE = "https://data.sec.gov"
MIN_INTERVAL_SECONDS = 0.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_json(path: str, user_agent: str) -> dict:
    request = Request(
        f"{BASE}{path}",
        headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
    )
    with urlopen(request, timeout=120) as response:
        if response.status != 200:
            raise RuntimeError(f"SEC request failed: {response.status} {path}")
        return json.loads(response.read())


def main(entity_map: Path, output: Path) -> None:
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in user_agent or len(user_agent) < 8:
        raise RuntimeError(
            "SEC_USER_AGENT must identify the application and a contact email"
        )
    mapping = pd.read_csv(entity_map, dtype={"cik": "string"})
    required = {"entity_id", "cik", "symbol", "sector"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise ValueError(f"entity map missing columns: {','.join(missing)}")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for row in mapping.drop_duplicates("cik").itertuples(index=False):
        cik = str(row.cik).zfill(10)
        issuer = output / cik
        issuer.mkdir(exist_ok=True)
        submissions = fetch_json(f"/submissions/CIK{cik}.json", user_agent)
        time.sleep(MIN_INTERVAL_SECONDS)
        companyfacts = fetch_json(f"/api/xbrl/companyfacts/CIK{cik}.json", user_agent)
        time.sleep(MIN_INTERVAL_SECONDS)
        submission_path = issuer / "submissions.json"
        fact_path = issuer / "companyfacts.json"
        submission_path.write_text(json.dumps(submissions) + "\n")
        fact_path.write_text(json.dumps(companyfacts) + "\n")
        additional = []
        for entry in submissions.get("filings", {}).get("files", []):
            name = entry.get("name")
            if not name:
                continue
            payload = fetch_json(f"/submissions/{name}", user_agent)
            time.sleep(MIN_INTERVAL_SECONDS)
            destination = issuer / name
            destination.write_text(json.dumps(payload) + "\n")
            additional.append({"file": str(destination), "sha256": sha256(destination)})
        records.append({
            "entity_id": row.entity_id, "symbol": row.symbol, "sector": row.sector,
            "cik": cik, "submissions": str(submission_path),
            "submissions_sha256": sha256(submission_path),
            "companyfacts": str(fact_path), "companyfacts_sha256": sha256(fact_path),
            "additional_submission_files": additional,
        })
    manifest = {
        "status": "SEC_RAW_SNAPSHOT_COLLECTED_NORMALIZATION_REQUIRED",
        "source": "data.sec.gov submissions and companyfacts APIs",
        "entities": records,
        "raw_files_immutable": True,
        "orders_allowed": False,
    }
    (output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"status": manifest["status"], "entities": len(records)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--entity-map", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.entity_map, args.output)
