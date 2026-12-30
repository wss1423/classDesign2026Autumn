"""Download open thesis metadata from OpenAlex and keep a raw, auditable copy.

OpenAlex metadata is published under CC0. Only bibliographic fields needed by
this course project are requested; author names are deliberately excluded.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


API_URL = "https://api.openalex.org/works"
SELECT = "id,doi,title,publication_year,language,type,primary_location"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/openalex_dissertations_zh_2010_2025.json"),
    )
    parser.add_argument("--per-page", type=int, default=200)
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--end-year", type=int, default=2025)
    args = parser.parse_args()

    filter_query = (
        "type:dissertation,language:zh,"
        f"publication_year:{args.start_year}-{args.end_year},"
        "primary_location.source.country_code:cn"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "title-similarity-course-project/1.0 (OpenAlex metadata reader)"}
    )
    records: list[dict] = []
    page = 1
    pages = 0
    total: int | None = None

    while True:
        params = {
            "filter": filter_query,
            "select": SELECT,
            "per-page": args.per_page,
            "page": page,
        }
        response = session.get(API_URL, params=params, timeout=45)
        response.raise_for_status()
        payload = response.json()
        meta = payload.get("meta", {})
        total = meta.get("count", total)
        batch = payload.get("results", [])
        if not batch:
            break
        records.extend(batch)
        pages += 1
        print(f"page={pages} received={len(batch)} accumulated={len(records)}/{total}")
        if len(records) >= (total or 0):
            break
        page += 1
        time.sleep(0.35)

    if total is not None and len(records) != total:
        print(f"WARNING: expected {total}, received {len(records)}", file=sys.stderr)

    document = {
        "source": "OpenAlex Works API",
        "api_url": API_URL,
        "license": "CC0 (OpenAlex metadata)",
        "filter": filter_query,
        "selected_fields": SELECT.split(","),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "reported_count": total,
        "records": records,
    }
    args.output.write_text(
        json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved {len(records)} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
