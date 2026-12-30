"""Filter the raw OpenAlex metadata into an auditable Chinese-title corpus."""

from __future__ import annotations

import csv
import json
import logging
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.logging_config import configure_logging  # noqa: E402

RAW = ROOT / "data" / "raw" / "openalex_dissertations_zh_2010_2025.json"
OUT = ROOT / "data" / "processed"
ALLOWED_SOURCE_MARKERS = ("Institutional Repository", "OpenIR", "Institutional knowledge base")
MIN_CJK_CHARS = 6
LOGGER = logging.getLogger("title_sim.data")


def cjk_count(text: str) -> int:
    return sum("\u3400" <= char <= "\u9fff" for char in text)


def normalized_key(text: str) -> str:
    return "".join(
        char.casefold()
        for char in unicodedata.normalize("NFKC", text)
        if char.isalnum()
    )


def normalized_display(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def main() -> int:
    configure_logging(console_level="INFO", log_file=ROOT / "logs" / "prepare_data.log")
    raw = json.loads(RAW.read_text(encoding="utf-8"))
    records = raw["records"]
    excluded = Counter()
    kept: list[dict] = []
    seen: dict[str, str] = {}
    duplicates: list[dict] = []

    for work in records:
        title = (work.get("title") or "").strip()
        location = work.get("primary_location") or {}
        source = location.get("source") or {}
        source_name = source.get("display_name") or ""
        if not any(marker in source_name for marker in ALLOWED_SOURCE_MARKERS):
            excluded["non_institutional_source"] += 1
            continue
        if cjk_count(title) < MIN_CJK_CHARS:
            excluded["too_few_cjk"] += 1
            continue
        key = normalized_key(title)
        if not key:
            excluded["empty_after_normalization"] += 1
            continue
        if key in seen:
            excluded["duplicate_normalized"] += 1
            duplicates.append({"retained": seen[key], "removed": work["id"], "title": title})
            continue
        seen[key] = work["id"]
        kept.append(
            {
                "openalex_id": work["id"],
                "raw_title": title,
                "publication_year": work.get("publication_year"),
                "source": source_name,
                "landing_page_url": location.get("landing_page_url") or "",
                "doi": work.get("doi") or "",
                "normalized_key": key,
                "normalized_title": normalized_display(title),
            }
        )

    kept.sort(key=lambda row: (row["publication_year"] or 0, row["openalex_id"]))
    for index, row in enumerate(kept, 1):
        row["title_id"] = f"T{index:04d}"

    OUT.mkdir(parents=True, exist_ok=True)
    fields = [
        "title_id", "openalex_id", "raw_title", "normalized_title", "publication_year",
        "source", "landing_page_url", "doi", "normalized_key",
    ]
    with (OUT / "titles.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in kept)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": str(RAW.relative_to(ROOT)).replace("\\", "/"),
        "license": raw.get("license"),
        "filter": raw.get("filter"),
        "rules": [
            "来源名称属于机构知识库或机构开放仓储",
            f"原始标题至少包含 {MIN_CJK_CHARS} 个汉字",
            "NFKC 规范化并仅保留字母、数字和汉字后去重",
        ],
        "raw_count": len(records),
        "retained_count": len(kept),
        "excluded": dict(excluded),
        "duplicates": duplicates,
        "by_year": dict(sorted(Counter(str(r["publication_year"]) for r in kept).items())),
        "by_source": dict(Counter(r["source"] for r in kept).most_common()),
    }
    (OUT / "data_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    LOGGER.info("data_prepared raw=%d retained=%d excluded=%s", len(records), len(kept), dict(excluded))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
