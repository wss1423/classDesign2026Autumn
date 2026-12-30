"""Create a stratified, title-only snapshot of the NDLTD open bibliography."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import requests
from opencc import OpenCC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.preprocess import normalize_for_edit  # noqa: E402

CATALOG = "https://data.gov.tw/dataset/14024"
LICENSE = "https://data.gov.tw/license"
YEARS = (105, 109, 112)
PER_CELL = 20
SCHOOL_CAP = 20
SEED = 42
DISCIPLINES = {
    "engineering": r"電機工程|機械工程|土木工程|化學工程|材料科學|環境工程|工業工程",
    "education": r"教育政策|教育行政|教育學|教育研究|幼兒教育|課程與教學|特殊教育",
    "law": r"法律|法學|財經法|科技法",
    "business": r"企業管理|財務金融|會計學|經濟學|國際企業|行銷管理",
    "health": r"公共衛生|護理學|醫學系|牙醫|職能治療|醫務管理|藥學",
    "agriculture": r"農藝|園藝|植物病理|農業經濟|森林學|動物科學|獸醫",
    "arts": r"美術|音樂學|戲劇|藝術史|電影學|音樂系|戲曲",
    "computing": r"資訊工程|資訊科學|資訊管理|資訊科技|電腦科學|人工智慧",
}
FIELDS = ("record_url", "raw_title", "school", "department", "academic_year", "degree", "discipline")


def collect(raw: bytes, year: int, groups: dict, converter: OpenCC) -> dict:
    audit = Counter()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        audit["input_rows"] += 1
        title = row["論文名稱"].strip()
        key = normalize_for_edit(converter.convert(title))
        if sum("\u3400" <= char <= "\u9fff" for char in key) < 6:
            audit["short_chinese_title"] += 1
            continue
        school = row["學校名稱"].strip()
        department = row["系所名稱"].strip()
        degree = row["學位類別"].strip()
        url = row["博碩士論文網址"].strip()
        parsed = urlparse(url)
        if (not school or not department or degree not in {"碩士", "博士"}
                or row["畢業學年度"].strip() != str(year)
                or parsed.scheme not in {"http", "https"}
                or parsed.hostname not in {"hdl.handle.net", "ndltd.ncl.edu.tw"}):
            audit["incomplete_metadata"] += 1
            continue
        matches = [name for name, pattern in DISCIPLINES.items() if re.search(pattern, department)]
        if len(matches) != 1:
            audit["no_unique_discipline_match"] += 1
            continue
        discipline = matches[0]
        groups[(discipline, year)].append((key, dict(zip(FIELDS, (
            url, title, school, department, year, degree, discipline,
        )))))
        audit["eligible_rows"] += 1
    return dict(audit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Use local CSVs named 105ndltd.csv, etc.")
    args = parser.parse_args()
    converter = OpenCC("t2s")
    groups = defaultdict(list)
    inputs = []
    for year in YEARS:
        url = f"https://ndltd.ncl.edu.tw/opendata/{year}ndltd.csv"
        if args.input_dir:
            raw = (args.input_dir / f"{year}ndltd.csv").read_bytes()
        else:
            response = requests.get(url, timeout=(15, 180))
            response.raise_for_status()
            raw = response.content
        counts = collect(raw, year, groups, converter)
        inputs.append({"academic_year": year, "url": url, "sha256": hashlib.sha256(raw).hexdigest(), **counts})

    with (ROOT / "data/processed/titles.csv").open(encoding="utf-8-sig", newline="") as handle:
        seen_titles = {normalize_for_edit(converter.convert(row["raw_title"])) for row in csv.DictReader(handle)}
    school_counts = Counter()
    seen_urls = set()
    selected = []
    for (discipline, year), candidates in sorted(groups.items()):
        candidates.sort(key=lambda item: (
            hashlib.sha256(f"{SEED}:{item[1]['record_url']}".encode()).digest(), item[1]["raw_title"],
        ))
        cell = []
        for key, row in candidates:
            school = row["school"]
            if key in seen_titles or row["record_url"] in seen_urls or school_counts[school] >= SCHOOL_CAP:
                continue
            cell.append(row)
            seen_titles.add(key)
            seen_urls.add(row["record_url"])
            school_counts[school] += 1
            if len(cell) == PER_CELL:
                break
        if len(cell) != PER_CELL:
            raise ValueError(f"Unable to fill {discipline}, {year}: {len(cell)} / {PER_CELL}")
        selected.extend(cell)
    if len(selected) != PER_CELL * len(DISCIPLINES) * len(YEARS):
        raise ValueError("At least one discipline/year cell is absent from source data")

    snapshot = ROOT / "data/raw/ndltd_sample.csv"
    with snapshot.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    manifest = {
        "source": "National Central Library NDLTD, government open data catalog 14024",
        "catalog_url": CATALOG, "license_url": LICENSE,
        "source_files": inputs,
        "sample_sha256_lf": hashlib.sha256(snapshot.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "seed": SEED, "per_discipline_year": PER_CELL, "per_school_cap": SCHOOL_CAP,
        "discipline_department_patterns": DISCIPLINES,
        "sampling_order": "Ascending discipline and academic year, then SHA-256 of seed and record URL",
        "title_count": len(selected), "school_count": len(school_counts),
        "by_school": dict(school_counts.most_common()),
        "by_degree": dict(Counter(row["degree"] for row in selected)),
        "by_discipline": dict(Counter(row["discipline"] for row in selected)),
    }
    snapshot.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(selected)} titles from {len(school_counts)} schools")


if __name__ == "__main__":
    main()
