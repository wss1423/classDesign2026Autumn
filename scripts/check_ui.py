"""Exercise the real Flask UI in installed Chrome and save evidence screenshots."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "screenshots"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    issues: list[str] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(CHROME), headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.on("pageerror", lambda error: issues.append(f"pageerror: {error}"))
        page.on("console", lambda message: issues.append(f"console: {message.text}") if message.type == "error" else None)
        base_url = os.environ.get("TITLE_SIM_URL", "http://127.0.0.1:5000")
        page.goto(base_url, wait_until="networkidle")
        page.wait_for_function("document.querySelector('#statTitles').textContent.includes('977')")
        page.screenshot(path=OUT / "01_home.png", full_page=True)

        page.locator("#compareExample").click()
        page.locator("#compareResult").wait_for(state="visible")
        page.wait_for_function("document.querySelector('#cosineLevel').textContent === '高分区'")
        assert "0.4118" in page.locator("#jaccardExplain").text_content()
        assert page.locator("#compareChart canvas").count() >= 1
        page.wait_for_timeout(1000)
        compare_cards = page.locator(".metric-note").count()
        assert compare_cards == 3
        page.screenshot(path=OUT / "02_compare.png", full_page=True)

        page.locator("#tab-search").click()
        page.locator("#searchExample").click()
        page.locator("#searchResult").wait_for(state="visible")
        page.wait_for_function("document.querySelectorAll('#neighborList .neighbor-item').length === 10")
        assert page.locator("#searchChart canvas").count() >= 1
        assert page.locator("#neighborList .neighbor-item").count() == 10
        assert page.locator("#neighborList .score-pair.jaccard").count() == 10
        page.wait_for_timeout(700)
        first_title = page.locator("#neighborList .neighbor-item h4").first.text_content()
        page.screenshot(path=OUT / "03_search.png", full_page=True)

        page.locator("#tab-cluster").click()
        page.wait_for_function("document.querySelector('#clusterCards .cluster-card') !== null")
        page.wait_for_selector("#clusterChart canvas")
        assert page.locator("#clusterCards .cluster-card").count() == 8
        page.wait_for_timeout(1000)
        cluster_text = page.locator("#clusterNarrative").text_content()
        page.screenshot(path=OUT / "04_clusters.png", full_page=True)

        page.set_viewport_size({"width": 390, "height": 844})
        page.locator("#tab-search").click()
        assert not page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
        page.locator("#tab-compare").click()
        page.wait_for_timeout(1100)
        overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
        page.screenshot(path=OUT / "05_mobile.png", full_page=True)
        browser.close()

    report = {
        "passed": not issues and not overflow,
        "compare_metric_cards": compare_cards,
        "search_results": 10,
        "search_first_title": first_title,
        "cluster_cards": 8,
        "cluster_narrative": cluster_text,
        "mobile_horizontal_overflow": overflow,
        "browser_issues": issues,
        "screenshots": sorted(path.name for path in OUT.glob("*.png")),
    }
    (OUT / "ui_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
