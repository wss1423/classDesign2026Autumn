"""Refresh Word fields/TOC, save the final DOCX and export the PDF preview."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pythoncom
import win32com.client

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "230103501041王顺--智能系统开发综合训练--说明书.docx"
PDF = ROOT / "reports" / "说明书预览.pdf"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    PDF.parent.mkdir(parents=True, exist_ok=True)
    pythoncom.CoInitialize()
    word = None
    document = None
    started = time.time()
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        document = word.Documents.Open(
            str(REPORT), ConfirmConversions=False, ReadOnly=False,
            AddToRecentFiles=False, Visible=False,
        )
        document.Repaginate()
        time.sleep(0.4)
        document.Fields.Update()
        for index in range(1, document.TablesOfContents.Count + 1):
            document.TablesOfContents(index).Update()
        document.Repaginate()
        time.sleep(0.6)
        document.Save()
        document.ExportAsFixedFormat(
            str(PDF), 17, False, 0, 0, 1, 1, 0, True, True, 0, False, False, False
        )
        print(
            f"pages={document.ComputeStatistics(2)} toc={document.TablesOfContents.Count} "
            f"docx_bytes={REPORT.stat().st_size} pdf_bytes={PDF.stat().st_size} "
            f"elapsed={time.time() - started:.1f}s"
        )
        document.Close(False)
        document = None
        word.Quit()
        word = None
    finally:
        if document is not None:
            try:
                document.Close(False)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
