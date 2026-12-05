"""Build storage/documents.json: one metadata entry per annual report.

Run: python make_manifest.py
Reads the PDFs in data/ only to count pages; nothing is re-ingested.
"""
import json
from pathlib import Path

DATA_DIR = Path("data")
OUT_PATH = Path("storage") / "documents.json"
FISCAL_YEAR = "FY2026"

# Copied from core.COMPANY_FILES so this script does not load torch/llama-index.
COMPANY_FILES = {
    "BHP": "260818_bhpannualreport2026.pdf",
    "CBA": "CBA-2026-Annual-Report.pdf",
    "Telstra": "telstra-financial-results-and-annual-report-for-the-year-ended-30-jun-2026.pdf",
    "Woolworths": "woolworths-2026-annual-report.pdf",
}

SECTORS = {
    "BHP": "Mining",
    "CBA": "Banking",
    "Telstra": "Telecommunications",
    "Woolworths": "Retail",
}

TOPICS = [
    "Revenue and profit",
    "Capital expenditure",
    "Dividends",
    "Risks and outlook",
    "Company details (ABN, registered office)",
]

EXAMPLE_QUESTIONS = {
    "BHP": "What was BHP's copper capital expenditure in FY2026?",
    "CBA": "What were CBA's key financial results in FY2026?",
    "Telstra": "What was Telstra's total income in FY2026?",
    "Woolworths": "What is Woolworths Group's ABN?",
}


def build_entry(company, file_name, pages, size_bytes):
    """Pure function: build one manifest entry (no PDF library needed)."""
    if company not in SECTORS:
        raise ValueError(f"Unknown company: {company}")
    if pages < 0 or size_bytes < 0:
        raise ValueError("pages and size_bytes must be non-negative")
    return {
        "company": company,
        "sector": SECTORS[company],
        "file_name": file_name,
        "pages": int(pages),
        "size_mb": round(size_bytes / (1024 * 1024), 1),
        "fiscal_year": FISCAL_YEAR,
        "ask_about": list(TOPICS),
        "example_question": EXAMPLE_QUESTIONS[company],
    }


def count_pages(path):
    import pymupdf  # imported here so tests and the API do not need it

    with pymupdf.open(path) as doc:
        return doc.page_count


def build_manifest(data_dir=DATA_DIR):
    entries = []
    for company, file_name in COMPANY_FILES.items():
        path = Path(data_dir) / file_name
        entries.append(
            build_entry(company, file_name, count_pages(path), path.stat().st_size)
        )
    return entries


def main():
    entries = build_manifest()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    for e in entries:
        print(f"{e['company']:<11} {e['pages']:>4} pages  {e['size_mb']:>6} MB  {e['file_name']}")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
