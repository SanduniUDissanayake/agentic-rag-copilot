import pytest

from make_manifest import COMPANY_FILES, EXAMPLE_QUESTIONS, build_entry


def test_build_entry_fields():
    e = build_entry("BHP", "bhp.pdf", 300, 5 * 1024 * 1024)
    assert e["company"] == "BHP"
    assert e["sector"] == "Mining"
    assert e["file_name"] == "bhp.pdf"
    assert e["pages"] == 300
    assert e["size_mb"] == 5.0
    assert e["fiscal_year"] == "FY2026"
    assert "Dividends" in e["ask_about"]
    assert e["example_question"] == "What was BHP's copper capital expenditure in FY2026?"


def test_build_entry_sectors_and_questions_for_all_companies():
    sectors = {c: build_entry(c, f, 1, 1)["sector"] for c, f in COMPANY_FILES.items()}
    assert sectors == {
        "BHP": "Mining",
        "CBA": "Banking",
        "Telstra": "Telecommunications",
        "Woolworths": "Retail",
    }
    assert set(EXAMPLE_QUESTIONS) == set(COMPANY_FILES)


def test_build_entry_rounds_size():
    assert build_entry("CBA", "cba.pdf", 10, 1_572_864)["size_mb"] == 1.5


def test_build_entry_topics_are_independent_copies():
    a = build_entry("Telstra", "t.pdf", 1, 1)
    a["ask_about"].append("x")
    assert "x" not in build_entry("Telstra", "t.pdf", 1, 1)["ask_about"]


def test_build_entry_rejects_unknown_company():
    with pytest.raises(ValueError):
        build_entry("Qantas", "q.pdf", 1, 1)


def test_build_entry_rejects_negative_values():
    with pytest.raises(ValueError):
        build_entry("BHP", "b.pdf", -1, 1)
