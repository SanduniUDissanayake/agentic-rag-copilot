import pytest

from ui_helpers import (
    company_label,
    describe_tool_call,
    escape_dollars,
    friendly_error,
    normalize_spaces,
    stream_words,
)

FORBIDDEN = ("http", "localhost", "traceback")


def _clean(msg):
    low = msg.lower()
    return not any(word in low for word in FORBIDDEN)


def test_friendly_error_429_daily_limit():
    msg = friendly_error(429, "Daily demo token limit reached. Please try again tomorrow.")
    assert "daily demo limit" in msg.lower() and "tomorrow" in msg.lower()


def test_friendly_error_429_without_detail_is_daily_limit():
    assert "tomorrow" in friendly_error(429).lower()


def test_friendly_error_429_per_question_budget():
    msg = friendly_error(429, "question ab12: 29000+2000 would exceed 30000 tokens")
    assert "tomorrow" not in msg.lower()


def test_friendly_error_503():
    msg = friendly_error(503, "All providers failed. Groq: timeout")
    assert "busy" in msg.lower() and "minute" in msg.lower()


@pytest.mark.parametrize("code, detail", [
    (500, "Traceback (most recent call last): File core.py"),
    (502, "upstream http://localhost:8001/query failed"),
    (None, "ConnectionError: http://localhost:8001"),
    (429, "http://localhost:8001 Traceback"),
    (503, "https://api.groq.com Traceback"),
    (418, None),
])
def test_friendly_error_never_leaks(code, detail):
    msg = friendly_error(code, detail)
    assert msg and _clean(msg)


@pytest.mark.parametrize("file_name, expected", [
    ("260818_bhpannualreport2026.pdf", "BHP"),
    ("CBA-2026-Annual-Report.pdf", "CBA"),
    ("telstra-financial-results-and-annual-report-for-the-year-ended-30-jun-2026.pdf", "Telstra"),
    ("woolworths-2026-annual-report.pdf", "Woolworths"),
])
def test_company_label_known_files(file_name, expected):
    assert company_label(file_name) == expected


def test_company_label_unknown():
    assert company_label("qantas-2026.pdf") == "qantas-2026"
    assert company_label("") == "Unknown report"
    assert company_label(None) == "Unknown report"


@pytest.mark.parametrize("text", [
    "",
    "one",
    "Telstra reported **$23,405 million**.",
    "  leading spaces and trailing  ",
    "# Heading\n\n- bullet one\n- bullet two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n",
    "tabs\tand\r\nwindows newlines\n",
])
def test_stream_words_roundtrip(text):
    assert "".join(stream_words(text)) == text


def test_stream_words_yields_word_chunks():
    assert list(stream_words("a b\nc")) == ["a ", "b\n", "c"]


def test_describe_tool_call_parses_kwargs():
    label, details = describe_tool_call(
        "company_search", "{'company': 'Telstra', 'question': 'total income'}"
    )
    assert label == "Searched one company's report"
    assert details == "company: Telstra · question: total income"


def test_describe_tool_call_unparseable_args():
    assert describe_tool_call("mystery", "not a dict(") == ("mystery", "not a dict(")


@pytest.mark.parametrize("raw, expected", [
    ("about $23.4 billion and $1.2 billion", r"about \$23.4 billion and \$1.2 billion"),
    ("**$23,405 million**", r"**\$23,405 million**"),
    ("- capex: $4.6B\n- plan: $1.4B", "- capex: \\$4.6B\n- plan: \\$1.4B"),
    (r"already \$5 escaped", r"already \$5 escaped"),
    (r"double \\$5 escaped", r"double \$5 escaped"),
    (r"triple \\\$5 escaped", r"triple \$5 escaped"),
    ("no dollars here", "no dollars here"),
    ("", ""),
])
def test_escape_dollars(raw, expected):
    assert escape_dollars(raw) == expected


@pytest.mark.parametrize("raw, expected", [
    ("was $23,405 million", "was $23,405 million"),
    ("FY 2026", "FY 2026"),
    ("thin space, figure space, hair space", "thin space, figure space, hair space"),
    ("year‑on‑year", "year-on-year"),
    ("plain text stays", "plain text stays"),
    ("", ""),
])
def test_normalize_spaces(raw, expected):
    assert normalize_spaces(raw) == expected


def test_normalize_then_escape_bold_first_sentence():
    raw = "**Telstra's total income was $23,405 million in FY 2026.**"
    out = escape_dollars(normalize_spaces(raw))
    assert out == "**Telstra's total income was \\$23,405 million in FY 2026.**"


def test_escape_dollars_every_dollar_is_singly_escaped():
    import re
    out = escape_dollars(r"a $1 b \$2 c \\$3 d $$4")
    matches = list(re.finditer(r"(\\*)\$", out))
    assert len(matches) == 5
    # every '$' is preceded by exactly one backslash
    assert all(m.group(1) == "\\" for m in matches)
