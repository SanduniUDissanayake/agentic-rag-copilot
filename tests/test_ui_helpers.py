import pytest

from ui_helpers import (
    MAX_CHATS,
    NEW_CHAT_TITLE,
    chat_title,
    company_label,
    delete_chat,
    describe_tool_call,
    escape_dollars,
    find_chat,
    friendly_error,
    new_chat,
    normalize_spaces,
    save_chat,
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


# ---- Recent chats -----------------------------------------------------------

def _chat(chat_id, *questions):
    c = new_chat(chat_id)
    c["messages"] = [{"q": q, "r": None, "error": None, "streamed": True} for q in questions]
    return c


def test_chat_title_short_question_unchanged():
    assert chat_title("What is Woolworths Group's ABN?") == "What is Woolworths Group's ABN?"


def test_chat_title_truncates_to_40_chars():
    title = chat_title("What was BHP's copper capital expenditure in FY2026 compared with FY2025?")
    assert len(title) == 40
    assert title.endswith("…")
    assert title.startswith("What was BHP's copper capital")


def test_chat_title_exactly_40_chars_kept():
    q = "x" * 40
    assert chat_title(q) == q


def test_chat_title_collapses_whitespace_and_empty():
    assert chat_title("  Telstra\n\n income  ") == "Telstra income"
    assert chat_title("") == NEW_CHAT_TITLE
    assert chat_title(None) == NEW_CHAT_TITLE


def test_save_chat_titles_from_first_question_and_puts_it_first():
    chats = save_chat([], _chat("a", "First question about BHP", "follow-up"))
    chats = save_chat(chats, _chat("b", "Second chat"))
    assert [c["id"] for c in chats] == ["b", "a"]
    assert chats[1]["title"] == "First question about BHP"


def test_save_chat_no_duplicates_and_moves_to_front():
    a, b = _chat("a", "qa"), _chat("b", "qb")
    chats = save_chat(save_chat([], a), b)
    chats = save_chat(chats, a)
    assert [c["id"] for c in chats] == ["a", "b"]


def test_save_chat_skips_empty_chat():
    assert save_chat([], new_chat("empty")) == []


def test_save_chat_keeps_at_most_20():
    chats = []
    for i in range(25):
        chats = save_chat(chats, _chat(f"c{i}", f"question {i}"))
    assert len(chats) == MAX_CHATS == 20
    assert chats[0]["id"] == "c24"          # newest first
    assert find_chat(chats, "c4") is None   # oldest five dropped
    assert find_chat(chats, "c5") is not None


def test_delete_chat():
    chats = [_chat("a", "qa"), _chat("b", "qb"), _chat("c", "qc")]
    assert [c["id"] for c in delete_chat(chats, "b")] == ["a", "c"]
    assert delete_chat(chats, "missing") == chats


def test_switching_chats_loads_messages_and_keeps_current():
    # current chat "a" is saved, then "b" is opened (same flow as app.open_chat)
    a, b = _chat("a", "Telstra income?"), _chat("b", "Woolworths ABN?")
    chats = save_chat([], b)
    chats = save_chat(chats, a)              # saving current before switching
    current = find_chat(chats, "b")
    assert current["messages"][0]["q"] == "Woolworths ABN?"
    assert find_chat(chats, "a")["messages"][0]["q"] == "Telstra income?"
    assert find_chat(chats, "nope") is None
