import json
from datetime import datetime, timezone

import pytest

from llm.budget import Budget, BudgetExceeded, estimate_tokens
from llm.ledger import record, summarize, tokens_today


def test_budget_allows_within_cap():
    b = Budget(100)
    b.check(planned=50)
    b.spend(50)
    assert b.remaining == 50


def test_budget_blocks_over_cap():
    b = Budget(100)
    b.spend(90)
    with pytest.raises(BudgetExceeded):
        b.check(planned=20)


def test_budget_rejects_bad_cap():
    with pytest.raises(ValueError):
        Budget(0)


def test_estimate_tokens_never_zero():
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 400) == 100


def test_ledger_records_and_summarizes(tmp_path):
    p = tmp_path / "usage.jsonl"
    record("copilot", "groq", "m1", 100, 20, path=p)
    record("copilot", "groq", "m1", 50, 10, path=p)
    s = summarize(p)["copilot|m1"]
    assert s["calls"] == 2
    assert s["total_tokens"] == 180


def test_summarize_missing_file(tmp_path):
    assert summarize(tmp_path / "none.jsonl") == {}


def _utc(*args):
    return datetime(*args, tzinfo=timezone.utc).timestamp()


def _write_entries(path, entries):
    lines = [json.dumps({"ts": ts, "total_tokens": n}) for ts, n in entries]
    path.write_text("\n".join(lines) + "\n\n", encoding="utf-8")


def test_tokens_today_missing_file(tmp_path):
    assert tokens_today(tmp_path / "none.jsonl") == 0


def test_tokens_today_counts_only_current_utc_day(tmp_path):
    p = tmp_path / "usage.jsonl"
    now = _utc(2026, 11, 30, 12, 0)
    _write_entries(p, [
        (_utc(2026, 11, 29, 23, 59, 59), 1000),  # yesterday: ignored
        (_utc(2026, 11, 30, 0, 0, 0), 300),      # start of today
        (_utc(2026, 11, 30, 11, 30), 200),       # today
    ])
    assert tokens_today(p, now=now) == 500


def test_tokens_today_ignores_yesterday_only(tmp_path):
    p = tmp_path / "usage.jsonl"
    _write_entries(p, [(_utc(2026, 11, 29, 10, 0), 4000)])
    assert tokens_today(p, now=_utc(2026, 11, 30, 9, 0)) == 0
