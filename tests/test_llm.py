import pytest

from llm.budget import Budget, BudgetExceeded, estimate_tokens
from llm.ledger import record, summarize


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
