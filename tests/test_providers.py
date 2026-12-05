import asyncio
from unittest.mock import AsyncMock

import pytest

from llm.budget import BudgetExceeded
from llm.providers import (
    configured_providers,
    failover_order,
    parse_providers,
    provider_list,
    run_failover,
)

ALL_KEYS = {"GROQ_API_KEY": "g", "GEMINI_API_KEY": "m", "HF_TOKEN": "h"}


def run(coro):
    return asyncio.run(coro)


# ---- order from PROVIDERS ---------------------------------------------------

def test_provider_list_default_when_unset():
    assert provider_list({}) == ["Groq", "Gemini"]


def test_provider_list_from_env():
    env = {"PROVIDERS": "HuggingFace,Groq,Gemini"}
    assert provider_list(env) == ["HuggingFace", "Groq", "Gemini"]


def test_parse_providers_case_spaces_dupes_unknown():
    assert parse_providers(" groq , huggingface,GROQ, openai ,") == ["Groq", "HuggingFace"]


def test_failover_order_preferred_first():
    assert failover_order("Gemini", ["Groq", "HuggingFace", "Gemini"]) == [
        "Gemini", "Groq", "HuggingFace"]


def test_failover_order_ignores_preferred_not_in_providers():
    assert failover_order("Gemini", ["HuggingFace", "Groq"]) == ["HuggingFace", "Groq"]


def test_configured_providers_requires_keys():
    env = {"PROVIDERS": "Groq,Gemini,HuggingFace", "GROQ_API_KEY": "g", "HF_TOKEN": "  "}
    assert configured_providers(env) == ["Groq"]


# ---- missing-key skip -------------------------------------------------------

def test_run_failover_skips_provider_without_key(capsys):
    attempt = AsyncMock(return_value="answer from HF")
    env = {"HF_TOKEN": "h"}  # no GROQ_API_KEY
    result = run(run_failover(["Groq", "HuggingFace"], attempt, env=env, run_id="r1"))
    assert result == "answer from HF"
    attempt.assert_awaited_once_with("HuggingFace")
    out = capsys.readouterr().out
    assert "[copilot] skipping Groq: no key" in out
    assert "[copilot] r1 trying HuggingFace" in out


def test_run_failover_no_keys_at_all():
    attempt = AsyncMock()
    with pytest.raises(RuntimeError, match="No model provider is configured"):
        run(run_failover(["Groq", "Gemini"], attempt, env={}))
    attempt.assert_not_awaited()


# ---- fallback when the first provider raises --------------------------------

def test_run_failover_falls_back_when_first_raises(capsys):
    async def attempt(provider):
        if provider == "Groq":
            raise TimeoutError("Groq timed out")
        return f"answer from {provider}"

    result = run(run_failover(["Groq", "HuggingFace", "Gemini"], attempt, env=ALL_KEYS))
    assert result == "answer from HuggingFace"
    assert "Groq failed: TimeoutError: Groq timed out" in capsys.readouterr().out


def test_run_failover_all_fail_lists_every_error():
    attempt = AsyncMock(side_effect=[ValueError("bad gateway"), ConnectionError("down")])
    with pytest.raises(RuntimeError) as exc:
        run(run_failover(["Groq", "Gemini"], attempt, env=ALL_KEYS))
    assert "Groq: bad gateway" in str(exc.value)
    assert "Gemini: down" in str(exc.value)


def test_run_failover_fatal_error_does_not_fall_back():
    attempt = AsyncMock(side_effect=BudgetExceeded("over budget"))
    with pytest.raises(BudgetExceeded):
        run(run_failover(["Groq", "Gemini"], attempt, env=ALL_KEYS,
                         fatal=(BudgetExceeded,)))
    attempt.assert_awaited_once_with("Groq")


def test_end_to_end_order_preferred_then_providers_env():
    env = {"PROVIDERS": "Groq,HuggingFace", **ALL_KEYS}
    tried = []

    async def attempt(provider):
        tried.append(provider)
        if provider == "HuggingFace":
            raise RuntimeError("HF 503")
        return provider

    order = failover_order("HuggingFace", provider_list(env))
    assert run(run_failover(order, attempt, env=env)) == "Groq"
    assert tried == ["HuggingFace", "Groq"]
