"""
Provider-neutral usage records, pricing, shared ledgers, and token estimates.

All of it is opt-in; the default usage records and totals are pinned in
``test_default_behavior.py``.
"""

from __future__ import annotations

import io
import json

import pytest

from thoughtflow import (
    LLM, MEMORY, ReplayLLM, TokenCalibrator, UsageLedger, estimate_tokens, standard_usage,
)

MESSAGES = [{"role": "user", "content": "x" * 300}]
OPENAI_USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 20,
    "prompt_tokens_details": {"cached_tokens": 40},
}
ANTHROPIC_USAGE = {
    "input_tokens": 60,
    "output_tokens": 20,
    "cache_read_input_tokens": 40,
    "cache_creation_input_tokens": 10,
}
PRICES = {"input": 10.0, "output": 100.0, "cache_read": 1.0, "cache_write": 20.0}


def provider(monkeypatch, usage, anthropic=False):
    """Answer every ``urlopen`` with a reply carrying ``usage``."""
    if anthropic:
        reply = {"content": [{"type": "text", "text": "yo"}], "usage": usage}
    else:
        reply = {"choices": [{"message": {"content": "yo"}}], "usage": usage}
    data = json.dumps(reply).encode()
    monkeypatch.setattr("urllib.request.urlopen", lambda request, **kwargs: io.BytesIO(data))


def test_standard_usage_counts_all_input_for_every_provider(monkeypatch):
    provider(monkeypatch, ANTHROPIC_USAGE, anthropic=True)
    llm = LLM("anthropic:m", key="k")
    llm.call(MESSAGES)

    assert llm.last_usage["prompt_tokens"] == 60
    assert standard_usage(llm.last_usage) == {
        "prompt_tokens": 110,
        "completion_tokens": 20,
        "cached_tokens": 40,
        "cache_write_tokens": 10,
        "reasoning_tokens": 0,
        "service": "anthropic",
        "model": "m",
    }


def test_standard_usage_leaves_openai_totals_alone():
    record = {"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 40, "cost": 0.5}

    standard = standard_usage(record)

    assert (standard["prompt_tokens"], standard["cached_tokens"], standard["cost"]) == (100, 40, 0.5)
    assert standard_usage(None) is None


def test_prices_fill_a_missing_cost(monkeypatch):
    provider(monkeypatch, ANTHROPIC_USAGE, anthropic=True)
    seen = []
    llm = LLM("anthropic:m", key="k", prices=PRICES, on_usage=seen.append)

    llm.call(MESSAGES)

    # 60 plain at 10, 40 read at 1, 10 written at 20, 20 out at 100, per million
    assert seen[0]["cost"] == pytest.approx((600 + 40 + 200 + 2000) / 1e6)
    assert llm.usage["cost"] == pytest.approx(seen[0]["cost"])
    assert llm.usage["unpriced_calls"] == 0


def test_cache_prices_default_to_the_input_price(monkeypatch):
    provider(monkeypatch, OPENAI_USAGE)
    llm = LLM("openai:m", key="k", prices={"input": 10.0, "output": 100.0})

    llm.call(MESSAGES)

    assert llm.usage["cost"] == pytest.approx((1000 + 2000) / 1e6)


def test_the_providers_own_cost_wins(monkeypatch):
    provider(monkeypatch, dict(OPENAI_USAGE, cost=0.25))
    llm = LLM("openrouter:m", key="k", prices=PRICES)

    llm.call(MESSAGES)

    assert llm.usage["cost"] == 0.25


def test_replies_without_usage_are_counted_as_unpriced(monkeypatch):
    provider(monkeypatch, None)
    llm = LLM("openai:m", key="k", prices=PRICES)

    llm.call(MESSAGES)

    assert llm.usage["unpriced_calls"] == 1
    assert llm.reset_usage().usage["unpriced_calls"] == 0


@pytest.mark.parametrize("prices", [
    {"input": 1}, {"input": 1, "output": 2, "cached": 3}, {"input": "1", "output": 2},
])
def test_bad_prices_are_refused(prices):
    with pytest.raises(ValueError):
        LLM("openai:m", key="k", prices=prices)


def test_a_ledger_is_shared_and_outlives_resets(monkeypatch):
    provider(monkeypatch, OPENAI_USAGE)
    ledger = UsageLedger()
    first = LLM("openai:a", key="k", ledger=ledger)
    second = LLM("openai:b", key="k", ledger=ledger)

    first.call(MESSAGES)
    second.call(MESSAGES)
    first.reset_usage()

    assert ledger.snapshot()["calls"] == 2
    assert ledger.snapshot()["prompt_tokens"] == 200
    ledger.reset()
    assert ledger.snapshot()["calls"] == 0


def test_replay_prices_and_ledgers_recorded_usage(monkeypatch):
    provider(monkeypatch, OPENAI_USAGE)
    memory = MEMORY()
    LLM("openai:m", key="k").record(memory).call(MESSAGES)
    ledger = UsageLedger()

    ReplayLLM(memory, prices=PRICES, ledger=ledger).call(MESSAGES)

    assert ledger.snapshot()["cost"] > 0


def test_estimate_tokens_accepts_text_messages_and_tools():
    assert estimate_tokens("abcdefgh") == 2
    assert estimate_tokens([{"role": "user", "content": [{"type": "text", "text": "abcd"}]}]) == 1
    assert estimate_tokens("", tools=[{"name": "f"}]) > 0
    assert estimate_tokens([]) == 0


def test_the_calibrator_learns_from_calls(monkeypatch):
    provider(monkeypatch, OPENAI_USAGE)
    calibrator = TokenCalibrator(initial_ratio=4.0, alpha=0.5)
    llm = LLM("openai:m", key="k", calibrator=calibrator)

    llm.call(MESSAGES)

    # 300 characters for 100 tokens is 3.0, so halfway from 4.0
    assert calibrator.ratio_for("m") == pytest.approx(3.5)
    assert calibrator.ratio_for("other") == 4.0
    assert calibrator.counter("m")("x" * 35) == 10


def test_the_calibrator_stays_within_bounds():
    calibrator = TokenCalibrator(initial_ratio=4.0, alpha=1.0)

    calibrator.observe("m", 1000, 1)
    assert calibrator.ratio_for("m") == 5.5
    calibrator.observe("m", 0, 10)
    assert calibrator.ratio_for("m") == 5.5
