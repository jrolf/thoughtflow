"""
Tests for opt-in time, cost, and warning budgets on AGENT.

The clock is patched, so these tests do not sleep. A plain AGENT keeps
today's budget keys and does not add a notice.
"""

from __future__ import annotations

import pytest

from thoughtflow import AGENT, MEMORY, TOOL
from thoughtflow.testing import ScriptedLLM
from thoughtflow import agent as agent_module
from tests.unit.loop_helpers import assert_valid_transcript


def user_memory(text="go"):
    """Return a MEMORY with one user message."""
    memory = MEMORY()
    memory.add_msg("user", text)
    return memory


def add_tool():
    """A tool that adds two integers."""
    return TOOL(
        "add",
        "Add",
        {"a": {"type": "integer"}, "b": {"type": "integer"}},
        lambda a, b: a + b,
    )


class Clock:
    """A clock that tests advance by hand."""

    def __init__(self):
        """Start at zero."""
        self.now = 0.0

    def __call__(self):
        """Return the current reading."""
        return self.now


def test_warn_at_must_be_between_zero_and_one():
    """warn_at outside (0, 1) is rejected. Unknown budget keys stay ignored."""
    with pytest.raises(ValueError, match="warn_at"):
        AGENT(llm=None, budget={"warn_at": 1})
    with pytest.raises(ValueError, match="warn_at"):
        AGENT(llm=None, budget={"warn_at": 0})
    AGENT(llm=None, budget={"not_a_limit": 3})


def test_max_seconds_and_max_cost_must_be_positive_numbers():
    """The new budget keys reject True, zero, negatives, and non-numbers."""
    with pytest.raises(ValueError, match="max_seconds"):
        AGENT(llm=None, budget={"max_seconds": True})
    with pytest.raises(ValueError, match="max_seconds"):
        AGENT(llm=None, budget={"max_seconds": 0})
    with pytest.raises(ValueError, match="max_seconds"):
        AGENT(llm=None, budget={"max_seconds": -1})
    with pytest.raises(ValueError, match="max_seconds"):
        AGENT(llm=None, budget={"max_seconds": "soon"})
    with pytest.raises(ValueError, match="max_cost"):
        AGENT(llm=None, budget={"max_cost": True})
    with pytest.raises(ValueError, match="max_cost"):
        AGENT(llm=None, budget={"max_cost": 0})
    with pytest.raises(ValueError, match="max_cost"):
        AGENT(llm=None, budget={"max_cost": -0.5})
    with pytest.raises(ValueError, match="max_cost"):
        AGENT(llm=None, budget={"max_cost": "x"})
    AGENT(llm=None, budget={"max_seconds": 1.5, "max_cost": 2})


def test_max_seconds_stops_and_names_the_budget(monkeypatch):
    """Active time past max_seconds stops the run and names the limit."""
    clock = Clock()
    monkeypatch.setattr(agent_module, "_now", clock)

    def slow_reply(messages, tools):
        """Advance the clock during the model call, then ask for a tool."""
        clock.now += 5
        return {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]}

    llm = ScriptedLLM(slow_reply)
    memory = AGENT(
        llm=llm, tools=[add_tool()], name="agent", budget={"max_seconds": 3},
    )(user_memory())

    assert memory.get_var("agent_status") == "budget_exhausted"
    assert memory.get_var("agent_outcome")["budget"] == "max_seconds"
    assert memory.get_var("agent_outcome")["seconds"] >= 5
    assert_valid_transcript(memory)


def test_time_budget_answers_remaining_tools(monkeypatch):
    """When time runs out before a tool, the call is answered and not run."""
    clock = Clock()
    monkeypatch.setattr(agent_module, "_now", clock)
    ran = []

    def add(a, b):
        """Record a run."""
        ran.append(1)
        return a + b

    def reply(messages, tools):
        """Spend the time budget during the model call."""
        clock.now += 4
        return {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]}

    memory = AGENT(
        llm=ScriptedLLM(reply),
        tools=[TOOL("add", "Add", {"a": {"type": "integer"}, "b": {"type": "integer"}}, add)],
        name="agent",
        budget={"max_seconds": 2},
    )(user_memory())

    assert ran == []
    assert memory.get_msgs(include=["tool"])[0]["content"] == "Error: time budget exhausted."
    assert memory.get_var("agent_outcome")["budget"] == "max_seconds"
    assert_valid_transcript(memory)


def test_max_cost_stops_and_unmeasured_cost_logs_once():
    """Cost past the limit stops. A reply with no cost writes one log."""
    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}],
         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "cost": 0.6}},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm, tools=[add_tool()], name="agent", budget={"max_cost": 0.5},
    )(user_memory())
    assert memory.get_var("agent_status") == "budget_exhausted"
    assert memory.get_var("agent_outcome")["budget"] == "max_cost"
    assert_valid_transcript(memory)

    llm = ScriptedLLM([
        {"content": "done", "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
    ])
    memory = AGENT(llm=llm, name="agent", budget={"max_cost": 1})(user_memory())
    assert memory.get_var("agent_status") == "final"
    logs = [log["content"] for log in memory.get_logs()]
    assert sum("cannot measure max_cost" in text for text in logs) == 1


def test_warn_at_adds_one_notice_and_the_last_call_notice():
    """warn_at adds one warning, and the last allowed call gets the final notice."""
    tool_call = {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]}
    llm = ScriptedLLM([tool_call, tool_call, {"content": "done"}])
    memory = AGENT(
        llm=llm,
        tools=[add_tool()],
        name="agent",
        max_iterations=3,
        budget={"warn_at": 0.5},
    )(user_memory())

    warn_count = 0
    for message in memory.get_msgs(include=["user"]):
        if message.get("content") == agent_module._WARN_NOTICE:
            warn_count += 1
    assert warn_count == 1
    assert llm.calls[2]["messages"][-1]["content"] == agent_module._LAST_CALL_NOTICE
    assert memory.get_var("agent_status") == "final"
    assert_valid_transcript(memory)


def test_plain_budget_stop_now_names_the_limit():
    """An existing call budget still stops, and the outcome names the key."""
    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]},
    ])
    memory = AGENT(
        llm=llm, tools=[add_tool()], name="agent", budget={"max_model_calls": 1},
    )(user_memory())
    assert memory.get_var("agent_status") == "budget_exhausted"
    assert memory.get_var("agent_outcome")["budget"] == "max_model_calls"
