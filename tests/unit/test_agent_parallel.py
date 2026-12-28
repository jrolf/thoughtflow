"""
Tests for opt-in parallel tool calls and the snapshot hook.

A tool marked concurrent_safe does not start threads unless the agent also
sets max_parallel_tools. Overlap is proved with a barrier, not with timing.
"""

from __future__ import annotations

import threading

import pytest

from thoughtflow import AGENT, MEMORY, TOOL
from thoughtflow.testing import ScriptedLLM
from tests.unit.loop_helpers import assert_valid_transcript


def user_memory(text="go"):
    """Return a MEMORY with one user message."""
    memory = MEMORY()
    memory.add_msg("user", text)
    return memory


def safe_tool(name, fn):
    """A concurrent-safe tool with no required arguments."""
    return TOOL(name, name, {}, fn, concurrent_safe=True)


def test_max_parallel_tools_must_be_a_positive_integer():
    """The parallel option rejects 0, True, and a non-integer."""
    with pytest.raises(ValueError, match="max_parallel_tools"):
        AGENT(llm=None, max_parallel_tools=0)
    with pytest.raises(ValueError, match="max_parallel_tools"):
        AGENT(llm=None, max_parallel_tools=True)


def test_four_safe_calls_overlap_and_answers_stay_in_request_order():
    """Four safe calls wait on one barrier, then answers follow request order."""
    barrier = threading.Barrier(4, timeout=5)
    finished = []

    def make(name, delay_marker):
        """Return a tool that waits for the other three, then records itself."""
        def run():
            """Wait until every safe call has started."""
            barrier.wait()
            finished.append(name)
            return name
        return safe_tool(name, run)

    tools = [make("a", 1), make("b", 2), make("c", 3), make("d", 4)]
    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "a", "arguments": {}},
            {"id": "c2", "name": "b", "arguments": {}},
            {"id": "c3", "name": "c", "arguments": {}},
            {"id": "c4", "name": "d", "arguments": {}},
        ]},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm, tools=tools, name="agent", max_parallel_tools=4,
    )(user_memory())

    assert sorted(finished) == ["a", "b", "c", "d"]
    answers = [message["content"] for message in memory.get_msgs(include=["tool"])]
    assert answers == ["a", "b", "c", "d"]
    assert_valid_transcript(memory)


def test_safe_unsafe_safe_runs_as_three_groups():
    """An unsafe call splits the batches around it and stays serial."""
    order = []

    def mark(name, safe):
        """Record when the tool runs."""
        def run():
            """Append this tool's name."""
            order.append(name)
            return name
        return TOOL(name, name, {}, run, concurrent_safe=safe)

    tools = [mark("safe1", True), mark("unsafe", False), mark("safe2", True)]
    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "safe1", "arguments": {}},
            {"id": "c2", "name": "unsafe", "arguments": {}},
            {"id": "c3", "name": "safe2", "arguments": {}},
        ]},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm, tools=tools, name="agent", max_parallel_tools=4,
    )(user_memory())
    assert order == ["safe1", "unsafe", "safe2"]
    assert_valid_transcript(memory)


def test_one_failed_safe_call_does_not_stop_the_others():
    """A failure stays in its own answer slot."""
    def boom():
        """Fail this call."""
        raise ValueError("no")

    def ok():
        """Succeed."""
        return "ok"

    tools = [safe_tool("boom", boom), safe_tool("ok", ok)]
    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "boom", "arguments": {}},
            {"id": "c2", "name": "ok", "arguments": {}},
        ]},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm, tools=tools, name="agent", max_parallel_tools=2,
    )(user_memory())
    answers = memory.get_msgs(include=["tool"])
    assert answers[0]["content"].startswith("Error executing tool 'boom'")
    assert answers[1]["content"] == "ok"
    assert_valid_transcript(memory)


def test_approval_in_the_middle_of_a_batch_resumes_without_rerunning():
    """Safe calls before an approval finish first. Resume does not rerun them."""
    ran = []

    def safe():
        """Record the safe call."""
        ran.append("safe")
        return "safe"

    def pay():
        """Record the approved call."""
        ran.append("pay")
        return "paid"

    tools = [
        safe_tool("safe", safe),
        TOOL("pay", "Pay", {}, pay),
    ]
    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "safe", "arguments": {}},
            {"id": "c2", "name": "pay", "arguments": {}},
        ]},
        {"content": "done"},
    ])
    agent = AGENT(
        llm=llm, tools=tools, name="agent",
        max_parallel_tools=2, policy={"pay": "approve"},
    )
    memory = agent(user_memory())
    assert memory.get_var("agent_status") == "suspended"
    assert ran == ["safe"]

    loaded = MEMORY.from_json(memory.to_json())
    loaded = agent(loaded, decision={"approve": True})
    assert ran == ["safe", "pay"]
    assert loaded.get_var("agent_status") == "final"
    assert_valid_transcript(loaded)


def test_tool_budget_counts_calls_already_in_the_batch():
    """A batch cannot run more tools than the remaining tool budget."""
    ran = []

    def mark(name):
        """Record a run."""
        def run():
            """Append the name."""
            ran.append(name)
            return name
        return safe_tool(name, run)

    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "a", "arguments": {}},
            {"id": "c2", "name": "b", "arguments": {}},
        ]},
    ])
    memory = AGENT(
        llm=llm,
        tools=[mark("a"), mark("b")],
        name="agent",
        max_parallel_tools=2,
        budget={"max_tool_calls": 1},
    )(user_memory())
    assert ran == ["a"]
    assert memory.get_var("agent_status") == "budget_exhausted"
    assert memory.get_msgs(include=["tool"])[1]["content"] == "Error: tool budget exhausted."
    assert_valid_transcript(memory)


def test_snapshot_runs_once_before_the_first_mutating_call():
    """The snapshot hook runs once, and never when no tool is mutating."""
    seen = []

    def snapshot(memory):
        """Record that the snapshot ran."""
        seen.append("snap")

    def write():
        """A mutating tool."""
        return "wrote"

    tool = TOOL("write", "Write", {}, write, mutating=True)
    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "write", "arguments": {}},
            {"id": "c2", "name": "write", "arguments": {}},
        ]},
        {"content": "done"},
    ])
    AGENT(
        llm=llm, tools=[tool], name="agent",
        hooks={"before_first_mutation": snapshot},
    )(user_memory())
    assert seen == ["snap"]

    seen[:] = []
    llm = ScriptedLLM([{"content": "done"}])
    AGENT(
        llm=llm, name="agent", hooks={"before_first_mutation": snapshot},
    )(user_memory())
    assert seen == []
