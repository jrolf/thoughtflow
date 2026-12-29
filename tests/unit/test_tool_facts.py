"""
Tests for opt-in TOOL facts, structured results, timeouts, and result caps.

A plain TOOL and a plain AGENT keep today's behavior. These tests turn one
option on at a time and check the new behavior, plus the cases that must
stay unchanged.
"""

from __future__ import annotations

import json
import time

import pytest

from thoughtflow import (
    ACTION,
    AGENT,
    MEMORY,
    TOOL,
    PlanActAgent,
    ReactAgent,
    ReflectAgent,
    tool_result,
)
from thoughtflow.tool import ReplayTOOL
from tests.unit.loop_helpers import StrictChat, assert_valid_transcript


def user_memory(text="go"):
    """Return a MEMORY with one user message."""
    memory = MEMORY()
    memory.add_msg("user", text)
    return memory


def calls_msg(*calls):
    """Build a native reply that asks for tool calls."""
    tool_calls = []
    for call_id, name, arguments in calls:
        tool_calls.append({
            "id": call_id,
            "name": name,
            "arguments": arguments,
            "raw_arguments": json.dumps(arguments),
            "arguments_error": None,
        })
    return {
        "content": "",
        "tool_calls": tool_calls,
        "finish_reason": "tool_calls",
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }


def final_msg(text):
    """Build a native reply with no tool calls."""
    return {
        "content": text,
        "tool_calls": [],
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }


class CallScript:
    """Scripted ``call()`` client."""

    def __init__(self, responses):
        """Store replies served in order."""
        self.responses = list(responses)
        self.calls = []
        self.service = "mock"

    def call(self, msgs, params=None):
        """Return the next reply."""
        self.calls.append(msgs)
        index = min(len(self.calls), len(self.responses)) - 1
        return [self.responses[index]]


def test_tool_options_round_trip_and_stay_out_of_the_default_dict():
    """Set options survive to_dict and from_dict. Defaults do not appear."""
    def read(path):
        """Return the path."""
        return path

    plain = TOOL("read", "Read", {}, read)
    assert "timeout_s" not in plain.to_dict()
    assert "concurrent_safe" not in plain.to_dict()

    tool = TOOL(
        "read",
        "Read",
        {},
        read,
        concurrent_safe=True,
        mutating=True,
        timeout_s=2,
        max_result_chars=40,
    )
    data = tool.to_dict()
    restored = TOOL.from_dict(data, {"read": read})
    replayed = tool.replay(MEMORY())

    assert restored.concurrent_safe is True
    assert restored.mutating is True
    assert restored.timeout_s == 2
    assert restored.max_result_chars == 40
    assert isinstance(replayed, ReplayTOOL)
    assert replayed.timeout_s == 2
    assert replayed.max_result_chars == 40
    assert tool.to_schema() == plain.to_schema()


def test_bad_tool_option_values_raise():
    """Timeouts and caps must be positive, and True is not a number."""
    with pytest.raises(ValueError, match="timeout_s"):
        TOOL("t", "T", {}, lambda: 1, timeout_s=True)
    with pytest.raises(ValueError, match="timeout_s"):
        TOOL("t", "T", {}, lambda: 1, timeout_s=0)
    with pytest.raises(ValueError, match="max_result_chars"):
        TOOL("t", "T", {}, lambda: 1, max_result_chars=1.5)
    with pytest.raises(ValueError, match="max_result_chars"):
        AGENT(llm=None, max_result_chars=0)


def test_from_action_accepts_tool_options():
    """A tool built from an ACTION can carry a timeout."""
    action = ACTION(name="note", fn=lambda memory, text="": text)
    tool = TOOL.from_action(action, timeout_s=3)
    assert tool.timeout_s == 3
    assert tool.needs_context is True


def test_timeout_returns_the_existing_error_shape():
    """A tool that runs past timeout_s is answered with the usual error prefix."""
    def slow():
        """Sleep longer than the timeout."""
        time.sleep(0.4)
        return "late"

    tool = TOOL("slow", "Slow", {}, slow, timeout_s=0.05)
    llm = StrictChat([calls_msg(("c1", "slow", {})), final_msg("ok")])
    memory = AGENT(llm=llm, tools=[tool], name="agent")(user_memory())

    text = memory.get_msgs(include=["tool"])[0]["content"]
    assert text.startswith("Error executing tool 'slow':")
    assert "timed out after 0.05 seconds" in text
    assert "may still be running" in text
    assert memory.get_var("agent_outcome")["tool_errors"] == 1
    assert_valid_transcript(memory)


def test_direct_tool_call_honors_timeout():
    """A direct TOOL call stops waiting when timeout_s is set."""
    def slow():
        """Sleep longer than the timeout."""
        time.sleep(0.4)
        return "late"

    tool = TOOL("slow", "Slow", {}, slow, timeout_s=0.05)
    with pytest.raises(TimeoutError, match="timed out after 0.05 seconds"):
        tool({})


def test_timed_out_recording_ignores_a_late_success():
    """A timeout records one failure, even if the function later returns."""
    record = MEMORY()

    def slow():
        """Sleep longer than the timeout, then return a late success."""
        time.sleep(0.4)
        return "late"

    tool = TOOL("slow", "Slow", {}, slow, timeout_s=0.05)
    tool.record(record)
    llm = StrictChat([calls_msg(("c1", "slow", {})), final_msg("ok")])
    memory = AGENT(llm=llm, tools=[tool], name="agent")(user_memory())

    text = memory.get_msgs(include=["tool"])[0]["content"]
    assert "timed out after 0.05 seconds" in text
    time.sleep(0.5)

    exchanges = record.get_exchanges(kind="tool")
    assert len(exchanges) == 1
    payload = exchanges[0]["response"][0]
    assert payload["ok"] is False
    assert payload["error_type"] == "TimeoutError"
    assert tool.last_result is None
    assert isinstance(tool.last_error, TimeoutError)

    replayed = tool.replay(record)
    with pytest.raises(RuntimeError, match="TimeoutError"):
        replayed({})


def test_assigned_timeout_is_checked_when_the_tool_runs():
    """A timeout set after construction still has to be a positive number."""
    tool = TOOL("slow", "Slow", {}, lambda: "ok")
    tool.timeout_s = "soon"
    with pytest.raises(ValueError, match="timeout_s"):
        tool({})


def test_timeout_applies_to_react_and_planact():
    """The timeout lives on the tool, so the other loops honor it too."""
    def slow():
        """Sleep longer than the timeout."""
        time.sleep(0.4)
        return "late"

    tool = TOOL("slow", "Slow", {}, slow, timeout_s=0.05)

    react_llm = CallScript([
        "Thought: wait\nAction: slow\nAction Input: {}",
        "Thought: done\nFinal Answer: stopped",
    ])
    react_memory = ReactAgent(llm=react_llm, tools=[tool], name="react")(user_memory())
    assert "timed out" in react_memory.get_msgs(include=["user"])[-1]["content"]

    plan = json.dumps([{"step": 1, "tool": "slow", "args": {}}])
    plan_llm = CallScript([plan, "stopped"])
    plan_memory = PlanActAgent(
        llm=plan_llm, tools=[tool], name="plan", replan_on_failure=False,
    )(user_memory("wait"))
    assert plan_memory.get_var("plan_outcome")["execution_log"][1]["success"] is False


def test_tool_result_sends_only_text_and_counts_errors():
    """A structured result sends text, and a failure is counted."""
    def missing():
        """Report a missing file without raising."""
        return tool_result("No such file", is_error=True, code="ENOENT")

    llm = StrictChat([calls_msg(("c1", "read", {})), final_msg("ok")])
    memory = AGENT(
        llm=llm, tools=[TOOL("read", "Read", {}, missing)], name="agent",
    )(user_memory())

    assert memory.get_msgs(include=["tool"])[0]["content"] == "No such file"
    assert memory.get_var("agent_outcome")["tool_errors"] == 1
    assert_valid_transcript(memory)


def test_tool_result_works_in_the_other_agent_classes():
    """Text, React, Reflect, and PlanAct all send the structured text."""
    def pack():
        """Return a structured success."""
        return tool_result("packed")

    tool = TOOL("pack", "Pack", {}, pack)

    text_call = json.dumps({"name": "pack", "arguments": {}})
    text_memory = AGENT(
        llm=CallScript([text_call, "done"]), tools=[tool], name="text",
    )(user_memory())
    assert '"result": "packed"' in text_memory.get_msgs(include=["result"])[0]["content"]

    react_memory = ReactAgent(
        llm=CallScript([
            "Thought: pack\nAction: pack\nAction Input: {}",
            "Thought: done\nFinal Answer: packed",
        ]),
        tools=[tool],
        name="react",
    )(user_memory())
    assert react_memory.get_msgs(include=["user"])[-1]["content"] == "Observation: packed"

    reflect_llm = StrictChat([calls_msg(("c1", "pack", {})), final_msg("packed")])
    # ReflectAgent runs the base loop first. A chat client keeps that pass native.
    reflect_memory = ReflectAgent(
        llm=reflect_llm, tools=[tool], name="reflect", max_revisions=0,
    )(user_memory())
    assert reflect_memory.get_msgs(include=["tool"])[0]["content"] == "packed"

    plan = json.dumps([{"step": 1, "tool": "pack", "args": {}}])
    plan_memory = PlanActAgent(
        llm=CallScript([plan, "done"]),
        tools=[tool],
        name="plan",
        replan_on_failure=False,
    )(user_memory("pack it"))
    assert plan_memory.get_var("plan_outcome")["execution_log"][1]["result"] == "packed"


def test_planact_treats_a_structured_error_as_failure():
    """PlanAct replans when a tool returns tool_result with is_error."""
    def fail():
        """Return a structured failure."""
        return tool_result("nope", is_error=True)

    plan = json.dumps([{"step": 1, "tool": "fail", "args": {}}])
    memory = PlanActAgent(
        llm=CallScript([plan, "gave up"]),
        tools=[TOOL("fail", "Fail", {}, fail)],
        name="plan",
        replan_on_failure=False,
    )(user_memory("try"))

    assert memory.get_var("plan_outcome")["execution_log"][1]["success"] is False
    assert memory.get_var("plan_outcome")["execution_log"][1]["result"] == "nope"


def test_tool_result_records_and_replays():
    """A recorded structured result comes back as the same dict."""
    memory = MEMORY()

    def pack():
        """Return a structured success."""
        return tool_result("packed", code=1)

    tool = TOOL("pack", "Pack", {}, pack)
    tool.record(memory)
    assert tool({})["text"] == "packed"

    replayed = tool.replay(memory)
    result = replayed({})
    assert result["type"] == "tool_result"
    assert result["text"] == "packed"
    assert result["code"] == 1


def test_result_cap_boundaries_and_tool_cap_wins():
    """A result of length N is unchanged. N+1 is cut. The tool cap wins."""
    def exact():
        """Return text whose length equals the cap."""
        return "abcd"

    def over():
        """Return one character past the cap."""
        return "abcde"

    exact_tool = TOOL("exact", "Exact", {}, exact, max_result_chars=4)
    over_tool = TOOL("over", "Over", {}, over, max_result_chars=4)

    exact_memory = AGENT(
        llm=StrictChat([calls_msg(("c1", "exact", {})), final_msg("ok")]),
        tools=[exact_tool],
        name="agent",
        max_result_chars=2,
    )(user_memory())
    assert exact_memory.get_msgs(include=["tool"])[0]["content"] == "abcd"

    over_memory = AGENT(
        llm=StrictChat([calls_msg(("c1", "over", {})), final_msg("ok")]),
        tools=[over_tool],
        name="agent",
        max_result_chars=100,
    )(user_memory())
    shown = over_memory.get_msgs(include=["tool"])[0]
    assert shown["content"] != "abcde"
    assert shown["content"].startswith("ab")
    assert shown["content"].endswith("de")
    assert "characters shown" in shown["content"]
    stamp = shown["metadata"]["full_result"]
    assert over_memory.get_obj(stamp) == "abcde"
    assert_valid_transcript(over_memory)


def test_capped_text_survives_save_and_load():
    """The full text can be read back after the memory is saved and loaded."""
    def big():
        """Return more text than the cap."""
        return "abcdefghij"

    tool = TOOL("big", "Big", {}, big, max_result_chars=4)
    memory = AGENT(
        llm=StrictChat([calls_msg(("c1", "big", {})), final_msg("ok")]),
        tools=[tool],
        name="agent",
    )(user_memory())
    stamp = memory.get_msgs(include=["tool"])[0]["metadata"]["full_result"]

    loaded = MEMORY.from_json(memory.to_json())
    assert loaded.get_obj(stamp) == "abcdefghij"
