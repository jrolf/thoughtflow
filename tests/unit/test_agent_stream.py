"""
Tests for opt-in AGENT streaming, cancel, and per-call params.

A plain AGENT still calls ``chat(messages, tools=...)`` and nothing else.
These tests turn one option on and check that it reaches the client, and
that cancel leaves a transcript the next run can continue.
"""

from __future__ import annotations

import threading

import pytest

from thoughtflow import AGENT, LLM, MEMORY, TOOL, PlanActAgent, ReactAgent, ReflectAgent
from thoughtflow.testing import ScriptedLLM
from tests.unit.loop_helpers import StrictChat, assert_valid_transcript


def user_memory(text="go"):
    """Return a MEMORY with one user message."""
    memory = MEMORY()
    memory.add_msg("user", text)
    return memory


def add_tool(fn=None):
    """A tool that adds two integers."""
    return TOOL(
        "add",
        "Add",
        {"a": {"type": "integer"}, "b": {"type": "integer"}},
        fn or (lambda a, b: a + b),
    )


def test_plain_agent_still_calls_strict_chat():
    """With no new option, a client that accepts only messages and tools still works."""
    llm = StrictChat([{
        "content": "done",
        "tool_calls": [],
        "finish_reason": "stop",
        "usage": None,
    }])
    memory = AGENT(llm=llm, name="agent")(user_memory())
    assert memory.get_var("agent_result") == "done"


def test_params_on_event_and_cancel_reach_chat():
    """Each option is forwarded, and an unset option is not passed as None."""
    seen = []

    def show(event):
        """Collect stream events."""
        seen.append(event["type"])

    cancel = threading.Event()
    llm = ScriptedLLM([{"content": "hello"}])
    memory = AGENT(
        llm=llm,
        name="agent",
        params={"temperature": 0},
        on_event=show,
        cancel=cancel,
    )(user_memory())

    assert memory.get_var("agent_result") == "hello"
    assert llm.calls[0]["params"]["temperature"] == 0
    assert "done" in seen


def test_cancel_before_a_model_call_stops_without_calling():
    """A cancel event that is already set ends the run before chat()."""
    cancel = threading.Event()
    cancel.set()
    llm = ScriptedLLM([{"content": "should not run"}])
    memory = AGENT(llm=llm, name="agent", cancel=cancel)(user_memory())

    assert memory.get_var("agent_status") == "cancelled"
    assert llm.calls == []
    assert memory.get_var("agent_result") is None


def test_cancel_during_a_call_stops_without_running_tools():
    """Cancel set while chat() is waiting ends the run and does not run tools."""
    cancel = threading.Event()
    llm = ScriptedLLM([{
        "content": "partial",
        "delay_s": 0.4,
        "tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 1}}],
    }])
    memory = user_memory()
    agent = AGENT(llm=llm, tools=[add_tool()], name="agent", cancel=cancel)

    worker = threading.Thread(target=agent, args=(memory,))
    worker.start()
    cancel.set()
    worker.join(2)

    assert worker.is_alive() is False
    assert memory.get_var("agent_status") == "cancelled"
    assert memory.get_msgs(include=["tool"]) == []
    assert memory.get_var("agent_result") is None


def test_cancel_before_a_tool_answers_the_rest():
    """Cancel set while the first tool runs answers the remaining calls."""
    cancel = threading.Event()
    ran = []

    def first(a, b):
        """Run, then ask the agent to stop."""
        ran.append("first")
        cancel.set()
        return a + b

    def second(a, b):
        """Must not run after cancel."""
        ran.append("second")
        return a + b

    tools = [
        TOOL("first", "First", {"a": {"type": "integer"}, "b": {"type": "integer"}}, first),
        TOOL("second", "Second", {"a": {"type": "integer"}, "b": {"type": "integer"}}, second),
    ]
    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "first", "arguments": {"a": 1, "b": 1}},
            {"id": "c2", "name": "second", "arguments": {"a": 2, "b": 2}},
        ]},
        {"content": "done"},
    ])
    memory = AGENT(llm=llm, tools=tools, name="agent", cancel=cancel)(user_memory())

    assert ran == ["first"]
    assert memory.get_var("agent_status") == "cancelled"
    answers = memory.get_msgs(include=["tool"])
    assert answers[0]["content"] == "2"
    assert answers[1]["content"] == "Error: run cancelled."
    assert_valid_transcript(memory)


def test_run_continues_after_cancel_is_cleared():
    """Clearing the event lets the same agent continue the transcript."""
    cancel = threading.Event()
    cancel.set()
    llm = ScriptedLLM([{"content": "continued"}])
    agent = AGENT(llm=llm, name="agent", cancel=cancel)
    memory = agent(user_memory())
    assert memory.get_var("agent_status") == "cancelled"

    cancel.clear()
    memory = agent(memory)
    assert memory.get_var("agent_status") == "final"
    assert memory.get_var("agent_result") == "continued"


def test_on_event_error_ends_the_run():
    """An exception from on_event ends the run with status error."""
    def boom(event):
        """Fail while the stream is delivered."""
        raise RuntimeError("ui failed")

    llm = ScriptedLLM([{"content": "hello"}])
    memory = AGENT(llm=llm, name="agent", on_event=boom)(user_memory())
    assert memory.get_var("agent_status") == "error"


def test_text_protocol_and_react_reject_loop_options():
    """Options that need chat() raise instead of being ignored."""
    llm = ScriptedLLM([{"content": "x"}])
    with pytest.raises(ValueError, match="on_event"):
        AGENT(llm=llm, protocol="text", on_event=lambda event: None)(user_memory())
    with pytest.raises(ValueError, match="cancel"):
        ReactAgent(llm=llm, cancel=threading.Event())(user_memory())
    with pytest.raises(ValueError, match="params"):
        PlanActAgent(llm=llm, params={"temperature": 0})(user_memory("task"))


def test_call_only_client_rejects_loop_options():
    """A client with no usable chat() cannot take these options."""
    class CallOnly:
        """A client that only implements call()."""

        def call(self, msgs, params=None):
            """Return a fixed reply."""
            return ["no"]

    with pytest.raises(ValueError, match="on_event"):
        AGENT(llm=CallOnly(), on_event=lambda event: None)(user_memory())


def test_anthropic_auto_stays_on_text_until_an_option_asks():
    """Anthropic auto uses call() until a loop option asks for native calls."""
    llm = LLM("anthropic:m", key="k")
    calls = []

    def fake_call(msgs, params=None):
        """Record a text-protocol call."""
        calls.append("call")
        return ["text answer"]

    def fake_chat(messages, tools=None, params=None, stream=False, cancel=None, on_event=None, cache=None):
        """Record a native call and return a final message."""
        calls.append("chat")
        return {
            "content": "native answer",
            "tool_calls": [],
            "finish_reason": "stop",
            "usage": None,
        }

    llm.call = fake_call
    llm.chat = fake_chat

    text_memory = AGENT(llm=llm, name="plain")(user_memory())
    assert calls == ["call"]
    assert text_memory.get_var("plain_result") == "text answer"

    calls[:] = []
    native_memory = AGENT(llm=llm, name="opt", params={"temperature": 0})(user_memory())
    assert calls == ["chat"]
    assert native_memory.get_var("opt_result") == "native answer"


def test_reflect_returns_early_when_cancelled():
    """ReflectAgent does not critique a cancelled run."""
    cancel = threading.Event()
    cancel.set()
    llm = ScriptedLLM([{"content": "draft"}])
    memory = ReflectAgent(llm=llm, name="agent", cancel=cancel, max_revisions=1)(user_memory())
    assert memory.get_var("agent_status") == "cancelled"
    assert llm.calls == []


def test_tool_loop_forwards_options():
    """tool_loop passes extra options through to AGENT."""
    from thoughtflow import tool_loop

    seen = []
    llm = ScriptedLLM([{"content": "ok"}])
    memory = tool_loop(
        user_memory(), llm, [], name="loop", on_event=lambda event: seen.append(event["type"]),
    )
    assert memory.get_var("loop_result") == "ok"
    assert "done" in seen
