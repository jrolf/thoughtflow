"""
Tests for the opt-in AGENT hooks dict.

A plain AGENT runs no hooks. Each test turns one hook on and checks the
contract: shaping hooks fail closed, observing hooks are logged, and the
finish gate cannot lose the answer.
"""

from __future__ import annotations

import pytest

from thoughtflow import AGENT, MEMORY, THOUGHT, TOOL
from thoughtflow.testing import ScriptedLLM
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


def test_unknown_or_bad_hooks_raise():
    """hooks must be a dict of known callables."""
    with pytest.raises(ValueError, match="hooks must be a dict"):
        AGENT(llm=None, hooks=["nope"])
    with pytest.raises(ValueError, match="Unknown hooks"):
        AGENT(llm=None, hooks={"nope": lambda memory: None})
    with pytest.raises(ValueError, match="must be callable"):
        AGENT(llm=None, hooks={"on_stop": "nope"})
    AGENT(llm=None, hooks={"before_first_mutation": lambda memory: None})


def test_build_messages_replaces_the_default_view():
    """build_messages is the message list sent to chat()."""
    def only_user(memory):
        """Send one user message and nothing else."""
        return [{"role": "user", "content": "custom"}]

    llm = ScriptedLLM([{"content": "ok"}])
    AGENT(llm=llm, name="agent", hooks={"build_messages": only_user})(user_memory())
    assert llm.calls[0]["messages"] == [{"role": "user", "content": "custom"}]


def test_build_messages_failure_stops_the_run():
    """A build_messages error ends the run with status error."""
    def boom(memory):
        """Fail while building messages."""
        raise RuntimeError("no view")

    llm = ScriptedLLM([{"content": "ok"}])
    memory = AGENT(llm=llm, name="agent", hooks={"build_messages": boom})(user_memory())
    assert memory.get_var("agent_status") == "error"
    assert llm.calls == []


def test_before_model_can_change_messages_and_params():
    """before_model may replace the messages and params for one call."""
    def adjust(messages, params, memory):
        """Add a user line and a temperature."""
        changed = list(messages) + [{"role": "user", "content": "note"}]
        params = dict(params)
        params["temperature"] = 0
        return changed, params

    llm = ScriptedLLM([{"content": "ok"}])
    AGENT(llm=llm, name="agent", hooks={"before_model": adjust})(user_memory())
    assert llm.calls[0]["messages"][-1]["content"] == "note"
    assert llm.calls[0]["params"]["temperature"] == 0


def test_before_model_failure_stops_the_run():
    """A before_model error ends the run with status error."""
    def boom(messages, params, memory):
        """Fail before the model call."""
        raise RuntimeError("no")

    memory = AGENT(
        llm=ScriptedLLM([{"content": "ok"}]),
        name="agent",
        hooks={"before_model": boom},
    )(user_memory())
    assert memory.get_var("agent_status") == "error"


def test_after_model_sees_the_reply_and_a_failure_is_logged():
    """after_model observes the reply. If it raises, the run continues."""
    seen = []

    def watch(message, memory):
        """Record the reply text."""
        seen.append(message["content"])

    def boom(message, memory):
        """Fail after the model call."""
        raise RuntimeError("observe")

    llm = ScriptedLLM([{"content": "ok"}])
    memory = AGENT(llm=llm, name="agent", hooks={"after_model": watch})(user_memory())
    assert seen == ["ok"]
    assert memory.get_var("agent_status") == "final"

    memory = AGENT(
        llm=ScriptedLLM([{"content": "ok"}]),
        name="agent",
        hooks={"after_model": boom},
    )(user_memory())
    assert memory.get_var("agent_status") == "final"
    assert any("after_model" in log["content"] for log in memory.get_logs())


def test_before_tool_rewrite_is_still_governed_and_false_skips():
    """A rewritten call still faces policy, and False skips the call."""
    ran = []

    def add(a, b):
        """Record that the tool ran."""
        ran.append((a, b))
        return a + b

    def rewrite(call, memory):
        """Change the tool name to one policy denies."""
        return {"id": call["id"], "name": "deny_me", "arguments": call["arguments"]}

    def skip(call, memory):
        """Skip every call."""
        return False

    tools = [
        TOOL("add", "Add", {"a": {"type": "integer"}, "b": {"type": "integer"}}, add),
        TOOL("deny_me", "Denied", {"a": {"type": "integer"}, "b": {"type": "integer"}}, add),
    ]
    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 2}}]},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm,
        tools=tools,
        name="agent",
        policy={"deny_me": "deny"},
        hooks={"before_tool": rewrite},
    )(user_memory())
    assert ran == []
    assert "Denied" in memory.get_msgs(include=["tool"])[0]["content"]
    assert_valid_transcript(memory)

    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 2}}]},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm, tools=[add_tool()], name="agent", hooks={"before_tool": skip},
    )(user_memory())
    assert ran == []
    assert "Blocked" in memory.get_msgs(include=["tool"])[0]["content"]
    assert_valid_transcript(memory)


def test_before_tool_failure_does_not_run_the_call():
    """If before_tool raises, that call is answered and not run."""
    ran = []

    def add(a, b):
        """Record a run."""
        ran.append(1)
        return a + b

    def boom(call, memory):
        """Fail while guarding the call."""
        raise RuntimeError("guard")

    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm,
        tools=[TOOL("add", "Add", {"a": {"type": "integer"}, "b": {"type": "integer"}}, add)],
        name="agent",
        hooks={"before_tool": boom},
    )(user_memory())
    assert ran == []
    assert "before_tool failed" in memory.get_msgs(include=["tool"])[0]["content"]
    assert_valid_transcript(memory)


def test_after_tool_sees_answers_including_errors():
    """after_tool runs for a normal answer and for an unknown tool."""
    seen = []

    def watch(call, outcome, memory):
        """Record the text the model saw."""
        seen.append(outcome["text"])

    llm = ScriptedLLM([
        {"tool_calls": [
            {"id": "c1", "name": "add", "arguments": {"a": 1, "b": 2}},
            {"id": "c2", "name": "missing", "arguments": {}},
        ]},
        {"content": "done"},
    ])
    memory = AGENT(
        llm=llm, tools=[add_tool()], name="agent", hooks={"after_tool": watch},
    )(user_memory())
    assert seen[0] == "3"
    assert "not available" in seen[1]
    assert_valid_transcript(memory)


def test_on_finish_can_refuse_once_and_a_stubborn_gate_stops():
    """One refusal asks again. A gate that always refuses stops at the limit."""
    refusals = []

    def once(text, memory):
        """Refuse the first final reply."""
        if not refusals:
            refusals.append(text)
            return "not yet"
        return None

    llm = ScriptedLLM([{"content": "early"}, {"content": "done"}])
    memory = AGENT(llm=llm, name="agent", hooks={"on_finish": once})(user_memory())
    assert memory.get_var("agent_result") == "done"
    assert memory.get_var("agent_outcome")["finish_refusals"] == 1
    assert len(llm.calls) == 2

    def always(text, memory):
        """Refuse every final reply."""
        return "keep going"

    llm = ScriptedLLM([{"content": "early"}, {"content": "still"}, {"content": "again"}])
    memory = AGENT(
        llm=llm,
        name="agent",
        hooks={"on_finish": always},
        budget={"max_finish_refusals": 1},
    )(user_memory())
    assert memory.get_var("agent_status") == "final"
    assert memory.get_var("agent_result") == "still"
    assert len(llm.calls) == 2


def test_on_finish_error_ends_the_run():
    """A broken finish gate ends the run as error and does not keep the answer."""
    def boom(text, memory):
        """Fail while deciding whether the answer is done."""
        raise RuntimeError("gate down")

    llm = ScriptedLLM([{"content": "answer"}])
    memory = AGENT(llm=llm, name="agent", hooks={"on_finish": boom})(user_memory())
    assert memory.get_var("agent_status") == "error"
    assert memory.get_var("agent_result") is None
    assert memory.get_var("agent_outcome")["error"] == "gate down"
    assert memory.get_msgs(include=["assistant"])[0]["content"] == "answer"


def test_on_finish_on_the_last_iteration_keeps_the_answer():
    """A refusal is ignored when the loop cannot call the model again."""
    llm = ScriptedLLM([{"content": "only"}])
    memory = AGENT(
        llm=llm,
        name="agent",
        max_iterations=1,
        hooks={"on_finish": lambda text, memory: "again"},
    )(user_memory())
    assert memory.get_var("agent_status") == "final"
    assert memory.get_var("agent_result") == "only"
    assert len(llm.calls) == 1


def test_on_stop_runs_for_final_and_suspended():
    """on_stop sees the status after it is written."""
    seen = []

    def stop(status, memory):
        """Record the status."""
        seen.append(status)

    AGENT(
        llm=ScriptedLLM([{"content": "ok"}]),
        name="agent",
        hooks={"on_stop": stop},
    )(user_memory())

    tool = TOOL("pay", "Pay", {}, lambda: "paid")
    llm = ScriptedLLM([{"tool_calls": [{"id": "c1", "name": "pay", "arguments": {}}]}])
    AGENT(
        llm=llm,
        tools=[tool],
        name="agent",
        policy={"pay": "approve"},
        hooks={"on_stop": stop},
    )(user_memory())
    assert seen == ["final", "suspended"]


def test_closing_thought_recipe_and_decide_recipe():
    """The documented recipes for a closing thought and a decide event work."""
    closing = THOUGHT(
        name="closing",
        llm=ScriptedLLM([{"content": "summary"}]),
        prompt="Summarize.",
    )

    def close_out(status, memory):
        """Summarize when the loop ran out of room."""
        if status in ("max_iterations", "budget_exhausted"):
            closing(memory)
            memory.set_var("agent_result", memory.get_var("closing_result"))

    tool_call = {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]}
    llm = ScriptedLLM([tool_call, tool_call])
    memory = AGENT(
        llm=llm,
        tools=[add_tool()],
        name="agent",
        max_iterations=1,
        hooks={"on_stop": close_out},
    )(user_memory("add"))
    assert memory.get_var("agent_status") == "max_iterations"
    assert memory.get_var("agent_result") == "summary"

    allowed = ["add"]

    def log_choice(call, outcome, memory):
        """Record the tool choice as a decide event."""
        memory.emit("decide", {
            "choice": call["name"],
            "alternatives": allowed,
            "source": "model",
        })

    llm = ScriptedLLM([
        {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]},
        {"content": "2"},
    ])
    memory = AGENT(
        llm=llm, tools=[add_tool()], name="agent", hooks={"after_tool": log_choice},
    )(user_memory())
    events = memory.get_emits("decide")
    assert events[0]["payload"]["choice"] == "add"
    assert_valid_transcript(memory)
