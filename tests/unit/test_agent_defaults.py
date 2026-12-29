"""
Golden tests for what AGENT and TOOL do when no new option is set.

WHY THIS FILE EXISTS
--------------------
Later work adds opt-in loop and tool options. These tests pin the transcript,
the messages sent to ``chat()``, the outcome keys, and the tool dict that a
plain constructor produces today. If one of them fails, the change under test
altered behavior for existing users: fix the change, not the test.
"""

from __future__ import annotations

import copy
import json
import pickle
import threading

from thoughtflow import MEMORY, TOOL, AGENT, ReactAgent, ReflectAgent, PlanActAgent
from tests.unit.loop_helpers import StrictChat, assert_valid_transcript


OUTCOME_KEYS = {
    "model_calls",
    "tool_calls",
    "total_tokens",
    "prompt_tokens",
    "completion_tokens",
    "vetoed",
    "length_hits",
    "error",
    "finish_reason",
    "status",
    "iterations",
    "ok",
}

TOOL_DICT_KEYS = {
    "name",
    "id",
    "description",
    "parameters",
    "fn_name",
    "execution_count",
    "needs_context",
}


def user_memory(text="go"):
    """Return a MEMORY that already holds one user message."""
    memory = MEMORY()
    memory.add_msg("user", text)
    return memory


def calls_msg(*calls, content=""):
    """
    Build a native assistant reply that asks for tool calls.

    Each call is ``(id, name, arguments)``.
    """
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
        "content": content,
        "tool_calls": tool_calls,
        "finish_reason": "tool_calls",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def final_msg(text):
    """Build a native assistant reply with no tool calls."""
    return {
        "content": text,
        "tool_calls": [],
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }


def add_tool():
    """A tool that adds two integers and returns the number."""
    return TOOL(
        "add",
        "Add two numbers.",
        {
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
        },
        lambda a, b: a + b,
    )


def stored_roles_and_contents(memory):
    """Return ``(role, content)`` pairs for every stored message."""
    pairs = []
    for message in memory.get_msgs():
        pairs.append((message["role"], message["content"]))
    return pairs


class CallScript:
    """Scripted ``call()`` client for the text protocol and the subclasses."""

    def __init__(self, responses):
        """Store replies served in order."""
        self.responses = list(responses)
        self.calls = []
        self.service = "mock"
        self.model = "mock-model"

    def call(self, msgs, params=None):
        """Record the request and return the next reply as a one-item list."""
        self.calls.append({"msgs": copy.deepcopy(msgs), "params": copy.deepcopy(params or {})})
        index = min(len(self.calls), len(self.responses)) - 1
        return [self.responses[index]]


def test_plain_tool_run_pins_request_and_transcript():
    """A plain native run sends only messages and tools, and stores today's transcript."""
    tool = add_tool()
    llm = StrictChat([
        calls_msg(("c1", "add", {"a": 2, "b": 3})),
        final_msg("5"),
    ])
    memory = AGENT(llm=llm, tools=[tool], name="agent")(user_memory("add"))

    assert llm.requests[0]["messages"] == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "add"},
    ]
    assert llm.requests[0]["tools"] == [tool.to_schema()]
    assert llm.requests[1]["messages"][-1] == {
        "role": "tool",
        "content": "5",
        "tool_call_id": "c1",
        "name": "add",
    }
    assert stored_roles_and_contents(memory) == [
        ("user", "add"),
        ("assistant", ""),
        ("tool", "5"),
        ("assistant", "5"),
    ]
    assert memory.get_var("agent_result") == "5"
    assert memory.get_var("agent_status") == "final"
    assert_valid_transcript(memory)


def test_failing_tool_keeps_the_error_string():
    """A tool that raises is answered with the existing error text."""
    def boom():
        """Raise so the loop has to record a tool failure."""
        raise ValueError("no")

    llm = StrictChat([calls_msg(("c1", "boom", {})), final_msg("ok")])
    memory = AGENT(llm=llm, tools=[TOOL("boom", "Boom", {}, boom)], name="agent")(user_memory())

    assert stored_roles_and_contents(memory) == [
        ("user", "go"),
        ("assistant", ""),
        ("tool", "Error executing tool 'boom': no"),
        ("assistant", "ok"),
    ]
    assert_valid_transcript(memory)


def test_unknown_tool_keeps_the_unavailable_string():
    """A call to a tool the agent does not have is answered and not run."""
    llm = StrictChat([calls_msg(("c1", "missing", {})), final_msg("ok")])
    memory = AGENT(llm=llm, tools=[add_tool()], name="agent")(user_memory())

    assert stored_roles_and_contents(memory) == [
        ("user", "go"),
        ("assistant", ""),
        ("tool", "Error: tool 'missing' is not available."),
        ("assistant", "ok"),
    ]
    assert_valid_transcript(memory)


def test_dict_return_is_sent_as_json():
    """A tool that returns a dict still sends that dict as JSON text."""
    llm = StrictChat([calls_msg(("c1", "pack", {})), final_msg("ok")])
    tool = TOOL("pack", "Pack", {}, lambda: {"sum": 5})
    memory = AGENT(llm=llm, tools=[tool], name="agent")(user_memory())

    assert memory.get_msgs(include=["tool"])[0]["content"] == '{"sum": 5}'
    assert_valid_transcript(memory)


def test_dict_with_text_and_is_error_is_still_json():
    """A dict that looks like a result is not treated as one unless a later option says so."""
    llm = StrictChat([calls_msg(("c1", "looks", {})), final_msg("ok")])
    tool = TOOL("looks", "Looks", {}, lambda: {"text": "hi", "is_error": True})
    memory = AGENT(llm=llm, tools=[tool], name="agent")(user_memory())

    assert memory.get_msgs(include=["tool"])[0]["content"] == '{"text": "hi", "is_error": true}'
    assert_valid_transcript(memory)


def test_native_run_event_types_stay_the_same():
    """A plain native tool run writes the same event types, in the same order."""
    llm = StrictChat([
        calls_msg(("c1", "add", {"a": 1, "b": 1})),
        final_msg("2"),
    ])
    memory = AGENT(llm=llm, tools=[add_tool()], name="agent")(user_memory("add"))

    types = []
    for event in memory.get_events():
        types.append(event.get("type"))
    assert types == ["msg", "emit", "msg", "msg", "emit", "msg", "var", "var", "var"]


def test_clean_run_outcome_keeps_its_keys():
    """A clean native run stores exactly today's outcome keys."""
    llm = StrictChat([final_msg("done")])
    memory = AGENT(llm=llm, name="agent")(user_memory())

    assert set(memory.get_var("agent_outcome")) == OUTCOME_KEYS


def test_tool_to_dict_keeps_its_keys():
    """``TOOL.to_dict`` gains no keys unless a later option asks for them."""
    tool = TOOL("add", "Add", {}, lambda: 1)
    assert set(tool.to_dict()) == TOOL_DICT_KEYS


def test_plain_run_starts_no_thread(monkeypatch):
    """No thread starts for a plain run, even if a tool was marked safe by hand."""
    started = []
    monkeypatch.setattr(threading.Thread, "start", lambda thread: started.append(thread))

    tool = add_tool()
    tool.concurrent_safe = True
    llm = StrictChat([
        calls_msg(("c1", "add", {"a": 1, "b": 2})),
        final_msg("3"),
    ])
    AGENT(llm=llm, tools=[tool], name="agent")(user_memory("add"))

    assert started == []


def test_agent_can_be_copied_and_pickled():
    """A plain AGENT still copies and pickles."""
    agent = AGENT(llm=None)
    copied = copy.deepcopy(agent)
    restored = pickle.loads(pickle.dumps(agent))

    assert copied.name == "agent"
    assert restored.name == "agent"
    assert restored.llm is None


def test_subclass_native_messages_override_is_honored():
    """A subclass that replaces ``_native_messages`` still controls the request."""
    class ExtraMessage(AGENT):
        """Append one user message after the default native view."""

        def _native_messages(self, memory):
            """Return the default messages plus one extra user line."""
            messages = AGENT._native_messages(self, memory)
            messages.append({"role": "user", "content": "extra"})
            return messages

    llm = StrictChat([final_msg("done")])
    ExtraMessage(llm=llm, name="agent")(user_memory())

    assert llm.requests[0]["messages"][-1] == {"role": "user", "content": "extra"}


def test_subclass_execute_tool_override_is_honored():
    """A subclass that replaces ``_execute_tool`` still supplies the tool result."""
    class FixedResult(AGENT):
        """Ignore the real tool and return a fixed string."""

        def _execute_tool(self, tool_name, arguments, context=None):
            """Return a fixed result for every tool call."""
            return "overridden"

    llm = StrictChat([
        calls_msg(("c1", "add", {"a": 1, "b": 1})),
        final_msg("done"),
    ])
    memory = FixedResult(llm=llm, tools=[add_tool()], name="agent")(user_memory("add"))

    assert memory.get_msgs(include=["tool"])[0]["content"] == "overridden"
    assert_valid_transcript(memory)


def test_subclass_process_calls_override_is_honored():
    """A subclass that wraps ``_process_calls`` still sees every pending call."""
    seen = []

    class Watching(AGENT):
        """Record the calls handed to ``_process_calls``."""

        def _process_calls(self, memory, calls, decision, state):
            """Remember the batch, then run the base handler."""
            seen.append([call.get("id") for call in calls])
            return AGENT._process_calls(self, memory, calls, decision, state)

    llm = StrictChat([
        calls_msg(("c1", "add", {"a": 1, "b": 1})),
        final_msg("done"),
    ])
    Watching(llm=llm, tools=[add_tool()], name="agent")(user_memory("add"))

    assert seen == [["c1"]]


def test_subclass_attributes_named_like_later_options_do_not_change_the_run():
    """Attributes a subclass already uses must not start changing a plain run."""
    class NamedLikeOptions(AGENT):
        """Set names that later options might use, after the base constructor."""

        def __init__(self, **kwargs):
            """Keep the base setup, then set the colliding attributes."""
            super().__init__(**kwargs)
            self.params = {"temperature": 0}
            self.hooks = {"before_model": None}
            self.cancel = threading.Event()
            self.on_event = lambda event: None

    llm = StrictChat([final_msg("done")])
    memory = NamedLikeOptions(llm=llm, name="agent")(user_memory())

    assert memory.get_var("agent_result") == "done"
    assert llm.requests[0]["messages"][0]["role"] == "system"


def test_text_protocol_transcript_is_unchanged():
    """A call-only client still stores action and result messages."""
    tool_call = json.dumps({"name": "add", "arguments": {"a": 1, "b": 2}})
    llm = CallScript([tool_call, "sum is 3"])
    memory = AGENT(llm=llm, tools=[add_tool()], name="agent")(user_memory("add"))

    assert stored_roles_and_contents(memory) == [
        ("user", "add"),
        ("action", '{"tool_call": {"name": "add", "arguments": {"a": 1, "b": 2}}}'),
        ("result", '{"name": "add", "result": "3"}'),
        ("assistant", "sum is 3"),
    ]
    assert memory.get_var("agent_result") == "sum is 3"
    assert "tools" in llm.calls[0]["params"]


def test_react_agent_transcript_is_unchanged():
    """ReactAgent still stores the action text and an Observation user message."""
    llm = CallScript([
        'Thought: add\nAction: add\nAction Input: {"a": 1, "b": 2}',
        "Thought: done\nFinal Answer: 3",
    ])
    memory = ReactAgent(llm=llm, tools=[add_tool()], name="agent")(user_memory("add"))

    assert stored_roles_and_contents(memory) == [
        ("user", "add"),
        ("assistant", 'Thought: add\nAction: add\nAction Input: {"a": 1, "b": 2}'),
        ("user", "Observation: 3"),
        ("assistant", "3"),
    ]
    assert memory.get_var("agent_result") == "3"


def test_reflect_agent_transcript_is_unchanged():
    """ReflectAgent still keeps the first draft when the critique approves it."""
    llm = CallScript(["Draft.", "APPROVED"])
    memory = ReflectAgent(llm=llm, name="agent", max_revisions=1)(user_memory("write"))

    assert stored_roles_and_contents(memory) == [
        ("user", "write"),
        ("assistant", "Draft."),
    ]
    assert memory.get_var("agent_result") == "Draft."
    assert memory.get_var("agent_outcome")["approved"] is True


def test_planact_agent_transcript_is_unchanged():
    """PlanActAgent still stores the plan, the step result, and the summary."""
    plan = json.dumps([
        {"step": 1, "tool": "add", "args": {"a": 1, "b": 2}},
        {"step": 2, "tool": None, "args": {}},
    ])
    llm = CallScript([plan, "The sum is 3."])
    memory = PlanActAgent(
        llm=llm, tools=[add_tool()], name="agent", replan_on_failure=False,
    )(user_memory("add 1 and 2"))

    assert stored_roles_and_contents(memory) == [
        ("user", "add 1 and 2"),
        ("assistant", "Plan:\n" + plan),
        ("assistant", "Step: 1\nResult: 3"),
        ("assistant", "The sum is 3."),
    ]
    assert memory.get_var("agent_result") == "The sum is 3."
    assert memory.get_var("agent_status") == "completed"
