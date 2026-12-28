"""
Unit tests for sending text-protocol tool turns to providers (issue #76).

The text agent loop stores ``action`` / ``result`` messages in MEMORY. On the
wire they must become an assistant ``tool_calls`` message followed by the
``tool`` message that answers it.
"""

from __future__ import annotations

import copy
import io
import json
from unittest.mock import patch

import pytest

from thoughtflow import AGENT, LLM, MEMORY, TOOL


def action(name, arguments):
    """Build an ``action`` message the way the text agent loop writes it."""
    content = json.dumps({"tool_call": {"name": name, "arguments": arguments}})
    return {"role": "action", "content": content}


def result(name, output):
    """Build a ``result`` message the way the text agent loop writes it."""
    return {"role": "result", "content": json.dumps({"name": name, "result": output})}


HISTORY = [
    {"role": "user", "content": "Temperature in New York and Boston?"},
    action("get_temperature", {"city": "New York"}),
    result("get_temperature", "22C"),
    action("get_temperature", {"city": "Boston"}),
    result("get_temperature", "18C"),
]


@pytest.mark.parametrize("service", ["openai", "groq", "openrouter"])
def test_openai_style_pairs_are_linked_by_id(service):
    """Each answer follows the assistant message that asked for it."""
    llm = LLM(model_id=service + ":m", key="k")
    wire = llm._prepare_messages_for_provider(HISTORY)

    assert [m["role"] for m in wire] == ["user", "assistant", "tool", "assistant", "tool"]
    for asked, answered in ((wire[1], wire[2]), (wire[3], wire[4])):
        call = asked["tool_calls"][0]
        assert call["type"] == "function"
        assert answered["tool_call_id"] == call["id"]
    assert wire[1]["tool_calls"][0]["id"] != wire[3]["tool_calls"][0]["id"]
    assert json.loads(wire[1]["tool_calls"][0]["function"]["arguments"]) == {"city": "New York"}
    assert wire[2]["content"] == "22C"


def test_ollama_pairs_use_object_arguments_and_tool_name():
    """Ollama's native endpoint takes objects and names the answering tool."""
    llm = LLM(model_id="ollama:gemma4", key="")
    wire = llm._prepare_messages_for_provider(HISTORY)

    assert wire[1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"function": {"name": "get_temperature", "arguments": {"city": "New York"}}}
        ],
    }
    assert wire[2] == {"role": "tool", "content": "22C", "tool_name": "get_temperature"}


@pytest.mark.parametrize("messages", [
    [{"role": "action", "content": "tool call"}, {"role": "result", "content": "tool output"}],
    [action("a", {}), result("b", "1")],
    [action("a", {}), {"role": "user", "content": "hi"}],
    [result("a", "1")],
    [action("a", {})],
])
def test_anything_but_a_matching_pair_keeps_the_plain_role_mapping(messages):
    """Hand-written or incomplete histories are sent as they were before."""
    llm = LLM(model_id="ollama:m", key="")
    wire = llm._prepare_messages(messages)

    assert [m["content"] for m in wire] == [m["content"] for m in messages]
    assert not any("tool_calls" in m for m in wire)


@pytest.mark.parametrize("model_id", ["anthropic:m", "gemini:m"])
def test_other_providers_are_unchanged(model_id):
    """Services that do not map these roles to ``tool`` keep the old shape."""
    llm = LLM(model_id=model_id, key="k")
    wire = llm._prepare_messages(HISTORY)

    assert not any("tool_calls" in m for m in wire)
    assert wire[1]["content"] == HISTORY[1]["content"]


def test_pairing_changes_neither_the_input_nor_the_replay_key():
    """Only the outgoing request changes, so existing recordings still match."""
    llm = LLM(model_id="openai:m", key="k")
    messages = copy.deepcopy(HISTORY)
    llm._prepare_messages_for_provider(messages)
    _, request = llm._request_signature(messages, {}, None)

    assert messages == HISTORY
    assert request["messages"] == HISTORY


@patch("urllib.request.urlopen")
def test_text_protocol_agent_sends_a_valid_tool_transcript(mock_urlopen):
    """End to end: the follow-up request carries the call and its output."""
    first = {
        "message": {
            "content": "",
            "tool_calls": [
                {"function": {"name": "get_temperature", "arguments": {"city": "New York"}}}
            ],
        },
        "done": True,
    }
    second = {"message": {"content": "It is 22C."}, "done": True}
    replies = [io.BytesIO(json.dumps(body).encode("utf-8")) for body in (first, second)]
    mock_urlopen.side_effect = replies
    tool = TOOL(
        "get_temperature",
        "Current temperature for a city",
        {"type": "object", "properties": {"city": {"type": "string"}}},
        lambda city: "22C",
    )
    agent = AGENT(llm=LLM("ollama:gemma4", key=""), tools=[tool], protocol="text")
    memory = MEMORY()
    memory.add_msg("user", "What is the temperature in New York?")

    memory = agent(memory)

    payload = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
    # The agent prepends its default system prompt; only the turn matters here
    sent = [m for m in payload["messages"] if m["role"] != "system"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"][0]["function"]["name"] == "get_temperature"
    assert sent[2]["content"] == "22C"
    assert memory.get_var("agent_result") == "It is 22C."
    stored = [m["role"] for m in memory.get_msgs()]
    assert stored == ["user", "action", "result", "assistant"]
