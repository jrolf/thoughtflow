"""
Per-model profiles, reasoning formats, chat cache markers, and redaction.

All opt-in. The requests sent without any of them are pinned in
``test_default_behavior.py``.
"""

from __future__ import annotations

import io
import json

import pytest

from thoughtflow import (
    LLM, MEMORY, ReplayLLM, apply_cache_markers, cached_system, drop_private_keys,
)
from thoughtflow.llm_cache import mark_for_cache

MESSAGES = [{"role": "user", "content": "hi"}]


def wire(monkeypatch, reply=None):
    """Capture ``call()`` request bodies, answering each with ``reply``."""
    bodies = []
    reply = reply or {"choices": [{"message": {"content": "yo"}}]}
    data = json.dumps(reply).encode()

    def opener(request, **kwargs):
        bodies.append(json.loads(request.data))
        return io.BytesIO(data)

    monkeypatch.setattr("urllib.request.urlopen", opener)
    return bodies


def chat_wire(monkeypatch):
    """Capture ``chat()`` request bodies."""
    bodies = []
    data = json.dumps({"choices": [{"message": {"content": "yo"}}]}).encode()

    class Connection:
        def __init__(self, netloc, timeout=None):
            self.sock = None

        def connect(self):
            pass

        def request(self, method, path, body, headers):
            bodies.append(json.loads(body))

        def getresponse(self):
            response = io.BytesIO(data)
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", Connection)
    return bodies


@pytest.mark.parametrize("use_chat", [False, True])
def test_profile_renames_the_cap_and_fills_sampling(monkeypatch, use_chat):
    bodies = chat_wire(monkeypatch) if use_chat else wire(monkeypatch)
    profile = {"max_tokens_field": "max_completion_tokens", "sampling": {"temperature": 0.2, "top_p": 0.5}}
    llm = LLM("openai:m", key="k", profile=profile, max_tokens=9, top_p=1.0)

    (llm.chat if use_chat else llm.call)(MESSAGES)

    assert bodies[0]["max_completion_tokens"] == 9
    assert "max_tokens" not in bodies[0]
    assert (bodies[0]["temperature"], bodies[0]["top_p"]) == (0.2, 1.0)


@pytest.mark.parametrize("profile, effort, expected", [
    ({"thinking_format": "chat_template"}, "high", {"chat_template_kwargs": {"enable_thinking": True}}),
    ({"thinking_format": "chat_template", "thinking_key": "thinking"}, "off",
     {"chat_template_kwargs": {"thinking": False}}),
    ({"thinking_level_map": {"max": "high"}}, "max", {"reasoning_effort": "high"}),
    ({"thinking_format": "effort"}, "low", {"reasoning_effort": "low"}),
    ({"thinking_format": "effort"}, "off", {}),
    ({"thinking_format": "effort", "thinking_key": "effort"}, "low", {"effort": "low"}),
    ({"context_window": 1000}, "banana", {"reasoning_effort": "banana"}),
])
def test_profile_thinking_on_openai_style_services(monkeypatch, profile, effort, expected):
    bodies = wire(monkeypatch)

    LLM("openai:m", key="k", profile=profile, reasoning_effort=effort).call(MESSAGES)

    assert bodies[0] == dict({"model": "m", "messages": MESSAGES}, **expected)


def test_unknown_profile_values_are_refused():
    with pytest.raises(ValueError, match="max_token_field"):
        LLM("openai:m", key="k", profile={"max_token_field": "x"})
    with pytest.raises(ValueError, match="thinking_format"):
        LLM("openai:m", key="k", profile={"thinking_format": "magic"})


ANTHROPIC_THINKING_REPLY = {
    "content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "yo"}],
}


@pytest.mark.parametrize("form, fields", [
    ("anthropic_adaptive", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
    ("anthropic_budget", {"thinking": {"type": "enabled", "budget_tokens": 7168}}),
])
@pytest.mark.parametrize("stream", [False, True])
def test_anthropic_thinking_needs_a_profile(monkeypatch, form, fields, stream):
    bodies = wire(monkeypatch, ANTHROPIC_THINKING_REPLY)
    llm = LLM("anthropic:m", key="k", profile={"thinking_format": form}, temperature=0.5)

    result = llm.call(MESSAGES, {"reasoning_effort": "high"}, stream=stream)

    assert list(result) == ["yo"]
    expected = {"model": "m", "max_tokens": 8192, "messages": MESSAGES}
    expected.update(fields)
    assert bodies[0] == expected


def test_anthropic_reasoning_is_still_dropped_without_a_profile(monkeypatch):
    bodies = wire(monkeypatch, {"content": [{"type": "text", "text": "yo"}]})

    LLM("anthropic:m", key="k", reasoning_effort="high", temperature=0.5).call(MESSAGES)

    assert bodies[0] == {"model": "m", "max_tokens": 1024, "messages": MESSAGES, "temperature": 0.5}


def test_anthropic_budget_needs_room(monkeypatch):
    wire(monkeypatch)
    llm = LLM("anthropic:m", key="k", profile={"thinking_format": "anthropic_budget"},
              reasoning_effort="low", max_tokens=1024)

    with pytest.raises(ValueError, match="1024"):
        llm.call(MESSAGES)


def test_anthropic_schema_with_thinking_does_not_force_the_tool(monkeypatch):
    reply = {"content": [
        {"type": "text", "text": "Sure."},
        {"type": "tool_use", "input": {"a": 1}},
    ]}
    bodies = wire(monkeypatch, reply)
    llm = LLM("anthropic:m", key="k", profile={"thinking_format": "anthropic_adaptive"},
              reasoning_effort="low")

    assert llm.call(MESSAGES, output_schema={"type": "object"}) == ['{"a": 1}']
    assert bodies[0]["tool_choice"] == {"type": "auto"}


@pytest.mark.parametrize("form, effort, config", [
    ("gemini_level", "xhigh", {"thinkingLevel": "high"}),
    ("gemini_budget", "low", {"thinkingBudget": 2048}),
])
def test_gemini_thinking_needs_a_profile(monkeypatch, form, effort, config):
    reply = {"candidates": [{"content": {"parts": [{"text": "hm", "thought": True}, {"text": "yo"}]}}]}
    bodies = wire(monkeypatch, reply)
    llm = LLM("gemini:m", key="k", profile={"thinking_format": form}, reasoning_effort=effort)

    assert llm.call(MESSAGES) == ["yo"]
    assert bodies[0]["generationConfig"] == {"thinkingConfig": config}


def test_chat_removes_cache_markers_from_marked_messages_only(monkeypatch):
    bodies = chat_wire(monkeypatch)
    plain = {"role": "user", "content": "hi", "name": "a"}

    LLM("openai:m", key="k").chat([cached_system("s"), plain])

    assert bodies[0]["messages"] == [{"role": "system", "content": "s"}, plain]


def test_cache_auto_marks_only_where_markers_exist(monkeypatch):
    bodies = chat_wire(monkeypatch)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]

    LLM("openai:m", key="k").chat(messages, cache="auto")

    assert bodies[0]["messages"] == messages
    marked = mark_for_cache(messages, "anthropic", "auto")
    assert [m.get("cache") for m in marked] == [True, True]
    assert "cache" not in messages[0]
    assert apply_cache_markers(marked, "anthropic")[0]["content"][0]["cache_control"]
    with pytest.raises(ValueError, match="cache"):
        LLM("openai:m", key="k").chat(messages, cache="always")


def test_replay_ignores_markers_and_still_reads_old_recordings(monkeypatch):
    chat_wire(monkeypatch)
    memory = MEMORY()
    LLM("openai:m", key="k").record(memory).chat([cached_system("s")])

    assert ReplayLLM(memory).chat([{"role": "system", "content": "s"}])["content"] == "yo"

    # What 0.3.3 wrote: the key computed from the messages with their markers
    old = MEMORY()
    marked = [cached_system("s")]
    key, request = LLM("openai:m", key="k")._chat_signature(marked, None, {}, strip=False)
    old.add_exchange(kind="chat", key=key, service="openai", model="m",
                     request=request, response=[{"role": "assistant", "content": "old"}])

    assert ReplayLLM(old).chat(marked)["content"] == "old"


SECRET = "sk-123"


def mask(message):
    """Replace the secret wherever it appears in a message's text."""
    message["content"] = message["content"].replace(SECRET, "[redacted]")
    return message


@pytest.mark.parametrize("use_chat", [False, True])
def test_redact_cleans_the_wire_and_the_recording(monkeypatch, use_chat):
    bodies = chat_wire(monkeypatch) if use_chat else wire(monkeypatch)
    messages = [{"role": "user", "content": "my key is " + SECRET}]
    memory = MEMORY()
    llm = LLM("openai:m", key="k", redact=mask).record(memory)

    (llm.chat if use_chat else llm.call)(messages)

    assert SECRET not in json.dumps(bodies)
    assert SECRET not in memory.to_json()
    assert SECRET in messages[0]["content"]
    replay = ReplayLLM(memory, redact=mask)
    assert (replay.chat if use_chat else replay.call)(messages)


def test_private_keys_are_sent_unless_the_hook_drops_them(monkeypatch):
    bodies = chat_wire(monkeypatch)
    messages = [{"role": "user", "content": "hi", "_step": 1}]

    LLM("openai:m", key="k").chat(messages)
    LLM("openai:m", key="k", redact=drop_private_keys).chat(messages)

    assert bodies[0]["messages"] == messages
    assert bodies[1]["messages"] == MESSAGES


def test_memory_exports_can_be_redacted_without_touching_memory():
    memory = MEMORY()
    memory.add_msg("user", "key " + SECRET)

    exported = memory.to_json(redact=mask)
    record = memory.to_dict(redact=lambda event: {"content": "gone"})

    assert SECRET not in exported
    assert SECRET in memory.get_msgs()[0]["content"]
    assert SECRET in memory.to_json()
    assert MEMORY.from_json(exported).get_msgs()[0]["content"] == "key [redacted]"
    assert MEMORY.from_dict(record).get_msgs()[0]["content"] == "gone"
