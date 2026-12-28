"""
The ``ChatDialect`` seam: a custom protocol, and provider state in a tool loop.

The default OpenAI protocol is pinned by the existing chat tests and by
``test_default_behavior.py``.
"""

from __future__ import annotations

import io
import json

import pytest

from thoughtflow import AGENT, LLM, MEMORY, TOOL, ChatDialect, ReplayLLM
from thoughtflow.llm_chat import ChatError, build_message, parse_tool_calls

STATE = {"dialect": "toy", "data": {"signature": "abc"}}
MESSAGES = [{"role": "user", "content": "hi"}]


class ToyDialect(ChatDialect):
    """A made-up protocol: ``{"say": str, "calls": [...]}`` in, one object or SSE out."""

    name = "toy"

    def build_request(self, llm, messages, tools, wire, transport, stream):
        """Post the messages to a fake host."""
        base = transport.get("base_url") or "https://toy.example/v1"
        return base + "/talk", {"X-Key": llm.api_key}, {"turns": messages, "stream": stream}

    def feed(self, state, chunk, whole):
        """Append text and remember any tool calls."""
        text = chunk.get("say") or ""
        if text:
            state["content"].append(text)
        for call in chunk.get("calls") or []:
            state["tool_calls"][len(state["tool_calls"])] = call
        return [{"type": "text_delta", "delta": text}] if text else []

    def finish(self, llm, state, aborted):
        """Assemble the message, attaching state when there are tool calls."""
        calls = [
            {"id": c["id"], "function": {"name": c["name"], "arguments": "{}"}}
            for _, c in sorted(state["tool_calls"].items())
        ]
        return build_message(
            llm.service, llm.model, "".join(state["content"]), "", parse_tool_calls(calls),
            "aborted" if aborted else "tool_calls" if calls else "stop",
            {"prompt_tokens": 3, "completion_tokens": 1},
            provider_state=STATE if calls else None,
        )


def serve(monkeypatch, *replies):
    """Answer successive requests with ``replies``; return the captured requests."""
    seen = []
    queue = list(replies)

    class Connection:
        def __init__(self, netloc, timeout=None):
            self.sock = None

        def connect(self):
            pass

        def request(self, method, path, body, headers):
            seen.append({"path": path, "body": json.loads(body), "headers": headers})

        def getresponse(self):
            reply = queue.pop(0)
            data = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
            response = io.BytesIO(data)
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", Connection)
    return seen


def toy(**kwargs):
    """A client on a service ``chat`` does not know."""
    return LLM("nosuch:model", key="k", dialect=ToyDialect(), **kwargs)


def test_an_explicit_dialect_serves_any_service(monkeypatch):
    seen = serve(monkeypatch, {"say": "yo"})

    message = toy().chat(MESSAGES)

    assert message["content"] == "yo"
    assert "provider_state" not in message
    assert seen[0]["path"] == "/v1/talk"
    assert seen[0]["body"] == {"turns": MESSAGES, "stream": False}
    assert seen[0]["headers"] == {"X-Key": "k"}


def test_a_dialect_streams_and_records(monkeypatch):
    stream = b'data: {"say": "a"}\n\ndata: {"say": "b"}\n\ndata: [DONE]\n\n'
    serve(monkeypatch, stream)
    memory = MEMORY()

    events = list(toy().record(memory).chat(MESSAGES, stream=True))

    assert [e.get("delta") for e in events[:-1]] == ["a", "b"]
    assert events[-1]["message"]["content"] == "ab"
    replay = ReplayLLM(memory, dialect=ToyDialect())
    assert replay.chat(MESSAGES)["content"] == "ab"


@pytest.mark.parametrize("reply, match", [
    (b"not json", "Non-JSON"),
    ({"error": "nope"}, "Provider error"),
])
def test_bad_bodies_raise(monkeypatch, reply, match):
    serve(monkeypatch, reply)

    with pytest.raises(ChatError, match=match):
        toy().chat(MESSAGES)


def test_without_a_dialect_unknown_services_are_refused():
    llm = LLM("nosuch:model", key="k")

    assert llm.supports_chat is None
    with pytest.raises(ValueError, match="openrouter"):
        llm.chat(MESSAGES)


def ping():
    """Return pong."""
    return "pong"


def test_agent_tool_loop_keeps_provider_state_across_save_and_load(monkeypatch):
    seen = serve(
        monkeypatch,
        {"calls": [{"id": "c1", "name": "ping"}]},
        {"say": "done"},
        {"say": "again"},
    )
    tool = TOOL(name="ping", fn=ping, description="ping",
                parameters={"type": "object", "properties": {}})
    memory = MEMORY()
    memory.add_msg("user", "go")

    memory = AGENT(llm=toy(), tools=[tool])(memory)
    loaded = MEMORY.from_json(memory.to_json())
    history = loaded.get_llm_msgs(format="openai")

    # Request turns are system, user, assistant; stored history starts at user
    assert seen[1]["body"]["turns"][2]["provider_state"] == STATE
    assert history[1]["provider_state"] == STATE

    toy().chat(history)
    assert seen[2]["body"]["turns"][1]["provider_state"] == STATE


def test_supports_chat_false_keeps_the_text_protocol():
    class TextOnly:
        supports_chat = False

        def chat(self, *args, **kwargs):
            raise AssertionError("not used")

        def call(self, messages, params={}):
            return ['{"final_answer": "ok"}']

    assert AGENT(llm=TextOnly())._use_native() is False


def test_reasoning_is_stored_but_never_sent():
    memory = MEMORY()
    memory.add_msg("assistant", "a", reasoning="because")

    assert memory.get_msgs()[0]["reasoning"] == "because"
    assert memory.get_llm_msgs() == [{"role": "assistant", "content": "a"}]


def test_openai_requests_drop_another_dialects_state(monkeypatch):
    seen = serve(monkeypatch, {"choices": [{"message": {"content": "yo"}}]})
    history = [{"role": "assistant", "content": "a", "provider_state": STATE}]

    LLM("openai:m", key="k").chat(history)

    assert seen[0]["body"]["messages"] == [{"role": "assistant", "content": "a"}]
    assert history[0]["provider_state"] == STATE


def test_call_drops_provider_state(monkeypatch):
    bodies = []

    def opener(request, **kwargs):
        bodies.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "yo"}}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", opener)

    LLM("openai:m", key="k").call([{"role": "assistant", "content": "a", "provider_state": STATE}])

    assert bodies[0]["messages"] == [{"role": "assistant", "content": "a"}]
