"""
The Anthropic, Gemini, and OpenAI Responses dialects, against fixtures.

No network: each test answers ``http.client`` with a canned body shaped like
the provider's documented response.
"""

from __future__ import annotations

import io
import json
import threading

import pytest

from thoughtflow import AGENT, LLM, MEMORY, TOOL, ReplayLLM, cached_system
from thoughtflow.llm_chat import ChatError

PNG = "data:image/png;base64,AAAA"
SCHEMA = {"type": "object", "properties": {}}
TOOLS = [{"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": SCHEMA}}]
HI = [{"role": "user", "content": "hi"}]

TRANSCRIPT = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": [
        {"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": PNG}}]},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{\"a\": 1}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "pong"},
    {"role": "system", "content": "hurry"},
]


def anthropic_reply(*blocks, stop="end_turn"):
    """A complete Messages API body."""
    return {"model": "claude", "content": list(blocks), "stop_reason": stop,
            "usage": {"input_tokens": 5, "output_tokens": 2, "cache_read_input_tokens": 7}}


def gemini_reply(*parts, stop="STOP"):
    """A complete ``generateContent`` body."""
    return {"candidates": [{"content": {"parts": list(parts)}, "finishReason": stop}],
            "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 2,
                              "thoughtsTokenCount": 3, "cachedContentTokenCount": 4}}


def responses_reply(*items, **extra):
    """A complete Responses body."""
    body = {"model": "gpt", "status": "completed", "output": list(items), "error": None,
            "usage": {"input_tokens": 6, "output_tokens": 2,
                      "input_tokens_details": {"cached_tokens": 1},
                      "output_tokens_details": {"reasoning_tokens": 1}}}
    body.update(extra)
    return body


ANSWERS = {
    "anthropic": anthropic_reply({"type": "text", "text": "done"}),
    "gemini": gemini_reply({"text": "done"}),
    "responses": responses_reply(
        {"type": "message", "content": [{"type": "output_text", "text": "done"}]}),
}

TOOL_CALLS = {
    "anthropic": anthropic_reply(
        {"type": "thinking", "thinking": "hm", "signature": "sig"},
        {"type": "tool_use", "id": "c1", "name": "ping", "input": {}},
        stop="tool_use"),
    "gemini": gemini_reply(
        {"functionCall": {"id": "c1", "name": "ping", "args": {}}, "thoughtSignature": "sig"}),
    "responses": responses_reply(
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "hm"}],
         "encrypted_content": "sig"},
        {"type": "function_call", "call_id": "c1", "name": "ping", "arguments": "{}"}),
}


def client(kind, **kwargs):
    """An ``LLM`` speaking the named dialect."""
    if kind == "responses":
        return LLM("openai:gpt", key="k", api="responses", **kwargs)
    model = "gemini:gemini-3-flash" if kind == "gemini" else "anthropic:claude"
    return LLM(model, key="k", **kwargs)


def sse(*events):
    """Server-sent events, with the ``event:`` lines providers add."""
    text = "".join("event: x\ndata: {}\n\n".format(json.dumps(e)) for e in events)
    return text.encode()


def serve(monkeypatch, *replies, status=200):
    """Answer successive requests with ``replies``; return the captured requests."""
    seen = []
    queue = list(replies)

    class Connection:
        def __init__(self, netloc, timeout=None):
            self.netloc = netloc
            self.sock = None

        def connect(self):
            pass

        def request(self, method, path, body, headers):
            seen.append({"host": self.netloc, "path": path, "body": json.loads(body), "headers": headers})

        def getresponse(self):
            reply = queue.pop(0)
            data = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
            response = io.BytesIO(data)
            response.status = status
            return response

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPSConnection", Connection)
    return seen


def test_anthropic_request_translation(monkeypatch):
    seen = serve(monkeypatch, ANSWERS["anthropic"])

    message = client("anthropic", temperature=0.5, stop="END").chat(TRANSCRIPT, tools=TOOLS)

    assert seen[0]["host"] == "api.anthropic.com"
    assert seen[0]["path"] == "/v1/messages"
    assert seen[0]["headers"]["x-api-key"] == "k"
    assert seen[0]["body"] == {
        "model": "claude", "max_tokens": 8192, "temperature": 0.5, "stop_sequences": ["END"],
        "system": [{"type": "text", "text": "be brief"}],
        "tools": [{"name": "ping", "description": "Ping", "input_schema": SCHEMA}],
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "c1", "name": "ping", "input": {"a": 1}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "c1", "content": "pong"},
                {"type": "text", "text": "[System note]\nhurry"}]},
        ],
    }
    assert message["content"] == "done"
    assert message["finish_reason"] == "stop"
    assert message["usage"]["prompt_tokens"] == 5
    assert message["usage"]["cache_read_input_tokens"] == 7


def test_gemini_request_translation(monkeypatch):
    seen = serve(monkeypatch, ANSWERS["gemini"])

    message = client("gemini", max_tokens=50, top_p=0.9).chat(TRANSCRIPT, tools=TOOLS)

    assert seen[0]["path"] == "/v1beta/models/gemini-3-flash:generateContent"
    assert seen[0]["headers"]["x-goog-api-key"] == "k"
    body = seen[0]["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "be brief"}]}
    assert body["generationConfig"] == {"maxOutputTokens": 50, "topP": 0.9}
    assert body["contents"][0]["parts"][1] == {"inlineData": {"mimeType": "image/png", "data": "AAAA"}}
    assert body["contents"][1]["parts"][0]["thoughtSignature"] == "skip_thought_signature_validator"
    assert body["contents"][2]["parts"][0]["functionResponse"] == {
        "name": "ping", "response": {"result": "pong"}}
    assert body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"] == SCHEMA
    assert message["usage"]["completion_tokens"] == 5
    assert message["usage"]["cached_tokens"] == 4
    assert message["usage"]["reasoning_tokens"] == 3


def test_responses_request_translation(monkeypatch):
    seen = serve(monkeypatch, ANSWERS["responses"])

    message = client("responses", max_tokens=50, base_url="https://proxy.example/v1",
                     extra_headers={"X-A": "1"}).chat(TRANSCRIPT, tools=TOOLS)

    assert (seen[0]["host"], seen[0]["path"]) == ("proxy.example", "/v1/responses")
    assert seen[0]["headers"]["X-A"] == "1"
    body = seen[0]["body"]
    assert body["instructions"] == "be brief"
    assert body["store"] is False
    assert body["max_output_tokens"] == 50
    assert "reasoning" not in body
    assert [item.get("type") or item["role"] for item in body["input"]] == [
        "user", "function_call", "function_call_output", "developer"]
    assert message["content"] == "done"
    assert message["usage"]["cached_tokens"] == 1
    assert message["usage"]["reasoning_tokens"] == 1


@pytest.mark.parametrize("model, profile, expected", [
    ("anthropic:claude", None,
     {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": "low"}}),
    ("anthropic:claude", {"thinking_format": "anthropic_budget"},
     {"thinking": {"type": "enabled", "budget_tokens": 2048}}),
    ("gemini:gemini-2.5-flash", None, {"thinkingBudget": 2048, "includeThoughts": True}),
    ("gemini:gemini-3-flash", None, {"thinkingLevel": "low", "includeThoughts": True}),
    ("gemini:gemini-3-flash", {"thinking_format": "gemini_budget"},
     {"thinkingBudget": 2048, "includeThoughts": True}),
])
def test_thinking_form_follows_the_profile_then_the_model(monkeypatch, model, profile, expected):
    service = model.split(":")[0]
    seen = serve(monkeypatch, ANSWERS[service])

    LLM(model, key="k", profile=profile, reasoning_effort="low", temperature=0.5).chat(HI)

    body = seen[0]["body"]
    if service == "gemini":
        assert body["generationConfig"]["thinkingConfig"] == expected
    else:
        assert {k: body[k] for k in expected} == expected
        assert "temperature" not in body


@pytest.mark.parametrize("kind", ["anthropic", "gemini", "responses"])
def test_cancel_before_sending_returns_an_aborted_message(monkeypatch, kind):
    serve(monkeypatch, ANSWERS[kind])
    cancel = threading.Event()
    cancel.set()

    events = list(client(kind).chat(HI, stream=True, cancel=cancel))

    assert events[-1]["message"]["finish_reason"] == "aborted"


STREAMS = {
    "anthropic": sse(
        {"type": "message_start", "message": {"model": "claude", "usage": {"input_tokens": 5}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "content_block_start", "index": 2,
         "content_block": {"type": "tool_use", "id": "c1", "name": "ping", "input": {}}},
        {"type": "content_block_delta", "index": 2,
         "delta": {"type": "input_json_delta", "partial_json": "{\"a\": 1}"}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    ),
    "gemini": sse(
        {"candidates": [{"content": {"parts": [{"text": "hm", "thought": True}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
        {"candidates": [{"content": {"parts": [
            {"functionCall": {"id": "c1", "name": "ping", "args": {"a": 1}},
             "thoughtSignature": "sig"}]}, "finishReason": "STOP"}],
         "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}},
    ),
    "responses": sse(
        {"type": "response.created", "response": {"model": "gpt"}},
        {"type": "response.reasoning_summary_text.delta", "delta": "hm"},
        {"type": "response.output_item.done", "output_index": 0, "item": {
            "type": "reasoning", "id": "rs_1", "summary": [{"text": "hm"}], "encrypted_content": "sig"}},
        {"type": "response.output_text.delta", "delta": "ok"},
        {"type": "response.output_item.done", "output_index": 1, "item": {
            "type": "message", "content": [{"type": "output_text", "text": "ok"}]}},
        {"type": "response.output_item.added", "output_index": 2, "item": {
            "type": "function_call", "call_id": "c1", "name": "ping", "arguments": ""}},
        {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": "{\"a\": 1}"},
        {"type": "response.output_item.done", "output_index": 2, "item": {
            "type": "function_call", "call_id": "c1", "name": "ping", "arguments": "{\"a\": 1}"}},
        {"type": "response.completed", "response": {
            "status": "completed", "usage": {"input_tokens": 5, "output_tokens": 2}}},
    ),
}


@pytest.mark.parametrize("kind", ["anthropic", "gemini", "responses"])
def test_streaming(monkeypatch, kind):
    seen = serve(monkeypatch, STREAMS[kind])

    events = list(client(kind).chat(HI, stream=True))

    message = events[-1]["message"]
    assert [e["type"] for e in events[:-1]][:2] == ["reasoning_delta", "text_delta"]
    assert (message["content"], message["reasoning"]) == ("ok", "hm")
    assert message["tool_calls"][0]["arguments"] == {"a": 1}
    assert message["finish_reason"] == "tool_calls"
    assert message["provider_state"]["dialect"] == kind
    assert message["usage"]["prompt_tokens"] == 5
    pieces = [e for e in events if e["type"] == "tool_call_delta"]
    assert {e["index"] for e in pieces} == {0}
    assert "".join(e["arguments_delta"] for e in pieces).replace(" ", "") == "{\"a\":1}"
    if kind == "gemini":
        assert seen[0]["path"].endswith(":streamGenerateContent?alt=sse")


@pytest.mark.parametrize("kind, reply, reason", [
    ("anthropic", anthropic_reply({"type": "text", "text": "a"}, stop="max_tokens"), "length"),
    ("anthropic", anthropic_reply({"type": "text", "text": "a"}, stop="refusal"), "content_filter"),
    ("gemini", gemini_reply({"text": "a"}, stop="MAX_TOKENS"), "length"),
    ("gemini", gemini_reply({"text": "a"}, stop="SAFETY"), "content_filter"),
    ("responses", responses_reply(
        status="incomplete", incomplete_details={"reason": "max_output_tokens"}), "length"),
])
def test_finish_reasons(monkeypatch, kind, reply, reason):
    serve(monkeypatch, reply)

    assert client(kind).chat(HI)["finish_reason"] == reason


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_rejected_thinking_is_explained_and_not_resent(monkeypatch, kind):
    seen = serve(monkeypatch, {"error": {"message": "thinking is not supported"}}, status=400)

    with pytest.raises(ChatError, match="thinking_format") as caught:
        client(kind, reasoning_effort="low").chat(HI)

    assert caught.value.status == 400
    assert len(seen) == 1


def ping():
    """Return pong."""
    return "pong"


def make_tool():
    """A tool the fixtures call."""
    return TOOL(name="ping", fn=ping, description="ping", parameters=SCHEMA)


def signature_in(kind, body):
    """The signature as it goes back out in a follow-up request."""
    if kind == "anthropic":
        return body["messages"][1]["content"][0]["signature"]
    if kind == "gemini":
        return body["contents"][1]["parts"][0]["thoughtSignature"]
    return body["input"][1]["encrypted_content"]


@pytest.mark.parametrize("kind", ["anthropic", "gemini", "responses"])
def test_tool_loop_survives_save_and_load(monkeypatch, kind):
    seen = serve(monkeypatch, TOOL_CALLS[kind], ANSWERS[kind], ANSWERS[kind])
    memory = MEMORY()
    memory.add_msg("user", "go")

    agent = AGENT(llm=client(kind), tools=[make_tool()], protocol="native", system_prompt="")
    memory = agent(memory)
    history = MEMORY.from_json(memory.to_json()).get_llm_msgs(format="openai")
    client(kind).chat(history)

    assert signature_in(kind, seen[1]["body"]) == "sig"
    assert signature_in(kind, seen[2]["body"]) == "sig"


@pytest.mark.parametrize("kind", ["anthropic", "gemini", "responses"])
def test_record_and_replay(monkeypatch, kind):
    serve(monkeypatch, ANSWERS[kind])
    memory = MEMORY()
    client(kind).record(memory).chat(HI)

    model = {"anthropic": "anthropic:claude", "gemini": "gemini:gemini-3-flash"}.get(kind, "openai:gpt")
    assert ReplayLLM(memory, model_id=model).chat(HI)["content"] == "done"


def test_cache_marks_only_on_request(monkeypatch):
    seen = serve(monkeypatch, ANSWERS["anthropic"], ANSWERS["anthropic"], ANSWERS["anthropic"])
    llm = client("anthropic")
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}]

    llm.chat(messages, tools=TOOLS)
    llm.chat([cached_system("s")] + messages[1:], tools=TOOLS)
    llm.chat(messages, tools=TOOLS, cache="auto")

    assert "cache_control" not in json.dumps(seen[0]["body"])
    assert json.dumps(seen[1]["body"]).count("cache_control") == 1
    assert seen[1]["body"]["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert json.dumps(seen[2]["body"]).count("cache_control") == 3
    assert "cache" not in TOOLS[0]


def test_api_is_checked_at_construction():
    with pytest.raises(ValueError, match="api"):
        LLM("anthropic:claude", key="k", api="responses")
    with pytest.raises(ValueError, match="api"):
        LLM("openai:gpt", key="k", api="assistants")


@pytest.mark.parametrize("kind", ["anthropic", "gemini"])
def test_agent_auto_stays_on_text_unless_governed(kind):
    assert AGENT(llm=client(kind))._use_native() is False
    assert AGENT(llm=client(kind), budget={"max_model_calls": 2})._use_native() is True

    class LookAlike:
        service = kind

        def chat(self, *args, **kwargs):
            raise AssertionError("not used")

    assert AGENT(llm=LookAlike())._use_native() is False
    with pytest.raises(ValueError):
        AGENT(llm=LookAlike(), budget={"max_model_calls": 2})._use_native()
