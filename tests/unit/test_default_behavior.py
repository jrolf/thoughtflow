"""
Golden tests for what ThoughtFlow does when no option is set.

WHY THIS FILE EXISTS
--------------------
New features in the provider layer are opt-in. These tests pin the exact URL,
headers, and JSON body that a plain ``LLM`` sends today, plus the failure and
usage behavior around it. If one of them fails, the change under test altered
behavior for existing users: fix the change, not the test.

The network is faked at the standard library boundary (``urlopen`` and the
``http.client`` connection classes), so the tests do not depend on any internal
function signature.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.error

import pytest

from thoughtflow import LLM, ChatError

MESSAGES = [
    {"role": "system", "content": "be brief"},
    {"role": "user", "content": "hi"},
]

OPENAI_REPLY = {"choices": [{"message": {"content": "yo"}, "finish_reason": "stop"}]}

SEVEN_USAGE_KEYS = {
    "calls",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "cost",
}


class FakeBody:
    """A ``urlopen`` response: readable, closable, and usable in ``with``."""

    def __init__(self, data):
        """Hold the response bytes."""
        self._stream = io.BytesIO(data)

    def read(self, size=-1):
        """Read up to ``size`` bytes."""
        return self._stream.read(size)

    def close(self):
        """Nothing to release."""

    def __enter__(self):
        """Support ``with urlopen(...) as response``."""
        return self

    def __exit__(self, *exc_info):
        """Never swallow errors."""
        return False


def fake_urlopen(monkeypatch, data):
    """
    Replace ``urlopen`` and return the list of requests it receives.

    Each entry is ``{"url", "headers", "body", "kwargs"}``.
    """
    seen = []

    def opener(request, **kwargs):
        seen.append({
            "url": request.full_url,
            "headers": dict(request.header_items()),
            "body": json.loads(request.data),
            "kwargs": kwargs,
        })
        return FakeBody(data)

    monkeypatch.setattr("urllib.request.urlopen", opener)
    return seen


def fake_http_client(monkeypatch, status, data):
    """
    Replace the ``http.client`` connection classes used by ``chat()``.

    Returns the list of requests sent, shaped like ``fake_urlopen`` entries.
    """
    seen = []

    class FakeResponse(io.BytesIO):
        """Response with a status, ``read()``, and line iteration."""

    class FakeConnection:
        """Record one POST and answer it with ``data``."""

        scheme = "http"

        def __init__(self, netloc, timeout=None):
            """Remember where the request goes."""
            self.netloc = netloc
            self.timeout = timeout
            self.sock = None

        def connect(self):
            """No socket is opened."""

        def request(self, method, path, body, headers):
            """Record the request."""
            seen.append({
                "url": "{}://{}{}".format(self.scheme, self.netloc, path),
                "method": method,
                "headers": dict(headers),
                "body": json.loads(body),
                "timeout": self.timeout,
            })

        def getresponse(self):
            """Return the scripted response."""
            response = FakeResponse(data)
            response.status = status
            return response

        def close(self):
            """Nothing to release."""

    class FakeSecureConnection(FakeConnection):
        """The HTTPS flavor, so the recorded URL shows the scheme."""

        scheme = "https"

    monkeypatch.setattr("http.client.HTTPConnection", FakeConnection)
    monkeypatch.setattr("http.client.HTTPSConnection", FakeSecureConnection)
    return seen


JSON_HEADERS = {"Authorization": "Bearer k", "Content-type": "application/json"}


@pytest.mark.parametrize("model_id, url, headers, body", [
    (
        "openai:m",
        "https://api.openai.com/v1/chat/completions",
        JSON_HEADERS,
        {"model": "m", "messages": MESSAGES},
    ),
    (
        "groq:m",
        "https://api.groq.com/openai/v1/chat/completions",
        dict(JSON_HEADERS, **{"User-agent": "Groq/Python 0.9.0"}),
        {"model": "m", "messages": MESSAGES},
    ),
    (
        "openrouter:m",
        "https://openrouter.ai/api/v1/chat/completions",
        dict(JSON_HEADERS, **{"Http-referer": "https://your-app.com", "X-title": "ThoughtFlow"}),
        {"model": "m", "messages": MESSAGES},
    ),
    (
        "ollama:m",
        "http://localhost:11434/api/chat",
        {"Content-type": "application/json"},
        {"model": "m", "messages": MESSAGES, "stream": False},
    ),
    (
        "anthropic:m",
        "https://api.anthropic.com/v1/messages",
        {"X-api-key": "k", "Anthropic-version": "2023-06-01", "Content-type": "application/json"},
        {
            "model": "m",
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": "hi"}],
            "system": "be brief",
        },
    ),
    (
        "gemini:m",
        "https://generativelanguage.googleapis.com/v1beta/models/m:generateContent?key=k",
        {"Content-type": "application/json"},
        {"contents": [
            {"role": "user", "parts": [{"text": "be brief"}]},
            {"role": "user", "parts": [{"text": "hi"}]},
        ]},
    ),
])
def test_call_wire_request(monkeypatch, model_id, url, headers, body):
    """``call()`` with a plain constructor sends exactly this request."""
    seen = fake_urlopen(monkeypatch, json.dumps(OPENAI_REPLY).encode())

    LLM(model_id, key="k").call(MESSAGES)

    assert len(seen) == 1
    assert seen[0]["url"] == url
    assert seen[0]["headers"] == headers
    assert seen[0]["body"] == body
    assert seen[0]["kwargs"] == {"timeout": 120}


SSE_REPLY = b'data: {"choices": [{"delta": {"content": "yo"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
NDJSON_REPLY = b'{"message": {"content": "yo"}, "done": true}\n'


@pytest.mark.parametrize("model_id, url, headers, reply", [
    ("openai:m", "https://api.openai.com/v1/chat/completions", JSON_HEADERS, SSE_REPLY),
    (
        "groq:m",
        "https://api.groq.com/openai/v1/chat/completions",
        dict(JSON_HEADERS, **{"User-agent": "Groq/Python 0.9.0"}),
        SSE_REPLY,
    ),
    (
        "openrouter:m",
        "https://openrouter.ai/api/v1/chat/completions",
        dict(JSON_HEADERS, **{"Http-referer": "https://your-app.com", "X-title": "ThoughtFlow"}),
        SSE_REPLY,
    ),
    (
        "ollama:m",
        "http://localhost:11434/api/chat",
        {"Content-type": "application/json"},
        NDJSON_REPLY,
    ),
])
def test_call_stream_wire_request(monkeypatch, model_id, url, headers, reply):
    """``call(stream=True)`` sends exactly this request and yields text."""
    seen = fake_urlopen(monkeypatch, reply)

    chunks = list(LLM(model_id, key="k").call(MESSAGES, stream=True))

    assert chunks == ["yo"]
    assert len(seen) == 1
    assert seen[0]["url"] == url
    assert seen[0]["headers"] == headers
    assert seen[0]["body"] == {"model": "m", "messages": MESSAGES, "stream": True}
    assert seen[0]["kwargs"] == {"timeout": 120}


# ``chat()`` builds its headers itself, so they keep their original spelling.
CHAT_HEADERS = {"Authorization": "Bearer k", "Content-Type": "application/json"}

CHAT_TARGETS = [
    ("openai:m", "k", "https://api.openai.com/v1/chat/completions", CHAT_HEADERS),
    (
        "groq:m",
        "k",
        "https://api.groq.com/openai/v1/chat/completions",
        dict(CHAT_HEADERS, **{"User-Agent": "Groq/Python 0.9.0"}),
    ),
    (
        "openrouter:m",
        "k",
        "https://openrouter.ai/api/v1/chat/completions",
        dict(CHAT_HEADERS, **{"HTTP-Referer": "https://your-app.com", "X-Title": "ThoughtFlow"}),
    ),
    ("ollama:m", "", "http://localhost:11434/v1/chat/completions", {"Content-Type": "application/json"}),
]


@pytest.mark.parametrize("model_id, key, url, headers", CHAT_TARGETS)
def test_chat_wire_request(monkeypatch, model_id, key, url, headers):
    """``chat()`` with a plain constructor sends exactly this request."""
    seen = fake_http_client(monkeypatch, 200, json.dumps(OPENAI_REPLY).encode())

    message = LLM(model_id, key=key).chat(MESSAGES)

    assert message["content"] == "yo"
    assert seen == [{
        "url": url,
        "method": "POST",
        "headers": headers,
        "body": {"model": "m", "messages": MESSAGES},
        "timeout": 120,
    }]


@pytest.mark.parametrize("model_id, key, url, headers", CHAT_TARGETS)
def test_chat_stream_wire_request(monkeypatch, model_id, key, url, headers):
    """``chat(stream=True)`` adds only ``stream`` and ``stream_options``."""
    seen = fake_http_client(monkeypatch, 200, SSE_REPLY)

    events = list(LLM(model_id, key=key).chat(MESSAGES, stream=True))

    assert events[-1]["type"] == "done"
    assert events[-1]["message"]["content"] == "yo"
    assert len(seen) == 1
    assert seen[0]["url"] == url
    assert seen[0]["headers"] == headers
    assert seen[0]["body"] == {
        "model": "m",
        "messages": MESSAGES,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def rate_limited_urlopen(monkeypatch):
    """Make every ``urlopen`` fail with HTTP 429 and count the attempts."""
    attempts = []

    def opener(request, **kwargs):
        attempts.append(request)
        raise urllib.error.HTTPError(
            request.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, io.BytesIO(b'{"error": "slow"}')
        )

    monkeypatch.setattr("urllib.request.urlopen", opener)
    return attempts


@pytest.mark.parametrize("model_id", [
    "openai:m", "groq:m", "openrouter:m", "ollama:m", "anthropic:m", "gemini:m",
])
def test_failed_call_returns_empty_list_after_one_request(monkeypatch, model_id):
    """A failure is not raised and not retried: ``[]`` plus ``last_error``."""
    attempts = rate_limited_urlopen(monkeypatch)
    llm = LLM(model_id, key="k")

    result = llm.call(MESSAGES)

    assert result == []
    assert "slow" in llm.last_error
    assert len(attempts) == 1


def test_failed_chat_raises_after_one_request(monkeypatch):
    """``chat()`` raises ``ChatError`` on the first 429 without retrying."""
    seen = fake_http_client(monkeypatch, 429, b'{"error": "slow"}')

    with pytest.raises(ChatError) as caught:
        LLM("openai:m", key="k").chat(MESSAGES)

    assert caught.value.status == 429
    assert caught.value.retryable is True
    assert str(caught.value) == 'HTTP 429: {"error": "slow"}'
    assert len(seen) == 1


def test_usage_ledger_keeps_its_seven_keys(monkeypatch):
    """``llm.usage`` gains no keys unless an option asks for them."""
    fake_urlopen(monkeypatch, json.dumps(OPENAI_REPLY).encode())
    llm = LLM("openai:m", key="k")

    assert set(llm.usage) == SEVEN_USAGE_KEYS
    llm.call(MESSAGES)
    assert set(llm.usage) == SEVEN_USAGE_KEYS


def test_anthropic_usage_record_is_unchanged(monkeypatch):
    """Cache reads and writes stay in their own keys, outside ``prompt_tokens``."""
    reply = {
        "content": [{"type": "text", "text": "yo"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "cache_read_input_tokens": 7,
            "cache_creation_input_tokens": 3,
        },
    }
    fake_urlopen(monkeypatch, json.dumps(reply).encode())
    llm = LLM("anthropic:m", key="k")

    assert llm.call(MESSAGES) == ["yo"]

    assert llm.last_usage == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "service": "anthropic",
        "model": "m",
        "cache_read_input_tokens": 7,
        "cache_creation_input_tokens": 3,
    }
    assert llm.usage == {
        "calls": 1,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "reasoning_tokens": 0,
        "cached_tokens": 7,
        "cost": 0.0,
    }


@pytest.mark.parametrize("stream", [False, True])
def test_chat_without_cancel_starts_no_thread(monkeypatch, stream):
    """No watcher or timer thread exists unless the caller asks for one."""
    reply = SSE_REPLY if stream else json.dumps(OPENAI_REPLY).encode()
    fake_http_client(monkeypatch, 200, reply)
    started = []
    monkeypatch.setattr(threading.Thread, "start", lambda thread: started.append(thread))

    result = LLM("openai:m", key="k").chat(MESSAGES, stream=stream)
    if stream:
        list(result)

    assert started == []
