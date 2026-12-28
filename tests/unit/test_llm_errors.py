"""
Failure kinds, opt-in raising, and the small client conveniences.

Covers ``ChatError.kind``, ``LLM(raise_errors=True)``, calling an ``LLM`` as a
function, and the short ``LLM.cassette`` form. The default behavior, a failed
``call()`` returning ``[]``, is pinned in ``test_default_behavior.py``.
"""

from __future__ import annotations

import io
import json
import socket
import urllib.error

import pytest

from thoughtflow import (
    LLM, MEMORY, THOUGHT, CerebrasLLM, ChatError, GroqLLM, LLMError, ReplayLLM,
)
from thoughtflow.llm_chat import error_kind, parse_retry_after

MESSAGES = [{"role": "user", "content": "hi"}]
REPLY = {"choices": [{"message": {"content": "yo"}, "finish_reason": "stop"}]}


def http_error(status, body='{"error": "nope"}', headers=None):
    """Build the exception ``urlopen`` raises for an HTTP failure."""
    return urllib.error.HTTPError("http://x", status, "no", headers or {}, io.BytesIO(body.encode()))


def scripted_urlopen(monkeypatch, *outcomes):
    """
    Answer successive ``urlopen`` calls with ``outcomes``.

    Each outcome is an exception to raise, a dict to send as JSON, or bytes.
    Returns the list of request bodies received.
    """
    queue = list(outcomes)
    bodies = []

    def opener(request, **kwargs):
        bodies.append(json.loads(request.data))
        outcome = queue.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, dict):
            outcome = json.dumps(outcome).encode()
        return io.BytesIO(outcome)

    monkeypatch.setattr("urllib.request.urlopen", opener)
    return bodies


@pytest.mark.parametrize("status, exc, kind", [
    (401, None, "auth"),
    (403, None, "auth"),
    (429, None, "rate_limit"),
    (408, None, "timeout"),
    (500, None, "server"),
    (503, None, "server"),
    (400, None, "bad_request"),
    (404, None, "bad_request"),
    ("aborted", None, "aborted"),
    (None, socket.timeout(), "timeout"),
    (None, urllib.error.URLError(socket.timeout()), "timeout"),
    (None, urllib.error.URLError("refused"), "network"),
    (None, ConnectionResetError(), "network"),
    (None, ValueError(), None),
    (None, None, None),
])
def test_error_kind(status, exc, kind):
    """Each status and transport failure has one name."""
    assert error_kind(status, exc) == kind


@pytest.mark.parametrize("value, seconds", [
    ("2", 2.0), ("0.5", 0.5), (None, None), ("soon", None), ("-1", None), ("inf", None),
])
def test_parse_retry_after(value, seconds):
    """Only a finite, non-negative number of seconds is used."""
    assert parse_retry_after(value) == seconds


def test_chat_error_stays_compatible():
    """Old positional construction works, and LLMError is the same class."""
    error = ChatError("boom", 500, "body", True)
    assert (error.status, error.body, error.retryable, error.kind) == (500, "body", True, "server")
    assert error.retry_after is None
    assert LLMError is ChatError


@pytest.mark.parametrize("model_id", [
    "openai:m", "groq:m", "openrouter:m", "ollama:m", "anthropic:m", "gemini:m",
])
def test_call_raises_when_asked(monkeypatch, model_id):
    """``raise_errors=True`` turns a failed call into a typed exception."""
    scripted_urlopen(monkeypatch, http_error(429, headers={"Retry-After": "7"}))

    with pytest.raises(LLMError) as caught:
        LLM(model_id, key="k", raise_errors=True).call(MESSAGES)

    assert caught.value.kind == "rate_limit"
    assert caught.value.status == 429
    assert caught.value.retryable is True
    assert caught.value.retry_after == 7.0


@pytest.mark.parametrize("outcome, kind", [
    (urllib.error.URLError("refused"), "network"),
    (socket.timeout("slow"), "timeout"),
    ({"error": {"message": "overloaded"}}, None),
    (b"<html>", None),
])
def test_call_raises_for_failures_without_a_status(monkeypatch, outcome, kind):
    """Network failures and unusable 200 responses raise too."""
    scripted_urlopen(monkeypatch, outcome)

    with pytest.raises(ChatError) as caught:
        LLM("openai:m", key="k", raise_errors=True).call(MESSAGES)

    assert caught.value.kind == kind


def test_null_error_field_is_not_a_failure(monkeypatch):
    """Some compatible servers send ``"error": null`` with a good reply."""
    scripted_urlopen(monkeypatch, dict(REPLY, error=None))

    assert LLM("openai:m", key="k", raise_errors=True).call(MESSAGES) == ["yo"]


def test_earlier_failure_is_not_raised_again(monkeypatch):
    """A success after a failure returns normally."""
    scripted_urlopen(monkeypatch, http_error(500), REPLY)
    llm = LLM("openai:m", key="k", raise_errors=True)

    with pytest.raises(ChatError):
        llm.call(MESSAGES)

    assert llm.call(MESSAGES) == ["yo"]


def test_raise_errors_may_come_from_default_params(monkeypatch):
    """The option is read after the merge and never reaches the wire."""
    bodies = scripted_urlopen(monkeypatch, http_error(400))
    llm = LLM("openai:m", key="k", default_params={"raise_errors": True})

    with pytest.raises(ChatError):
        llm.call(MESSAGES)

    assert "raise_errors" not in bodies[0]


@pytest.mark.parametrize("model_id, outcome", [
    ("openai:m", http_error(500)),
    ("openai:m", b'data: {"error": "died"}\n\n'),
    ("ollama:m", b'{"error": "died"}\n'),
    ("anthropic:m", http_error(500)),
])
def test_stream_raises_when_it_ends(monkeypatch, model_id, outcome):
    """A streamed failure raises where the stream would have stopped."""
    scripted_urlopen(monkeypatch, outcome)

    with pytest.raises(ChatError):
        list(LLM(model_id, key="k", raise_errors=True).call(MESSAGES, stream=True))


def test_failed_exchange_is_not_recorded(monkeypatch):
    """A raised failure leaves nothing behind to replay."""
    scripted_urlopen(monkeypatch, http_error(500), http_error(500))
    memory = MEMORY()
    llm = LLM("openai:m", key="k", raise_errors=True).record(memory)

    with pytest.raises(ChatError):
        llm.call(MESSAGES)
    with pytest.raises(ChatError):
        list(llm.call(MESSAGES, stream=True))

    assert memory.get_exchanges() == []


def test_cerebras_fallback_key_still_wins(monkeypatch):
    """A first key that fails does not raise if the second one works."""
    scripted_urlopen(monkeypatch, http_error(401, '{"error": "unauthorized"}'), REPLY)
    llm = CerebrasLLM("m", key="bad", fallback_keys=["good"], raise_errors=True)

    assert llm.call(MESSAGES) == ["yo"]


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}


def test_thought_keeps_its_schema_fallback(monkeypatch):
    """A rejected schema is retried as a prompt instruction, raising or not."""
    bodies = scripted_urlopen(
        monkeypatch,
        http_error(400, '{"error": "response_format json_schema is not supported"}'),
        {"choices": [{"message": {"content": '{"a": 1}'}}]},
    )
    llm = LLM("groq:m", key="k", raise_errors=True)
    memory = THOUGHT(name="t", llm=llm, prompt="go", output_schema=SCHEMA)(MEMORY())

    assert memory.get_var("t_result") == {"a": 1}
    assert "response_format" not in bodies[1]


@pytest.mark.parametrize("raise_errors", [False, True])
def test_thought_outcome_names_the_kind_only_when_opted_in(monkeypatch, raise_errors):
    """Failures are recorded the same way; the kind is extra information."""
    scripted_urlopen(monkeypatch, http_error(401))
    llm = LLM("openai:m", key="k", raise_errors=raise_errors)
    memory = THOUGHT(name="t", llm=llm, prompt="go", max_retries=1)(MEMORY())
    outcome = memory.get_var("t_outcome")

    assert outcome["ok"] is False
    assert outcome["error_class"] == "http"
    assert outcome.get("error_kind") == ("auth" if raise_errors else None)
    assert ("error_kind" in outcome) is raise_errors


def test_instances_are_callable(monkeypatch):
    """``llm(msgs)`` is ``llm.call(msgs)`` for every client class."""
    scripted_urlopen(monkeypatch, REPLY, REPLY)
    memory = MEMORY()
    live = LLM("openai:m", key="k").record(memory)

    assert live(MESSAGES) == ["yo"]
    assert GroqLLM("m", key="k")(MESSAGES) == ["yo"]
    assert ReplayLLM(memory)(MESSAGES) == ["yo"]


@pytest.mark.parametrize("live", [
    lambda: LLM("openai:m", key="k"),
    LLM("openai:m", key="k"),
    None,
])
def test_cassette_records_then_replays(monkeypatch, tmp_path, live):
    """A factory, an instance, and the short form all work both ways."""
    bodies = scripted_urlopen(monkeypatch, REPLY)
    path = tmp_path / "cassette.json"
    options = {"live": live}
    if live is None:
        options = {"model_id": "openai:m", "key": "k"}

    recorder = LLM.cassette(path, **options)
    assert recorder.call(MESSAGES) == ["yo"]
    player = LLM.cassette(path, **options)

    assert player.cassette_mode == "replay"
    assert player.call(MESSAGES) == ["yo"]
    assert len(bodies) == 1


def test_cassette_keeps_its_errors(tmp_path):
    """A missing cassette with nothing to record from still explains itself."""
    with pytest.raises(ValueError, match="no 'live' LLM or factory"):
        LLM.cassette(tmp_path / "missing.json")
    with pytest.raises(TypeError, match="'live' must be an LLM instance"):
        LLM.cassette(tmp_path / "missing.json", live="openai:m")
