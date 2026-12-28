"""
``thoughtflow.testing.ScriptedLLM`` and the ``base_url`` fix on ``EMBED``.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time

import pytest

from thoughtflow import AGENT, EMBED, MEMORY, TOOL, ChatError, ReplayLLM
from thoughtflow.testing import ScriptedLLM

HI = [{"role": "user", "content": "hi"}]
READ = {"tool_calls": [{"name": "read", "arguments": {"path": "a.py"}}]}


def test_entries_are_served_in_order_and_requests_are_kept():
    llm = ScriptedLLM([READ, {"content": "cut", "finish_reason": "length"}])

    first = llm.chat(HI, tools=[{"type": "function"}], params={"temperature": 0})
    second = llm.chat(HI)

    assert first["finish_reason"] == "tool_calls"
    assert first["tool_calls"][0]["arguments"] == {"path": "a.py"}
    assert (second["content"], second["finish_reason"]) == ("cut", "length")
    assert llm.calls[0] == {
        "messages": HI, "tools": [{"type": "function"}], "params": {"temperature": 0}}
    with pytest.raises(RuntimeError, match="no entry for request number 3"):
        llm.chat(HI)


def test_a_callable_script_sees_the_request():
    llm = ScriptedLLM(lambda messages, tools: {"content": messages[-1]["content"].upper()})

    assert llm.chat(HI)["content"] == "HI"
    assert llm.call(HI) == ["HI"]


def test_broken_arguments_are_reported():
    llm = ScriptedLLM([{"tool_calls": [{"name": "read", "raw_arguments": "{oops"}]}])

    call = llm.chat(HI)["tool_calls"][0]

    assert call["arguments"] == {}
    assert call["arguments_error"]


def test_streaming_and_on_event():
    llm = ScriptedLLM([{"content": "a"}, {"content": "b"}])
    seen = []

    events = list(llm.chat(HI, stream=True))
    message = llm.chat(HI, on_event=seen.append)

    assert [e["type"] for e in events] == ["text_delta", "done"]
    assert message["content"] == "b"
    assert [e["type"] for e in seen] == ["text_delta", "done"]


def test_errors_raise_and_retry_recovers():
    with pytest.raises(ChatError) as caught:
        ScriptedLLM([{"error": {"status": 429}}]).chat(HI)
    assert (caught.value.status, caught.value.retryable, caught.value.kind) == (429, True, "rate_limit")

    llm = ScriptedLLM([{"error": {"status": 503}}, {"content": "ok"}],
                      retry={"max": 1, "backoff_s": 0})
    assert llm.chat(HI)["content"] == "ok"
    assert len(llm.calls) == 2


def test_call_follows_the_llm_error_contract():
    llm = ScriptedLLM([{"error": {"status": 500}}])
    assert llm.call(HI) == []
    assert "500" in llm.last_error

    with pytest.raises(ChatError):
        ScriptedLLM([{"error": {"status": 500}}], raise_errors=True).call(HI)
    assert "".join(ScriptedLLM([{"content": "s"}]).call(HI, stream=True)) == "s"


def test_a_delay_can_be_cancelled():
    cancel = threading.Event()
    threading.Timer(0.05, cancel.set).start()
    started = time.monotonic()

    message = ScriptedLLM([{"delay_s": 30}]).chat(HI, cancel=cancel)

    assert message["finish_reason"] == "aborted"
    assert time.monotonic() - started < 5


def ping():
    """Return pong."""
    return "pong"


def test_agent_runs_against_it_and_the_run_replays():
    tool = TOOL(name="ping", fn=ping, description="ping",
                parameters={"type": "object", "properties": {}})
    llm = ScriptedLLM([{"tool_calls": [{"name": "ping"}]}, {"content": "done"}])
    recorded = MEMORY()
    llm.record(recorded)
    memory = MEMORY()
    memory.add_msg("user", "go")

    memory = AGENT(llm=llm, tools=[tool])(memory)

    assert memory.get_var("agent_result") == "done"
    assert llm.calls[1]["messages"][-1]["content"] == "pong"
    assert ReplayLLM(recorded).chat(llm.calls[0]["messages"], tools=llm.calls[0]["tools"])["tool_calls"]


def test_it_is_not_imported_with_the_package():
    code = "import sys, thoughtflow; print('thoughtflow.testing' in sys.modules)"

    assert subprocess.check_output([sys.executable, "-c", code]).strip() == b"False"


@pytest.mark.parametrize("service, public", [
    ("groq", "https://api.groq.com/openai/v1/embeddings"),
    ("openrouter", "https://openrouter.ai/api/v1/embeddings"),
])
def test_embed_honors_base_url(monkeypatch, service, public):
    urls = []

    def opener(request, **kwargs):
        urls.append(request.full_url)
        return io.BytesIO(json.dumps({"data": [{"index": 0, "embedding": [1.0]}]}).encode())

    monkeypatch.setattr("urllib.request.urlopen", opener)

    EMBED(service + ":m", key="k").call("x")
    EMBED(service + ":m", key="k", base_url="https://proxy.example/v1/").call("x")

    assert urls == [public, "https://proxy.example/v1/embeddings"]
