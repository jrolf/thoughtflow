"""
Opt-in deadlines, stall watching, retries, parameter stripping, and on_event.

A local HTTP server plays the slow or failing provider, one scripted behavior
per request, with sub-second limits. What happens with none of these options
set is pinned in ``test_default_behavior.py``.
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from thoughtflow import LLM, MEMORY, ChatError, ReplayLLM
from thoughtflow.llm_resilience import parse_retry

MESSAGES = [{"role": "user", "content": "hi"}]
REPLY = {"choices": [{"message": {"content": "yo"}, "finish_reason": "stop"}]}


class Server:
    """
    Answer each POST with the next behavior in ``script``.

    A behavior is ``"ok"``, ``"sse"``, ``"trickle"``, ``"silent"``,
    ``"silent_stream"``, or a ``(status, headers, body)`` tuple. The last one
    repeats.
    """

    def __init__(self):
        """Start listening on a free local port."""
        self.script = ["ok"]
        self.bodies = []
        self.release = threading.Event()
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                provider.bodies.append(json.loads(self.rfile.read(length)))
                index = min(len(provider.bodies), len(provider.script)) - 1
                try:
                    provider.reply(self, provider.script[index])
                except OSError:
                    pass  # The client hung up, which several tests intend

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.base_url = "http://127.0.0.1:{}/v1".format(self.http.server_address[1])

    def reply(self, handler, behavior):
        """Carry out one scripted behavior."""
        if behavior == "silent":
            self.release.wait(5)
            return
        if isinstance(behavior, tuple):
            status, headers, body = behavior
            self.send(handler, status, headers, body.encode())
            return
        if behavior == "ok":
            self.send(handler, 200, {}, json.dumps(REPLY).encode())
            return

        handler.send_response(200)
        handler.end_headers()
        if behavior == "trickle":
            for _ in range(100):
                handler.wfile.write(b" ")
                handler.wfile.flush()
                if self.release.wait(0.05):
                    return
        chunk = {"choices": [{"delta": {"content": "part"}}]}
        handler.wfile.write("data: {}\n\n".format(json.dumps(chunk)).encode())
        handler.wfile.flush()
        if behavior == "silent_stream":
            self.release.wait(5)
            return
        done = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
        handler.wfile.write("data: {}\n\ndata: [DONE]\n\n".format(json.dumps(done)).encode())

    @staticmethod
    def send(handler, status, headers, data):
        """Send a complete response."""
        handler.send_response(status)
        for name, value in headers.items():
            handler.send_header(name, value)
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def stop(self):
        """Release any sleeping handler and shut down."""
        self.release.set()
        self.http.shutdown()
        self.http.server_close()


@pytest.fixture
def server():
    scripted = Server()
    yield scripted
    scripted.stop()


def client(server, **options):
    """An LLM pointed at the local server."""
    return LLM("openai:m", key="k", base_url=server.base_url, **options)


def failure(status, body='{"error": "nope"}', **headers):
    """A scripted HTTP failure."""
    return (status, {name.replace("_", "-"): value for name, value in headers.items()}, body)


def use_call(llm):
    return "".join(llm.call(MESSAGES))


def use_call_stream(llm):
    return "".join(llm.call(MESSAGES, stream=True))


def use_chat(llm):
    return llm.chat(MESSAGES)["content"]


def use_chat_stream(llm):
    events = list(llm.chat(MESSAGES, stream=True))
    return events[-1]["message"]["content"]


@pytest.mark.parametrize("use", [use_call, use_chat, use_call_stream, use_chat_stream])
def test_deadline_ends_a_response_that_never_finishes(server, use):
    server.script = ["silent"]
    started = time.monotonic()

    with pytest.raises(ChatError) as caught:
        use(client(server, deadline_s=0.3, raise_errors=True))

    assert caught.value.kind == "timeout"
    assert "Deadline" in str(caught.value)
    assert time.monotonic() - started < 2


@pytest.mark.parametrize("use", [use_call, use_chat])
def test_deadline_ends_a_trickling_body(server, use):
    server.script = ["trickle"]
    started = time.monotonic()

    with pytest.raises(ChatError, match="Deadline"):
        use(client(server, deadline_s=0.3, raise_errors=True))

    assert time.monotonic() - started < 2


def test_quiet_call_reports_the_deadline_in_last_error(server):
    server.script = ["silent"]
    llm = client(server, deadline_s=0.3)

    assert llm.call(MESSAGES) == []
    assert "Deadline" in llm.last_error


@pytest.mark.parametrize("use", [use_call, use_chat, use_call_stream, use_chat_stream])
def test_limits_leave_a_prompt_reply_alone(server, use):
    server.script = ["sse" if "stream" in use.__name__ else "ok"]

    text = use(client(server, deadline_s=5, stall_s=5, raise_errors=True))

    assert text in ("yo", "part")
    assert server.bodies[0]["messages"] == MESSAGES
    assert "deadline_s" not in server.bodies[0]


@pytest.mark.parametrize("behavior", ["silent", "silent_stream"])
def test_stall_ends_a_silent_chat_stream(server, behavior):
    server.script = [behavior]

    with pytest.raises(ChatError, match="stalled"):
        use_chat_stream(client(server, stall_s=0.3))


def test_stall_ends_a_silent_call_stream(server):
    server.script = ["silent_stream"]
    llm = client(server, stall_s=0.3)

    assert list(llm.call(MESSAGES, stream=True)) == ["part"]
    assert "stalled" in llm.last_error

    with pytest.raises(ChatError, match="stalled"):
        list(client(server, stall_s=0.3, raise_errors=True).call(MESSAGES, stream=True))


@pytest.mark.parametrize("chat", [False, True])
def test_a_slow_consumer_is_not_a_stall(server, chat):
    server.script = ["sse"]
    llm = client(server, stall_s=0.2, raise_errors=True)
    stream = llm.chat(MESSAGES, stream=True) if chat else llm.call(MESSAGES, stream=True)

    seen = []
    for item in stream:
        seen.append(item)
        time.sleep(0.4)

    assert seen


@pytest.mark.parametrize("use", [use_call, use_chat, use_call_stream, use_chat_stream])
def test_rate_limit_is_retried_after_the_requested_wait(server, use):
    server.script = [
        failure(429, Retry_After="0.2"),
        "sse" if "stream" in use.__name__ else "ok",
    ]
    llm = client(server, retry={"max": 1, "backoff_s": 0.01})
    started = time.monotonic()

    assert use(llm) in ("yo", "part")
    assert len(server.bodies) == 2
    assert time.monotonic() - started >= 0.2
    assert llm.last_error is None
    assert llm.usage["calls"] <= 1


@pytest.mark.parametrize("use", [use_call, use_call_stream])
def test_quiet_call_gives_up_with_its_usual_empty_result(server, use):
    server.script = [failure(500)]
    llm = client(server, retry={"max": 2, "backoff_s": 0.01})

    assert not use(llm)
    assert len(server.bodies) == 3
    assert "nope" in llm.last_error


@pytest.mark.parametrize("use", [use_call, use_chat, use_chat_stream])
def test_client_errors_are_not_retried(server, use):
    server.script = [failure(400)]

    with pytest.raises(ChatError):
        use(client(server, retry=3, raise_errors=True))

    assert len(server.bodies) == 1


@pytest.mark.parametrize("on_timeout, requests", [(False, 1), (True, 3)])
@pytest.mark.parametrize("use", [use_call, use_chat])
def test_timeouts_are_retried_only_on_request(server, use, on_timeout, requests):
    server.script = ["silent"]
    llm = client(
        server,
        request_timeout=0.2,
        raise_errors=True,
        retry={"max": 2, "backoff_s": 0.01, "on_timeout": on_timeout},
    )

    with pytest.raises(ChatError) as caught:
        use(llm)

    assert caught.value.kind == "timeout"
    assert len(server.bodies) == requests


def test_rate_limits_have_their_own_budget(server):
    server.script = [failure(429), failure(429), failure(500), "ok"]
    llm = client(server, retry={"max": 1, "rate_limit_max": 2, "backoff_s": 0.01})

    assert llm.call(MESSAGES) == ["yo"]
    assert len(server.bodies) == 4


@pytest.mark.parametrize("use", [use_call, use_chat])
def test_no_wait_starts_that_would_pass_the_deadline(server, use):
    server.script = [failure(500)]
    llm = client(server, deadline_s=1, raise_errors=True, retry={"max": 3, "backoff_s": 30})
    started = time.monotonic()

    with pytest.raises(ChatError) as caught:
        use(llm)

    assert caught.value.status == 500
    assert len(server.bodies) == 1
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("stream", [False, True])
def test_cancel_ends_a_backoff_wait(server, stream):
    server.script = [failure(429, Retry_After="30")]
    llm = client(server, retry=2)
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    started = time.monotonic()

    result = llm.chat(MESSAGES, stream=stream, cancel=cancel)
    message = list(result)[-1]["message"] if stream else result

    assert message["finish_reason"] == "aborted"
    assert time.monotonic() - started < 2


@pytest.mark.parametrize("use", [use_call, use_chat, use_call_stream, use_chat_stream])
def test_a_rejected_parameter_is_removed_once_and_remembered(server, use):
    ok = "sse" if "stream" in use.__name__ else "ok"
    server.script = [failure(400, '{"error": "Unsupported parameter: \'top_k\'"}'), ok]
    llm = client(server, on_rejected_param="strip_once", top_k=4, temperature=0)

    assert use(llm) in ("yo", "part")
    use(llm)

    assert "top_k" in server.bodies[0]
    assert ["top_k" in body for body in server.bodies[1:]] == [False, False]
    assert server.bodies[1]["temperature"] == 0


def test_required_parts_of_a_request_are_never_removed(server):
    server.script = [failure(400, '{"error": "model and messages are wrong"}')]
    llm = client(server, on_rejected_param="strip_once")

    assert llm.call(MESSAGES) == []
    assert len(server.bodies) == 1


def test_resilient_call_returns_its_own_empty_shape(monkeypatch):
    """Anthropic with a schema answers ``[""]`` on failure, retried or not."""
    attempts = []

    def opener(request, **kwargs):
        attempts.append(request)
        raise urllib.error.HTTPError(request.full_url, 500, "no", {}, io.BytesIO(b"{}"))

    monkeypatch.setattr("urllib.request.urlopen", opener)
    llm = LLM("anthropic:m", key="k", retry={"max": 1, "backoff_s": 0.01})

    assert llm.call(MESSAGES, output_schema={"type": "object"}) == [""]
    assert len(attempts) == 2


def test_options_merge_from_default_params():
    llm = LLM("openai:m", key="k", default_params={"retry": 2, "deadline_s": 3, "stall_s": 1})

    assert (llm.retry["max"], llm.deadline_s, llm.stall_s) == (2, 3, 1)
    assert llm.default_params == {}


@pytest.mark.parametrize("options", [
    {"retry": {"maximum": 1}},
    {"retry": -1},
    {"retry": True},
    {"deadline_s": 0},
    {"stall_s": "1"},
    {"on_rejected_param": "always"},
])
def test_bad_option_values_are_refused(options):
    with pytest.raises(ValueError):
        LLM("openai:m", key="k", **options)


def test_parse_retry_fills_in_the_policy():
    assert parse_retry(None) is None
    assert parse_retry(2)["rate_limit_max"] == 2
    assert parse_retry({"rate_limit_max": 4})["max"] == 0


def test_on_event_streams_and_returns_the_message(server):
    server.script = ["sse"]
    events = []

    message = client(server).chat(MESSAGES, on_event=events.append)

    assert server.bodies[0]["stream"] is True
    assert message["content"] == "part"
    assert [event["type"] for event in events] == ["text_delta", "done"]


def test_on_event_errors_propagate(server):
    server.script = ["silent_stream"]

    def explode(event):
        raise KeyError("boom")

    started = time.monotonic()
    with pytest.raises(KeyError):
        client(server).chat(MESSAGES, on_event=explode)

    assert time.monotonic() - started < 2


def test_on_event_works_in_replay(server):
    server.script = ["ok"]
    memory = MEMORY()
    client(server).record(memory).chat(MESSAGES)
    events = []

    message = ReplayLLM(memory).chat(MESSAGES, on_event=events.append)

    assert message["content"] == "yo"
    assert events[-1]["type"] == "done"
