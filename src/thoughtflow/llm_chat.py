"""
Structured chat completions for ThoughtFlow's LLM (``LLM.chat``).

WHY THIS MODULE EXISTS
----------------------
``LLM.call`` returns a list of strings. That is the right shape for THOUGHT and
the other text primitives, but it throws away everything an agent loop needs:
native ``tool_calls``, the reasoning text kept apart from the answer, the
``finish_reason`` and the token usage. ``LLM.chat`` is the structured twin of
``call``: it takes OpenAI-format messages (including assistant ``tool_calls``
and ``tool`` results, passed through verbatim) and an optional ``tools`` list,
and returns the whole assistant message as one plain dict.

THE RESULT SHAPE (plain dict)
-----------------------------
    {
        "role": "assistant",
        "content": "the answer text, possibly empty",
        "reasoning": "reasoning text, kept separate from content",
        "tool_calls": [
            {"id": "call_1", "name": "read", "arguments": {"path": "a.py"},
             "raw_arguments": "{\\"path\\": \\"a.py\\"}", "arguments_error": None},
        ],
        "finish_reason": "stop" | "tool_calls" | "length" | "aborted" | ...,
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, ...} or None,
        "model": "model name echoed by the server",
    }

A tool call whose arguments are not valid JSON keeps ``arguments`` as ``{}``,
keeps the raw text in ``raw_arguments``, and sets ``arguments_error``. The
caller decides what to do (an agent loop turns it into an error tool result
the model can see and retry). It is never silently repaired here.

STREAMING
---------
``chat(..., stream=True)`` returns a generator of event dicts:

    {"type": "text_delta", "delta": "..."}
    {"type": "reasoning_delta", "delta": "..."}
    {"type": "tool_call_delta", "index": 0, "id": "call_1", "name": "read",
     "arguments_delta": "{\\"pa"}
    {"type": "done", "message": {... the result shape above ...}}

The last event is always ``done``. Errors raise ``ChatError`` from the
generator. Pass ``cancel=threading.Event()`` to abort from another thread: the
socket is shut down immediately (even while waiting for the first byte of a long
prompt-processing delay), and the stream ends with a ``done`` event whose
``finish_reason`` is ``"aborted"`` and whose message holds whatever arrived.

SCOPE
-----
Services that speak the OpenAI chat-completions dialect: ``openai`` (including
any ``base_url`` such as a local MLX server), ``openrouter``, ``ollama`` and ``groq``.
Anthropic, Gemini, and OpenAI's Responses API are translated to and from this
shape by ``thoughtflow.llm_dialects``. HTTP goes
through ``http.client`` (not ``urllib``) so a socket is in hand for abort; as a
consequence environment proxy variables are not honored.

Nothing here prints. Library code that writes to stdout breaks hosts that use
stdout as a protocol channel (RPC mode), so failures are exceptions, not prints.
"""

from __future__ import annotations

import http.client
import json
import math
import socket
import threading
import time
import urllib.parse

from thoughtflow.llm_params import normalize_usage

# Services whose request and response shapes this module understands.
CHAT_SERVICES = frozenset({"openai", "openrouter", "groq", "ollama"})

# HTTP statuses worth retrying: timeouts, conflicts, rate limits, and any server error.
RETRYABLE_STATUSES = frozenset({408, 409, 425, 429})


def error_kind(status, exc=None):
    """
    Name the kind of failure behind an HTTP status or a transport exception.

    Args:
        status (int, str or None): HTTP status, ``"aborted"``, or None.
        exc (Exception, optional): The transport exception, when there was no
            HTTP status.

    Returns:
        str or None: ``auth``, ``rate_limit``, ``timeout``, ``server``,
        ``bad_request``, ``aborted``, ``network``, or None when unknown.

    Example:
        >>> error_kind(429)
        'rate_limit'
        >>> error_kind(None, ConnectionRefusedError())
        'network'
    """
    if status == "aborted":
        return "aborted"
    if isinstance(status, int):
        if status in (401, 403):
            return "auth"
        if status == 429:
            return "rate_limit"
        if status == 408:
            return "timeout"
        if status >= 500:
            return "server"
        if status >= 400:
            return "bad_request"
        return None

    # urllib wraps the real cause, such as a socket timeout, in ``reason``
    cause = getattr(exc, "reason", None)
    if not isinstance(cause, BaseException):
        cause = exc
    if isinstance(cause, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(cause, (OSError, http.client.HTTPException)):
        return "network"
    return None


def is_retryable_status(status):
    """
    Report whether an HTTP status is worth trying again.

    Example:
        >>> is_retryable_status(503), is_retryable_status(400)
        (True, False)
    """
    return status in RETRYABLE_STATUSES or status >= 500


def parse_retry_after(value):
    """
    Read a numeric ``Retry-After`` header.

    Args:
        value (str or None): Header value. HTTP dates are not interpreted.

    Returns:
        float or None: Seconds to wait, when the header is a usable number.

    Example:
        >>> parse_retry_after("2"), parse_retry_after("soon")
        (2.0, None)
    """
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


class ChatError(Exception):
    """
    A failed chat request.

    Attributes:
        status (int or None): HTTP status when the failure was an HTTP error.
        body (str): Response body text (truncated), when there was one.
        retryable (bool): True for rate limits, server errors, and network
            failures; False for client errors such as a bad request.
        kind (str or None): What went wrong; see ``error_kind``.
        retry_after (float or None): Seconds the server asked us to wait.
    """

    def __init__(self, message, status=None, body="", retryable=False, kind=None, retry_after=None):
        """Initialize a ChatError; ``kind`` follows from ``status`` when not given."""
        super().__init__(message)
        self.status = status
        self.body = body
        self.retryable = retryable
        self.kind = kind or error_kind(status)
        self.retry_after = retry_after


# The same class under a name that does not suggest ``chat()`` only, since
# ``call()`` raises it too when ``LLM(raise_errors=True)``.
LLMError = ChatError


def chat_endpoint(service, api_key, transport):
    """
    Return ``(url, headers)`` for an OpenAI-compatible chat-completions call.

    Args:
        service (str): ``openai``, ``openrouter``, ``groq``, or ``ollama``.
        api_key (str): Bearer token (unused for local keyless ``ollama``).
        transport (dict): Transport params split out of the call params
            (``base_url`` for ``openai``, ``openrouter``, and ``groq``;
            ``extra_headers``, ``referer``, ``title``, ``ollama_url``).

    Raises:
        ValueError: For a service this module does not support.
    """
    transport = transport or {}
    headers = {
        "Authorization": "Bearer " + str(api_key),
        "Content-Type": "application/json",
    }
    if service == "openai":
        base_url = transport.get("base_url") or "https://api.openai.com/v1"
        url = base_url.rstrip("/") + "/chat/completions"
    elif service == "openrouter":
        base_url = transport.get("base_url") or "https://openrouter.ai/api/v1"
        url = base_url.rstrip("/") + "/chat/completions"
        headers["HTTP-Referer"] = transport.get("referer", "https://your-app.com")
        headers["X-Title"] = transport.get("title", "ThoughtFlow")
    elif service == "groq":
        base_url = transport.get("base_url") or "https://api.groq.com/openai/v1"
        url = base_url.rstrip("/") + "/chat/completions"
        headers["User-Agent"] = "Groq/Python 0.9.0"
    elif service == "ollama":
        base_url = transport.get("ollama_url") or "http://localhost:11434"
        url = base_url.rstrip("/") + "/v1/chat/completions"
        if api_key in ("", "API_KEY", None):
            headers.pop("Authorization", None)
    else:
        raise ValueError(
            "LLM.chat supports the openai, openrouter, groq and ollama services, "
            "not '{}'.".format(service)
        )
    extra_headers = transport.get("extra_headers")
    if extra_headers:
        headers.update(extra_headers)
    return url, headers


def build_chat_payload(model, messages, tools, wire_params, stream):
    """
    Build the JSON request body.

    Messages and tools go through verbatim. For streaming, ``stream_options``
    asks the server to append a final usage chunk, unless the caller already
    set it in ``wire_params``.
    """
    payload = {"model": model, "messages": messages}
    payload.update(wire_params)
    if tools:
        payload["tools"] = tools
    if stream:
        payload["stream"] = True
        payload.setdefault("stream_options", {"include_usage": True})
    return payload


def drop_private_keys(message):
    """
    Return ``message`` without keys that start with ``_``.

    A ready-made ``redact=`` hook for loops that keep bookkeeping on messages.

    Example:
        >>> drop_private_keys({"role": "user", "content": "hi", "_step": 3})
        {'role': 'user', 'content': 'hi'}
    """
    return {key: value for key, value in message.items() if not str(key).startswith("_")}


def shutdown_connection(connection):
    """
    Shut the socket down so a thread blocked in recv wakes up, then close.

    ``http.client`` sets ``connection.sock`` to None once a response is known to
    close the connection (every HTTP/1.0 style reply), but the response keeps
    reading from the same socket. ``open_chat_request`` therefore saves the socket
    as ``connection.tf_sock`` right after connecting, and that is what we shut down.
    """
    sock = getattr(connection, "tf_sock", None) or connection.sock
    try:
        if sock is not None:
            sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        connection.close()
    except OSError:
        pass


def new_watch(deadline_s, deadline, stall_s):
    """
    Describe the time limits on one request, or None when there are none.

    Args:
        deadline_s (float or None): The caller's budget, used in messages.
        deadline (float or None): ``time.monotonic`` value the call must not pass.
        stall_s (float or None): Longest silence allowed while streaming.

    Returns:
        dict or None: ``last`` is when the current wait on the server began
        (None while not waiting), and ``reason`` is set by the watcher.
    """
    if deadline is None and stall_s is None:
        return None
    return {
        "deadline_s": deadline_s, "deadline": deadline, "stall_s": stall_s,
        "last": None, "reason": None,
    }


def expiry_error(watch):
    """
    Return the ``ChatError`` for a limit that has been hit, else None.

    Args:
        watch (dict or None): From ``new_watch``.
    """
    if watch is None:
        return None
    reason = watch["reason"]
    if reason is None and watch["deadline"] is not None and time.monotonic() >= watch["deadline"]:
        reason = "deadline"
    if reason == "deadline":
        message = "Deadline of {} seconds exceeded".format(watch["deadline_s"])
    elif reason == "stall":
        message = "Stream stalled for {} seconds".format(watch["stall_s"])
    else:
        return None
    return ChatError(message, retryable=True, kind="timeout")


def watched_lines(response, watch):
    """
    Iterate response lines, timing only the waits on the server.

    The time a consumer spends between lines is not counted as a stall.
    """
    lines = iter(response)
    while True:
        watch["last"] = time.monotonic()
        try:
            line = next(lines)
        except StopIteration:
            return
        finally:
            watch["last"] = None
        yield line


def _watch_cancel(cancel, connection, finished, watch=None):
    """Background watcher: abort the connection on ``cancel`` or an expired limit."""
    while not finished.is_set():
        if cancel is None:
            finished.wait(0.05)
        elif cancel.wait(0.05):
            if not finished.is_set():
                shutdown_connection(connection)
            return
        if watch is None or finished.is_set():
            continue
        now = time.monotonic()
        last = watch["last"]
        if watch["deadline"] is not None and now >= watch["deadline"]:
            watch["reason"] = "deadline"
        elif watch["stall_s"] is not None and last is not None and now - last >= watch["stall_s"]:
            watch["reason"] = "stall"
        if watch["reason"]:
            shutdown_connection(connection)
            return


def open_chat_request(url, headers, body, timeout, cancel, watch=None):
    """
    Open the HTTP request and return ``(connection, response, finished)``.

    ``finished`` is an Event the caller sets when done with the response, which
    lets the watcher thread exit. The watcher exists only when ``cancel`` or
    ``watch`` (from ``new_watch``) is given. Raises ``ChatError`` for HTTP
    errors, network failures, and expired limits, and marks an abort (cancel
    set while connecting or waiting for headers) with a ``ChatError`` whose
    ``status`` is ``"aborted"``.
    """
    if watch is not None:
        if watch["deadline"] is not None:
            # Also bounds connecting, before the watcher has a socket to shut
            remaining = watch["deadline"] - time.monotonic()
            if remaining <= 0:
                raise expiry_error(watch)
            timeout = remaining if timeout is None else min(timeout, remaining)
        watch["last"] = time.monotonic()
    parts = urllib.parse.urlsplit(url)
    connection_class = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    connection = connection_class(parts.netloc, timeout=timeout)
    finished = threading.Event()
    path = parts.path + ("?" + parts.query if parts.query else "")
    try:
        connection.connect()
        connection.tf_sock = connection.sock
        if cancel is not None or watch is not None:
            watcher = threading.Thread(
                target=_watch_cancel, args=(cancel, connection, finished, watch), daemon=True)
            watcher.start()
        connection.request("POST", path, body, headers)
        response = connection.getresponse()
    except (OSError, http.client.HTTPException) as exc:
        finished.set()
        shutdown_connection(connection)
        if cancel is not None and cancel.is_set():
            raise ChatError("aborted", status="aborted")
        raise expiry_error(watch) or ChatError(
            "Network error: {}".format(exc), retryable=True, kind=error_kind(None, exc))
    if watch is not None:
        watch["last"] = None
        if watch["reason"]:
            finished.set()
            shutdown_connection(connection)
            raise expiry_error(watch)

    if response.status >= 400:
        body_text = response.read().decode("utf-8", errors="replace")[:2000]
        finished.set()
        shutdown_connection(connection)
        # A substitute connection class may offer no headers at all
        get_header = getattr(response, "getheader", None)
        retry_after = parse_retry_after(get_header("Retry-After")) if get_header else None
        raise ChatError(
            "HTTP {}: {}".format(response.status, body_text[:300]),
            status=response.status, body=body_text,
            retryable=is_retryable_status(response.status), retry_after=retry_after,
        )
    return connection, response, finished


def parse_tool_calls(raw_tool_calls):
    """
    Normalize provider ``tool_calls`` into the result shape.

    Args:
        raw_tool_calls (list): The ``tool_calls`` list of an OpenAI-format
            message: ``{"id", "type", "function": {"name", "arguments"}}``,
            where ``arguments`` is normally a JSON string.

    Returns:
        list[dict]: ``{"id", "name", "arguments", "raw_arguments", "arguments_error"}``.
    """
    calls = []
    for position, raw in enumerate(raw_tool_calls or []):
        function = raw.get("function") or {}
        raw_arguments = function.get("arguments", "")
        arguments = {}
        error = None
        if isinstance(raw_arguments, dict):
            arguments = raw_arguments
            raw_arguments = json.dumps(raw_arguments)
        elif str(raw_arguments).strip():
            try:
                parsed = json.loads(raw_arguments)
            except ValueError as exc:
                parsed = None
                error = "Arguments are not valid JSON: {}".format(exc)
            if parsed is not None and not isinstance(parsed, dict):
                error = "Arguments must be a JSON object, got {}".format(type(parsed).__name__)
            elif parsed is not None:
                arguments = parsed
        calls.append({
            "id": raw.get("id") or "call_{}".format(position),
            "name": function.get("name", ""),
            "arguments": arguments,
            "raw_arguments": raw_arguments,
            "arguments_error": error,
        })
    return calls


def normalize_chat_usage(service, model, raw_usage):
    """Normalize a raw usage block, keeping the provider-reported ``cost`` when present."""
    if not raw_usage:
        return None
    usage = normalize_usage({"usage": raw_usage}, service, model) or {}
    if raw_usage.get("cost") is not None:
        usage["cost"] = raw_usage["cost"]
    return usage


def drop_provider_state(messages):
    """
    Remove ``provider_state`` before messages go out through ``call()``.

    Only a chat dialect can use it, and providers refuse unknown message keys.

    Returns:
        list: ``messages`` itself when no message carries the key.
    """
    # Only lists are inspected, so a one-pass iterable is not consumed here
    if not isinstance(messages, list):
        return messages
    if not any(isinstance(m, dict) and "provider_state" in m for m in messages):
        return messages
    return [
        {k: v for k, v in m.items() if k != "provider_state"} if isinstance(m, dict) else m
        for m in messages
    ]


def build_message(service, model, content, reasoning, tool_calls, finish_reason, raw_usage, echoed_model=None,
                  provider_state=None):
    """
    Assemble the result-shape dict from its parts.

    ``provider_state`` is a ``{"dialect", "data"}`` dict a dialect wants back
    on the next turn; the key is present only when there is one.
    """
    message = {
        "role": "assistant",
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": normalize_chat_usage(service, model, raw_usage),
        "model": echoed_model or model,
    }
    if provider_state is not None:
        message["provider_state"] = provider_state
    return message


def message_reasoning(message):
    """Reasoning text from a provider message (``reasoning`` or ``reasoning_content``)."""
    return message.get("reasoning") or message.get("reasoning_content") or ""


def read_chat_response(service, model, response):
    """Parse a complete (non-streaming) response body into the result shape."""
    text = response.read().decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except ValueError:
        raise ChatError("Non-JSON response: {}".format(text[:200]), body=text[:2000])
    if isinstance(parsed, dict) and parsed.get("error"):
        raise ChatError("Provider error: {}".format(str(parsed["error"])[:300]), body=text[:2000], retryable=True)
    choices = parsed.get("choices") or []
    if not choices:
        raise ChatError("Response had no choices: {}".format(text[:200]), body=text[:2000])
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = str(content)
    return build_message(
        service, model, content, message_reasoning(message),
        parse_tool_calls(message.get("tool_calls")), choice.get("finish_reason"),
        parsed.get("usage"), parsed.get("model"),
    )


def new_stream_state():
    """Fresh accumulator for a streamed response (plain dict)."""
    return {
        "content": [], "reasoning": [], "tool_calls": {}, "finish_reason": None,
        "usage": None, "model": None,
    }


def feed_stream_chunk(state, chunk):
    """
    Fold one parsed SSE chunk into ``state`` and return the events it produced.

    Raises:
        ChatError: When the chunk carries a provider error (OpenRouter and
            others report mid-stream failures this way).
    """
    events = []
    if chunk.get("error"):
        raise ChatError("Provider error: {}".format(str(chunk["error"])[:300]), retryable=True)
    if chunk.get("model"):
        state["model"] = chunk["model"]
    if chunk.get("usage"):
        state["usage"] = chunk["usage"]
    for choice in chunk.get("choices") or []:
        delta = choice.get("delta") or {}
        text = delta.get("content")
        if text:
            state["content"].append(text)
            events.append({"type": "text_delta", "delta": text})
        thinking = delta.get("reasoning") or delta.get("reasoning_content")
        if thinking:
            state["reasoning"].append(thinking)
            events.append({"type": "reasoning_delta", "delta": thinking})
        for raw in delta.get("tool_calls") or []:
            index = raw.get("index", 0)
            slot = state["tool_calls"].setdefault(index, {"id": None, "name": "", "arguments": ""})
            function = raw.get("function") or {}
            if raw.get("id"):
                slot["id"] = raw["id"]
            if function.get("name"):
                slot["name"] += function["name"]
            piece = function.get("arguments") or ""
            slot["arguments"] += piece
            events.append({
                "type": "tool_call_delta", "index": index, "id": slot["id"],
                "name": slot["name"], "arguments_delta": piece,
            })
        if choice.get("finish_reason"):
            state["finish_reason"] = choice["finish_reason"]
    return events


def finish_stream_state(service, model, state, aborted=False):
    """Turn a stream accumulator into the result-shape message."""
    raw_calls = []
    for index in sorted(state["tool_calls"]):
        slot = state["tool_calls"][index]
        raw_calls.append({
            "id": slot["id"],
            "function": {"name": slot["name"], "arguments": slot["arguments"]},
        })
    finish_reason = "aborted" if aborted else state["finish_reason"]
    return build_message(
        service, model, "".join(state["content"]), "".join(state["reasoning"]),
        parse_tool_calls(raw_calls), finish_reason, state["usage"], state["model"],
    )


def iter_stream_chunks(response):
    """Yield parsed JSON chunks from an SSE response, stopping at ``[DONE]``."""
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        # Blank lines separate events; lines starting with ':' are SSE comments
        # (OpenRouter sends ': OPENROUTER PROCESSING' keep-alives).
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        if line == "[DONE]":
            return
        try:
            yield json.loads(line)
        except ValueError:
            continue


def message_to_events(message):
    """
    Replay a finished message as the events a live stream would have produced.

    Used by ReplayLLM so streaming consumers work unchanged against recordings.
    """
    events = []
    if message.get("reasoning"):
        events.append({"type": "reasoning_delta", "delta": message["reasoning"]})
    if message.get("content"):
        events.append({"type": "text_delta", "delta": message["content"]})
    for index, call in enumerate(message.get("tool_calls") or []):
        events.append({
            "type": "tool_call_delta", "index": index, "id": call["id"],
            "name": call["name"], "arguments_delta": call.get("raw_arguments", ""),
        })
    events.append({"type": "done", "message": message})
    return events
