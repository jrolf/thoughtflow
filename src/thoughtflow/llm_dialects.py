"""
How ``LLM.chat`` talks to one provider: the ``ChatDialect`` seam.

WHY THIS MODULE EXISTS
----------------------
Providers disagree about the URL, the headers, the request body, and the shape
of what comes back. Everything else about a chat request (timeouts, retries,
cancel, streaming, recording, usage) is the same for all of them. A dialect
holds only the part that differs, so ``LLM`` never branches on the provider
while a request is in flight.

A dialect keeps no state of its own. One instance can serve many threads;
whatever accumulates while a response arrives lives in the dict from
``new_state``.

PROVIDER STATE
--------------
Some providers must get back something they sent, such as signed thinking
blocks, on the next turn of a tool loop. A dialect puts it on the message as

    message["provider_state"] = {"dialect": "<name>", "data": ...}

with JSON-safe ``data``. MEMORY keeps it with the message, and a dialect reads
only state carrying its own name.

Example:
    >>> llm = LLM("myhost:my-model", key="k", dialect=MyDialect())
    >>> llm.chat([{"role": "user", "content": "hi"}])["content"]
"""

from __future__ import annotations

import json

from thoughtflow.llm_cache import apply_cache_markers
from thoughtflow.llm_chat import (
    ChatError,
    build_chat_payload,
    chat_endpoint,
    feed_stream_chunk,
    finish_stream_state,
    new_stream_state,
    read_chat_response,
)


class ChatDialect:
    """
    Base class for a provider's chat protocol.

    Subclasses set ``name`` and implement ``build_request``, ``feed``, and
    ``finish``. Pass an instance as ``LLM(dialect=...)``; it then works with
    any service name, and ``AGENT`` uses native tool calls with that client.

    Example:
        >>> class Echo(ChatDialect):
        ...     name = "echo"
        ...     def build_request(self, llm, messages, tools, wire, transport, stream):
        ...         return "http://localhost:8000/echo", {}, {"messages": messages}
    """

    name = ""

    def build_request(self, llm, messages, tools, wire, transport, stream):
        """
        Describe one HTTP POST.

        Args:
            llm (LLM): The client; ``model``, ``service``, ``api_key``.
            messages (list[dict]): OpenAI-format messages (do not mutate).
            tools (list[dict] or None): OpenAI function-calling declarations.
            wire (dict): Model params for the body; a copy, free to change.
            transport (dict): ``base_url``, ``extra_headers``, and the like.
            stream (bool): Whether the reply should stream as server-sent events.

        Returns:
            tuple: ``(url, headers, payload)`` with a JSON-serializable payload.
        """
        raise NotImplementedError

    def new_state(self):
        """
        A fresh accumulator for one response.

        It must keep the ``content``, ``reasoning``, ``tool_calls``, and
        ``finish_reason`` keys of the base dict; ``LLM`` reads them to tell an
        empty or cut-off stream from a finished one.
        """
        return new_stream_state()

    def feed(self, state, chunk, whole):
        """
        Fold one parsed JSON object into ``state``.

        Args:
            state (dict): From ``new_state``.
            chunk (dict): One server-sent event, or the complete response body.
            whole (bool): True when ``chunk`` is a non-streaming response body.

        Returns:
            list[dict]: Stream events (``text_delta``, ``reasoning_delta``,
            ``tool_call_delta``); ignored when ``whole``.

        Raises:
            ChatError: The chunk reports a provider error.
        """
        raise NotImplementedError

    def finish(self, llm, state, aborted):
        """Turn ``state`` into the message dict ``chat`` returns."""
        raise NotImplementedError

    def read_response(self, llm, response):
        """
        Parse a complete (non-streaming) response body into the message dict.

        Raises:
            ChatError: The body is not JSON or reports a provider error.
        """
        text = response.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text)
        except ValueError:
            raise ChatError("Non-JSON response: {}".format(text[:200]), body=text[:2000])
        if isinstance(parsed, dict) and parsed.get("error"):
            raise ChatError(
                "Provider error: {}".format(str(parsed["error"])[:300]),
                body=text[:2000], retryable=True)
        state = self.new_state()
        self.feed(state, parsed, True)
        return self.finish(llm, state, False)


class OpenAIDialect(ChatDialect):
    """
    The OpenAI chat-completions protocol, the default for ``CHAT_SERVICES``.

    A thin wrapper over the functions in ``thoughtflow.llm_chat``.
    """

    name = "openai"

    def build_request(self, llm, messages, tools, wire, transport, stream):
        """Endpoint and body for ``openai``, ``openrouter``, ``groq``, and ``ollama``."""
        url, headers = chat_endpoint(llm.service, llm.api_key, transport)
        outgoing = []
        changed = False
        for message in messages:
            if isinstance(message, dict) and (message.get("cache") or "provider_state" in message):
                # Another dialect's state means nothing here and may be refused
                message = {k: v for k, v in message.items() if k != "provider_state"}
                if message.get("cache"):
                    message = apply_cache_markers([message], llm.service)[0]
                changed = True
            outgoing.append(message)
        # An untouched transcript goes through as the caller's own object
        if not changed:
            outgoing = messages
        return url, headers, build_chat_payload(llm.model, outgoing, tools, wire, stream)

    def feed(self, state, chunk, whole):
        """One streamed chunk; complete bodies go through ``read_response``."""
        return feed_stream_chunk(state, chunk)

    def finish(self, llm, state, aborted):
        """The message assembled from a stream."""
        return finish_stream_state(llm.service, llm.model, state, aborted=aborted)

    def read_response(self, llm, response):
        """A complete chat-completions body."""
        return read_chat_response(llm.service, llm.model, response)
