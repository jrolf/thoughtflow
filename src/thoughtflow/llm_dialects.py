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

NATIVE DIALECTS
---------------
``AnthropicDialect``, ``GeminiDialect``, and ``OpenAIResponsesDialect`` translate
between the OpenAI message shape and each provider's own:

```text
OpenAI shape              Anthropic Messages     Gemini generateContent    Responses
leading system messages   "system" blocks        "systemInstruction"       "instructions"
later system messages     user "[System note]"   user "[System note]"      "developer" item
assistant tool_calls      "tool_use" blocks      "functionCall" parts      "function_call" items
tool results              "tool_result" blocks   "functionResponse" parts  "function_call_output" items
```

All three sign their reasoning and want it back while a tool loop continues.
That is what ``provider_state`` carries. None of them ever sends a second
request on its own; retrying is ``LLM(retry=...)``.

Example:
    >>> llm = LLM("anthropic:claude-sonnet-4-5", key="sk-ant-...")
    >>> llm.chat([{"role": "user", "content": "hi"}])["content"]
"""

from __future__ import annotations

import base64
import json
import uuid

from thoughtflow.llm_cache import apply_cache_markers
from thoughtflow.llm_chat import (
    ChatError,
    build_chat_payload,
    build_message,
    chat_endpoint,
    feed_stream_chunk,
    finish_stream_state,
    new_stream_state,
    parse_tool_calls,
    read_chat_response,
)
from thoughtflow.llm_params import (
    THINKING_REQUEST_KEY,
    anthropic_thinking_fields,
    gemini_thinking_config,
    normalize_reasoning_params,
    reasoning_level,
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

    def prepare_wire(self, llm, wire):
        """
        Adjust the wire params once per call, before the first request.

        The default leaves them alone, so a custom dialect sees reasoning
        settings exactly as the caller wrote them.
        """

    def explain_error(self, error):
        """
        Add a hint to a failed request's ``ChatError``.

        Args:
            error (ChatError): The failure. Its status and body are kept.

        Returns:
            ChatError: ``error``, possibly with a longer message.
        """
        return error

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

    def prepare_wire(self, llm, wire):
        """Translate ``reasoning`` into the field this service reads."""
        normalize_reasoning_params(wire, llm.service)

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


# ---------------------------------------------------------------------------
# Shared translation helpers
# ---------------------------------------------------------------------------

_EPHEMERAL = {"type": "ephemeral"}


def _content_parts(content):
    """
    Split OpenAI message content into ``("text", str)`` and ``("image", url)`` pairs.

    Unknown part types are sent as their JSON text, so nothing is silently lost.

    Example:
        >>> _content_parts("hi")
        [('text', 'hi')]
    """
    if content is None:
        return []
    if not isinstance(content, list):
        return [("text", str(content))]
    parts = []
    for part in content:
        if not isinstance(part, dict):
            parts.append(("text", str(part)))
        elif part.get("type") == "text":
            parts.append(("text", str(part.get("text") or "")))
        elif part.get("type") == "image_url":
            image = part.get("image_url") or {}
            url = image.get("url") if isinstance(image, dict) else image
            if url:
                parts.append(("image", str(url)))
        else:
            parts.append(("text", json.dumps(part)))
    return parts


def _content_text(content):
    """Only the text of a message's content, joined with blank lines."""
    return "\n\n".join(
        value for kind, value in _content_parts(content) if kind == "text" and value.strip())


def _is_marked(message):
    """True when the message asks for a cache breakpoint."""
    if message.get("cache"):
        return True
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(part, dict) and part.get("cache_control") for part in content)


def _split_data_url(url):
    """
    ``(mime_type, base64_data)`` for a ``data:`` URL, else ``("", "")``.

    Example:
        >>> _split_data_url("data:image/png;base64,AAAA")
        ('image/png', 'AAAA')
    """
    if not url.startswith("data:") or "," not in url:
        return "", ""
    header, data = url[5:].split(",", 1)
    mime = header.split(";", 1)[0] or "image/png"
    if ";base64" not in header:
        data = base64.b64encode(data.encode("utf-8")).decode("ascii")
    return mime, data


def _tool_name(call):
    """A tool call's name, from the stored or the wire shape."""
    function = call.get("function") or {}
    return str(function.get("name") or call.get("name") or "")


def _tool_arguments(call):
    """A tool call's arguments as a dict, from the stored or the wire shape."""
    function = call.get("function") or {}
    raw = function.get("arguments", call.get("arguments", {}))
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw) if str(raw).strip() else {}
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _tool_declaration(tool):
    """``(name, description, json_schema)`` of one OpenAI-format tool."""
    function = tool.get("function") or tool
    schema = function.get("parameters") or {"type": "object", "properties": {}}
    return str(function.get("name") or ""), str(function.get("description") or ""), schema


def _state_data(message, name):
    """The ``provider_state`` data this dialect stored on a message, or None."""
    state = message.get("provider_state")
    if isinstance(state, dict) and state.get("dialect") == name:
        return state.get("data")
    return None


def _merge_turns(turns, key):
    """Join consecutive turns of one role; both providers require alternation."""
    merged = []
    for turn in turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1][key].extend(turn[key])
        else:
            merged.append(turn)
    return merged


def _base_url(transport, default):
    """The endpoint root, honoring a ``base_url`` override."""
    return str(transport.get("base_url") or default).rstrip("/")


def _with_extra_headers(headers, transport):
    """``headers`` plus the caller's ``extra_headers``."""
    headers.update(transport.get("extra_headers") or {})
    return headers


def _stop_list(wire):
    """``stop`` or ``stop_sequences`` as a list, or None."""
    stops = wire.get("stop_sequences") or wire.get("stop")
    if isinstance(stops, str):
        return [stops]
    return list(stops) if stops else None


def _take_thinking(wire, default_format):
    """
    Turn the caller's reasoning settings into a thinking request.

    A ``profile`` with a ``thinking_format`` has already left one in ``wire``;
    otherwise ``default_format`` applies, and only when a level was given.
    """
    level = reasoning_level(wire)
    wire.pop("reasoning", None)
    wire.pop("reasoning_effort", None)
    if level and level != "off":
        wire.setdefault(THINKING_REQUEST_KEY, {"format": default_format, "level": level})


def _with_thinking_hint(error, forms):
    """Name the ``profile`` setting when a model rejects the thinking form."""
    if error.status == 400 and "thinking" in str(error.body).lower():
        error.args = ('{} (set profile={{"thinking_format": ...}} to {} to match this model)'.format(
            error, forms),)
    return error


# ---------------------------------------------------------------------------
# Anthropic Messages
# ---------------------------------------------------------------------------

_ANTHROPIC_FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "content_filter",
}


class AnthropicDialect(ChatDialect):
    """
    ``chat()`` over the Anthropic Messages API (``POST /v1/messages``).

    Chosen automatically for the ``anthropic`` service. Thinking is requested
    only when a reasoning level is set, in adaptive form unless the client's
    ``profile`` says ``anthropic_budget``. Cache breakpoints are added only to
    messages marked ``cache=True`` (or with ``chat(..., cache="auto")``).

    Example:
        >>> llm = LLM("anthropic:claude-sonnet-4-5", key="sk-ant-...")
        >>> llm.chat(messages, tools=[tool.to_schema()])["tool_calls"]
    """

    name = "anthropic"

    def prepare_wire(self, llm, wire):
        """Adaptive thinking by default."""
        _take_thinking(wire, "anthropic_adaptive")

    def explain_error(self, error):
        """Point at the other thinking form."""
        return _with_thinking_hint(error, '"anthropic_adaptive" or "anthropic_budget"')

    def build_request(self, llm, messages, tools, wire, transport, stream):
        """One Messages API call."""
        thinking = wire.pop(THINKING_REQUEST_KEY, None)
        system, turns = self._translate(messages)
        max_tokens = wire.get("max_tokens") or wire.get("max_completion_tokens") or 8192
        payload = {"model": llm.model, "max_tokens": max_tokens, "messages": turns}

        fields = {}
        if thinking:
            fields = anthropic_thinking_fields(thinking, max_tokens)
            if fields["thinking"]["type"] == "adaptive":
                # Without this the thinking text is omitted from the reply
                fields["thinking"]["display"] = "summarized"
            elif self._loop_lacks_thinking(turns):
                # A budget request cannot continue a tool turn it did not sign
                fields = {}
        payload.update(fields)
        if not fields:
            # Anthropic rejects sampling settings while thinking
            for key in ("temperature", "top_p", "top_k"):
                if key in wire:
                    payload[key] = wire[key]

        stops = _stop_list(wire)
        if stops:
            payload["stop_sequences"] = stops
        # Settings already in Anthropic's own shape pass through
        for key in ("tool_choice", "metadata", "thinking", "output_config"):
            if isinstance(wire.get(key), dict):
                payload[key] = wire[key]

        if system:
            payload["system"] = system
        if tools:
            declared = []
            for tool in tools:
                name, description, schema = _tool_declaration(tool)
                entry = {"name": name, "description": description, "input_schema": schema}
                if tool.get("cache"):
                    entry["cache_control"] = dict(_EPHEMERAL)
                declared.append(entry)
            payload["tools"] = declared
        if stream:
            payload["stream"] = True

        headers = {
            "x-api-key": str(llm.api_key),
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        base = _base_url(transport, "https://api.anthropic.com")
        if base.endswith("/v1"):
            base = base[:-3]
        return base + "/v1/messages", _with_extra_headers(headers, transport), payload

    def _translate(self, messages):
        """``(system_blocks, turns)`` for the request body."""
        system = []
        turns = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                text = _content_text(message.get("content"))
                if not text.strip():
                    continue
                if turns:
                    role = "user"
                    blocks = [{"type": "text", "text": "[System note]\n" + text}]
                else:
                    blocks = [{"type": "text", "text": text}]
            elif role == "assistant":
                blocks = self._assistant_blocks(message)
            elif role == "tool":
                role = "user"
                blocks = [{
                    "type": "tool_result",
                    "tool_use_id": str(message.get("tool_call_id") or ""),
                    "content": _content_text(message.get("content")) or "(no output)",
                }]
            else:
                role = "user"
                blocks = self._user_blocks(message.get("content"))

            if not blocks:
                continue
            if _is_marked(message):
                blocks[-1] = dict(blocks[-1], cache_control=dict(_EPHEMERAL))
            if role == "system":
                system.extend(blocks)
            else:
                turns.append({"role": role, "content": blocks})

        turns = _merge_turns(turns, "content")
        if not turns or turns[0]["role"] != "user":
            turns.insert(0, {"role": "user", "content": [{"type": "text", "text": "(continue)"}]})
        return system, turns

    def _user_blocks(self, content):
        """Text and image blocks for a user message."""
        blocks = []
        for kind, value in _content_parts(content):
            if kind == "text":
                if value.strip():
                    blocks.append({"type": "text", "text": value})
                continue
            mime, data = _split_data_url(value)
            if data:
                source = {"type": "base64", "media_type": mime, "data": data}
            else:
                source = {"type": "url", "url": value}
            blocks.append({"type": "image", "source": source})
        return blocks or [{"type": "text", "text": "(empty)"}]

    def _assistant_blocks(self, message):
        """Signed thinking first, then text, then tool calls."""
        blocks = list(_state_data(message, self.name) or [])
        text = _content_text(message.get("content"))
        if text.strip():
            blocks.append({"type": "text", "text": text})
        for index, call in enumerate(message.get("tool_calls") or []):
            blocks.append({
                "type": "tool_use",
                "id": str(call.get("id") or "toolu_{}".format(index)),
                "name": _tool_name(call),
                "input": _tool_arguments(call),
            })
        return blocks

    @staticmethod
    def _loop_lacks_thinking(turns):
        """True when the newest assistant turn has ``tool_use`` but no thinking block."""
        for turn in reversed(turns):
            if turn["role"] != "assistant":
                continue
            kinds = {block.get("type") for block in turn["content"]}
            return "tool_use" in kinds and not kinds & {"thinking", "redacted_thinking"}
        return False

    def new_state(self):
        """Adds the content blocks by index and the usage counters."""
        return dict(new_stream_state(), blocks={}, usage={})

    def feed(self, state, chunk, whole):
        """One server-sent event, or a complete message body."""
        if whole:
            for index, block in enumerate(chunk.get("content") or []):
                state["blocks"][index] = dict(block)
                if block.get("type") == "tool_use":
                    state["blocks"][index]["json"] = json.dumps(block.get("input") or {})
            state["finish_reason"] = chunk.get("stop_reason")
            state["usage"] = dict(chunk.get("usage") or {})
            state["model"] = chunk.get("model")
            return []

        kind = chunk.get("type")
        if kind == "error":
            error = chunk.get("error") or {}
            raise ChatError(
                "Provider error: {}".format(str(error.get("message") or error)[:300]),
                retryable=error.get("type") in ("overloaded_error", "api_error", "rate_limit_error"))
        if kind == "message_start":
            message = chunk.get("message") or {}
            state["model"] = message.get("model")
            state["usage"].update(message.get("usage") or {})
        elif kind == "message_delta":
            stop_reason = (chunk.get("delta") or {}).get("stop_reason")
            if stop_reason:
                state["finish_reason"] = stop_reason
            state["usage"].update(chunk.get("usage") or {})
        elif kind == "content_block_start":
            index = chunk.get("index")
            block = dict(chunk.get("content_block") or {})
            state["blocks"][index] = block
            if block.get("type") == "tool_use":
                block["json"] = ""
                state["tool_calls"][index] = True
                return [self._tool_event(state, index, "")]
        elif kind == "content_block_delta":
            return self._feed_delta(state, chunk.get("index"), chunk.get("delta") or {})
        return []

    def _feed_delta(self, state, index, delta):
        """Grow one content block and report what was added."""
        block = state["blocks"].setdefault(index, {"type": "text", "text": ""})
        kind = delta.get("type")
        if kind == "text_delta":
            piece = delta.get("text", "")
            block["text"] = block.get("text", "") + piece
            state["content"].append(piece)
            return [{"type": "text_delta", "delta": piece}]
        if kind == "thinking_delta":
            piece = delta.get("thinking", "")
            block["thinking"] = block.get("thinking", "") + piece
            state["reasoning"].append(piece)
            return [{"type": "reasoning_delta", "delta": piece}]
        if kind == "signature_delta":
            block["signature"] = block.get("signature", "") + delta.get("signature", "")
        elif kind == "input_json_delta":
            piece = delta.get("partial_json", "")
            block["json"] = block.get("json", "") + piece
            return [self._tool_event(state, index, piece)]
        return []

    @staticmethod
    def _tool_event(state, block_index, piece):
        """A ``tool_call_delta`` numbered among the tool calls, not all blocks."""
        block = state["blocks"][block_index]
        return {
            "type": "tool_call_delta", "index": sorted(state["tool_calls"]).index(block_index),
            "id": block.get("id"), "name": block.get("name", ""), "arguments_delta": piece,
        }

    def finish(self, llm, state, aborted):
        """The message, with signed thinking kept when tools were called."""
        texts = []
        thoughts = []
        signed = []
        raw_calls = []
        for index in sorted(state["blocks"]):
            block = state["blocks"][index]
            kind = block.get("type")
            if kind == "text":
                texts.append(block.get("text", ""))
            elif kind == "thinking":
                thoughts.append(block.get("thinking", ""))
                signed.append({
                    "type": "thinking", "thinking": block.get("thinking", ""),
                    "signature": block.get("signature", ""),
                })
            elif kind == "redacted_thinking":
                signed.append({"type": "redacted_thinking", "data": block.get("data", "")})
            elif kind == "tool_use":
                raw_calls.append({
                    "id": block.get("id"),
                    "function": {"name": block.get("name", ""), "arguments": block.get("json") or "{}"},
                })
        tool_calls = parse_tool_calls(raw_calls)

        provider_state = None
        if signed and tool_calls and not aborted:
            provider_state = {"dialect": self.name, "data": signed}
        if aborted:
            finish = "aborted"
        else:
            finish = _ANTHROPIC_FINISH.get(state["finish_reason"], state["finish_reason"])
            if finish is None:
                finish = "tool_calls" if tool_calls else "stop"
        return build_message(
            llm.service, llm.model, "".join(texts), "".join(thoughts), tool_calls, finish,
            state["usage"] or None, state["model"], provider_state=provider_state)


# ---------------------------------------------------------------------------
# Gemini generateContent
# ---------------------------------------------------------------------------

# Google's documented placeholder for a call whose real signature is unknown,
# such as a turn written by another model.
_GEMINI_SKIP_SIGNATURE = "skip_thought_signature_validator"

_GEMINI_FINISH = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}


class GeminiDialect(ChatDialect):
    """
    ``chat()`` over the Gemini ``generateContent`` API.

    Chosen automatically for the ``gemini`` service. Tools are declared with
    ``parametersJsonSchema``, so a JSON Schema goes through unchanged. Thinking
    is requested only when a reasoning level is set: a token budget on Gemini
    2.x and a level on newer models, unless ``profile`` says otherwise.

    Example:
        >>> llm = LLM("gemini:gemini-2.5-flash", key="AIza...")
        >>> llm.chat([{"role": "user", "content": "hi"}])["content"]
    """

    name = "gemini"

    def prepare_wire(self, llm, wire):
        """Budget or level, by model family."""
        _take_thinking(wire, "gemini_budget" if llm.model.startswith("gemini-2") else "gemini_level")

    def explain_error(self, error):
        """Point at the other thinking form."""
        return _with_thinking_hint(error, '"gemini_level" or "gemini_budget"')

    def build_request(self, llm, messages, tools, wire, transport, stream):
        """One ``generateContent`` or ``streamGenerateContent`` call."""
        thinking = wire.pop(THINKING_REQUEST_KEY, None)
        system, contents = self._translate(messages)
        payload = {"contents": contents}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            declared = []
            for tool in tools:
                name, description, schema = _tool_declaration(tool)
                declared.append({
                    "name": name, "description": description, "parametersJsonSchema": schema})
            payload["tools"] = [{"functionDeclarations": declared}]

        generation = {}
        max_tokens = wire.get("max_tokens") or wire.get("max_completion_tokens")
        if max_tokens:
            generation["maxOutputTokens"] = max_tokens
        for source, target in (("temperature", "temperature"), ("top_p", "topP"), ("top_k", "topK")):
            if source in wire:
                generation[target] = wire[source]
        stops = _stop_list(wire)
        if stops:
            generation["stopSequences"] = stops
        if thinking:
            generation["thinkingConfig"] = dict(gemini_thinking_config(thinking), includeThoughts=True)
        if generation:
            payload["generationConfig"] = generation

        base = _base_url(transport, "https://generativelanguage.googleapis.com/v1beta")
        method = "streamGenerateContent?alt=sse" if stream else "generateContent"
        url = "{}/models/{}:{}".format(base, llm.model, method)
        headers = {"x-goog-api-key": str(llm.api_key), "Content-Type": "application/json"}
        return url, _with_extra_headers(headers, transport), payload

    def _translate(self, messages):
        """``(system_text, contents)`` for the request body."""
        system = []
        contents = []
        call_names = {}
        for message in messages:
            role = message.get("role")
            if role == "system":
                text = _content_text(message.get("content"))
                if not text.strip():
                    continue
                if contents:
                    contents.append({"role": "user", "parts": [{"text": "[System note]\n" + text}]})
                else:
                    system.append(text)
            elif role == "assistant":
                for call in message.get("tool_calls") or []:
                    call_names[str(call.get("id") or "")] = _tool_name(call)
                parts = self._model_parts(message)
                if parts:
                    contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                call_id = str(message.get("tool_call_id") or "")
                name = str(message.get("name") or call_names.get(call_id) or "tool")
                result = _content_text(message.get("content")) or "(no output)"
                response = {"name": name, "response": {"result": result}}
                contents.append({"role": "user", "parts": [{"functionResponse": response}]})
            else:
                contents.append({"role": "user", "parts": self._user_parts(message.get("content"))})

        contents = _merge_turns(contents, "parts")
        if not contents or contents[0]["role"] != "user":
            contents.insert(0, {"role": "user", "parts": [{"text": "(continue)"}]})
        return "\n\n".join(system), contents

    def _user_parts(self, content):
        """Text and inline image parts. A remote image URL is named, not fetched."""
        parts = []
        for kind, value in _content_parts(content):
            if kind == "text":
                if value.strip():
                    parts.append({"text": value})
                continue
            mime, data = _split_data_url(value)
            if data:
                parts.append({"inlineData": {"mimeType": mime, "data": data}})
            else:
                parts.append({"text": "[image: {}]".format(value)})
        return parts or [{"text": "(empty)"}]

    def _model_parts(self, message):
        """An assistant turn, with thought signatures back on their calls."""
        parts = []
        text = _content_text(message.get("content"))
        if text.strip():
            parts.append({"text": text})
        signatures = _state_data(message, self.name) or {}
        calls = []
        for call in message.get("tool_calls") or []:
            part = {"functionCall": {"name": _tool_name(call), "args": _tool_arguments(call)}}
            signature = signatures.get(call.get("id"))
            if signature:
                part["thoughtSignature"] = signature
            calls.append(part)
        if calls and not any("thoughtSignature" in part for part in calls):
            calls[0]["thoughtSignature"] = _GEMINI_SKIP_SIGNATURE
        return parts + calls

    def new_state(self):
        """Adds the usage block; calls are kept with their signatures."""
        return dict(new_stream_state(), usage={})

    def feed(self, state, chunk, whole):
        """One streamed chunk and a complete body have the same shape."""
        error = chunk.get("error")
        if error:
            raise ChatError(
                "Provider error: {}".format(str(error.get("message") or error)[:300]), retryable=True)
        if chunk.get("modelVersion"):
            state["model"] = chunk["modelVersion"]
        if chunk.get("usageMetadata"):
            state["usage"] = dict(chunk["usageMetadata"])
        candidates = chunk.get("candidates") or []
        if not candidates:
            return []

        events = []
        for part in (candidates[0].get("content") or {}).get("parts") or []:
            if "functionCall" in part:
                function = part["functionCall"] or {}
                index = len(state["tool_calls"])
                # Gemini often sends no id, and tool results are matched by id
                call_id = str(function.get("id") or "call_{}_{}".format(uuid.uuid4().hex[:8], index))
                arguments = json.dumps(function.get("args") or {})
                name = str(function.get("name") or "")
                state["tool_calls"][index] = {
                    "id": call_id, "name": name, "arguments": arguments,
                    "signature": part.get("thoughtSignature"),
                }
                events.append({
                    "type": "tool_call_delta", "index": index, "id": call_id,
                    "name": name, "arguments_delta": arguments,
                })
            elif part.get("text"):
                thought = part.get("thought")
                state["reasoning" if thought else "content"].append(part["text"])
                kind = "reasoning_delta" if thought else "text_delta"
                events.append({"type": kind, "delta": part["text"]})
        if candidates[0].get("finishReason"):
            state["finish_reason"] = candidates[0]["finishReason"]
        return events

    def finish(self, llm, state, aborted):
        """The message, with usage in the OpenAI shape."""
        raw_calls = []
        signatures = {}
        for index in sorted(state["tool_calls"]):
            call = state["tool_calls"][index]
            raw_calls.append({
                "id": call["id"],
                "function": {"name": call["name"], "arguments": call["arguments"]},
            })
            if call["signature"]:
                signatures[call["id"]] = call["signature"]
        tool_calls = parse_tool_calls(raw_calls)

        usage = state["usage"]
        raw_usage = None
        if usage:
            thoughts = usage.get("thoughtsTokenCount") or 0
            raw_usage = {
                "prompt_tokens": usage.get("promptTokenCount") or 0,
                "completion_tokens": (usage.get("candidatesTokenCount") or 0) + thoughts,
                "prompt_tokens_details": {"cached_tokens": usage.get("cachedContentTokenCount") or 0},
                "completion_tokens_details": {"reasoning_tokens": thoughts},
            }

        reason = state["finish_reason"]
        finish = _GEMINI_FINISH.get(reason, str(reason or "stop").lower())
        # A cut-off or filtered reply keeps saying so, even with calls in it
        if tool_calls and finish == "stop":
            finish = "tool_calls"
        provider_state = None
        if signatures and not aborted:
            provider_state = {"dialect": self.name, "data": signatures}
        return build_message(
            llm.service, llm.model, "".join(state["content"]), "".join(state["reasoning"]),
            tool_calls, "aborted" if aborted else finish, raw_usage, state["model"],
            provider_state=provider_state)


# ---------------------------------------------------------------------------
# OpenAI Responses
# ---------------------------------------------------------------------------


class OpenAIResponsesDialect(ChatDialect):
    """
    ``chat()`` over OpenAI's Responses API (``POST /v1/responses``).

    Chosen with ``LLM("openai:...", api="responses")``. Requests are stateless
    (``store: false``): the whole conversation is sent each time, and encrypted
    reasoning items travel in ``provider_state``.

    Example:
        >>> llm = LLM("openai:gpt-5", key="sk-...", api="responses")
        >>> llm.chat([{"role": "user", "content": "hi"}])["content"]
    """

    name = "responses"

    def prepare_wire(self, llm, wire):
        """``reasoning`` and ``reasoning_effort`` become one ``reasoning_effort``."""
        normalize_reasoning_params(wire, "openai")

    def build_request(self, llm, messages, tools, wire, transport, stream):
        """One Responses call."""
        instructions, items = self._translate(messages)
        payload = {"model": llm.model, "input": items, "store": False}
        if instructions:
            payload["instructions"] = instructions
        max_tokens = wire.get("max_completion_tokens") or wire.get("max_tokens")
        if max_tokens:
            payload["max_output_tokens"] = max_tokens
        effort = wire.get("reasoning_effort")
        if effort and effort != "off":
            payload["reasoning"] = {"effort": effort}
            if effort != "none":
                payload["reasoning"]["summary"] = "auto"
                payload["include"] = ["reasoning.encrypted_content"]
        for key in ("temperature", "top_p", "tool_choice", "prompt_cache_key"):
            if key in wire:
                payload[key] = wire[key]
        if tools:
            declared = []
            for tool in tools:
                name, description, schema = _tool_declaration(tool)
                declared.append({
                    "type": "function", "name": name,
                    "description": description, "parameters": schema,
                })
            payload["tools"] = declared
        if stream:
            payload["stream"] = True
        headers = {
            "Authorization": "Bearer {}".format(llm.api_key),
            "Content-Type": "application/json",
        }
        url = _base_url(transport, "https://api.openai.com/v1") + "/responses"
        return url, _with_extra_headers(headers, transport), payload

    def _translate(self, messages):
        """``(instructions, input_items)`` for the request body."""
        instructions = []
        items = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                text = _content_text(message.get("content"))
                if not text.strip():
                    continue
                if items:
                    items.append({"role": "developer", "content": text})
                else:
                    instructions.append(text)
            elif role == "assistant":
                # Reasoning items go directly before what they produced
                items.extend(_state_data(message, self.name) or [])
                text = _content_text(message.get("content"))
                if text.strip():
                    items.append({"role": "assistant", "content": text})
                for index, call in enumerate(message.get("tool_calls") or []):
                    items.append({
                        "type": "function_call",
                        "call_id": str(call.get("id") or "call_{}".format(index)),
                        "name": _tool_name(call),
                        "arguments": json.dumps(_tool_arguments(call)),
                    })
            elif role == "tool":
                items.append({
                    "type": "function_call_output",
                    "call_id": str(message.get("tool_call_id") or ""),
                    "output": _content_text(message.get("content")) or "(no output)",
                })
            else:
                items.append({"role": "user", "content": self._user_parts(message.get("content"))})
        return "\n\n".join(instructions), items

    def _user_parts(self, content):
        """``input_text`` and ``input_image`` parts."""
        parts = []
        for kind, value in _content_parts(content):
            if kind == "image":
                parts.append({"type": "input_image", "image_url": value})
            elif value.strip():
                parts.append({"type": "input_text", "text": value})
        return parts or [{"type": "input_text", "text": "(empty)"}]

    def new_state(self):
        """Adds the output items by index and the usage block."""
        return dict(new_stream_state(), items={}, usage={})

    def _absorb(self, state, response):
        """Model, usage, status, and any output items from a response object."""
        state["model"] = response.get("model") or state["model"]
        if response.get("usage"):
            state["usage"] = dict(response["usage"])
        if response.get("status") == "incomplete":
            why = (response.get("incomplete_details") or {}).get("reason")
            state["finish_reason"] = "length" if why == "max_output_tokens" else "content_filter"
        if not state["items"]:
            state["items"] = dict(enumerate(response.get("output") or []))

    def feed(self, state, chunk, whole):
        """One server-sent event, or a complete response object."""
        if whole:
            self._absorb(state, chunk)
            return []
        kind = chunk.get("type") or ""
        index = chunk.get("output_index")
        if kind in ("error", "response.failed"):
            error = chunk.get("error") or (chunk.get("response") or {}).get("error") or chunk
            code = str(error.get("code") or "")
            raise ChatError(
                "Provider error: {}".format(str(error.get("message") or error)[:300]),
                retryable=code in ("", "server_error", "rate_limit_exceeded") or "overloaded" in code)
        if kind == "response.created":
            state["model"] = (chunk.get("response") or {}).get("model")
        elif kind == "response.output_item.added":
            item = chunk.get("item") or {}
            state["items"].setdefault(index, dict(item))
            if item.get("type") == "function_call":
                state["tool_calls"][index] = True
                return [self._tool_event(state, index, "")]
        elif kind == "response.function_call_arguments.delta":
            state["tool_calls"][index] = True
            return [self._tool_event(state, index, chunk.get("delta", ""))]
        elif kind == "response.output_item.done":
            state["items"][index] = chunk.get("item") or {}
        elif kind == "response.output_text.delta":
            state["content"].append(chunk.get("delta", ""))
            return [{"type": "text_delta", "delta": chunk.get("delta", "")}]
        elif kind == "response.reasoning_summary_text.delta":
            state["reasoning"].append(chunk.get("delta", ""))
            return [{"type": "reasoning_delta", "delta": chunk.get("delta", "")}]
        elif kind in ("response.completed", "response.incomplete"):
            self._absorb(state, chunk.get("response") or {})
            state["finish_reason"] = state["finish_reason"] or "stop"
        return []

    @staticmethod
    def _tool_event(state, output_index, piece):
        """A ``tool_call_delta`` numbered among the function calls."""
        item = state["items"].get(output_index) or {}
        return {
            "type": "tool_call_delta", "index": sorted(state["tool_calls"]).index(output_index),
            "id": item.get("call_id"), "name": item.get("name", ""), "arguments_delta": piece,
        }

    def finish(self, llm, state, aborted):
        """The message, with reasoning items kept when tools were called."""
        texts = []
        thoughts = []
        reasoning_items = []
        raw_calls = []
        for index in sorted(state["items"]):
            item = state["items"][index]
            kind = item.get("type")
            if kind == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text":
                        texts.append(part.get("text", ""))
            elif kind == "reasoning":
                thoughts.extend(part.get("text", "") for part in item.get("summary") or [])
                if item.get("encrypted_content"):
                    reasoning_items.append({
                        "type": "reasoning", "id": item.get("id"),
                        "summary": item.get("summary") or [],
                        "encrypted_content": item["encrypted_content"],
                    })
            elif kind == "function_call":
                raw_calls.append({
                    "id": item.get("call_id"),
                    "function": {
                        "name": item.get("name", ""), "arguments": item.get("arguments") or "{}"},
                })
        tool_calls = parse_tool_calls(raw_calls)

        usage = state["usage"]
        raw_usage = None
        if usage:
            sent = usage.get("input_tokens_details") or {}
            made = usage.get("output_tokens_details") or {}
            raw_usage = {
                "prompt_tokens": usage.get("input_tokens") or 0,
                "completion_tokens": usage.get("output_tokens") or 0,
                "prompt_tokens_details": {"cached_tokens": sent.get("cached_tokens") or 0},
                "completion_tokens_details": {"reasoning_tokens": made.get("reasoning_tokens") or 0},
            }

        finish = state["finish_reason"]
        if aborted:
            finish = "aborted"
        elif finish not in ("length", "content_filter"):
            finish = "tool_calls" if tool_calls else "stop"
        provider_state = None
        if reasoning_items and tool_calls and not aborted:
            provider_state = {"dialect": self.name, "data": reasoning_items}
        # Finished items are authoritative; deltas cover a Stop before they close
        return build_message(
            llm.service, llm.model,
            "".join(texts) or "".join(state["content"]),
            "\n\n".join(thoughts).strip() or "".join(state["reasoning"]).strip(),
            tool_calls, finish, raw_usage, state["model"], provider_state=provider_state)
