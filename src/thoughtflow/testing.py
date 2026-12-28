"""
Test doubles for code built on ThoughtFlow.

Record and replay repeat a real conversation. ``ScriptedLLM`` is for what a live
model will not do on demand: a reply cut off at the output limit, a slow call, a
429 followed by success, or a tool call with broken arguments.

Not imported by ``import thoughtflow``; use ``thoughtflow.testing``.

Example:
    >>> from thoughtflow.testing import ScriptedLLM
    >>> llm = ScriptedLLM([{"content": "Done."}])
    >>> llm.chat([{"role": "user", "content": "go"}])["content"]
    'Done.'
    >>> llm.calls[0]["messages"]
    [{'role': 'user', 'content': 'go'}]
"""

from __future__ import annotations

import collections
import copy
import time

from thoughtflow.llm import LLM
from thoughtflow.llm_chat import (
    ChatError,
    build_message,
    is_retryable_status,
    message_to_events,
    parse_tool_calls,
)
from thoughtflow.llm_params import merge_call_params, split_call_params
from thoughtflow.llm_resilience import with_retries


class ScriptedLLM(LLM):
    """
    An ``LLM`` that answers ``chat()`` and ``call()`` from a script.

    Each entry is a dict with any of:

    - message fields: ``content``, ``reasoning``, ``tool_calls`` (each
      ``{"name", "arguments"}``, optionally ``id`` or ``raw_arguments``),
      ``finish_reason``, ``usage``, ``provider_state``
    - ``error``: ``{"status", "retryable", "kind", "message"}``, raised as
      ``ChatError`` (``retryable`` follows from the status when left out)
    - ``delay_s``: seconds to wait first

    Attributes:
        calls (list): One ``{"messages", "tools", "params"}`` per request.

    Example:
        >>> llm = ScriptedLLM([
        ...     {"error": {"status": 429}},
        ...     {"tool_calls": [{"name": "read", "arguments": {"path": "a.py"}}]},
        ...     {"content": "Done."},
        ... ], retry=1)
    """

    # AGENT uses native tool calls with this client
    supports_chat = True

    def __init__(self, script, model_id="scripted:model", **kwargs):
        """
        Args:
            script (list or callable): Entries served in order, or
                ``fn(messages, tools)`` returning the next entry.
            model_id (str): ``service:model`` to report; no request is sent.
            **kwargs: Any ``LLM`` option, such as ``retry`` or ``raise_errors``.
        """
        super().__init__(model_id, key="scripted", **kwargs)
        self._script = script if callable(script) else collections.deque(script)
        self._served = 0
        self.calls = []

    def chat(self, messages, tools=None, params=None, stream=False, cancel=None,
             on_event=None, cache=None):
        """Serve the next entry in the ``LLM.chat`` result shape."""
        messages = self._redacted(messages)
        merged = merge_call_params(self.default_params, params or {})
        self.last_params = dict(merged)
        _wire, _transport = split_call_params(merged)
        key = request = None
        if self._record_memory is not None:
            key, request = self._chat_signature(messages, tools, merged)

        def answer():
            """One scripted reply, noted like a live one."""
            entry = self._next_entry(messages, tools, merged)
            message = self._play(entry, cancel)
            self._note_chat_message(message)
            if key is not None:
                self._record_chat_message(key, request, message)
            return message

        def events():
            """The reply as stream events; errors surface while iterating."""
            yield from message_to_events(with_retries(self.retry, answer, cancel))

        if on_event is not None:
            return self._deliver_events(events(), on_event)
        if stream:
            return events()
        return with_retries(self.retry, answer, cancel)

    def _next_entry(self, messages, tools, params):
        """
        Note the request and take the entry that answers it.

        Raises:
            RuntimeError: A list script has no entries left.
        """
        self.calls.append(copy.deepcopy({"messages": messages, "tools": tools, "params": params}))
        if callable(self._script):
            return self._script(messages, tools)
        if not self._script:
            raise RuntimeError(
                "ScriptedLLM has no entry for request number {}; the script "
                "held {}.".format(len(self.calls), self._served))
        self._served += 1
        return self._script.popleft()

    def _play(self, entry, cancel):
        """Wait, fail, or build the message an entry describes."""
        delay = entry.get("delay_s")
        if cancel is not None and cancel.wait(delay or 0):
            return build_message(self.service, self.model, "", "", [], "aborted", None)
        if cancel is None and delay:
            time.sleep(delay)

        error = entry.get("error")
        if error is not None:
            status = error.get("status")
            retryable = error.get("retryable")
            if retryable is None:
                retryable = isinstance(status, int) and is_retryable_status(status)
            failure = ChatError(
                error.get("message") or "Scripted error (status {})".format(status),
                status=status, retryable=retryable, kind=error.get("kind"))
            self.last_error = str(failure)
            raise failure

        raw_calls = []
        for index, call in enumerate(entry.get("tool_calls") or []):
            raw_calls.append({
                "id": call.get("id") or "call_{}_{}".format(len(self.calls), index),
                "function": {
                    "name": call["name"],
                    # Raw text lets a script send arguments that are not JSON
                    "arguments": call.get("raw_arguments", call.get("arguments", {})),
                },
            })
        tool_calls = parse_tool_calls(raw_calls)
        finish_reason = entry.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
        return build_message(
            self.service, self.model, entry.get("content", ""), entry.get("reasoning", ""),
            tool_calls, finish_reason, entry.get("usage"),
            provider_state=entry.get("provider_state"))

    # ``call()`` keeps all of its own behavior; only the request is scripted
    def _dispatch_call(self, msg_list, params, transport):
        """Answer a ``call()``: ``[content]``, or ``[]`` with the failure noted."""
        entry = self._next_entry(msg_list, None, self.last_params)
        try:
            message = self._play(entry, None)
        except ChatError as exc:
            self._note_failure(
                str(exc), status=exc.status, retryable=exc.retryable, kind=exc.kind)
            return []
        self.last_error = None
        self.last_finish_reason = message["finish_reason"]
        self._take_usage(message["usage"])
        return [message["content"]]

    def _stream(self, msg_list, wire_params, transport, output_schema=None):
        """``call(stream=True)``: the content as one chunk."""
        choices = self._dispatch_call(msg_list, wire_params, transport)
        if choices:
            yield choices[0]
