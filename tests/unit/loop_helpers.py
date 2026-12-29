"""
Shared helpers for agent-loop tests.

``StrictChat`` stands in for a custom ``chat()`` client that only accepts the
keywords AGENT passes today. ``assert_valid_transcript`` checks the write-ahead
contract: every tool call is answered once, in request order, before the next
turn.
"""

from __future__ import annotations

import copy


class StrictChat:
    """
    Scripted ``chat()`` client that accepts only ``messages`` and ``tools``.

    Any extra keyword, including one whose value is ``None``, raises
    ``TypeError``. That is how these tests notice AGENT starting to pass
    options a custom client never declared.

    Args:
        steps (list): Message dicts returned in order. The last step repeats
            if the loop asks for more replies than the script holds.

    Example:
        >>> llm = StrictChat([{"content": "hi", "tool_calls": []}])
        >>> llm.chat([{"role": "user", "content": "go"}], tools=None)["content"]
        'hi'
    """

    def __init__(self, steps):
        """Store the script and an empty request log."""
        self.steps = list(steps)
        self.requests = []

    def chat(self, messages, tools=None):
        """
        Record the request and return the next scripted message.

        Args:
            messages (list): Messages AGENT built for this call.
            tools (list, optional): Tool schemas, or None.

        Returns:
            dict: A copy of the next scripted message.
        """
        self.requests.append({
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
        })
        index = min(len(self.requests), len(self.steps)) - 1
        return copy.deepcopy(self.steps[index])


def assert_valid_transcript(memory):
    """
    Assert that every assistant tool call has exactly one answer, in order.

    Walks stored messages. After an assistant message that carries
    ``tool_calls``, the following messages must be ``tool`` answers whose
    ``tool_call_id`` values match those calls in request order. A later
    ``user`` or ``assistant`` message may appear only after every call in
    that batch is answered.

    Do not call this while a run is suspended: the waiting call has no
    answer yet, and that is correct.

    Args:
        memory: MEMORY holding the run.

    Example:
        >>> assert_valid_transcript(memory)  # doctest: +SKIP
    """
    messages = memory.get_msgs()
    index = 0
    while index < len(messages):
        message = messages[index]
        calls = None
        if message.get("role") == "assistant":
            calls = message.get("tool_calls")
        if not calls:
            index += 1
            continue

        expected_ids = []
        for call in calls:
            expected_ids.append(call.get("id"))

        answered_ids = []
        index += 1
        while index < len(messages) and messages[index].get("role") == "tool":
            answered_ids.append(messages[index].get("tool_call_id"))
            index += 1

        assert answered_ids == expected_ids, (
            "tool answers {} do not match calls {}".format(answered_ids, expected_ids)
        )
        assert len(answered_ids) == len(set(answered_ids)), (
            "a tool call was answered more than once: {}".format(answered_ids)
        )
