"""
Combination checks for the opt-in agent options.

Each pair of options, and all of them together, runs against one script that
uses safe, mutating, failing, oversized, and approval-gated calls. Every
finished run must leave a valid transcript that survives save and load.
"""

from __future__ import annotations

import itertools
import json
import threading

from thoughtflow import AGENT, MEMORY, TOOL, tool_result
from thoughtflow.testing import ScriptedLLM
from tests.unit.loop_helpers import assert_valid_transcript


KNOWN_STATUSES = {
    "final",
    "suspended",
    "max_iterations",
    "budget_exhausted",
    "vetoed",
    "length",
    "content_filter",
    "cancelled",
    "error",
}


def user_memory():
    """Return a MEMORY with one user message."""
    memory = MEMORY()
    memory.add_msg("user", "go")
    return memory


def tools():
    """Tools used by the combination script."""
    def read():
        """A safe read."""
        return "read"

    def write():
        """A mutating write."""
        return "wrote"

    def boom():
        """A tool that fails."""
        return tool_result("nope", is_error=True)

    def big():
        """A result longer than the cap used in these runs."""
        return "x" * 80

    def pay():
        """An approval-gated tool."""
        return "paid"

    return [
        TOOL("read", "Read", {}, read, concurrent_safe=True),
        TOOL("write", "Write", {}, write, mutating=True),
        TOOL("boom", "Boom", {}, boom),
        TOOL("big", "Big", {}, big),
        TOOL("pay", "Pay", {}, pay),
    ]


def script():
    """One reply with every kind of call, then a final answer."""
    return [
        {"tool_calls": [
            {"id": "c1", "name": "read", "arguments": {}},
            {"id": "c2", "name": "write", "arguments": {}},
            {"id": "c3", "name": "boom", "arguments": {}},
            {"id": "c4", "name": "big", "arguments": {}},
            {"id": "c5", "name": "pay", "arguments": {}},
        ]},
        {"content": "done"},
    ]


OPTION_TABLE = {
    "params": {"params": {"temperature": 0}},
    "on_event": {"on_event": lambda event: None},
    "cancel": {"cancel": threading.Event()},
    "hooks": {"hooks": {
        "after_model": lambda message, memory: None,
        "before_first_mutation": lambda memory: None,
    }},
    "parallel": {"max_parallel_tools": 2},
    "cap": {"max_result_chars": 20},
    "budget": {"budget": {"warn_at": 0.9}},
}


def option_sets():
    """Every pair of options, plus the full set."""
    names = list(OPTION_TABLE)
    sets = []
    for left, right in itertools.combinations(names, 2):
        sets.append((left, right))
    sets.append(tuple(names))
    return sets


def build_agent(names):
    """Build an AGENT with the named options and an approval policy."""
    kwargs = {
        "llm": ScriptedLLM(script()),
        "tools": tools(),
        "name": "agent",
        "policy": {"pay": "approve"},
    }
    for name in names:
        kwargs.update(OPTION_TABLE[name])
    return AGENT(**kwargs)


def test_option_pairs_and_the_full_set_leave_a_valid_run():
    """Each pair, and all options together, can suspend, resume, and reload."""
    for names in option_sets():
        agent = build_agent(names)
        memory = agent(user_memory())
        status = memory.get_var("agent_status")
        assert status in KNOWN_STATUSES, names
        if status == "suspended":
            memory = agent(memory, decision={"approve": True})
            status = memory.get_var("agent_status")
        assert status in KNOWN_STATUSES, names
        assert_valid_transcript(memory)
        saved = memory.to_json()
        json.loads(saved)
        loaded = MEMORY.from_json(saved)
        assert [message["content"] for message in loaded.get_msgs()] == [
            message["content"] for message in memory.get_msgs()
        ]
