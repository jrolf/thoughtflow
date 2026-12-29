"""
Tests for AGENT.post and delivery before the next model call.

With no posts, the transcript stays as it is today.
"""

from __future__ import annotations

import threading

from thoughtflow import AGENT, MEMORY, TOOL
from thoughtflow.testing import ScriptedLLM
from tests.unit.loop_helpers import assert_valid_transcript


def user_memory(text="go"):
    """Return a MEMORY with one user message."""
    memory = MEMORY()
    memory.add_msg("user", text)
    return memory


def test_posts_from_another_thread_arrive_before_the_next_call():
    """A post made during a model call is in the next request, in order."""
    agent = AGENT(llm=None, name="agent")

    def reply(messages, tools):
        """Post twice while the first call is in flight."""
        if len(agent.llm.calls) == 1:
            worker = threading.Thread(target=agent.post, args=("second",))
            agent.post("first")
            worker.start()
            worker.join()
            return {"tool_calls": [{"id": "c1", "name": "add", "arguments": {"a": 1, "b": 1}}]}
        return {"content": "done"}

    agent.llm = ScriptedLLM(reply)
    agent.tools = [TOOL(
        "add", "Add",
        {"a": {"type": "integer"}, "b": {"type": "integer"}},
        lambda a, b: a + b,
    )]
    agent._tool_map = {tool.name: tool for tool in agent.tools}
    memory = agent(user_memory())

    request = agent.llm.calls[1]["messages"]
    assert request[-1]["role"] == "user"
    assert request[-1]["content"] == "first\n\nsecond"
    assert request[-2]["role"] == "tool"
    emits = memory.get_emits("notices_delivered")
    assert emits[0]["payload"]["count"] == 2
    assert_valid_transcript(memory)


def test_notice_posts_are_internal_and_user_posts_are_not():
    """A post with no user source is marked internal."""
    agent = AGENT(llm=ScriptedLLM([{"content": "ok"}]), name="agent")
    agent.post("budget note", source="system")
    memory = agent(user_memory())
    posted = memory.get_msgs(include=["user"])[-1]
    assert posted["content"] == "budget note"
    assert posted["metadata"]["internal"] is True
    assert posted["metadata"]["inbox"] == ["system"]


def test_post_after_the_run_waits_for_the_next_run():
    """A post made after the run is delivered on the next run."""
    llm = ScriptedLLM([{"content": "one"}, {"content": "two"}])
    agent = AGENT(llm=llm, name="agent")
    memory = agent(user_memory())
    agent.post("later")
    memory = agent(memory)
    assert llm.calls[1]["messages"][-1]["content"] == "later"
    assert memory.get_var("agent_result") == "two"


def test_no_posts_writes_no_notice_event():
    """A plain run does not emit notices_delivered."""
    memory = AGENT(llm=ScriptedLLM([{"content": "ok"}]), name="agent")(user_memory())
    assert memory.get_emits("notices_delivered") == []
