# Agent

AGENT is the autonomous execution loop — the primitive that turns an LLM into an agent. It combines an LLM, a list of TOOLs, and a MEMORY, and runs the cycle: call the LLM, execute any tools it requests, feed the results back, repeat until the LLM produces a final answer.

---

## The Contract

Like every ThoughtFlow primitive, AGENT honors the universal contract:

```python
memory = agent(memory)
```

The agent reads the conversation from MEMORY, runs its loop, and returns the same MEMORY with the full interaction history appended. No hidden state, no separate session object.

---

## Basic Usage

```python
from thoughtflow import LLM, MEMORY, TOOL, AGENT

llm = LLM("openai:gpt-4o", key="sk-...")

weather_tool = TOOL(
    name="get_weather",
    description="Get the current weather for a city.",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": "City name"},
        },
        "required": ["city"],
    },
    fn=lambda city: {"city": city, "temp": 22, "units": "celsius"},
)

agent = AGENT(
    llm=llm,
    tools=[weather_tool],
    system_prompt="You are a helpful weather assistant.",
    max_iterations=5,
)

memory = MEMORY()
memory.add_msg("user", "What's the weather in Paris?")
memory = agent(memory)

print(memory.last_asst_msg(content_only=True))
```

The final response is added to memory as an `assistant` message and also stored in the variable `{name}_result` (here: `agent_result`).

---

## The Tool Loop: Native Write-Ahead vs Text Fallback

`AGENT` supports two execution protocols (`protocol="auto"` by default):

### 1. Native Write-Ahead Protocol (`openai`, `openrouter`, `groq`, `ollama`, or custom `.chat()` LLMs)

When the `LLM` supports `chat()`, `AGENT` (and the functional `tool_loop(memory, llm, tools, ...)` helper) runs a durable, governed write-ahead loop:

1. **Build OpenAI messages** via `memory.get_llm_msgs(format="openai", merge_augments=self.merge_augments)`.
2. **Call `llm.chat(messages, tools=...)`** to obtain native `tool_calls` with stable IDs and usage metrics.
3. **Write-ahead persist** — write the `assistant` message with its `tool_calls` to `MEMORY` *before* any tool executes, and fire `checkpoint(memory)` if configured.
4. **Govern & execute** — check `allow=[...]`, `on_tool_call`, `policy` (`"allow"`, `"deny"`, `"approve"`, `"approve_over"`, or `callable(name, args)`), and `budget` (`max_model_calls`, `max_tool_calls`, `max_tokens`). Every `tool_call_id` receives a `role="tool"` answer (even when vetoed, unknown, or budget-halted) and triggers `checkpoint(memory)`.
5. **Suspend & resume** — if a call requires approval, `AGENT` calls `memory.suspend(...)` and returns with `{name}_status == "suspended"`. Rehydrate the `MEMORY` later and call `agent(memory, decision={"approve": True})` to resume directly from the unanswered `tool_calls` without re-running completed tools.
6. **Finish reasons (opt-in)** — This native loop records the reason in `{name}_outcome["finish_reason"]` and by default does not act on it. Set `max_length_retries` to any integer, `0` included, to act on it: a `length` or `max_tokens` reply is then not treated as success, its tool calls are answered with an error and are not run, the partial text stays in `{name}_result`, and the model is asked again up to that many times. A `content_filter` reply stops with that status and keeps its tool calls on the transcript without running them. The text protocol does not read `finish_reason`.
7. **Outcome recording** — stores `{name}_status` (`"final"`, `"suspended"`, `"max_iterations"`, `"budget_exhausted"`, `"vetoed"`, `"length"`, `"content_filter"`, `"cancelled"`, or `"error"`) and `{name}_outcome` (`ok`, `model_calls`, `tool_calls`, `length_hits`, token counts, `vetoed`). A failed tool adds `tool_errors`. A budget stop adds `budget`.

### 2. Text-JSON Fallback Protocol (`anthropic`, `gemini`, or `call()`-only mocks)

When the `LLM` does not support `LLM.chat()`, `AGENT` automatically runs the text-JSON loop: calling `llm.call()`, parsing JSON tool-call blocks, and recording interactions under `action` and `result` roles (translated at the provider boundary via `PROVIDER_ROLE_MAP`).

---

## Streaming and cancel

```python
agent = AGENT(llm=llm, tools=tools, on_event=show)
```

`params={...}` is sent with every `llm.chat` call. `cancel=event` stops the next step and ends the run with status `cancelled`. A reply that already completed is kept. Clear the event before reusing the agent. An exception raised by `on_event` ends the run with status `error`. These options need native tool calls. `protocol="text"`, `ReactAgent`, and `PlanActAgent` raise `ValueError` if you pass them.

## Hooks

`AGENT(..., hooks={...})` is off until you pass it. Every hook receives `memory` last.

- `build_messages(memory)` replaces the default message list
- `before_model(messages, params, memory)` returns `None` or `(messages, params)`
- `after_model(message, memory)` observes the reply
- `before_tool(call, memory)` returns `None`, a replacement call, or `False` to skip. It runs again for the waiting call when a suspended run resumes.
- `after_tool(call, outcome, memory)` observes each answer written for one call
- `on_finish(text, memory)` returns `None` to accept, or a string to refuse and ask again. If this hook raises, the run ends as `error`.
- `on_stop(status, memory)` runs after the status is written

A hook that shapes or guards the run fails closed. A hook that only observes is logged if it raises, and the run continues. With `max_parallel_tools`, `before_tool` for a batch runs before any tool in that batch finishes, so a later hook in the same batch does not see an earlier result.

Closing thought when the loop ran out of room:

```python
def close_out(status, memory):
    if status in ("max_iterations", "budget_exhausted"):
        closing_thought(memory)
        memory.set_var("agent_result", memory.get_var("closing_result"))

agent = AGENT(llm=llm, tools=tools, hooks={"on_stop": close_out})
```

Tool choices as decide events:

```python
def log_choice(call, outcome, memory):
    memory.emit("decide", {"choice": call["name"], "alternatives": ["add"], "source": "model"})

agent = AGENT(llm=llm, tools=tools, hooks={"after_tool": log_choice})
```

## Time, cost, and warnings

`budget` also accepts `max_seconds` and `max_cost`. Both must be positive numbers. A stop still uses status `budget_exhausted`, and `{name}_outcome["budget"]` names the limit. `max_seconds` counts active run time and does not interrupt a call already in progress. Use `LLM(deadline_s=...)` or a tool `timeout_s` for that. `max_cost` needs a cost on the usage record. If a reply has no cost, the agent logs that once and names `LLM(prices=...)`.

`budget={"warn_at": 0.85}` adds one internal notice when any set limit is nearly used, and one notice before the last allowed model call. Without `warn_at`, no notice is added.

## Talking to a running agent

`agent.post(text)` queues a message. Before each model call, everything waiting is delivered as one user message. A post whose source is not `user` is marked internal. A post that arrives after the last model call waits for the next run. `PlanActAgent` does not deliver posts.

## Parallel tools

Two choices are required. The tool sets `concurrent_safe=True`, and the agent sets `max_parallel_tools=4`. Either one alone leaves the run serial. A concurrent-safe tool must not write to MEMORY. A tool that is recording stays serial.

`hooks={"before_first_mutation": snapshot}` runs once, before the first tool marked `mutating=True`.

## Capped tool results

`AGENT(..., max_result_chars=N)` shortens a tool result longer than N characters, unless that tool sets its own `max_result_chars`. The shown text keeps the head, a cut note, and the tail, so it can be longer than N. The full text stays in MEMORY. Without the option, results are unchanged.

## The on_tool_call Hook

Pass `on_tool_call` to observe or veto tool executions. It receives `(tool_name, arguments)` before each execution; returning `False` blocks the call.

```python
def guard(tool_name, arguments):
    print("Agent wants to call {} with {}".format(tool_name, arguments))
    return tool_name != "delete_database"

agent = AGENT(llm=llm, tools=tools, on_tool_call=guard)
```

This is the natural place for approval gates, logging, and rate limits.

---

## LLM_ROLES Filtering

MEMORY can hold many role types — reflections, logs, queries — but only conversation-relevant roles should reach the LLM. The class attribute `LLM_ROLES` defines the filter:

```python
class AGENT:
    LLM_ROLES = {'user', 'assistant', 'system', 'action', 'result'}
```

When the agent builds messages, anything outside this set is omitted. Subclass and override `LLM_ROLES` to forward additional roles.

---

## Methodology Subclasses

Three subclasses override parts of the loop to implement specific agentic methodologies. All keep the `memory = agent(memory)` contract.

### ReactAgent

Reason + Act. Instead of the function-calling API, the LLM is prompted to emit explicit `Thought:` / `Action:` / `Action Input:` steps, observations are fed back as messages, and the loop ends on `Final Answer:`. The full reasoning trace lands in memory.

```python
from thoughtflow import ReactAgent

agent = ReactAgent(llm=llm, tools=[search_tool, calculator_tool])
memory = MEMORY()
memory.add_msg("user", "What is 23 * 47?")
memory = agent(memory)
```

### ReflectAgent

Generate, critique, revise. After the base loop produces a response, the agent critiques it with a separate LLM call and revises until the critique approves or `max_revisions` (default 2) is exhausted. Useful when quality matters more than latency.

```python
from thoughtflow import ReflectAgent

agent = ReflectAgent(llm=llm, system_prompt="You are a careful writer.", max_revisions=2)
memory = MEMORY()
memory.add_msg("user", "Write a haiku about programming.")
memory = agent(memory)
```

### PlanActAgent

Plan, then execute. The LLM first generates a structured plan (a JSON list of steps, each naming a tool and its arguments), then the agent executes the steps in order. If a step fails structurally and `replan_on_failure` is `True` (the default), it regenerates and executes a revised plan up to `max_replans` (default `2`) times, records `{name}_status` and `{name}_outcome`, and finishes with an LLM-written summary.

```python
from thoughtflow import PlanActAgent

agent = PlanActAgent(llm=llm, tools=[search_tool, write_tool])
memory = MEMORY()
memory.add_msg("user", "Research Python frameworks and write a summary.")
memory = agent(memory)
```

---

## All of the options

The plain constructor stays first. This example turns the options on together. Each one can also be passed alone.

```python
# stop = threading.Event()
# agent = AGENT(
#     llm=llm,
#     tools=tools,
#     params={"temperature": 0},
#     on_event=show,
#     cancel=stop,
#     hooks={"on_finish": check_done},
#     budget={"max_seconds": 60, "max_cost": 1.0, "warn_at": 0.85},
#     max_parallel_tools=4,
#     max_result_chars=4000,
# )
```

## Design Philosophy

- **One contract**: `memory = agent(memory)`, same as every other primitive
- **Visible history**: every tool request and result is an event in memory
- **Bounded**: `max_iterations` makes runaway loops impossible
- **Hookable**: `on_tool_call` puts a human (or policy) in the loop

For the complete API reference, see [primitives/AGENT.md](https://github.com/jrolf/thoughtflow/blob/main/primitives/AGENT.md).
