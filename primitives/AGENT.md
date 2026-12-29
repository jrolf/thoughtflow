# AGENT

> The autonomous tool-use loop that makes an LLM into an agent.

## Philosophy

AGENT exists because an LLM alone cannot act. It can generate text, but it cannot search the web, run code, or query a database. The agentic loop bridges that gap: the LLM reasons about what to do, requests tool calls, and the framework executes them and feeds results back. This cycle continues until the LLM produces a final answer or a limit is reached.

AGENT is the base primitive for all agentic behavior in ThoughtFlow. It sits above LLM, TOOL, and MEMORY, orchestrating their interaction. The contract is simple: `memory = agent(memory)`. Whatever goes in comes out enriched with tool interactions and a final response. Subclasses (ReactAgent, ReflectAgent, PlanActAgent) override specific parts of the loop to implement different methodologies while inheriting the core execution and memory handling.

## How It Works

The core loop runs up to `max_iterations` times. Each iteration:

1. **Build messages** — System prompt plus conversation history from memory.
2. **Call the LLM** — With tool schemas in the params (OpenAI-compatible format).
3. **Parse tool calls** — The response may contain JSON with `tool_calls`, `tool_call`, or a single `name`/`arguments` structure.
4. **Inspect the finish reason (opt-in)** — The native `chat()` loop records it in `{name}_outcome["finish_reason"]` and by default does not act on it. Set `max_length_retries` to any integer, 0 included, to act on it: a `length` or `max_tokens` reply is then not treated as success, its tool calls are answered with an error and are not run, the partial text stays in `{name}_result`, and the model is asked again up to that many times. A `content_filter` reply stops with that status and also does not run its tool calls. The text protocol never reads it.
5. **If no tool calls** — Treat a normal response as final. Store it in memory as assistant message and in `{name}_result`. Exit.
6. **If tool calls exist** — Run `on_tool_call` hook (if set). If it returns False, skip that call. Otherwise execute each tool, add "action" and "result" messages to memory, and repeat from step 1.

Tool interactions are stored in memory using "action" (the tool request) and "result" (the tool output) roles so the LLM sees the full context on the next iteration.

## Inputs & Configuration

| Parameter | Description | Default |
|-----------|-------------|---------|
| llm | LLM instance for generation | Required |
| tools | List of TOOL instances | [] |
| system_prompt | System-level instructions | "You are a helpful assistant." |
| max_iterations | Max tool-use loop iterations | 10 |
| max_length_retries | Turns on finish-reason handling; extra attempts after a cut-off reply | None (off) |
| name | Identifier for logging and result storage | "agent" |
| on_tool_call | Callable(tool_name, arguments) called before each execution; return False to block | None |
| merge_augments | Fold augmenting memory events into user messages for LLM calls only | False |
| max_result_chars | Default cap on tool result text for tools that set none | None (off) |
| params | Dict passed to every `llm.chat` call | None (off) |
| on_event | Callback for stream events; setting it streams the call | None (off) |
| cancel | `threading.Event` that stops the next step. A reply that already completed is kept. | None (off) |
| hooks | Dict of loop hooks. See the hooks section below. | None (off) |
| max_parallel_tools | Run tools marked `concurrent_safe` together, up to this many at a time | None (off) |

## Native tool calls, governance, and resume

When the llm has `chat()` (`protocol="auto"` or `"native"`), AGENT uses native tool calls and follows a write-ahead contract: the assistant message with its `tool_calls` is written to MEMORY before any tool runs, a `checkpoint(memory)` hook fires after it and after every tool result, every `tool_call_id` is answered (including vetoed, unknown, and budget-skipped calls, which strict providers require), and pending work is derived from the transcript, so a crashed run continues without re-running answered calls. LLMs that only have `call()` keep the original text-JSON loop.

Governance options (native protocol only): `allow=[names]`; `policy={"refund": {"mode": "approve_over", "field": "amount", "limit": 100}}` with modes `allow`, `deny` (add `"halt": True` to end the run), `approve`, and `approve_over`, or a callable `policy(name, arguments)`; `budget={"max_model_calls", "max_tool_calls", "max_tokens", "max_seconds", "max_cost", "warn_at"}`. A call that needs approval suspends the run (`memory.suspend`, `{name}_status == "suspended"`). Rehydrate the MEMORY later and call `agent(memory, decision={"approve": True})` (or a list or dict of call ids) to resume; repeating the decision never double-executes a tool.

`{name}_status` ends as `final`, `suspended`, `max_iterations`, `budget_exhausted`, `vetoed`, `length`, `content_filter`, `cancelled`, or `error`, and `{name}_outcome` carries counters (`model_calls`, `tool_calls`, `length_hits`, token usage, `vetoed`). A failed tool adds `tool_errors`. A budget stop adds `budget`, naming the limit. `tool_loop(memory, llm, tools, policy=..., budget=..., allow=..., checkpoint=..., decision=...)` is a one-call helper over the same code. Extra AGENT options can be passed through `tool_loop`.

## Hooks

`AGENT(..., hooks={...})` is off until you pass it. Every hook receives `memory` last.

- `build_messages(memory)` replaces the default message list
- `before_model(messages, params, memory)` returns `None` or `(messages, params)`
- `after_model(message, memory)` observes the reply
- `before_tool(call, memory)` returns `None`, a replacement call, or `False` to skip
- `after_tool(call, outcome, memory)` observes each answer written for one call
- `on_finish(text, memory)` returns `None` to accept, or a string to refuse and ask again. If this hook raises, the run ends as `error`.
- `on_stop(status, memory)` runs after the status is written
- `before_first_mutation(memory)` runs once before the first tool marked `mutating=True`

A hook that shapes or guards the run fails closed. A hook that only observes is logged if it raises, and the run continues. With `max_parallel_tools`, `before_tool` for a batch runs before any tool in that batch finishes.

## Posts, time, and parallel tools

`agent.post(text)` queues a message. Before each model call, waiting posts are delivered as one user message. `budget` may also set `max_seconds` and `max_cost`. Both must be positive numbers. `max_parallel_tools` runs concurrent-safe tools together only when the tool also sets `concurrent_safe=True`.

## Usage

```python
from thoughtflow import LLM, MEMORY, TOOL, AGENT

llm = LLM("openai:gpt-4o", key="sk-...")
tools = [TOOL("search", "Search the web", {"query": {"type": "string"}}, search_fn)]
agent = AGENT(llm=llm, tools=tools, system_prompt="You are helpful.")

memory = MEMORY()
memory.add_msg("user", "What is the weather in Paris?")
memory = agent(memory)
print(memory.get_var("agent_result"))
```

With an approval hook:

```python
def approve_tool(tool_name, arguments):
    return tool_name != "delete_file"

agent = AGENT(llm=llm, tools=tools, on_tool_call=approve_tool)
memory = agent(memory)
```

## Relationship to Other Primitives

- **LLM** — AGENT calls the LLM each iteration. The LLM never sees AGENT directly; it receives messages and params.
- **TOOL** — AGENT holds a list of TOOLs, converts them to schemas for the LLM, and executes them when the LLM requests.
- **MEMORY** — AGENT reads and writes memory. It builds messages from memory, adds tool interactions, and stores the final result.
- **ReactAgent, ReflectAgent, PlanActAgent** — Subclasses of AGENT. They override prompt building, response parsing, or add post-loop logic.

## Considerations for Future Development

- Structured output for tool-call parsing on the text protocol.
- A tool or a policy question that pauses the run, beyond approval.
