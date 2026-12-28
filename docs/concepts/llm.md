# LLM

LLM is the single interface to every language model provider. One class, one `call()` method, zero dependencies — every provider is reached through Python's standard library.

There is nothing to install or configure per provider. The provider is part of the model string.

---

## The service:model Format

An LLM is identified by a single string: `"service:model"`.

```python
from thoughtflow import LLM

llm = LLM("openai:gpt-4o", key="sk-...")

response = llm.call([
    {"role": "user", "content": "Hello!"}
])
print(response[0])
```

`call()` always returns a `list[str]` — one string per choice. Most of the time you want `response[0]`.

### Supported Providers

| Service | Example |
|---------|---------|
| `openai` | `LLM("openai:gpt-4o", key=...)` |
| `anthropic` | `LLM("anthropic:claude-3-5-sonnet-20241022", key=...)` |
| `groq` | `LLM("groq:llama-3.1-70b-versatile", key=...)` |
| `gemini` | `LLM("gemini:gemini-1.5-pro", key=...)` |
| `openrouter` | `LLM("openrouter:meta-llama/llama-3.1-70b-instruct", key=...)` |
| `ollama` | `LLM("ollama:llama3.2")` — local, no key needed |

### Native convenience classes (optional)

Production harnesses may prefer thin subclasses with safe defaults. All inherit the same param and caching pipeline as `LLM`:

```python
from thoughtflow import GroqLLM, CerebrasLLM, OpenRouterLLM

groq = GroqLLM("qwen/qwen3-32b", key=...)       # reasoning_format=hidden for Qwen
cerebras = CerebrasLLM("gpt-oss-120b", key=...)  # Cloudflare-safe User-Agent
router = OpenRouterLLM("anthropic/claude-3.5-sonnet", key=...)  # Referer + Title headers
```

Switching providers is a one-line change. Everything built on top of the LLM — THOUGHT, AGENT, WORKFLOW — stays the same.

---

## Parameters and Defaults

Constructor kwargs become defaults applied to every call. Per-call `params` override them. The merged result is always available on `last_params`. You can also pass those defaults as `default_params={...}`; an explicit keyword wins when both name the same setting. `timeout`, `api_key`, `max_retries`, and `retries` emit a `UserWarning` at construction, because they are not LLM options. Use `request_timeout`, `key`, and `retry`. `api_key` is discarded after the warning so it never reaches a request body; the others are kept as ordinary defaults.

### Param buckets

| Bucket | Examples | Sent on wire? | In replay key? |
|--------|----------|---------------|----------------|
| **Model** | `temperature`, `max_tokens`, `reasoning_effort`, `prompt_cache_key` | Yes | Yes |
| **Transport** | `base_url` (`openai`, `openrouter`, `groq`), `extra_headers`, `referer`, `title`, `ollama_url`, `account_id` | No (headers/URL only) | No |
| **Reserved** | `request_timeout`, `on_usage`, `record`, `allow_reasoning_fallback` | No | No |

```python
llm = LLM(
    "openai:gpt-4o",
    key="sk-...",
    temperature=0.7,
    max_tokens=1024,
    request_timeout=90,  # default is 120s; pass None for blocking
)

response = llm.call(messages)
response = llm.call(messages, params={"temperature": 0.1})  # override one knob
```

### Param spectrum

| Family | Keys | Notes |
|--------|------|-------|
| Sampling | `temperature`, `top_p`, `frequency_penalty`, `presence_penalty`, `seed` | May be ignored when reasoning mode is active on some models |
| Budget | `max_tokens` | Mapped to `generationConfig` on Gemini |
| Reasoning | `reasoning_effort`, `reasoning_format` | Pass-through on OpenAI-compatible hosts; use `GroqLLM` for Qwen. On `ollama`, `call()` sends `reasoning_effort` as `think` (`low`, `medium`, `high`, `max`, or `none` to disable); models that cannot think may reject it |
| Cache namespace | `prompt_cache_key` | OpenAI-compatible optional wire param |

OpenAI-compatible services (`openai`, `groq`, `openrouter`, `OpenAICompatibleLLM`, `CerebrasLLM`) pass unknown kwargs through to the API body — tier dicts keep working without ThoughtFlow enumerating every knob.

---

## Prompt caching

Modern agentic loops resend the same system prompt every turn. Provider prompt caching cuts latency and cost. Mark stable prefixes explicitly:

```python
from thoughtflow import LLM, cached_system

SYSTEM = cached_system("You are a planner. ... thousand tokens ...")

llm = LLM("anthropic:claude-3-5-sonnet", key=..., temperature=0)
llm.call([SYSTEM, {"role": "user", "content": user_turn}])

# Inspect cache hits on the instance after each call
print(llm.last_usage.get("cache_read_input_tokens"))
```

| Mechanism | What it caches |
|-----------|----------------|
| **Provider prompt cache** | Input token prefixes at the API (live production) |
| **LLM.record / replay** | Full request→response exchanges in MEMORY (tests, CI) |

Cache markers (`cache=True`) are stripped from replay exchange keys — recordings stay stable whether or not caching was enabled during record. Model params like `temperature` still affect replay keys.

`chat()` honors marked messages too, and `chat(..., cache="auto")` marks the system prompt, tools, and newest message on services with explicit markers (Anthropic); elsewhere it changes nothing. `apply_cache_markers(messages, service)` is exported for hand-built requests.

Anthropic: `cache=True` becomes `cache_control: {type: ephemeral}` on content blocks. OpenAI-compatible: automatic prefix caching on supported models; optional `prompt_cache_key` in params.

---

## Per-model profiles (opt-in)

Models disagree about field names and about how to ask for reasoning. A `profile` states those facts once, on the client. Without one, requests are what they always were.

```python
llm = LLM(
    "openrouter:qwen/qwen3-32b",
    key=...,
    profile={"thinking_format": "chat_template", "thinking_level_map": {"max": "high"}},
    reasoning_effort="high",
)
```

| Key | Meaning |
|-----|---------|
| `max_tokens_field` | Name to send `max_tokens` under, such as `max_completion_tokens` (OpenAI-style services only) |
| `thinking_format` | How this model is asked to think (table below) |
| `thinking_key` | Field name for the `chat_template` (default `enable_thinking`) and `effort` (default `reasoning_effort`) forms |
| `thinking_level_map` | Translate your level to one the provider accepts, such as `{"xhigh": "high"}` |
| `sampling` | Sampling defaults for this model; used only for settings you did not pass |
| `context_window`, `max_output_tokens` | Informational; kept on `llm.profile` for your own code |

Unknown keys raise `ValueError`. The level comes from `reasoning_effort` or `reasoning`, on one scale: `off` (or `none`), `minimal`, `low`, `medium`, `high`, `xhigh`, `max`. Nothing about thinking is sent unless you set a level.

| `thinking_format` | Sends |
|-------------------|-------|
| `effort` | `reasoning_effort: <level>`; nothing for `off` |
| `chat_template` | `chat_template_kwargs: {"enable_thinking": true or false}` |
| `anthropic_adaptive` | `thinking: {type: adaptive}` and `output_config.effort` |
| `anthropic_budget` | `thinking: {type: enabled, budget_tokens}` |
| `gemini_level` | `thinkingConfig.thinkingLevel` |
| `gemini_budget` | `thinkingConfig.thinkingBudget` |

Without a `thinking_format`, `call()` keeps dropping reasoning settings on Anthropic and Gemini. With an Anthropic form, sampling settings are left out, `max_tokens` defaults to 8192 (thinking counts against it), a budget needs `max_tokens` above 1024, and the returned choices hold only the answer text.

---

## Redaction before sending (opt-in)

`redact` is a function that takes one message dict and returns what should be sent. It gets a copy, so your transcript is not changed, and recordings hold the redacted request. It sees messages only, not tool schemas, params, or the model's reply.

```python
import re
from thoughtflow import LLM

KEY_PREFIXES = re.compile(r"\b(sk-|ghp_|AKIA)[A-Za-z0-9_-]+")

def hide_keys(message):
    if isinstance(message.get("content"), str):
        message["content"] = KEY_PREFIXES.sub("[redacted]", message["content"])
    return message

llm = LLM("openai:gpt-4o", key=..., redact=hide_keys)
```

That example catches a few common prefixes; it is not a secret scanner. `drop_private_keys` is a ready-made hook that removes keys starting with `_`. `memory.to_json(redact=hide_keys)` and `memory.to_dict(redact=...)` apply the same kind of function to stored messages in the export only; logs, variables, and recorded exchanges are not passed to it.

---

## Error and usage visibility

After every call, inspect the LLM instance:

```python
if llm.last_error:
    print("transport failure:", llm.last_error)
else:
    print("usage:", llm.last_usage)
```

`last_usage` normalizes token counts plus cache and cost fields (`cached_tokens`, `cache_read_input_tokens`, `cache_write_tokens`, `reasoning_tokens`, `cost`) across providers, `llm.usage` maintains a thread-safe cumulative ledger across calls (reset via `llm.reset_usage()`), and `last_finish_reason` normalizes stop reasons (`stop`, `length`, `tool_calls`). When recording into a `MEMORY` (or inside `THOUGHT` / `AGENT`), each call also emits a `'usage'` event onto `MEMORY`.

By default, `LLM.call()` never prints HTTP errors to stdout and never falls back to `message.reasoning` when `content` is empty (preventing `max_tokens`-truncated reasoning traces from masquerading as answers; pass `allow_reasoning_fallback=True` when targeting hosts that place final answers in `reasoning`).

---

### Raising on failure (opt-in)

By default a failed `call()` returns `[]` and sets `last_error`. That default does not change. Ask for exceptions when you want them:

```python
from thoughtflow import LLM, LLMError

llm = LLM("openai:gpt-4o", key="sk-...", raise_errors=True)
try:
    llm.call(messages)
except LLMError as exc:
    print(exc.kind, exc.status, exc.retry_after)
```

`LLMError` is another name for `ChatError`, which `chat()` has always raised. `kind` is `auth`, `rate_limit`, `timeout`, `server`, `bad_request`, `network`, `aborted`, or `None`. `retry_after` is the numeric `Retry-After` header when the server sent one. A streamed call raises where the stream would have ended. `THOUGHT` and `DECIDE` handle a raising client the same way they handle a quiet one, and `THOUGHT` adds `error_kind` to `{name}_outcome`.

An `LLM` can also be called like a function: `llm(messages)` is `llm.call(messages)`.

## Deadlines, stalls, and retries (opt-in)

None of this exists until you ask for it: without these options there is one request, no timer, and no extra thread.

```python
llm = LLM(
    "openai:gpt-4o",
    key="sk-...",
    retry=2,                          # or a policy dict, below
    deadline_s=60,                    # the whole call, retries included
    stall_s=20,                       # longest silence while streaming
    on_rejected_param="strip_once",   # drop a parameter the provider names as bad
)
```

**`retry`** repeats rate limits, server errors, and network failures. A number is the count of retries. A dict accepts `max`, `rate_limit_max` (defaults to `max`), `backoff_s` (1.0, doubled each time), `max_backoff_s` (30.0), `honor_retry_after` (True), and `on_timeout` (False, because a request that timed out may still be running and billed). No wait starts if it would pass the deadline. A stream is retried only before its first chunk or event, so nothing is ever delivered twice. A quiet `call()` that runs out of retries returns what it always returns on failure.

**`deadline_s`** and **`stall_s`** end a request by shutting its socket, with a `ChatError` of kind `timeout` (or `[]` plus `last_error` from a quiet `call()`). `stall_s` applies to streams only, counts the wait for the first byte, and does not count time your own code spends between chunks. With either set, `call()` uses `http.client` as `chat()` does, so proxy environment variables and redirects are not followed.

**`on_rejected_param="strip_once"`** handles a 400 that names a parameter you set: it is removed, remembered on this instance, and the request is sent once more. `model`, `messages`, `tools`, and `stream` are never removed.

`THOUGHT` has its own `retry=` and `max_retries`. They sit on top of these, so the attempt counts multiply.

### Streaming with a callback

`chat(messages, on_event=fn)` streams, calls `fn(event)` for each event, and returns the final message dict.

## Usage, cost, and token estimates (opt-in)

Usage records keep the shape each provider reports. `standard_usage(record)` returns one shape for all of them, in which `prompt_tokens` is all input, cached or not.

```python
from thoughtflow import LLM, UsageLedger, TokenCalibrator, standard_usage

ledger = UsageLedger()
calibrator = TokenCalibrator()
llm = LLM(
    "anthropic:claude-sonnet-4-5",
    key="sk-ant-...",
    prices={"input": 3.0, "output": 15.0, "cache_read": 0.3, "cache_write": 3.75},
    ledger=ledger,
    calibrator=calibrator,
)
llm.call(messages)
standard_usage(llm.last_usage)
ledger.snapshot()["cost"]
```

`prices` are per million tokens and are used only when the provider reports no cost. `cache_read` and `cache_write` default to `input`. With `prices` set, `llm.usage` also has `unpriced_calls`, the replies that arrived without usage numbers. A `UsageLedger` can be shared by several clients, and `llm.reset_usage()` leaves it alone. `call(stream=True)` reports no usage at all.

`estimate_tokens(messages)` gives a rough count without a tokenizer. A `TokenCalibrator` learns characters per token from each reply's usage, and `calibrator.counter(model)` can be passed to `memory.get_llm_msgs(token_counter=...)`. `MEMORY` budgeting is unchanged unless you pass it.

## Structured Chat (`LLM.chat`)

While `llm.call()` returns `list[str]` for text thoughts, `llm.chat()` is its structured twin. It works on OpenAI-compatible services (`openai`, `openrouter`, and `groq` with any `base_url`, plus `ollama`) and natively on `anthropic` and `gemini`. It returns the complete assistant message dict (`content`, separate `reasoning`, native `tool_calls` with parsed `arguments`, `finish_reason`, `usage`, `model`), streams typed delta events (`text_delta`, `reasoning_delta`, `tool_call_delta`, `done`), and supports immediate cross-thread socket abort via `cancel=threading.Event()`:

```python
import threading

msg = llm.chat([{"role": "user", "content": "Read a.py"}], tools=[read_tool.to_schema()])
# msg["tool_calls"][0] -> {"id": "call_1", "name": "read", "arguments": {"path": "a.py"}, ...}

cancel = threading.Event()
for ev in llm.chat(messages, tools=tools, stream=True, cancel=cancel):
    if ev["type"] == "text_delta":
        print(ev["delta"], end="")
```

Failures raise `ChatError` (`status`, `body`, `retryable`), and `LLM.record()` / `ReplayLLM.chat()` record and replay both non-streaming and streaming calls identically.

Optional metering hook:

```python
def meter(record):
    log_tokens(record["prompt_tokens"], record.get("cached_tokens", 0))

llm = LLM("openai:gpt-4o", key=..., on_usage=meter)
```

When the API returns an error dict instead of choices, `last_error` is set — distinguish transport failure from an empty model response (also check `last_error` when choices look empty).

---

### Native providers

`chat()` speaks each provider's own API where it has one. Messages and tools stay in the OpenAI shape; the translation happens inside.

| Client | Endpoint |
|--------|----------|
| `LLM("anthropic:...")` | `POST /v1/messages` |
| `LLM("gemini:...")` | `generateContent` |
| `LLM("openai:...", api="responses")` | `POST /v1/responses` |

`base_url` and `extra_headers` are honored by `chat()` (`call()` still ignores `base_url` on Anthropic and Gemini). `api="responses"` changes `chat()` only.

Thinking is requested only when you set `reasoning_effort`: adaptive on Anthropic, a token budget on Gemini 2.x, and a level on newer Gemini models. If a model rejects that form, the error says which `profile={"thinking_format": ...}` to set. No second request is sent for you.

Signed reasoning travels on the message as `provider_state`, so a tool loop keeps working after `MEMORY` is saved and loaded.

`AGENT` with `protocol="auto"` still uses the text protocol on Anthropic and Gemini. Pass `protocol="native"` for native tool calls; governance options (`allow`, `policy`, `budget`, `checkpoint`) switch to native by themselves. `call()`, `THOUGHT`, and `DECIDE` are unchanged.

---

## Structured Output

Pass a JSON Schema via `output_schema` and the model is constrained to return conforming JSON:

```python
import json

schema = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "temperature_c": {"type": "number"},
    },
    "required": ["city", "temperature_c"],
    "additionalProperties": False,
}

response = llm.call(messages, output_schema=schema)
data = json.loads(response[0])
```

Each provider's native mechanism is used where one exists: `response_format` for OpenAI, Groq, and OpenRouter; tool-use wrapping for Anthropic; the `format` key for Ollama. Providers without native support fall back to prompt injection.

---

## Streaming

Pass `stream=True` to get a generator of text chunks instead of a complete response:

```python
for chunk in llm.call(messages, stream=True):
    print(chunk, end="", flush=True)
```

OpenAI, Groq, OpenRouter, and Ollama stream natively. Anthropic and Gemini currently fall back to a single-yield non-streaming call in `call()`, so the same code works everywhere; `chat(stream=True)` streams them natively.

A failed stream ends without raising, so check `llm.last_error` after the loop to tell a failure from an empty reply.

---

## Role Mapping

ThoughtFlow uses a small set of internal message roles. Beyond the familiar `user`/`assistant`/`system`, the agent loop records tool interactions with `action` (the tool request) and `result` (the tool output). Providers do not accept these strings directly, so the LLM translates them at the API boundary using `PROVIDER_ROLE_MAP`:

- `action`/`result` become `tool` for OpenAI-style APIs and `assistant` for Anthropic.
- Gemini maps `action`/`result`/`assistant` to `model` and `system` to `user`.

For `openai`, `groq`, `openrouter`, and `ollama`, an `action` followed by its `result` (as written by the text-protocol agent loop) is sent as an assistant message with `tool_calls` plus the `tool` message answering it. A `tool` message with no matching call is invalid, and some model templates silently drop it. Only the request changes; MEMORY keeps `action` and `result`.

Your code and your MEMORY always use ThoughtFlow roles; translation is a transport detail. Roles without a mapping pass through unchanged — if a provider rejects one, you get the provider's error rather than a silent rewrite.

---

## Local Models

Three ways to run against local or self-hosted models:

```python
# 1. Ollama (http://localhost:11434 by default)
llm = LLM("ollama:llama3.2")
llm = LLM("ollama:llama3.2", ollama_url="http://192.168.1.10:11434")

# 2. Any OpenAI-compatible server, via base_url
llm = LLM("openai:my-model", key="dummy", base_url="http://127.0.0.1:8000/v1")

# 3. The convenience class for the same thing
from thoughtflow import OpenAICompatibleLLM

llm = OpenAICompatibleLLM(
    model="mlx-community/Llama-3-8B-Instruct",
    base_url="http://127.0.0.1:8765/v1",
)
```

`base_url` works with vLLM, llama.cpp, LM Studio, MLX, and anything else that speaks the OpenAI chat completions protocol. It also redirects `openrouter` and `groq` traffic through a proxy or gateway, while keeping that service's headers. Use `extra_headers` to add custom headers (e.g. for a proxy in front of the server).

---

## Record and Replay

Every LLM can record its exchanges into a MEMORY and later replay them deterministically — offline, instant, byte-identical:

```python
llm = LLM("openai:gpt-4o", key="sk-...").record(memory)
# ... run your flow; every exchange is captured as MEMORY events ...
memory.to_json("session.json")

# Later: no network, no API key
replay_llm = LLM.replay(MEMORY.from_json("session.json"))
```

This is the foundation of deterministic testing in ThoughtFlow. Provider prompt caching and replay are orthogonal — see [Deterministic Replay](replay.md).

---

`LLM.cassette` does both in one call, recording when the file is missing and replaying when it exists:

```python
llm = LLM.cassette("tests/cassettes/hello.json", model_id="openai:gpt-4o", key="sk-...")
```

## Scripted test double

Record and replay repeat a real conversation. `ScriptedLLM` is for what a live model will not do on demand, such as a cut-off reply or a 429 followed by success. It serves `chat()` and `call()` from a list, or from a function of `(messages, tools)`, and keeps every request on `llm.calls`.

```python
from thoughtflow.testing import ScriptedLLM

llm = ScriptedLLM([
    {"tool_calls": [{"name": "read", "arguments": {"path": "a.py"}}]},
    {"error": {"status": 429}},
    {"content": "Done.", "delay_s": 0.2},
], retry=1)
memory = AGENT(llm=llm, tools=[read])(memory)
```

---

## Design Philosophy

- **One string, one class**: the provider lives in the model ID, not in your architecture
- **Stdlib only**: every provider is reached with `urllib` — nothing to install
- **Roles are stable**: ThoughtFlow roles in your code; provider translation at the boundary
- **Recordable**: any LLM becomes a deterministic test fixture
- **Params pass through**: tier dicts forward provider knobs without a central enum
- **Cache when stable**: opt-in `cache=True` on messages; no magic auto-cache

For the complete API reference, see [primitives/LLM.md](https://github.com/jrolf/thoughtflow/blob/main/primitives/LLM.md).
