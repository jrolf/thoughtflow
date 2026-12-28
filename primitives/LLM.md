# LLM

> The multi-provider interface for calling language model services — the mouth of the framework.

## Philosophy

Every cognitive primitive in ThoughtFlow that needs to talk to a language model goes through LLM. It exists to unify the fragmented landscape of model providers behind a single, consistent interface. Instead of wiring your THOUGHTs, AGENTs, or CHAT flows to OpenAI-specific code, Anthropic-specific code, or local Ollama code, you wire them to LLM. Swap providers by changing a string; the rest of your system stays unchanged.

LLM is deliberately minimal. It uses only the Python standard library (urllib, json) — zero external dependencies. A unified param pipeline (`merge_call_params` + `split_call_params`) ensures model knobs reach the wire cleanly while transport keys stay in headers and URLs. Prompt caching is first-class via `cache=True` on messages.

## How It Works

LLM parses a `service:model` identifier and routes calls to `_call_*` provider methods. Each method receives pre-split wire params (model knobs) and transport context (base_url, referer, extra_headers). Messages flow through `_prepare_messages_for_provider()` which normalizes structure, maps roles, and applies cache wire adapters.

After every call: `last_params` (full merge), `last_error` (transport/API failure), `last_usage` (normalized token + cache fields). Optional `on_usage(record)` callback for metering.

Record/replay exchange keys use messages with cache markers stripped — semantic content hashes stay stable.

## Inputs & Configuration

### Constructor

| Parameter | Description |
|-----------|-------------|
| `model_id` | `service:model` format |
| `key` | API key |
| `secret` | Optional API secret |
| `request_timeout` | Socket timeout in seconds (default 120; pass `None` for no timeout) |
| `on_usage` | Optional callback `fn(record)` after successful calls with usage |
| `record` | Optional MEMORY to record exchanges into |
| `default_params` | Dict of defaults merged first; explicit keywords win on conflict |
| `**kwargs` | Default model + transport params (see buckets below) |

`timeout`, `api_key`, `max_retries`, and `retries` emit a `UserWarning` at construction, because they are not LLM options. Use `request_timeout`, `key`, and `retry`. `api_key` is discarded after the warning so it never reaches a request body; the others are kept as ordinary defaults.

`raise_errors` (default `False`): when True, `call` raises `ChatError` (also exported as `LLMError`) for a failed request in place of returning `[]`. The error carries `status`, `body`, `retryable`, `kind` (`auth`, `rate_limit`, `timeout`, `server`, `bad_request`, `network`, `aborted`, or `None`), and `retry_after`. An instance is callable: `llm(msgs)` is `llm.call(msgs)`. `LLM.cassette(path, model_id="openai:gpt-4o", key=...)` records or replays without a `live=` factory.

Resilience options, all `None` by default, and with `None` none of the machinery exists: `retry` (count, or a dict with `max`, `rate_limit_max`, `backoff_s`, `max_backoff_s`, `honor_retry_after`, `on_timeout`), `deadline_s` (whole call, retries included), `stall_s` (streams only), and `on_rejected_param="strip_once"`. Streams retry only before their first chunk. With `deadline_s` or `stall_s`, `call()` does not honor proxy environment variables. `THOUGHT` retries multiply with these. `chat(..., on_event=fn)` streams to `fn` and returns the final message.

Accounting options, all `None` by default: `prices` (per million tokens: `input`, `output`, optional `cache_read` and `cache_write`), `ledger` (a shared `UsageLedger` with `add`, `snapshot`, `reset`), and `calibrator` (a `TokenCalibrator`). `standard_usage(record)` gives one usage shape for every provider. `estimate_tokens(messages, tools=None, ratio=4.0)` is the tokenizer-free estimate.

Wire options, both `None` by default: `profile` (per-model facts: `max_tokens_field`, `thinking_format`, `thinking_key`, `thinking_level_map`, `sampling`, `context_window`, `max_output_tokens`; unknown keys raise `ValueError`) and `redact` (a function of one message dict, applied to a copy before sending and recording). `chat(..., cache="auto")` marks the stable prefix for providers with explicit cache markers. See `docs/concepts/llm.md`.

### Param buckets

| Bucket | Examples | `default_params`? | On wire? |
|--------|----------|-------------------|----------|
| Reserved | `request_timeout`, `on_usage`, `record` | No | No |
| Transport | `base_url` (`openai`, `openrouter`, `groq`), `extra_headers`, `referer`, `title`, `ollama_url` | Yes | No |
| Model | `temperature`, `max_tokens`, `reasoning_effort`, `prompt_cache_key` | Yes | Yes |

### Common model parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `temperature` | float | Sampling randomness |
| `max_tokens` | int | Response token budget |
| `top_p` | float | Nucleus sampling |
| `frequency_penalty` | float | Repetition penalty (OpenAI-compat) |
| `presence_penalty` | float | Presence penalty (OpenAI-compat) |
| `reasoning_effort` | str | gpt-oss / GLM reasoning depth; sent as `think` by `call()` on Ollama |
| `reasoning_format` | str | Groq Qwen think visibility (`hidden` recommended) |
| `prompt_cache_key` | str | OpenAI-compatible cache namespace |

### Prompt caching

| Helper | Description |
|--------|-------------|
| `cached_system(text)` | System message with `cache=True` |
| `cached_message(role, content)` | Any role with `cache=True` |

Anthropic: transforms to `cache_control: {type: ephemeral}`. OpenAI-compatible: prefix caching + optional `prompt_cache_key`. Ollama/Gemini: markers stripped (no-op).

### Instance state after `.call()`

| Attribute | Description |
|-----------|-------------|
| `last_params` | Full merged default + per-call params |
| `last_error` | str or None — API/transport failure, including failed streams |
| `last_usage` | Normalized usage dict or None |
| `usage` | Thread-safe cumulative usage ledger (`calls`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `cached_tokens`, `reasoning_tokens`, `cost`, `by_model`); reset via `reset_usage()` |
| `last_finish_reason` | Canonical stop reason (`stop`, `length`, `tool_calls`, etc.) or None |

By default, `LLM.call()` does not fall back to `message.reasoning` when `content` is empty so truncated reasoning traces do not pass as valid answers. Pass `allow_reasoning_fallback=True` when targeting a server that intentionally places final answers in `reasoning`.

### Native provider classes

| Class | Module | Defaults |
|-------|--------|----------|
| `GroqLLM` | `thoughtflow.providers` | Qwen `reasoning_format=hidden` |
| `CerebrasLLM` | `thoughtflow.providers` | User-Agent, optional key fallback |
| `OpenRouterLLM` | `thoughtflow.providers` | Referer + Title headers |

## Usage

```python
from thoughtflow import LLM, cached_system, GroqLLM

llm = LLM(
    model_id="openai:gpt-4o",
    key="OPENAI_API_KEY",
    temperature=0.7,
    request_timeout=90,
)

choices = llm.call([
    cached_system("Long stable system prompt."),
    {"role": "user", "content": "Plan the next step."},
])

if llm.last_error:
    raise RuntimeError(llm.last_error)
print(llm.last_usage)
```

```python
# Production tier — Groq Qwen with safe defaults
llm = GroqLLM("qwen/qwen3-32b", key=GROQ_KEY, max_tokens=12000, reasoning_effort="low")
```

```python
# Cerebras — Cloudflare-safe
from thoughtflow import CerebrasLLM

llm = CerebrasLLM("gpt-oss-120b", key=CEREBRAS_KEY, reasoning_effort="low")
```

## Structured chat (`LLM.chat`)

`call` returns strings. `chat` returns the whole assistant message, which is what an agent loop needs: native tool calls, reasoning kept apart from the answer, `finish_reason`, and usage.

```python
message = llm.chat(
    [{"role": "user", "content": "Read a.py"}],
    tools=[tool.to_schema()],
)
message["tool_calls"][0]["name"]       # "read"
message["tool_calls"][0]["arguments"]  # {"path": "a.py"}, already parsed
message["finish_reason"]               # "tool_calls"
message["usage"]                       # normalized, includes provider "cost" when reported
```

Streaming and abort:

```python
import threading
cancel = threading.Event()
for event in llm.chat(messages, tools=tools, stream=True, cancel=cancel):
    if event["type"] == "text_delta":
        print(event["delta"], end="")
    elif event["type"] == "done":
        message = event["message"]   # finish_reason is "aborted" if cancel was set
```

A tool call whose arguments are not valid JSON keeps `arguments` as `{}`, preserves `raw_arguments`, and sets `arguments_error`; the caller decides what to do. Failures raise `ChatError` (`status`, `body`, `retryable`). Supported services: `openai`, `openrouter`, and `groq` (any `base_url`), `ollama`, and natively `anthropic` and `gemini`; `LLM("openai:...", api="responses")` uses the Responses API. `AGENT` stays on the text protocol for Anthropic and Gemini unless `protocol="native"` or a governance option is set. HTTP uses `http.client`, so environment proxy variables are not honored. See `src/thoughtflow/llm_chat.py` for the full contract.

### Chat dialects

A `ChatDialect` holds the part of `chat()` that differs between providers. Timeouts, retries, cancel, recording, and usage stay in `LLM`. Pass one as `LLM(dialect=...)` to talk to a protocol ThoughtFlow does not know; it then works with any service name, and `AGENT` uses native tool calls with that client.

| Member | Contract |
|--------|----------|
| `name` | Short string that tags this dialect's `provider_state` |
| `build_request(llm, messages, tools, wire, transport, stream)` | Returns `(url, headers, payload)` |
| `new_state()` | A dict with at least `content`, `reasoning`, `tool_calls`, `finish_reason` |
| `feed(state, chunk, whole)` | Folds one parsed JSON object in; returns stream events |
| `finish(llm, state, aborted)` | Returns the message dict |
| `read_response(llm, response)` | Optional override for non-streaming bodies |

A message may carry `provider_state = {"dialect": name, "data": ...}` (JSON-safe) for things the provider must get back. `AGENT` stores it with tool calls, `MEMORY` returns it in `get_llm_msgs`, and a dialect ignores state that is not its own. Set `supports_chat = True` or `False` on your own client object to tell `AGENT` which protocol to use.

### Testing without a provider

`thoughtflow.testing.ScriptedLLM(script)` is an `LLM` that answers from a list or a function, for errors, delays, cut-off replies, and broken tool arguments. It records each request on `calls`. It is not imported by `import thoughtflow`.

## Relationship to Other Primitives

LLM is consumed by THOUGHT, AGENT, and CHAT. EMBED mirrors the record/replay seam. See `docs/concepts/llm.md` for the concept guide.

## Considerations for Future Development

- Native streaming for Anthropic and Gemini in `call()` (`chat()` has it)
- Gemini context cache API (separate from message cache markers)
- OpenAI Responses API (`OpenAIResponsesLLM`) — deferred
