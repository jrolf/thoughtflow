"""
Model-parameter pipeline for ThoughtFlow LLM calls.

Every LLM connection class shares one contract:

1. Constructor kwargs split into **reserved** (client-only), **transport** (headers/URL),
   and **model** (wire) buckets.
2. Per-call ``params`` merge with ``default_params``; per-call wins.
3. ``split_call_params`` removes transport keys before JSON bodies are built.
4. Provider profiles decide how wire params map onto each API shape.

See ``docs/concepts/llm.md`` and ``primitives/LLM.md`` for the author-facing guide.
"""

from __future__ import annotations

from thoughtflow._util import TRANSPORT_PARAM_KEYS

# Constructor/call kwargs that are never model parameters and never on the wire.
LLM_RESERVED_KEYS = frozenset({
    "record",
    "request_timeout",
    "on_usage",
    "allow_reasoning_fallback",
    "raise_errors",
    "retry",
    "deadline_s",
    "stall_s",
    "on_rejected_param",
    "prices",
    "ledger",
    "calibrator",
    "profile",
    "redact",
    "dialect",
    "api",
})

# Names that look like client options but are not LLM constructor arguments.
# A string value is the option the caller probably meant. None means LLM has
# no such option, so the error should say that instead of suggesting a rename.
LLM_MISNAMED_OPTIONS = {
    "timeout": "request_timeout",
    "api_key": "key",
    "max_retries": "retry",
    "retries": "retry",
}

# OpenAI-compatible services pass wire params through unchanged.
OPENAI_COMPAT_SERVICES = frozenset({
    "openai",
    "groq",
    "openrouter",
})

# Anthropic body fields we map explicitly from wire params.
ANTHROPIC_WIRE_KEYS = frozenset({
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
})


def merge_call_params(default_params, per_call):
    """
    Merge constructor defaults with per-call overrides.

    Per-call values win on conflict. Neither operand is mutated.
    """
    return {**default_params, **(per_call or {})}


def split_call_params(merged):
    """
    Split merged call params into wire payload params and transport context.

    Transport keys (base_url, referer, extra_headers, etc.) are client-side
    routing metadata. They must not appear in provider JSON bodies.

    Args:
        merged (dict): Output of merge_call_params.

    Returns:
        tuple: (wire_params, transport_ctx) — both new dicts.
    """
    wire = dict(merged)
    transport = {}
    for key in TRANSPORT_PARAM_KEYS:
        if key in wire:
            transport[key] = wire.pop(key)
    return wire, transport


def normalize_usage(response, service, model):
    """
    Normalize provider usage blocks into one inspectable dict.

    Captures standard token counts plus cache and reasoning fields when the
    provider returns them (OpenAI cached_tokens, Anthropic cache_read_input_tokens,
    Groq reasoning_tokens, etc.).

    Args:
        response (dict): Parsed JSON response from _send_request.
        service (str): ThoughtFlow service name.
        model (str): Model slug.

    Returns:
        dict: Normalized usage record, or None when no usage block exists.
    """
    if not isinstance(response, dict):
        return None
    usage = response.get("usage")
    if not usage:
        return None

    record = {
        "prompt_tokens": usage.get("prompt_tokens", usage.get("input_tokens", 0)),
        "completion_tokens": usage.get("completion_tokens", usage.get("output_tokens", 0)),
        "service": service,
        "model": model,
    }

    prompt_details = (
        usage.get("prompt_tokens_details")
        or usage.get("input_tokens_details")
        or {}
    )
    cached = prompt_details.get("cached_tokens")
    if cached:
        record["cached_tokens"] = cached
    if prompt_details.get("cache_write_tokens"):
        record["cache_write_tokens"] = prompt_details["cache_write_tokens"]

    if usage.get("cache_read_input_tokens"):
        record["cache_read_input_tokens"] = usage["cache_read_input_tokens"]
    if usage.get("cache_creation_input_tokens"):
        record["cache_creation_input_tokens"] = usage["cache_creation_input_tokens"]

    completion_details = usage.get("completion_tokens_details") or {}
    reasoning = completion_details.get("reasoning_tokens")
    if reasoning:
        record["reasoning_tokens"] = reasoning

    if "cost" in usage and usage["cost"] is not None:
        record["cost"] = usage["cost"]

    return record


def standard_usage(record):
    """
    Express a usage record the same way for every provider.

    Records stay as each provider reports them. Anthropic, for one, leaves cache
    reads and writes out of ``prompt_tokens`` while OpenAI counts them in. This
    returns a new dict in which ``prompt_tokens`` is all input, cached or not.

    Args:
        record (dict or None): A record from ``llm.last_usage``, a ``chat()``
            message, or ``on_usage``.

    Returns:
        dict or None: ``prompt_tokens``, ``completion_tokens``,
        ``cached_tokens``, ``cache_write_tokens``, ``reasoning_tokens``,
        ``service``, ``model``, and ``cost`` when the record has one.

    Example:
        >>> standard_usage({"prompt_tokens": 10, "completion_tokens": 2,
        ...                 "cache_read_input_tokens": 90})["prompt_tokens"]
        100
    """
    if not isinstance(record, dict):
        return None
    prompt = int(record.get("prompt_tokens") or 0)
    cached = record.get("cached_tokens")
    cache_write = record.get("cache_write_tokens")

    # Anthropic's keys count input that its prompt_tokens does not include
    anthropic = "cache_read_input_tokens" in record or "cache_creation_input_tokens" in record
    if anthropic and cached is None:
        cached = record.get("cache_read_input_tokens")
        cache_write = record.get("cache_creation_input_tokens")
        prompt += int(cached or 0) + int(cache_write or 0)

    standard = {
        "prompt_tokens": prompt,
        "completion_tokens": int(record.get("completion_tokens") or 0),
        "cached_tokens": int(cached or 0),
        "cache_write_tokens": int(cache_write or 0),
        "reasoning_tokens": int(record.get("reasoning_tokens") or 0),
        "service": record.get("service"),
        "model": record.get("model"),
    }
    if record.get("cost") is not None:
        standard["cost"] = record["cost"]
    return standard


PRICE_KEYS = ("input", "output", "cache_read", "cache_write")


def check_prices(prices):
    """
    Validate the ``prices=`` option.

    Args:
        prices (dict or None): Cost per million tokens: ``input`` and ``output``,
            and optionally ``cache_read`` and ``cache_write``, which default to
            ``input``.

    Returns:
        dict or None: A complete copy, or None when the option is off.

    Raises:
        ValueError: Missing or unknown key, or a price that is not a number.
    """
    if prices is None:
        return None
    unknown = sorted(set(prices) - set(PRICE_KEYS))
    if unknown or "input" not in prices or "output" not in prices:
        raise ValueError("prices needs 'input' and 'output', and allows 'cache_read' and 'cache_write'")
    complete = dict(prices)
    complete.setdefault("cache_read", complete["input"])
    complete.setdefault("cache_write", complete["input"])
    for name, value in complete.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError("price {!r} must be a non-negative number".format(name))
    return complete


def price_usage(record, prices):
    """
    Cost of one usage record at the given per-million prices.

    Args:
        record (dict): Any usage record.
        prices (dict): From ``check_prices``.

    Returns:
        float: The cost.

    Example:
        >>> prices = check_prices({"input": 2.0, "output": 10.0})
        >>> price_usage({"prompt_tokens": 1000000, "completion_tokens": 0}, prices)
        2.0
    """
    usage = standard_usage(record)
    plain_input = usage["prompt_tokens"] - usage["cached_tokens"] - usage["cache_write_tokens"]
    total = (
        max(plain_input, 0) * prices["input"]
        + usage["cached_tokens"] * prices["cache_read"]
        + usage["cache_write_tokens"] * prices["cache_write"]
        + usage["completion_tokens"] * prices["output"]
    )
    return round(total / 1000000.0, 10)


# One vocabulary for how hard a model should think. ``none`` means ``off``.
REASONING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")

# Token budgets for models that take a number where others take a level name.
THINKING_BUDGETS = {
    "minimal": 1024,
    "low": 2048,
    "medium": 8192,
    "high": 16384,
    "xhigh": 24576,
    "max": 32000,
}

THINKING_FORMATS = (
    "effort", "chat_template", "anthropic_adaptive", "anthropic_budget",
    "gemini_level", "gemini_budget",
)

PROFILE_KEYS = frozenset({
    "max_tokens_field", "thinking_format", "thinking_key",
    "thinking_level_map", "sampling", "context_window", "max_output_tokens",
})

# Private wire key carrying a thinking request to the Anthropic and Gemini
# request builders. It is popped there and never sent.
THINKING_REQUEST_KEY = "_thinking"

# Services whose body takes OpenAI-style field names.
_OPENAI_STYLE_SERVICES = frozenset({"openai", "groq", "openrouter", "ollama"})


def check_profile(profile):
    """
    Validate the ``profile=`` option, so a typo fails at construction.

    Args:
        profile (dict or None): Per-model facts, any of ``PROFILE_KEYS``.

    Returns:
        dict or None: A copy, or None when the option is off.

    Raises:
        ValueError: Unknown key or unknown ``thinking_format``.

    Example:
        >>> check_profile({"max_tokens_field": "max_completion_tokens"})
        {'max_tokens_field': 'max_completion_tokens'}
    """
    if profile is None:
        return None
    unknown = sorted(set(profile) - PROFILE_KEYS)
    if unknown:
        raise ValueError("Unknown profile keys: {}.".format(", ".join(unknown)))
    thinking_format = profile.get("thinking_format")
    if thinking_format is not None and thinking_format not in THINKING_FORMATS:
        raise ValueError("thinking_format must be one of {}".format(", ".join(THINKING_FORMATS)))
    return dict(profile)


def reasoning_level(wire_params):
    """
    Read the requested reasoning level in any of its spellings.

    Args:
        wire_params (dict): Wire params (not mutated).

    Returns:
        str or None: Lower-case level with ``none`` read as ``off``, or None
        when the caller said nothing about reasoning.

    Example:
        >>> reasoning_level({"reasoning": {"effort": "High"}})
        'high'
    """
    level = wire_params.get("reasoning_effort")
    reasoning = wire_params.get("reasoning")
    if level is None:
        if isinstance(reasoning, dict):
            level = reasoning.get("effort")
            if level is None and reasoning.get("enabled") is False:
                level = "off"
        elif isinstance(reasoning, str):
            level = reasoning
    level = str(level or "").strip().lower()
    if level == "none":
        return "off"
    return level or None


def _write_reasoning_level(wire_params, level):
    """Replace the reasoning level, keeping the spelling the caller used."""
    if "reasoning_effort" in wire_params:
        wire_params["reasoning_effort"] = level
    elif isinstance(wire_params.get("reasoning"), dict):
        wire_params["reasoning"] = dict(wire_params["reasoning"], effort=level)
    else:
        wire_params["reasoning"] = level


def apply_profile(wire_params, service, profile):
    """
    Apply per-model facts to wire params in place; nothing happens without one.

    Runs before ``normalize_reasoning_params``.

    Args:
        wire_params (dict): Mutable wire param dict.
        service (str): Provider service identifier.
        profile (dict or None): From ``check_profile``.

    Returns:
        dict: ``wire_params``.

    Example:
        >>> apply_profile({"max_tokens": 5}, "openai",
        ...               {"max_tokens_field": "max_completion_tokens"})
        {'max_completion_tokens': 5}
    """
    if not profile:
        return wire_params

    for name, value in (profile.get("sampling") or {}).items():
        wire_params.setdefault(name, value)

    # Anthropic and Gemini builders read "max_tokens", so leave theirs alone
    field = profile.get("max_tokens_field")
    if field and field != "max_tokens" and service in _OPENAI_STYLE_SERVICES:
        if "max_tokens" in wire_params:
            wire_params.setdefault(field, wire_params.pop("max_tokens"))

    level = reasoning_level(wire_params)
    if level is None:
        return wire_params
    mapped = (profile.get("thinking_level_map") or {}).get(level, level)

    thinking_format = profile.get("thinking_format")
    foreign = thinking_format and thinking_format.split("_")[0] in ("anthropic", "gemini") \
        and thinking_format.split("_")[0] != service
    if not thinking_format or foreign:
        if mapped != level:
            _write_reasoning_level(wire_params, mapped)
        return wire_params

    wire_params.pop("reasoning", None)
    wire_params.pop("reasoning_effort", None)
    if thinking_format == "chat_template":
        # These templates think unless told not to, so "off" is said out loud
        template = dict(wire_params.get("chat_template_kwargs") or {})
        template.setdefault(profile.get("thinking_key") or "enable_thinking", mapped != "off")
        wire_params["chat_template_kwargs"] = template
    elif mapped == "off":
        return wire_params
    elif thinking_format == "effort":
        wire_params[profile.get("thinking_key") or "reasoning_effort"] = mapped
    else:
        wire_params[THINKING_REQUEST_KEY] = {"format": thinking_format, "level": mapped}
    return wire_params


def anthropic_thinking_fields(thinking, max_tokens):
    """
    Body fields that turn thinking on for an Anthropic request.

    Args:
        thinking (dict): ``{"format", "level"}``.
        max_tokens (int): The output cap of the request.

    Returns:
        dict: ``thinking`` and, in adaptive form, ``output_config``.

    Raises:
        ValueError: Budget form with ``max_tokens`` of 1024 or less, which
            leaves no room for the smallest budget Anthropic accepts.
    """
    level = thinking["level"]
    if thinking["format"] == "anthropic_budget":
        if max_tokens <= 1024:
            raise ValueError("max_tokens must exceed 1024 to use a thinking budget")
        # Leave the answer room beside the thinking, within Anthropic's minimum
        budget = min(THINKING_BUDGETS.get(level, 8192), max_tokens - 1024)
        return {"thinking": {"type": "enabled", "budget_tokens": max(budget, 1024)}}
    effort = "low" if level == "minimal" else level
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}


def gemini_thinking_config(thinking):
    """
    The ``thinkingConfig`` for a Gemini request.

    Args:
        thinking (dict): ``{"format", "level"}``.

    Returns:
        dict: ``thinkingBudget`` or ``thinkingLevel``.
    """
    level = thinking["level"]
    if thinking["format"] == "gemini_budget":
        return {"thinkingBudget": THINKING_BUDGETS.get(level, 8192)}
    # Gemini's scale stops at "high"
    if level in ("xhigh", "max"):
        level = "high"
    return {"thinkingLevel": level}


def build_gemini_generation_config(wire_params):
    """
    Extract OpenAI-style sampling keys into Gemini generationConfig.

    Popped keys are removed from wire_params in place so they are not duplicated
    at the top level of the Gemini payload.

    Args:
        wire_params (dict): Mutable wire param dict.

    Returns:
        dict: generationConfig object (may be empty).
    """
    generation_config = {}
    if "max_tokens" in wire_params:
        generation_config["maxOutputTokens"] = wire_params.pop("max_tokens")
    if "temperature" in wire_params:
        generation_config["temperature"] = wire_params.pop("temperature")
    if "top_p" in wire_params:
        generation_config["topP"] = wire_params.pop("top_p")
    if "n" in wire_params:
        generation_config["candidateCount"] = wire_params.pop("n")
    return generation_config


def pick_anthropic_wire_params(wire_params):
    """
    Return Anthropic message API fields from wire params.

    Only known keys are forwarded; provider-specific extensions belong in
    documented wire keys or OpenAI-compatible services.

    Args:
        wire_params (dict): Wire params (not mutated).

    Returns:
        dict: Subset safe to merge into Anthropic payload.
    """
    return {k: wire_params[k] for k in ANTHROPIC_WIRE_KEYS if k in wire_params}


def normalize_reasoning_params(wire_params, service):
    """
    Normalize ``reasoning`` / ``reasoning_effort`` onto provider wire shapes in place.

    Accepts ``reasoning={"effort": "low", ...}``, ``reasoning="low"``, or
    ``reasoning_effort="low"`` and translates to the target service:
      - ``openrouter``: ``wire_params["reasoning"] = {"effort": ...}`` (preserving
        extra OpenRouter reasoning keys such as ``max_tokens`` or ``exclude``).
      - ``openai`` / ``groq`` / ``ollama``: ``wire_params["reasoning_effort"] = "<level>"``.
        Ollama's native ``/api/chat`` needs one more step, ``ollama_native_think``.
      - Other services (``anthropic``, ``gemini``): stripped cleanly
        so unsupported keys never cause HTTP 400 errors.

    Args:
        wire_params (dict): Mutable wire param dict.
        service (str): Provider service identifier.

    Returns:
        dict: ``wire_params`` mutated in place.
    """
    has_reasoning = "reasoning" in wire_params
    has_effort = "reasoning_effort" in wire_params
    if not has_reasoning and not has_effort:
        return wire_params

    raw_reasoning = wire_params.pop("reasoning", None)
    raw_effort = wire_params.pop("reasoning_effort", None)

    effort = raw_effort
    if effort is None:
        if isinstance(raw_reasoning, dict):
            effort = raw_reasoning.get("effort")
        elif isinstance(raw_reasoning, str) and raw_reasoning.strip():
            effort = raw_reasoning.strip()

    if service == "openrouter":
        if isinstance(raw_reasoning, dict):
            cfg = dict(raw_reasoning)
            if effort is not None and "effort" not in cfg:
                cfg["effort"] = str(effort)
            if cfg:
                wire_params["reasoning"] = cfg
        elif effort is not None:
            wire_params["reasoning"] = {"effort": str(effort)}
    elif service in ("openai", "groq", "ollama"):
        if effort is not None:
            wire_params["reasoning_effort"] = str(effort)

    return wire_params


def ollama_native_think(wire_params):
    """
    Translate ``reasoning_effort`` for Ollama's native ``/api/chat`` in place.

    ``/api/chat`` ignores ``reasoning_effort`` and only reads ``think``.

    Args:
        wire_params (dict): Mutable wire param dict.

    Returns:
        dict: ``wire_params`` mutated in place.
    """
    effort = wire_params.pop("reasoning_effort", None)
    if effort is not None:
        wire_params.setdefault("think", False if effort == "none" else effort)
    return wire_params

