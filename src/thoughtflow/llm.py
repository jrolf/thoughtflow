"""
LLM class for ThoughtFlow.

A unified interface for calling various language model services.

Unified param pipeline (v0.2.2+):
  - Constructor kwargs split into reserved (request_timeout, on_usage, record),
    transport (base_url, referer, extra_headers), and model (temperature, etc.).
  - split_call_params() ensures transport keys never leak into JSON bodies.
  - Prompt caching via cache=True on messages or cached_system() helpers.

Also home to ThoughtFlow's record/replay system: LLM.record(memory) captures
every exchange as MEMORY events, and LLM.replay(memory) returns a ReplayLLM
that serves those recorded responses deterministically — offline, instant,
and byte-identical. Because MEMORY is event-sourced, no separate session or
trace machinery is needed: the memory IS the recording.
"""

from __future__ import annotations

import copy
import http.client
import json
import os
import tempfile
import threading
import time
import warnings
import urllib.request
import urllib.error

from thoughtflow._util import exchange_key, TRANSPORT_PARAM_KEYS
from thoughtflow.llm_params import (
    LLM_MISNAMED_OPTIONS,
    LLM_RESERVED_KEYS,
    merge_call_params,
    split_call_params,
    normalize_usage,
    standard_usage,
    check_prices,
    price_usage,
    THINKING_REQUEST_KEY,
    anthropic_thinking_fields,
    apply_profile,
    check_profile,
    gemini_thinking_config,
    normalize_reasoning_params,
    ollama_native_think,
    build_gemini_generation_config,
    pick_anthropic_wire_params,
)
from thoughtflow.llm_cache import (
    apply_cache_markers,
    strip_cache_markers,
    format_anthropic_system,
    mark_for_cache,
)
from thoughtflow.llm_dialects import (
    AnthropicDialect,
    GeminiDialect,
    OpenAIDialect,
    OpenAIResponsesDialect,
)
from thoughtflow.llm_chat import (
    CHAT_SERVICES,
    ChatError,
    build_message,
    drop_provider_state,
    error_kind,
    expiry_error,
    is_retryable_status,
    iter_stream_chunks,
    message_to_events,
    new_watch,
    open_chat_request,
    parse_retry_after,
    shutdown_connection,
    watched_lines,
)
from thoughtflow.tokens import prompt_chars
from thoughtflow.llm_resilience import (
    check_seconds,
    find_rejected_param,
    open_watched,
    parse_retry,
    with_retries,
)


class ReplayMissError(KeyError):
    """Raised when a ReplayLLM receives a request that was never recorded."""


def _empty_usage_ledger():
    """
    Create a fresh zeroed usage ledger dictionary.

    Returns:
        dict: Token and cost counters initialized to zero.
    """
    return {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "cost": 0.0,
    }


def _accumulate_usage_into(ledger, usage_record):
    """
    Add one normalized usage record into a mutable ledger dictionary.

    Handles OpenAI, Anthropic, Groq, and OpenRouter cache/reasoning token
    fields uniformly and keeps floating-point cost rounded cleanly.

    Args:
        ledger (dict): Mutable ledger created by ``_empty_usage_ledger()``.
        usage_record (dict or None): Normalized usage from ``normalize_usage``.
    """
    if not isinstance(usage_record, dict) or not usage_record:
        return
    prompt = int(usage_record.get("prompt_tokens") or 0)
    completion = int(usage_record.get("completion_tokens") or 0)
    total = int(usage_record.get("total_tokens") or (prompt + completion))
    reasoning = int(usage_record.get("reasoning_tokens") or 0)
    cached = int(usage_record.get("cached_tokens") or 0) + int(
        usage_record.get("cache_read_input_tokens") or 0
    )
    cost = float(usage_record.get("cost") or 0.0)

    ledger["calls"] += 1
    ledger["prompt_tokens"] += prompt
    ledger["completion_tokens"] += completion
    ledger["total_tokens"] += total
    ledger["reasoning_tokens"] += reasoning
    ledger["cached_tokens"] += cached
    ledger["cost"] = round(ledger["cost"] + cost, 10)


class UsageLedger:
    """
    A running total of usage that several ``LLM`` instances can share.

    Pass the same ledger as ``ledger=`` to each client. ``llm.usage`` still
    counts per instance, and ``llm.reset_usage()`` leaves the ledger alone.

    Example:
        >>> ledger = UsageLedger()
        >>> writer = LLM("openai:gpt-4o", key="sk-...", ledger=ledger)
        >>> critic = LLM("anthropic:claude-sonnet-4-5", key="sk-ant-...", ledger=ledger)
        >>> ledger.snapshot()["calls"]
        0
    """

    def __init__(self):
        """Start from zero."""
        self._lock = threading.Lock()
        self._totals = _empty_usage_ledger()

    def add(self, record):
        """Add one usage record; None and empty records are ignored."""
        with self._lock:
            _accumulate_usage_into(self._totals, record)

    def snapshot(self):
        """Return a copy of the totals, with the same keys as ``llm.usage``."""
        with self._lock:
            return dict(self._totals)

    def reset(self):
        """Zero the totals."""
        with self._lock:
            self._totals = _empty_usage_ledger()


def _atomic_write_json_memory(memory, path):
    """
    Persist a MEMORY snapshot to ``path`` atomically via temp file + replace.

    Creates parent directories if missing so ``LLM.cassette("tests/cassettes/x.json")``
    works out of the box without manual directory setup.

    Args:
        memory: MEMORY instance to serialize.
        path (str or os.PathLike): Destination JSON file path.
    """
    target = os.path.abspath(os.fspath(path))
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = memory.to_json()
    fd, tmp_path = tempfile.mkstemp(prefix=".cassette_", suffix=".tmp", dir=parent or None)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


# Maps ThoughtFlow-internal roles to each provider's accepted role strings.
# Only non-identity mappings are listed; roles not present here pass through
# unchanged.  This is pure configuration — behaviour lives in _map_roles().
PROVIDER_ROLE_MAP = {
    "openai":     {"action": "tool",      "result": "tool"},
    "groq":       {"action": "tool",      "result": "tool"},
    "anthropic":  {"action": "assistant", "result": "assistant", "tool": "user"},
    "ollama":     {"action": "tool",      "result": "tool"},
    "gemini":     {"action": "model",     "result": "model",     "tool": "user",
                   "assistant": "model",  "system": "user"},
    "openrouter": {"action": "tool",      "result": "tool"},
}


class LLM:
    """
    The LLM class is designed to interface with various language model services.
    
    Attributes:
        service (str): The name of the service provider (e.g., 'openai', 'groq', 'anthropic').
        model (str): The specific model to be used within the service.
        api_key (str): The API key for authenticating requests.
        api_secret (str): The API secret for additional authentication.
        default_params (dict): Default parameters applied to every call (set via constructor kwargs).
        last_params (dict): Stores the merged parameters used in the last API call.

    Methods:
        __init__(model_id, key, secret, **kwargs):
            Initializes the LLM instance. Any additional keyword arguments
            (temperature, max_tokens, top_p, frequency_penalty, presence_penalty,
            etc.) are stored as defaults applied to every call.  Per-call params
            override these defaults.
        
        call(msg_list, params):
            Calls the appropriate API based on the service with the given message list and parameters.
        
        _normalize_messages(msg_list):
            Structural normalization only — coerces inputs into message dicts
            without changing roles.
        
        _map_roles(msg_list):
            Translates ThoughtFlow-internal roles (e.g. 'action', 'result')
            to provider-native role strings using PROVIDER_ROLE_MAP.
        
        _prepare_messages(msg_list):
            Convenience pipeline: _normalize_messages() then _map_roles().
            All _call_* methods use this.
        
        _call_openai(msg_list, params):
            Sends a request to the OpenAI API with the specified messages and parameters.
        
        _call_groq(msg_list, params):
            Sends a request to the Groq API with the specified messages and parameters.
        
        _call_anthropic(msg_list, params):
            Sends a request to the Anthropic API with the specified messages and parameters.

        _call_ollama(msg_list, params):
            Sends a request to the Ollama API with the specified messages and parameters.
        
        _send_request(url, data, headers):
            Helper function to send HTTP requests to the specified URL with data and headers.
    """
    def __init__(self, model_id='', key='API_KEY', secret='API_SECRET', **kwargs):
        """
        Initialize an LLM client with a ``service:model`` identifier, credentials, and defaults.

        Args:
            model_id (str): Provider and model slug (e.g. ``'openai:gpt-4o'``,
                ``'anthropic:claude-3-5-sonnet-20241022'``, ``'ollama:llama3.2'``).
            key (str): Provider API key (not required for local ``ollama``).
            secret (str): Optional secondary credential.
            **kwargs: Constructor options, split into four groups:

                Reserved client options, never stored in ``default_params`` and
                never sent on the wire: ``request_timeout`` (default 120),
                ``on_usage``, ``record``, ``allow_reasoning_fallback``, and
                ``raise_errors``. With ``raise_errors=True``, ``call`` raises a
                ``ChatError`` (also named ``LLMError``) for a failed request in
                place of returning an empty result. Default False.

                Resilience options, all off by default: ``retry`` (a number of
                retries or a policy dict, see ``parse_retry``), ``deadline_s``
                (wall-clock budget for a whole call, retries included),
                ``stall_s`` (longest silence allowed while streaming), and
                ``on_rejected_param="strip_once"`` (drop a parameter the
                provider rejects by name and send once more).

                Accounting options, all off by default: ``prices`` (cost per
                million tokens, used when the provider reports none),
                ``ledger`` (a ``UsageLedger`` shared across clients), and
                ``calibrator`` (a ``TokenCalibrator`` to train).

                Wire options, off by default: ``profile`` (a dict of per-model
                facts, see ``check_profile``) and ``redact`` (a function given
                a copy of each outgoing message that returns what to send).

                ``dialect`` (a ``ChatDialect``) tells ``chat()`` how to talk to
                a provider it does not know. ``api="responses"`` sends an
                ``openai`` client's ``chat()`` to the Responses API.

                Transport options, kept out of the JSON body: ``base_url``
                (``openai``, ``openrouter``, and ``groq``), ``extra_headers``,
                ``referer``, ``title``, ``ollama_url``.

                ``default_params``: a dict of defaults merged first. Explicit
                keywords win when the same name appears in both places.

                Any other keyword is a default wire model parameter
                (``temperature``, ``max_tokens``, and so on).

                These names emit a ``UserWarning`` because they are easy to
                confuse with client options from other libraries:
                ``timeout`` (use ``request_timeout``), ``api_key`` (use
                ``key``), ``max_retries``, and ``retries`` (use ``retry``). ``api_key`` is then discarded so a secret never
                reaches a request body. The others are kept as ordinary
                defaults, as in earlier releases.
        """
        # Parse model ID on the first colon so local tags like "ollama:mistral:7b" survive intact
        if ':' not in model_id: model_id = 'openai:gpt-4-turbo'
        
        service, model = model_id.split(':', 1)
        self.service = service
        self.model = model
        self.api_key = key
        self.api_secret = secret
        self.last_params = {}
        self.default_params = {}
        self.last_error = None
        self.last_usage = None
        self.last_finish_reason = None
        self.request_timeout = 120
        self.on_usage = None
        self.allow_reasoning_fallback = False
        self._usage_lock = threading.Lock()
        self._usage = _empty_usage_ledger()
        self.cassette_path = None
        self.cassette_mode = None

        # Reserved client keys — never stored in default_params or sent on wire
        self._record_memory = kwargs.pop('record', None)
        if 'request_timeout' in kwargs:
            self.request_timeout = kwargs.pop('request_timeout')
        if 'on_usage' in kwargs:
            self.on_usage = kwargs.pop('on_usage')
        if 'allow_reasoning_fallback' in kwargs:
            self.allow_reasoning_fallback = bool(kwargs.pop('allow_reasoning_fallback'))

        # default_params= is the natural name for the attribute, so accept it
        # and merge. Explicit keywords win when both name the same setting.
        defaults = kwargs.pop('default_params', None)
        if defaults is not None:
            if not isinstance(defaults, dict):
                raise TypeError("default_params must be a dict")
            for name, value in defaults.items():
                kwargs.setdefault(name, value)

        # Popped after the merge so default_params= can carry it too
        self.raise_errors = bool(kwargs.pop('raise_errors', False))
        # The latest failure on each thread, for call() to raise when asked to
        self._local = threading.local()
        self.retry = parse_retry(kwargs.pop('retry', None))
        self.deadline_s = check_seconds('deadline_s', kwargs.pop('deadline_s', None))
        self.stall_s = check_seconds('stall_s', kwargs.pop('stall_s', None))
        self.on_rejected_param = kwargs.pop('on_rejected_param', None)
        if self.on_rejected_param not in (None, "strip_once"):
            raise ValueError("on_rejected_param must be None or 'strip_once'")
        self._rejected_params = set()
        self.prices = check_prices(kwargs.pop('prices', None))
        self.ledger = kwargs.pop('ledger', None)
        self.calibrator = kwargs.pop('calibrator', None)
        if self.prices:
            self._usage["unpriced_calls"] = 0
        self.profile = check_profile(kwargs.pop('profile', None))
        self.redact = kwargs.pop('redact', None)
        self.dialect = kwargs.pop('dialect', None)
        self.api = kwargs.pop('api', None)
        if self.api is not None and (self.api != "responses" or self.service != "openai"):
            raise ValueError("api must be None, or 'responses' on the openai service")

        # Catch a short list of misspellings. Validating every model parameter
        # would break whenever a provider adds a new one.
        for name, right in LLM_MISNAMED_OPTIONS.items():
            if name not in kwargs:
                continue
            if right:
                hint = " Did you mean {!r}?".format(right)
            else:
                hint = " LLM has no retry option."
            warnings.warn(
                "{!r} is not an LLM option.{}".format(name, hint),
                UserWarning,
                stacklevel=2,
            )
            if name == "api_key":
                del kwargs[name]

        # Model + transport kwargs (transport split out at call time via split_call_params)
        for k, v in kwargs.items():
            if k in LLM_RESERVED_KEYS:
                continue
            if v is not None:
                self.default_params[k] = v

    def __call__(self, *args, **kwargs):
        """
        Call the instance as a function; the same arguments as ``call``.

        Example:
            >>> llm([{"role": "user", "content": "Hello"}])
            ['Hi there!']
        """
        return self.call(*args, **kwargs)

    @property
    def usage(self):
        """
        Return cumulative token and cost usage across all calls on this LLM instance.

        Thread-safe snapshot dictionary with keys ``calls``, ``prompt_tokens``,
        ``completion_tokens``, ``total_tokens``, ``reasoning_tokens``,
        ``cached_tokens``, and ``cost``.

        Returns:
            dict: Defensive copy of the cumulative usage counters.

        Example:
            >>> llm.call([{"role": "user", "content": "Hello"}])
            >>> llm.usage["calls"]
            1
        """
        with self._usage_lock:
            return dict(self._usage)

    def reset_usage(self):
        """
        Reset cumulative ``llm.usage`` counters back to zero.

        Returns:
            LLM: ``self`` for chaining.
        """
        with self._usage_lock:
            self._usage = _empty_usage_ledger()
            if self.prices:
                self._usage["unpriced_calls"] = 0
        return self

    def _take_usage(self, record):
        """
        Account for one successful reply: totals, ledger, and callbacks.

        Args:
            record (dict or None): Normalized usage, or None when the provider
                sent none. With ``prices`` set, a record lacking a cost gets one.
        """
        if self.prices:
            if not record:
                with self._usage_lock:
                    self._usage["unpriced_calls"] += 1
            elif record.get("cost") is None:
                record["cost"] = price_usage(record, self.prices)
        self.last_usage = record
        self._accumulate_usage(record)
        if not record:
            return
        if self.ledger is not None:
            self.ledger.add(record)
        if self.calibrator is not None:
            chars = getattr(self._local, "prompt_chars", None)
            self.calibrator.observe(self.model, chars, standard_usage(record)["prompt_tokens"])
        if self.on_usage and callable(self.on_usage):
            self.on_usage(record)

    def _redacted(self, messages):
        """
        Run the ``redact`` hook over outgoing messages.

        The hook gets copies, so the caller's transcript is never changed.
        Returns ``messages`` itself when there is no hook.
        """
        if self.redact is None:
            return messages
        cleaned = []
        for message in messages:
            if not isinstance(message, dict):
                message = {"role": "user", "content": str(message)}
            cleaned.append(self.redact(copy.deepcopy(message)))
        return cleaned

    @property
    def supports_chat(self):
        """
        True when ``chat`` is known to work because a ``dialect`` was given.

        None means "decide by the service name", which is how ``AGENT`` treats
        clients that do not say.
        """
        return True if self.dialect is not None else None

    def _chat_dialect(self):
        """
        The dialect ``chat`` speaks for this client.

        Raises:
            ValueError: No dialect given and the service is not supported.
        """
        if self.dialect is not None:
            return self.dialect
        if self.api == "responses":
            return OpenAIResponsesDialect()
        if self.service == "anthropic":
            return AnthropicDialect()
        if self.service == "gemini":
            return GeminiDialect()
        if self.service in CHAT_SERVICES:
            return OpenAIDialect()
        raise ValueError(
            "LLM.chat supports the openai, openrouter, groq and ollama services, "
            "not '{}'.".format(self.service)
        )

    def _note_prompt_size(self, messages, tools=None):
        """Remember how much text this thread is sending, for the calibrator."""
        if self.calibrator is not None:
            self._local.prompt_chars = prompt_chars(messages, tools)

    def _accumulate_usage(self, usage_record):
        """Thread-safely fold one call's normalized usage into ``self._usage``."""
        if not isinstance(usage_record, dict) or not usage_record:
            return
        with self._usage_lock:
            _accumulate_usage_into(self._usage, usage_record)

    def save_cassette(self):
        """
        Flush recorded exchanges to ``self.cassette_path`` when in cassette record mode.

        Safe no-op when this client was not created in ``LLM.cassette`` record mode.

        Returns:
            LLM: ``self`` for chaining.
        """
        if self.cassette_mode == "record" and self.cassette_path and self._record_memory is not None:
            _atomic_write_json_memory(self._record_memory, self.cassette_path)
        return self

    def __enter__(self):
        """Support ``with LLM.cassette(...) as llm:`` context management."""
        return self

    def __exit__(self, exc_type, exc, tb):
        """Flush any cassette recording atomically on context exit."""
        self.save_cassette()
        return False

    def record(self, memory):
        """
        Start recording every exchange into the given MEMORY.

        Each subsequent call() appends an exchange event (request + response,
        keyed by content hash) to the memory. Save the memory and use
        LLM.replay() to re-run the flow deterministically without the network.

        Args:
            memory: A MEMORY instance, or None to stop recording.

        Returns:
            self (for chaining: ``llm = LLM(...).record(memory)``).
        """
        self._record_memory = memory
        return self

    def _request_signature(self, msg_list, params, output_schema):
        """Build the canonical (key, request) pair for an exchange.

        Messages are structurally normalized but NOT provider-role-mapped,
        and transport-only params are excluded — so the key depends purely
        on logical content and survives endpoint changes.
        """
        clean_params = {
            k: v for k, v in params.items() if k not in TRANSPORT_PARAM_KEYS
        }
        request = {
            'messages': strip_cache_markers(self._normalize_messages(msg_list)),
            'params': clean_params,
            'output_schema': output_schema,
        }
        key = exchange_key(self.service, self.model, request)
        return key, request

    def _clean_default_params(self):
        """Return constructor ``default_params`` stripped of transport-only keys."""
        return {
            k: v for k, v in self.default_params.items() if k not in TRANSPORT_PARAM_KEYS
        }

    def _record_exchange(self, key, request, choices):
        """Append one exchange event (and usage emit) to the recording memory."""
        if self._record_memory is None:
            return
        self._record_memory.add_exchange(
            kind='chat',
            key=key,
            service=self.service,
            model=self.model,
            request=request,
            response=list(choices),
            usage=self.last_usage,
            default_params=self._clean_default_params(),
        )
        if self.last_usage and hasattr(self._record_memory, "emit"):
            self._record_memory.emit("usage", dict(self.last_usage, kind="call"))
        self.save_cassette()

    def _record_stream(self, gen, key, request):
        """Wrap a streaming generator so the joined text is recorded on completion."""
        chunks = []
        for chunk in gen:
            chunks.append(chunk)
            yield chunk
        self._record_exchange(key, request, ["".join(chunks)])

    @classmethod
    def replay(cls, memory, on_miss='raise', model_id=None, **kwargs):
        """
        Build a ReplayLLM that serves responses recorded in the given MEMORY.

        The returned object is call-compatible with LLM, so it can be handed
        to any THOUGHT, AGENT, or WORKFLOW in place of a live model. Requests
        are matched by content hash, and recorded constructor sampling params
        are adopted automatically so callers do not need to copy
        ``default_params`` manually.

        Args:
            memory: A MEMORY containing recorded exchanges (see LLM.record).
            on_miss: 'raise' (default) to fail loudly on an unrecorded
                request, or a live LLM instance to fall back to.
            model_id: 'service:model' to replay as. Only needed when the
                memory contains recordings from more than one model.
            **kwargs: Optional explicit parameter overrides on top of the
                adopted recording defaults.

        Returns:
            ReplayLLM

        Example:
            >>> recorded = MEMORY.from_json('session.json')
            >>> llm = LLM.replay(recorded)
            >>> memory = my_flow(MEMORY(), llm)   # deterministic, offline
        """
        return ReplayLLM(memory, on_miss=on_miss, model_id=model_id, **kwargs)

    @classmethod
    def cassette(cls, path, live=None, on_miss='raise', model_id=None, **kwargs):
        """
        Record if ``path`` does not exist yet; otherwise replay deterministically from ``path``.

        Eliminates test-suite boilerplate around ``LLM.record`` and ``LLM.replay``.
        Works both as a plain assignment (auto-flushing atomically after every
        recorded exchange) and as a ``with LLM.cassette(...) as llm:`` context
        manager.

        Args:
            path (str or os.PathLike): JSON file path storing the recorded MEMORY.
            live (LLM or callable, optional): Live ``LLM`` instance or zero-arg
                factory ``() -> LLM`` invoked only when ``path`` is missing.
                May be left out when ``model_id`` is given; a plain ``LLM`` is
                then built from ``model_id`` and ``**kwargs``.
            on_miss: Passed to ``LLM.replay`` when replaying (default ``'raise'``).
            model_id (str, optional): Passed to ``LLM.replay`` when multi-model.
            **kwargs: Optional parameter overrides passed to ``LLM.replay``.

        Returns:
            LLM: Either a ``ReplayLLM`` (when ``path`` exists) or the live ``LLM``
            configured to record and flush atomically to ``path``.

        Raises:
            ValueError: When ``path`` does not exist and ``live`` is None.
            TypeError: When ``live`` does not resolve to an ``LLM`` instance.

        Example:
            >>> llm = LLM.cassette(
            ...     "tests/cassettes/greeting.json",
            ...     live=lambda: LLM("openai:gpt-4o", temperature=0.0),
            ... )
        """
        from thoughtflow.memory import MEMORY

        target = os.fspath(path)
        if os.path.isfile(target):
            if live is None:
                # The short form passes credentials for recording; replay needs
                # none, and ReplayLLM supplies its own placeholder key
                kwargs.pop("key", None)
                kwargs.pop("secret", None)
            recorded = MEMORY.from_json(target)
            replayer = cls.replay(recorded, on_miss=on_miss, model_id=model_id, **kwargs)
            replayer.cassette_path = target
            replayer.cassette_mode = "replay"
            return replayer

        if live is None and model_id is not None:
            # LLM, not cls: provider subclasses take other constructor arguments
            live = LLM(model_id, **kwargs)
        if live is None:
            raise ValueError(
                "Cassette file {!r} does not exist and no 'live' LLM or factory was provided.".format(
                    target
                )
            )
        # An LLM instance is callable too, so it must not be mistaken for a factory
        if isinstance(live, LLM) or not callable(live):
            client = live
        else:
            client = live()
        if not isinstance(client, LLM):
            raise TypeError(
                "'live' must be an LLM instance or a callable returning an LLM, got {}.".format(
                    type(client).__name__
                )
            )
        cassette_mem = MEMORY()
        client.record(cassette_mem)
        client.cassette_path = target
        client.cassette_mode = "record"
        return client

    def _normalize_messages(self, msg_list):
        """
        Structural normalization only — coerces inputs into message dicts.

        Roles are passed through exactly as provided; no provider-specific
        translation happens here.  Use _prepare_messages() to also apply
        provider role mapping.

        Accepts:
            - list[str] -> converts to [{'role':'user','content': str}, ...]
            - list[dict] with 'role' and 'content' -> passes through unchanged
            - list[dict] with only 'content' -> assumes role='user'

        Returns:
            list[{'role': str, 'content': str or list[...]}]
        """
        norm = []
        for m in msg_list:
            if isinstance(m, dict):
                role = m.get("role", "user")
                content = m.get("content", "")
                if content is None:
                    content = ""
                entry = {"role": role, "content": content}
                if m.get("tool_calls"):
                    entry["tool_calls"] = list(m["tool_calls"])
                if m.get("tool_call_id"):
                    entry["tool_call_id"] = m["tool_call_id"]
                if m.get("name"):
                    entry["name"] = m["name"]
                if m.get("cache"):
                    entry["cache"] = True
                norm.append(entry)
            else:
                # treat as plain user text
                norm.append({"role": "user", "content": str(m)})
        return norm

    def _map_roles(self, msg_list):
        """
        Translate ThoughtFlow roles to provider-native role strings.

        Uses the PROVIDER_ROLE_MAP lookup for the current service.  Roles
        without an explicit mapping entry pass through unchanged — if the
        provider rejects them, the API error is surfaced honestly rather
        than the role being silently dropped or rewritten.

        Args:
            msg_list: List of normalised message dicts (from _normalize_messages).

        Returns:
            list[dict]: New message dicts with translated roles.
        """
        role_map = PROVIDER_ROLE_MAP.get(self.service, {})
        if not role_map:
            return msg_list
        mapped = []
        for m in msg_list:
            m_copy = dict(m)
            m_copy["role"] = role_map.get(m["role"], m["role"])
            mapped.append(m_copy)
        return mapped

    def _pair_tool_messages(self, msg_list):
        """
        Rewrite text-protocol ``action`` / ``result`` pairs as native tool turns.

        The text agent loop records a tool request as an ``action`` message and
        its output as a ``result`` message. Where both roles map to ``tool``,
        sending them as they are gives the provider tool output that no
        assistant message asked for, which some model templates discard. Each
        adjacent, well-formed pair therefore becomes an assistant ``tool_calls``
        message followed by the ``tool`` message answering it.

        This only shapes the outgoing request: MEMORY keeps its roles, and
        record/replay keys are computed from the unpaired messages. Anything
        that is not a matching pair is left for ``_map_roles`` to handle.

        Args:
            msg_list (list): Normalised message dicts.

        Returns:
            list[dict]: A new list, or ``msg_list`` itself when this service
                does not send ``action`` messages as ``tool``.

        Example:
            >>> llm = LLM("openai:gpt-4o", key="k")
            >>> paired = llm._pair_tool_messages([
            ...     {"role": "action", "content": '{"tool_call": {"name": "f", "arguments": {}}}'},
            ...     {"role": "result", "content": '{"name": "f", "result": "22"}'},
            ... ])
            >>> [m["role"] for m in paired]
            ['assistant', 'tool']
        """
        if PROVIDER_ROLE_MAP.get(self.service, {}).get("action") != "tool":
            return msg_list

        paired = []
        index = 0
        while index < len(msg_list):
            action = msg_list[index]
            result = msg_list[index + 1] if index + 1 < len(msg_list) else None
            turn = self._tool_turn(action, result, "call_{}".format(index))
            if turn is None:
                paired.append(action)
                index += 1
            else:
                paired.extend(turn)
                index += 2
        return paired

    def _tool_turn(self, action, result, call_id):
        """
        Build the two provider messages for one ``action`` / ``result`` pair.

        Args:
            action (dict): Candidate ``action`` message.
            result (dict): The message that follows it, or None.
            call_id (str): Id linking the call to its answer. It comes from the
                message position, so identical histories give identical requests.

        Returns:
            list[dict]: ``[assistant_message, tool_message]``, or None when the
                two messages are not a matching text-protocol pair.
        """
        if result is None or action["role"] != "action" or result["role"] != "result":
            return None
        try:
            request = json.loads(action["content"])["tool_call"]
            answer = json.loads(result["content"])
            name = request["name"]
            arguments = request["arguments"]
            output = answer["result"]
            matched = answer["name"] == name
        except (KeyError, TypeError, ValueError):
            # Hand-written or foreign content; leave it exactly as it was
            return None
        if not matched:
            return None
        if not isinstance(output, str):
            output = json.dumps(output)

        # Ollama's native /api/chat takes object arguments and names the tool;
        # OpenAI-style APIs take a JSON string and link the answer by id.
        if self.service == "ollama":
            call = {"function": {"name": name, "arguments": arguments}}
            reply = {"role": "tool", "content": output, "tool_name": name}
        else:
            function = {"name": name, "arguments": json.dumps(arguments)}
            call = {"id": call_id, "type": "function", "function": function}
            reply = {"role": "tool", "content": output, "tool_call_id": call_id}

        # dict(...) keeps flags such as ``cache`` from the original messages
        assistant = dict(action, role="assistant", content="", tool_calls=[call])
        return [assistant, reply]

    def _prepare_messages(self, msg_list):
        """
        Normalise structure, pair tool turns, then translate roles.

        Convenience pipeline: _normalize_messages() (structural), then
        _pair_tool_messages() and _map_roles() (both provider-aware).  All
        _call_* methods should use this instead of calling
        _normalize_messages() directly.

        Args:
            msg_list: Raw messages (strings, dicts, or a mix).

        Returns:
            list[dict]: Provider-ready message dicts.
        """
        normalized = self._normalize_messages(msg_list)
        paired = self._pair_tool_messages(normalized)
        return self._map_roles(paired)

    def _prepare_messages_for_provider(self, msg_list):
        """
        Full message pipeline: normalize, map roles, apply cache wire adapters.

        All network _call_* methods use this so cache=True markers reach the
        provider in native form.
        """
        mapped = self._prepare_messages(msg_list)
        return apply_cache_markers(mapped, self.service)

    def _extract_message_text(self, message, allow_reasoning=None):
        """
        Extract user-visible assistant content from a provider message dict.

        By default, chain-of-thought ``reasoning`` / ``reasoning_content`` is NOT
        returned when ``content`` is empty so truncated replies do not masquerade
        as valid answers. Set ``allow_reasoning_fallback=True`` on the LLM (or
        per call) when targeting hosts that place final answers in ``reasoning``.
        """
        if allow_reasoning is None:
            allow_reasoning = self.allow_reasoning_fallback
        if not isinstance(message, dict):
            return str(message or "").strip()
        content = message.get("content")
        if content is not None and content != "":
            if isinstance(content, str):
                text = content.strip()
                if text:
                    return text
            else:
                return str(content).strip()
        if allow_reasoning:
            reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
            return str(reasoning).strip()
        return ""

    @staticmethod
    def _normalize_finish_reason(raw_reason):
        """Map provider-specific stop reasons onto canonical strings."""
        if not raw_reason:
            return None
        r = str(raw_reason)
        low = r.lower()
        if low in ("end_turn", "stop_sequence", "stop"):
            return "stop"
        if low in ("max_tokens", "max_output_tokens", "length"):
            return "length"
        if low in ("tool_use", "tool_calls", "function_call"):
            return "tool_calls"
        return low

    def _resolve_openai_transport(self, transport):
        """
        Build OpenAI-compatible URL and headers from transport context.

        Transport keys (base_url, extra_headers) never enter JSON bodies —
        they are split out by split_call_params before _call_* runs.
        """
        transport = transport or {}
        base_url = transport.get('base_url')
        extra_headers = transport.get('extra_headers')

        if base_url:
            url = base_url.rstrip('/') + '/chat/completions'
        else:
            url = "https://api.openai.com/v1/chat/completions"

        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        return url, headers, bool(base_url)

    @staticmethod
    def _schema_prompt_instruction(output_schema):
        """Build a system message instructing the model to return schema-conforming JSON.

        Used as a fallback for OpenAI-compatible servers that do not support
        the native response_format json_schema mechanism.
        """
        return {
            "role": "system",
            "content": (
                "You must respond with ONLY valid JSON (no markdown, no explanation) "
                "conforming to this JSON Schema:\n"
                + json.dumps(output_schema, separators=(',', ':'))
            ),
        }

    def call(self, msg_list, params={}, output_schema=None, stream=False):
        """
        Call the appropriate LLM API with the given messages and parameters.

        Args:
            msg_list (list): Messages to send to the LLM.
            params (dict): Provider-specific parameters (temperature, max_tokens,
                top_p, frequency_penalty, presence_penalty, etc.).  Per-call
                values override any defaults set in the constructor.
            output_schema (dict, optional): JSON Schema dict to enforce structured
                output. When provided, the LLM is constrained to return JSON
                matching this schema via the provider's native structured output
                mechanism (response_format for OpenAI/Groq/OpenRouter, tool-use
                wrapping for Anthropic). Providers without native support fall back
                to prompt injection.
            stream (bool): If True, return a generator yielding response chunks
                instead of waiting for the full response. Defaults to False.

        Returns:
            list[str]: Response strings (one per choice) when stream=False.
            generator: Yields string chunks when stream=True.
        """
        msg_list = drop_provider_state(self._redacted(msg_list))
        merged = merge_call_params(self.default_params, params)
        self.last_params = dict(merged)
        allow_reasoning = merged.pop("allow_reasoning_fallback", self.allow_reasoning_fallback)
        wire_params, transport = split_call_params(merged)
        apply_profile(wire_params, self.service, self.profile)
        normalize_reasoning_params(wire_params, self.service)
        self.last_finish_reason = None

        requested_n = wire_params.get("n")
        if requested_n is not None:
            if isinstance(requested_n, bool) or not isinstance(requested_n, int) or requested_n < 1:
                raise ValueError("Parameter 'n' must be a positive integer, got {!r}.".format(requested_n))
            if requested_n > 1:
                if stream:
                    raise ValueError("Streaming does not support params={'n': > 1}.")
                if self.service in ("anthropic", "ollama", "groq"):
                    raise ValueError(
                        "Service '{}' does not support multiple completions (n={}).".format(
                            self.service, requested_n
                        )
                    )

        # Compute the exchange signature up front (params are mutated by the
        # provider methods) so recording sees the canonical request.
        recording = self._record_memory is not None
        if recording:
            key, request = self._request_signature(msg_list, merged, output_schema)

        self._local.failure = None
        self._drop_rejected(wire_params)
        self._note_prompt_size(msg_list)
        if stream:
            if self.retry or self.on_rejected_param or self.deadline_s or self.stall_s:
                gen = self._resilient_stream(msg_list, wire_params, transport, output_schema)
            else:
                gen = self._stream(msg_list, wire_params, transport, output_schema)
            if self.raise_errors:
                gen = self._raise_after_stream(gen)
            if recording:
                return self._record_stream(gen, key, request)
            return gen

        call_params = dict(wire_params)
        call_params["_allow_reasoning_fallback"] = bool(allow_reasoning)
        if output_schema:
            call_params['_output_schema'] = output_schema

        deadline = self._new_deadline()
        outcome = {}

        def send():
            """One request. The provider methods pop keys, so give them a copy."""
            self._local.failure = None
            self._local.watch = new_watch(self.deadline_s, deadline, None)
            try:
                outcome["choices"] = self._dispatch_call(msg_list, dict(call_params), transport)
            finally:
                self._local.watch = None
            # Raised here, after the provider method, so one that tries a second
            # key or endpoint has had its chance to succeed
            if self.raise_errors or self.retry or self.on_rejected_param:
                self._raise_failure()
            return outcome["choices"]

        try:
            choices = with_retries(
                self.retry, lambda: self._strip_once(send, call_params), deadline=deadline)
        except ChatError:
            if self.raise_errors or "choices" not in outcome:
                raise
            choices = outcome["choices"]

        if recording:
            self._record_exchange(key, request, choices)
        return choices

    def _dispatch_call(self, msg_list, params, transport):
        """Send one non-streaming request through this service's provider method."""
        if self.service == 'openai':
            return self._call_openai(msg_list, params, transport)
        if self.service == 'groq':
            return self._call_groq(msg_list, params, transport)
        if self.service == 'anthropic':
            return self._call_anthropic(msg_list, params, transport)
        if self.service == 'ollama':
            return self._call_ollama(msg_list, params, transport)
        if self.service == 'gemini':
            return self._call_gemini(msg_list, params, transport)
        if self.service == 'openrouter':
            return self._call_openrouter(msg_list, params, transport)
        raise ValueError("Unsupported service '{}'.".format(self.service))

    def _new_deadline(self):
        """The ``time.monotonic`` value this call must not pass, or None."""
        if self.deadline_s is None:
            return None
        return time.monotonic() + self.deadline_s

    def _drop_rejected(self, wire):
        """Remove parameters this provider has already rejected by name."""
        for name in self._rejected_params:
            wire.pop(name, None)

    def _strip_once(self, send, wire):
        """
        Run ``send``, and on a named bad parameter remove it and send again.

        Does nothing beyond ``send()`` unless ``on_rejected_param`` is set.

        Args:
            send (callable): Builds its request from ``wire`` each time.
            wire (dict): Mutable wire parameters.
        """
        if self.on_rejected_param is None:
            return send()
        try:
            return send()
        except ChatError as exc:
            name = find_rejected_param(exc, wire)
            if name is None:
                raise
            del wire[name]
            self._rejected_params.add(name)
            return send()

    def _resilient_stream(self, msg_list, wire, transport, output_schema):
        """
        ``_stream`` with limits and retries. Once text is out, nothing is resent.
        """
        deadline = self._new_deadline()
        # Anthropic and Gemini answer in one piece here, so they cannot stall
        stall_s = None if self.service in ("anthropic", "gemini") else self.stall_s

        def start():
            """Send one request and read up to its first chunk."""
            self._local.failure = None
            self._local.watch = new_watch(self.deadline_s, deadline, stall_s)
            try:
                chunks = self._stream(msg_list, dict(wire), transport, output_schema)
                for first in chunks:
                    if first or self._local.failure is None:
                        return first, chunks
                self._raise_failure()
                return None, chunks
            finally:
                self._local.watch = None

        try:
            first, chunks = with_retries(
                self.retry, lambda: self._strip_once(start, wire), deadline=deadline)
        except ChatError:
            if self.raise_errors:
                raise
            return
        if first is not None:
            yield first
            yield from chunks

    def _note_failure(self, message, **details):
        """Keep this thread's latest ``call()`` failure as a ``ChatError``."""
        self._local.failure = ChatError(message, **details)

    def _raise_failure(self):
        """Raise the failure noted by the request just made, when there was one."""
        failure = getattr(self._local, "failure", None)
        if failure is not None:
            self._local.failure = None
            raise failure

    def _raise_after_stream(self, gen):
        """Pass a text stream through, then raise if the request failed."""
        for chunk in gen:
            yield chunk
        self._raise_failure()

    # ------------------------------------------------------------------
    # Structured chat (see thoughtflow/llm_chat.py for the full contract)
    # ------------------------------------------------------------------

    def chat(self, messages, tools=None, params=None, stream=False, cancel=None,
             on_event=None, cache=None):
        """
        Structured chat completion: native tool calls, separate reasoning, usage.

        ``call`` returns a list of strings. ``chat`` returns the whole assistant
        message as one dict, which is what an agent loop needs. Messages are
        OpenAI-format dicts passed through verbatim (assistant ``tool_calls`` and
        ``tool`` results included), and ``tools`` is the OpenAI function-calling
        list (``TOOL.to_schema()`` produces one entry).

        Args:
            messages (list[dict]): OpenAI-format messages.
            tools (list[dict], optional): Tool declarations.
            params (dict, optional): Per-call model and transport params, merged
                over the constructor defaults exactly like ``call``.
            stream (bool): If True, return a generator of event dicts that ends
                with a ``done`` event carrying the final message.
            cancel (threading.Event, optional): Set it from another thread to
                abort. The socket is shut down at once. A stream ends with a
                ``done`` event whose ``finish_reason`` is ``"aborted"``; a
                non-streaming call returns an aborted message.
            on_event (callable, optional): Called with each stream event while
                the call streams; ``chat`` then returns the final message dict.
                An exception from it closes the connection and propagates.
            cache (str, optional): ``"auto"`` marks the system prompt, tools,
                and newest message for provider prompt caching where the
                provider uses explicit markers. Messages marked ``cache=True``
                are honored either way.

        Returns:
            dict or generator: The message dict (``stream=False``) or the event
            generator (``stream=True``). See ``thoughtflow.llm_chat``.

        Raises:
            ValueError: Service not supported by ``chat``.
            ChatError: Failed request. ``retryable`` says whether to try again.

        Example:
            >>> message = llm.chat([{"role": "user", "content": "Read a.py"}], tools=[tool.to_schema()])
            >>> message["tool_calls"][0]["name"]
            'read'
        """
        dialect = self._chat_dialect()
        messages = self._redacted(messages)
        messages = mark_for_cache(messages, self.service, cache)
        merged = merge_call_params(self.default_params, params or {})
        self.last_params = dict(merged)
        wire_params, transport = split_call_params(merged)
        apply_profile(wire_params, self.service, self.profile)
        dialect.prepare_wire(self, wire_params)

        key = request = None
        if self._record_memory is not None:
            key, request = self._chat_signature(messages, tools, merged)

        self._drop_rejected(wire_params)
        self._note_prompt_size(messages, tools)
        streaming = stream or on_event is not None
        deadline = self._new_deadline()

        def send():
            """Build the body from the current parameters and send it once."""
            declared = tools
            if tools and cache == "auto" and self.service == "anthropic":
                # A breakpoint on the last tool covers the whole tool list
                declared = list(tools[:-1]) + [dict(tools[-1], cache=True)]
            url, headers, payload = dialect.build_request(
                self, messages, declared, dict(wire_params), transport, streaming)
            body = json.dumps(payload).encode("utf-8")
            watch = new_watch(self.deadline_s, deadline, self.stall_s if streaming else None)
            if streaming:
                return self._chat_stream(url, headers, body, cancel, watch, dialect)
            return self._chat_once(url, headers, body, cancel, watch, dialect)

        if streaming:
            if self.retry or self.on_rejected_param:
                events = self._resilient_chat_stream(send, wire_params, cancel, deadline)
            else:
                events = send()
            if key is not None:
                events = self._record_chat_stream(events, key, request)
            if on_event is not None:
                return self._deliver_events(events, on_event)
            return events

        try:
            message = with_retries(
                self.retry, lambda: self._strip_once(send, wire_params), cancel, deadline)
        except ChatError as exc:
            # Cancelled while waiting to retry
            if exc.status != "aborted":
                raise
            message = build_message(self.service, self.model, "", "", [], "aborted", None)
        if key is not None:
            self._record_chat_message(key, request, message)
        return message

    def _resilient_chat_stream(self, send, wire, cancel, deadline):
        """Retry a chat stream, but only until its first event."""
        def start():
            """Open a stream and read its first event."""
            events = send()
            return next(events), events

        try:
            first, events = with_retries(
                self.retry, lambda: self._strip_once(start, wire), cancel, deadline)
        except ChatError as exc:
            if exc.status != "aborted":
                raise
            message = build_message(self.service, self.model, "", "", [], "aborted", None)
            yield {"type": "done", "message": message}
            return
        yield first
        yield from events

    @staticmethod
    def _deliver_events(events, on_event):
        """Feed each event to ``on_event`` and return the final message."""
        message = None
        try:
            for event in events:
                on_event(event)
                if event["type"] == "done":
                    message = event["message"]
        finally:
            # Closes the connection when the callback raised part way through
            close = getattr(events, "close", None)
            if close:
                close()
        return message

    def _chat_signature(self, messages, tools, merged, strip=True):
        """
        Canonical (key, request) pair for a structured chat exchange.

        Cache markers are left out, so turning caching on does not change the
        key. ``strip=False`` gives the key that 0.3.3 and earlier recorded.
        """
        if strip:
            messages = strip_cache_markers(messages)
        clean_params = {k: v for k, v in merged.items() if k not in TRANSPORT_PARAM_KEYS}
        request = {"chat": True, "messages": messages, "tools": tools, "params": clean_params}
        return exchange_key(self.service, self.model, request), request

    def _record_chat_message(self, key, request, message):
        """Record one structured exchange (with usage) and emit usage on recording memory."""
        msg_usage = message.get("usage") if isinstance(message, dict) else None
        self._record_memory.add_exchange(
            kind='chat',
            key=key,
            service=self.service,
            model=self.model,
            request=request,
            response=[message],
            usage=msg_usage,
            default_params=self._clean_default_params(),
        )
        if msg_usage and hasattr(self._record_memory, "emit"):
            self._record_memory.emit("usage", dict(msg_usage, kind="chat"))
        self.save_cassette()

    def _record_chat_stream(self, events, key, request):
        """Pass events through and record the final message when ``done`` arrives."""
        for event in events:
            if event["type"] == "done":
                self._record_chat_message(key, request, event["message"])
            yield event

    def _note_chat_message(self, message):
        """Update ``last_error``, ``last_usage``, ``usage``, ``last_finish_reason`` and fire ``on_usage``."""
        self.last_error = None
        self.last_finish_reason = message.get("finish_reason")
        self._take_usage(message.get("usage"))

    def _chat_once(self, url, headers, body, cancel, watch=None, dialect=None):
        """One non-streaming chat request. Returns the message dict."""
        dialect = dialect or OpenAIDialect()
        try:
            connection, response, finished = open_chat_request(
                url, headers, body, self.request_timeout, cancel, watch)
        except ChatError as exc:
            exc = dialect.explain_error(exc)
            self.last_error = str(exc)[:500]
            self.last_usage = None
            if exc.status == "aborted":
                return build_message(self.service, self.model, "", "", [], "aborted", None)
            raise
        try:
            message = dialect.read_response(self, response)
            # A socket shut by the watcher can look like a complete body
            if watch is not None and watch["reason"]:
                raise expiry_error(watch)
        except (OSError, http.client.HTTPException) as exc:
            if cancel is not None and cancel.is_set():
                return build_message(self.service, self.model, "", "", [], "aborted", None)
            failure = expiry_error(watch) or ChatError(
                "Network error: {}".format(exc), retryable=True, kind=error_kind(None, exc))
            self.last_error = str(failure if watch else exc)[:500]
            raise failure
        except ChatError as exc:
            failure = expiry_error(watch) or exc
            self.last_error = str(failure)[:500]
            raise failure
        finally:
            finished.set()
            shutdown_connection(connection)
        self._note_chat_message(message)
        return message

    def _chat_stream(self, url, headers, body, cancel, watch=None, dialect=None):
        """Generator behind ``chat(stream=True)``. Yields events, ends with ``done``."""
        dialect = dialect or OpenAIDialect()
        state = dialect.new_state()
        try:
            connection, response, finished = open_chat_request(
                url, headers, body, self.request_timeout, cancel, watch)
        except ChatError as exc:
            exc = dialect.explain_error(exc)
            self.last_error = str(exc)[:500]
            if exc.status == "aborted":
                yield {"type": "done", "message": dialect.finish(self, state, True)}
                return
            raise
        aborted = False
        lines = response if watch is None else watched_lines(response, watch)
        try:
            for chunk in iter_stream_chunks(lines):
                for event in dialect.feed(state, chunk, False):
                    yield event
                if cancel is not None and cancel.is_set():
                    aborted = True
                    break
        except (OSError, http.client.HTTPException) as exc:
            if cancel is not None and cancel.is_set():
                aborted = True
            else:
                failure = expiry_error(watch) or ChatError(
                    "Network error: {}".format(exc), retryable=True, kind=error_kind(None, exc))
                self.last_error = str(failure if watch else exc)[:500]
                raise failure
        except ChatError as exc:
            failure = expiry_error(watch) or exc
            self.last_error = str(failure)[:500]
            raise failure
        finally:
            finished.set()
            shutdown_connection(connection)
        if cancel is not None and cancel.is_set():
            aborted = True
        # Cut off by the watcher before the model said it was done
        cut_off = watch is not None and watch["reason"] and state["finish_reason"] is None
        if cut_off and not aborted:
            failure = expiry_error(watch)
            self.last_error = str(failure)[:500]
            raise failure
        empty = not state["content"] and not state["reasoning"] and not state["tool_calls"]
        if empty and not aborted and state["finish_reason"] is None:
            self.last_error = "Stream ended with no content"
            raise ChatError("Stream ended with no content", retryable=True)
        message = dialect.finish(self, state, aborted)
        if message["finish_reason"] is None:
            message["finish_reason"] = "tool_calls" if message["tool_calls"] else "stop"
        self._note_chat_message(message)
        yield {"type": "done", "message": message}

    def _call_openai(self, msg_list, params, transport=None):
        url, headers, is_local = self._resolve_openai_transport(transport)
        output_schema = params.pop('_output_schema', None)
        allow_reasoning = params.pop('_allow_reasoning_fallback', self.allow_reasoning_fallback)

        messages = self._prepare_messages_for_provider(msg_list)
        if output_schema and is_local:
            messages = messages + [self._schema_prompt_instruction(output_schema)]

        payload = {
            "model": self.model,
            "messages": messages,
            **params
        }
        if output_schema and not is_local:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": output_schema.get("name", "response"),
                    "strict": True,
                    "schema": output_schema,
                },
            }

        data = json.dumps(payload).encode("utf-8")
        res = self._send_request(url, data, headers)
        raw_choices = res.get("choices", [])
        if raw_choices:
            self.last_finish_reason = self._normalize_finish_reason(
                raw_choices[0].get("finish_reason")
            )
        choices = [
            self._extract_message_text(a.get("message", {}), allow_reasoning=allow_reasoning)
            for a in raw_choices
        ]
        return choices

    def _call_groq(self, msg_list, params, transport=None):
        transport = transport or {}
        base_url = transport.get("base_url") or "https://api.groq.com/openai/v1"
        url = base_url.rstrip("/") + "/chat/completions"

        output_schema = params.pop('_output_schema', None)
        allow_reasoning = params.pop('_allow_reasoning_fallback', self.allow_reasoning_fallback)
        payload = {
            "model": self.model,
            "messages": self._prepare_messages_for_provider(msg_list),
            **params
        }
        if output_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": output_schema.get("name", "response"),
                    "strict": True,
                    "schema": output_schema,
                },
            }

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "User-Agent": "Groq/Python 0.9.0",
        }
        res = self._send_request(url, data, headers)
        raw_choices = res.get("choices", [])
        if raw_choices:
            self.last_finish_reason = self._normalize_finish_reason(
                raw_choices[0].get("finish_reason")
            )
        choices = [
            self._extract_message_text(a.get("message", {}), allow_reasoning=allow_reasoning)
            for a in raw_choices
        ]
        return choices

    def _split_system_messages(self, msg_list):
        """Extract system prompts for Anthropic's top-level ``system`` field."""
        system_parts = []
        system_messages = []
        conversation = []
        for msg in self._normalize_messages(msg_list):
            if msg.get("role") == "system":
                content = msg.get("content", "")
                if content:
                    system_messages.append(dict(msg))
                    if isinstance(content, str):
                        system_parts.append(content)
                    else:
                        system_parts.append(str(content))
            else:
                conversation.append(msg)
        return system_parts, system_messages, self._map_roles(conversation)

    def _call_anthropic(self, msg_list, params, transport=None):
        url = "https://api.anthropic.com/v1/messages"

        output_schema = params.pop('_output_schema', None)
        params.pop('_allow_reasoning_fallback', None)
        thinking = params.pop(THINKING_REQUEST_KEY, None)
        system_parts, system_messages, messages = self._split_system_messages(msg_list)
        messages = apply_cache_markers(messages, "anthropic")

        anthropic_params = pick_anthropic_wire_params(params)
        payload = {
            "model": self.model,
            # Thinking counts against the cap, so it needs a larger default
            "max_tokens": anthropic_params.get("max_tokens", 8192 if thinking else 1024),
            "messages": messages,
        }
        for key in ("temperature", "top_p", "top_k", "stop_sequences"):
            # Anthropic rejects sampling settings while thinking
            if key in anthropic_params and (key == "stop_sequences" or not thinking):
                payload[key] = anthropic_params[key]
        if thinking:
            payload.update(anthropic_thinking_fields(thinking, payload["max_tokens"]))

        system_value = format_anthropic_system(system_parts, system_messages)
        if system_value is not None:
            payload["system"] = system_value

        # Anthropic uses a tool-use pattern for structured output: define a
        # tool whose input_schema is the desired output shape, then force the
        # model to call it via tool_choice.
        if output_schema:
            schema_name = output_schema.get("name", "structured_response")
            payload["tools"] = [{
                "name": schema_name,
                "description": "Return a structured response matching the schema.",
                "input_schema": output_schema,
            }]
            payload["tool_choice"] = {"type": "tool", "name": schema_name}
            if thinking:
                # A forced tool is not allowed together with thinking
                payload["tool_choice"] = {"type": "auto"}

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        res = self._send_request(url, data, headers)
        self.last_finish_reason = self._normalize_finish_reason(res.get("stop_reason"))

        # When structured output is used, the response is in tool_use blocks
        if output_schema:
            choices = []
            for block in res.get("content", []):
                if block.get("type") == "tool_use":
                    choices.append(json.dumps(block.get("input", {})))
                elif block.get("type") == "text":
                    choices.append(block.get("text", ""))
            if thinking:
                # With an unforced tool the model may talk first; keep the answer
                used = [
                    json.dumps(block.get("input", {}))
                    for block in res.get("content", []) if block.get("type") == "tool_use"
                ]
                choices = used or choices
            return choices or [""]

        blocks = res.get("content", [])
        if thinking:
            # A thinking block would otherwise be an empty first choice
            blocks = [block for block in blocks if block.get("type") == "text"]
        choices = [c.get("text", "") for c in blocks]
        return choices

    def _call_gemini(self, msg_list, params, transport=None):
        """
        Calls Google Gemini/SVertexAI chat-supported models via REST API.
        Requires self.api_key to be set.
        """
        call_params = dict(params)
        call_params.pop('_output_schema', None)
        call_params.pop('_allow_reasoning_fallback', None)
        thinking = call_params.pop(THINKING_REQUEST_KEY, None)
        url = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent?key={}".format(self.model, self.api_key)
        gemini_msgs = []
        for m in self._prepare_messages_for_provider(msg_list):
            gemini_msgs.append({
                "role": m["role"],
                "parts": [{"text": str(m["content"])}] if isinstance(m["content"], str) else m["content"]
            })
        generation_config = build_gemini_generation_config(call_params)
        if thinking:
            generation_config["thinkingConfig"] = gemini_thinking_config(thinking)
        payload = {"contents": gemini_msgs}
        if generation_config:
            payload["generationConfig"] = generation_config
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }
        res = self._send_request(url, data, headers)
        candidates = res.get("candidates", [])
        if candidates:
            self.last_finish_reason = self._normalize_finish_reason(
                candidates[0].get("finishReason")
            )
        choices = []
        for cand in candidates:
            parts = cand.get("content", {}).get("parts", [])
            if thinking:
                parts = [p for p in parts if not p.get("thought")]
            text = "".join([p.get("text", "") for p in parts])
            choices.append(text)
        return choices

    def _call_openrouter(self, msg_list, params, transport=None):
        """
        Calls an LLM via the OpenRouter API. Requires self.api_key.
        API docs: https://openrouter.ai/docs
        Model list: https://openrouter.ai/docs#models
        """
        transport = transport or {}
        output_schema = params.pop('_output_schema', None)
        allow_reasoning = params.pop('_allow_reasoning_fallback', self.allow_reasoning_fallback)
        base_url = transport.get("base_url") or "https://openrouter.ai/api/v1"
        url = base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.model,
            "messages": self._prepare_messages_for_provider(msg_list),
            **params
        }
        if output_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": output_schema.get("name", "response"),
                    "strict": True,
                    "schema": output_schema,
                },
            }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "HTTP-Referer": transport.get("referer", "https://your-app.com"),
            "X-Title": transport.get("title", "ThoughtFlow"),
        }
        res = self._send_request(url, data, headers)
        raw_choices = res.get("choices", [])
        if raw_choices:
            self.last_finish_reason = self._normalize_finish_reason(
                raw_choices[0].get("finish_reason")
            )
        choices = [
            self._extract_message_text(a.get("message", {}), allow_reasoning=allow_reasoning)
            for a in raw_choices
        ]
        return choices

    def _call_ollama(self, msg_list, params, transport=None):
        """
        Calls a local model served via Ollama (http://localhost:11434 by default).
        Expects no authentication. Ollama messages format is like OpenAI's.
        """
        output_schema = params.pop('_output_schema', None)
        params.pop('_allow_reasoning_fallback', None)
        ollama_native_think(params)
        # split_call_params moves ollama_url out of params and into transport
        transport = transport or {}
        base_url = transport.get("ollama_url") or "http://localhost:11434"
        url = base_url.rstrip('/') + "/api/chat"
        payload = {
            "model": self.model,
            "messages": self._prepare_messages_for_provider(msg_list),
            "stream": False,
            **{k: v for k, v in params.items() if k != "model"}
        }
        # Ollama supports structured output via the 'format' key
        if output_schema:
            payload["format"] = output_schema
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
        }
        res = self._send_request(url, data, headers)

        def _message_to_choice(message: dict) -> str:
            """
            Convert an Ollama message to include tool calls in the content.
            """
            tools = message.get("tool_calls", [])
            if not tools:
                return message.get("content", "")
                
            output = []
            for tool in tools:
                func = tool.get("function", {})
                args = func.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                output.append({"name": func.get("name", ""), "arguments": args})
            return json.dumps({"tool_calls": output})
            
        # Ollama returns {"message": {...}, ...} or {"choices": [{...}]}
        # Prefer OpenAI-style extraction if available, else fallback
        if "choices" in res:
            choices = [_message_to_choice(a["message"]) for a in res.get("choices", [])]
        elif "message" in res:
            # single result
            self.last_finish_reason = self._normalize_finish_reason(res.get("done_reason") or ("stop" if res.get("done") else None))
            choices = [_message_to_choice(res["message"])]
        elif "response" in res:
            # streaming/fallback
            choices = [res["response"]]
        else:
            choices = []
        return choices

    def _stream(self, msg_list, wire_params, transport, output_schema=None):
        """
        Stream a response from the LLM, yielding text chunks as they arrive.

        Opens an HTTP connection with stream=True and parses the Server-Sent
        Events (SSE) protocol that OpenAI-compatible APIs use. Each yielded
        value is a string fragment of the response.

        Currently supports OpenAI, Groq, OpenRouter, and Ollama. Anthropic
        and Gemini use different streaming protocols that may be added later;
        for now they fall back to a single-yield non-streaming call.

        Failed requests and error chunks do not raise. The stream ends and
        ``last_error`` holds the reason, matching non-streaming ``call``.

        Args:
            msg_list (list): Messages to send.
            wire_params (dict): Model params for the wire (transport already split).
            transport (dict): Transport context (base_url, referer, etc.).
            output_schema (dict, optional): Structured output schema.

        Yields:
            str: Text chunks as they arrive from the provider.
        """
        transport = transport or {}
        params = dict(wire_params)

        # For providers without SSE streaming support, fall back to full call
        if self.service in ('anthropic', 'gemini'):
            call_params = dict(params)
            if output_schema:
                call_params['_output_schema'] = output_schema
            if self.service == 'anthropic':
                result = self._call_anthropic(msg_list, call_params, transport)
            else:
                result = self._call_gemini(msg_list, call_params, transport)
            for text in result:
                yield text
            return

        is_local = False

        # Build the URL and headers per provider
        if self.service == 'openai':
            url, headers, is_local = self._resolve_openai_transport(transport)
        elif self.service == 'groq':
            base_url = transport.get("base_url") or "https://api.groq.com/openai/v1"
            url = base_url.rstrip("/") + "/chat/completions"
            headers = {
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "User-Agent": "Groq/Python 0.9.0",
            }
        elif self.service == 'openrouter':
            base_url = transport.get("base_url") or "https://openrouter.ai/api/v1"
            url = base_url.rstrip("/") + "/chat/completions"
            headers = {
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "HTTP-Referer": transport.get("referer", "https://your-app.com"),
                "X-Title": transport.get("title", "ThoughtFlow"),
            }
        elif self.service == 'ollama':
            ollama_native_think(params)
            base_url = transport.get("ollama_url") or "http://localhost:11434"
            url = base_url.rstrip('/') + "/api/chat"
            headers = {"Content-Type": "application/json"}
        else:
            raise ValueError("Streaming not supported for service '{}'.".format(self.service))

        # Build the payload
        if self.service == 'ollama':
            payload = {
                "model": self.model,
                "messages": self._prepare_messages_for_provider(msg_list),
                "stream": True,
                **{k: v for k, v in params.items() if k != "model"}
            }
        else:
            messages = self._prepare_messages_for_provider(msg_list)
            if output_schema and is_local:
                messages = messages + [self._schema_prompt_instruction(output_schema)]

            payload = {
                "model": self.model,
                "messages": messages,
                "stream": True,
                **params
            }
            if output_schema and not is_local:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": output_schema.get("name", "response"),
                        "strict": True,
                        "schema": output_schema,
                    },
                }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers)

        self._local.failure = None
        watch = getattr(self._local, "watch", None)

        # Clear any error left by an earlier call so callers such as THOUGHT
        # never blame this stream for a previous failure.
        self.last_error = None

        try:
            response = self._open_url(req, watch)
        except urllib.error.HTTPError as e:
            # The body holds the provider's reason; str(e) is only the status line
            error_msg = e.read().decode("utf-8", errors="replace")
            self.last_error = (error_msg or "HTTP {}".format(e.code))[:500]
            self._note_http_failure(e, error_msg)
            return
        except Exception as e:
            self.last_error = str(e)[:500]
            self._note_transport_failure(e)
            return

        # Parse the SSE / NDJSON stream
        try:
            if self.service == 'ollama':
                # Ollama uses newline-delimited JSON
                for line in self._iter_lines(response):
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    # A 200 response can still fail partway through the stream
                    if chunk.get("error"):
                        self.last_error = str(chunk["error"])[:500]
                        self._note_provider_failure(chunk["error"])
                        break
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
                    if chunk.get("done"):
                        self.last_finish_reason = self._normalize_finish_reason(
                            chunk.get("done_reason") or "stop"
                        )
                        break
            else:
                # OpenAI-compatible SSE format
                for line in self._iter_lines(response):
                    if not line:
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    if line.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("error"):
                        self.last_error = str(chunk["error"])[:500]
                        self._note_provider_failure(chunk["error"])
                        break
                    choice0 = chunk.get("choices", [{}])[0] if chunk.get("choices") else {}
                    if choice0.get("finish_reason"):
                        self.last_finish_reason = self._normalize_finish_reason(
                            choice0.get("finish_reason")
                        )
                    delta = choice0.get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        yield content
        except ChatError as exc:
            # Only a watched response raises this: a deadline or stall expired
            self.last_error = str(exc)[:500]
            self._local.failure = exc
        finally:
            response.close()

    def _iter_lines(self, response):
        """
        Yield lines from an HTTP response, handling buffered reads.

        Reads the response in small chunks and yields complete lines. This
        avoids loading the entire stream into memory at once.

        Args:
            response: An open urllib response object.

        Yields:
            str: Individual lines from the response.
        """
        buf = ""
        while True:
            chunk = response.read(4096)
            if not chunk:
                if buf:
                    yield buf
                break
            buf += chunk.decode("utf-8", errors="replace")
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                yield line.strip()

    def _send_request(self, url, data, headers):
        """
        Send an HTTP POST request and return the parsed JSON response.

        Updates last_error and last_usage on every call. Invokes on_usage
        when configured and the response includes a usage block.
        """
        self._local.failure = None
        watch = getattr(self._local, "watch", None)
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with self._open_url(req, watch) as response:
                response_data = response.read().decode("utf-8")
                try:
                    parsed = json.loads(response_data)
                except json.JSONDecodeError:
                    self.last_error = "Non-JSON response"
                    self.last_usage = None
                    self._note_failure(
                        "Non-JSON response: {}".format(response_data[:200]),
                        body=response_data[:2000],
                    )
                    return {"error": "Non-JSON response", "response_data": response_data}

                if isinstance(parsed, dict) and "error" in parsed:
                    err = parsed["error"]
                    self.last_error = str(err)[:500]
                    self.last_usage = None
                    # Some servers send "error": null on success
                    if err:
                        self._note_provider_failure(err)
                    return parsed

                self.last_error = None
                self._take_usage(normalize_usage(parsed, self.service, self.model))
                return parsed

        except urllib.error.HTTPError as e:
            error_msg = e.read().decode("utf-8", errors="replace")
            self.last_error = (error_msg or "HTTP {}".format(e.code))[:500]
            self.last_usage = None
            self._note_http_failure(e, error_msg)
            try:
                return {"error": json.loads(error_msg) if error_msg else "Unknown HTTP error"}
            except json.JSONDecodeError:
                return {"error": error_msg or "Unknown HTTP error"}
        except Exception as e:
            self.last_error = str(e)[:500]
            self.last_usage = None
            self._note_transport_failure(e)
            return {"error": str(e)}

    def _open_url(self, request, watch):
        """
        Send a ``call()`` request: ``urlopen``, or the watched opener under limits.
        """
        if watch is not None:
            return open_watched(request, self.request_timeout, watch)
        open_kwargs = {}
        if self.request_timeout is not None:
            open_kwargs["timeout"] = self.request_timeout
        return urllib.request.urlopen(request, **open_kwargs)

    def _note_provider_failure(self, error):
        """Note an error object returned inside a successful HTTP response."""
        self._note_failure(
            "Provider error: {}".format(str(error)[:300]),
            body=str(error)[:2000],
            retryable=True,
        )

    def _note_http_failure(self, exc, body):
        """Note an ``HTTPError`` whose response body is ``body``."""
        headers = getattr(exc, "headers", None)
        retry_after = parse_retry_after(headers.get("Retry-After")) if headers else None
        self._note_failure(
            "HTTP {}: {}".format(exc.code, body[:300]),
            status=exc.code,
            body=body[:2000],
            retryable=is_retryable_status(exc.code),
            retry_after=retry_after,
        )

    def _note_transport_failure(self, exc):
        """Note a request that got no HTTP response at all."""
        if isinstance(exc, ChatError):
            self._local.failure = exc
            return
        kind = error_kind(None, exc)
        self._note_failure(
            "Network error: {}".format(exc),
            retryable=kind in ("network", "timeout"),
            kind=kind,
        )


class ReplayLLM(LLM):
    """
    An LLM that serves recorded responses instead of calling the network.

    ReplayLLM is the other half of ThoughtFlow's record/replay system. Feed
    it a MEMORY that contains recorded exchanges (created via LLM.record),
    and it answers every call() by content-hash lookup: same request in,
    same response out. Deterministic, offline, instant.

    Repeated identical requests are served in their recorded order; once
    recordings for a key are exhausted, the last response repeats (a given
    request always has an answer once it has one).

    Construct via LLM.replay(memory) or directly.

    Example:
        >>> live = LLM("openai:gpt-4o", key="sk-...").record(memory)
        >>> memory = my_flow(memory)          # hits the API, records
        >>> memory.to_json("session.json")
        >>>
        >>> recorded = MEMORY.from_json("session.json")
        >>> llm = LLM.replay(recorded)
        >>> memory2 = my_flow(MEMORY())       # no network, same outputs
    """

    def __init__(self, memory, on_miss='raise', model_id=None, **kwargs):
        """
        Args:
            memory: MEMORY containing recorded 'chat' exchanges.
            on_miss: 'raise' to raise ReplayMissError on unrecorded requests
                (default — fail loudly), or a live LLM instance to fall back
                to (useful for re-recording drifted flows).
            model_id: 'service:model' to replay as. Optional when the memory
                contains recordings from exactly one model.
            **kwargs: Explicit parameter/client overrides applied on top of
                the adopted recording parameters.
        """
        exchanges = memory.get_exchanges(kind='chat')

        identities = {(e.get('service'), e.get('model')) for e in exchanges}
        if model_id is not None:
            service, model = model_id.split(':', 1)
        elif len(identities) == 1:
            service, model = next(iter(identities))
        elif len(identities) == 0:
            service, model = 'replay', 'empty'
        else:
            raise ValueError(
                "Memory contains recordings from multiple models ({}). "
                "Pass model_id='service:model' to choose one.".format(
                    ", ".join(sorted("{}:{}".format(s, m) for s, m in identities))
                )
            )

        model_exchanges = [
            e for e in exchanges if (e.get('service'), e.get('model')) == (service, model)
        ]
        adopted_params = self._infer_recorded_default_params(model_exchanges)
        init_kwargs = dict(adopted_params)
        init_kwargs.update(kwargs)

        super().__init__(model_id="{}:{}".format(service, model), key='replay', **init_kwargs)
        self.on_miss = on_miss
        self.misses = []

        # key -> list of recorded responses and usages, in chronological order
        self._responses = {}
        self._usages = {}
        self._all_exchange_usages = []
        self._cursor = {}
        for e in model_exchanges:
            ex_key = e['key']
            resp = e.get('response', [])
            self._responses.setdefault(ex_key, []).append(resp)
            ex_usage = e.get('usage')
            if ex_usage is None and isinstance(resp, list) and resp and isinstance(resp[0], dict):
                ex_usage = resp[0].get('usage')
            self._usages.setdefault(ex_key, []).append(ex_usage)
            if isinstance(ex_usage, dict) and ex_usage:
                self._all_exchange_usages.append(copy.deepcopy(ex_usage))
            self._cursor[ex_key] = 0

    @staticmethod
    def _infer_recorded_default_params(model_exchanges):
        """
        Infer constructor ``default_params`` from recorded exchanges.

        Prefers explicit ``default_params`` captured at record time; falls back
        to the intersection of identical ``request['params']`` entries across
        all exchanges so legacy recordings replay without manual setup.
        """
        if not model_exchanges:
            return {}

        for exchange in model_exchanges:
            explicit = exchange.get("default_params")
            if isinstance(explicit, dict):
                return copy.deepcopy(explicit)

        first_params = (model_exchanges[0].get("request") or {}).get("params") or {}
        if not isinstance(first_params, dict) or not first_params:
            return {}

        shared = {}
        for param_key, param_val in first_params.items():
            canonical_val = json.dumps(param_val, sort_keys=True)
            consistent = True
            for other in model_exchanges[1:]:
                other_params = (other.get("request") or {}).get("params") or {}
                if param_key not in other_params:
                    consistent = False
                    break
                if json.dumps(other_params[param_key], sort_keys=True) != canonical_val:
                    consistent = False
                    break
            if consistent:
                shared[param_key] = copy.deepcopy(param_val)
        return shared

    def total_usage(self):
        """
        Compute total token and cost usage across all exchanges stored in this recording.

        Works offline directly from the recorded exchanges before or after replay.

        Returns:
            dict: Aggregated ledger with ``calls``, ``prompt_tokens``,
            ``completion_tokens``, ``total_tokens``, ``reasoning_tokens``,
            ``cached_tokens``, and ``cost``.
        """
        ledger = _empty_usage_ledger()
        for ex_usage in self._all_exchange_usages:
            _accumulate_usage_into(ledger, ex_usage)
        return ledger

    def call(self, msg_list, params={}, output_schema=None, stream=False):
        """
        Serve a recorded response for the given request.

        Matches by content hash of (normalized messages, params minus
        transport keys, output_schema, service, model) — exactly the key
        used at record time.
        """
        msg_list = drop_provider_state(self._redacted(msg_list))
        merged = merge_call_params(self.default_params, params)
        self.last_params = dict(merged)

        key, _request = self._request_signature(msg_list, merged, output_schema)
        recorded = self._responses.get(key)

        if recorded is None:
            self.misses.append({
                "kind": "call",
                "key": key,
                "request": copy.deepcopy(_request),
            })
            if self.on_miss == 'raise' or self.on_miss is None:
                raise ReplayMissError(
                    "No recorded response for this request (key={}). The flow "
                    "has drifted from the recording. Re-record the session, or "
                    "construct the ReplayLLM with on_miss=<live LLM> to fall "
                    "back.".format(key)
                )
            # Fall back to a live LLM
            return self.on_miss.call(
                msg_list, params=params, output_schema=output_schema, stream=stream
            )

        idx = min(self._cursor[key], len(recorded) - 1)
        self._cursor[key] += 1
        choices = list(recorded[idx])
        usages_for_key = self._usages.get(key) or []
        replayed_usage = copy.deepcopy(usages_for_key[idx]) if idx < len(usages_for_key) else None
        self.last_error = None
        self.last_finish_reason = "stop"
        self._take_usage(replayed_usage)
        if self._record_memory is not None:
            self._record_exchange(key, _request, choices)

        if stream:
            def _single_yield():
                for text in choices[:1]:
                    yield text
            return _single_yield()
        return choices

    def chat(self, messages, tools=None, params=None, stream=False, cancel=None,
             on_event=None, cache=None):
        """
        Serve a recorded structured chat exchange (see ``LLM.chat``).

        Matches by content hash of (messages, tools, params). With ``stream=True``
        the recorded message is replayed as the events a live stream produces,
        so streaming consumers run unchanged against recordings.
        """
        messages = self._redacted(messages)
        merged = merge_call_params(self.default_params, params or {})
        self.last_params = dict(merged)
        key, _request = self._chat_signature(messages, tools, merged)
        if key not in self._responses:
            # Recordings made by 0.3.3 and earlier kept cache markers in the key
            old_key, _old = self._chat_signature(messages, tools, merged, strip=False)
            if old_key in self._responses:
                key = old_key
        recorded = self._responses.get(key)
        if recorded is None:
            self.misses.append({
                "kind": "chat",
                "key": key,
                "request": copy.deepcopy(_request),
            })
            if self.on_miss == 'raise' or self.on_miss is None:
                raise ReplayMissError(
                    "No recorded chat response for this request (key={}). The flow "
                    "has drifted from the recording. Re-record the session, or "
                    "construct the ReplayLLM with on_miss=<live LLM> to fall "
                    "back.".format(key)
                )
            # Passed on only when set, since custom clients may not take it
            extra = {} if on_event is None else {"on_event": on_event}
            if cache is not None:
                extra["cache"] = cache
            return self.on_miss.chat(
                messages, tools=tools, params=params, stream=stream, cancel=cancel, **extra)
        idx = min(self._cursor[key], len(recorded) - 1)
        self._cursor[key] += 1
        message = copy.deepcopy(recorded[idx][0])
        usages_for_key = self._usages.get(key) or []
        if message.get("usage") is None and idx < len(usages_for_key) and usages_for_key[idx] is not None:
            message["usage"] = copy.deepcopy(usages_for_key[idx])
        self._note_chat_message(message)
        if self._record_memory is not None:
            self._record_chat_message(key, _request, message)
        if on_event is not None:
            return self._deliver_events(iter(message_to_events(message)), on_event)
        if stream:
            return iter(message_to_events(message))
        return message


class OpenAICompatibleLLM(LLM):
    """Convenience subclass for connecting to any OpenAI-compatible server.

    Wraps LLM with the ``openai`` service and a custom ``base_url`` so you
    can talk to local inference servers (MLX, vLLM, llama.cpp, LM Studio,
    etc.) without remembering the ``service:model`` format or dummy key.

    Example::

        from thoughtflow import OpenAICompatibleLLM

        llm = OpenAICompatibleLLM(
            model="mlx-community/Llama-3-8B-Instruct",
            base_url="http://127.0.0.1:8765/v1",
        )
        choices = llm.call([{"role": "user", "content": "Hello!"}])
    """

    def __init__(self, model, base_url, key="dummy", **kwargs):
        """Initialize an OpenAI-compatible client pointed at ``base_url``."""
        super().__init__(
            model_id="openai:{}".format(model),
            key=key,
            base_url=base_url,
            **kwargs,
        )
