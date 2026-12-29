"""
TOOL class for ThoughtFlow.

A TOOL wraps a callable and adds a schema layer that LLM providers use for
function-calling / tool-use. The key boundary between TOOL and ACTION:

- ACTION is imperative: your code calls it directly.
- TOOL is declarative: the LLM selects it via a schema, and the agent loop
  executes it on the LLM's behalf.

A TOOL can wrap an ACTION (via .from_action()), a plain function, or any
other callable. It adds a name, description, and parameter schema that can
be formatted into the JSON structure expected by LLM provider tool-calling APIs.
"""

from __future__ import annotations

import copy
import threading
import time as time_module

from thoughtflow._util import estimate_size, event_stamp, exchange_key


def _positive_number(value, name):
    """
    Return ``value`` when it is a positive number, or ``None`` when unset.

    ``bool`` is rejected because ``True`` is an ``int`` in Python and would
    otherwise look like a one-second timeout.

    Args:
        value: The caller value, or ``None``.
        name (str): Option name used in the error.

    Returns:
        The same number, or ``None``.

    Raises:
        ValueError: When the value is set and is not a positive number.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError("{} must be a positive number, got {!r}".format(name, value))
    return value


def _positive_int(value, name):
    """
    Return ``value`` when it is a positive int, or ``None`` when unset.

    Args:
        value: The caller value, or ``None``.
        name (str): Option name used in the error.

    Returns:
        int or None: The same integer, or ``None``.

    Raises:
        ValueError: When the value is set and is not a positive int.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("{} must be a positive integer, got {!r}".format(name, value))
    return value


def tool_result(text, is_error=False, **extra):
    """
    Build a structured tool result the agent loop can read.

    A plain return value is still sent to the model as text. This dict is
    the opt-in form: the loop sends ``text`` and records ``is_error``. Extra
    keys are kept for the host. The ``type`` key is what tells this dict
    apart from a tool that happens to return ``text`` and ``is_error``.

    Args:
        text: The text the model should see.
        is_error (bool): True when the tool failed.
        **extra: More keys kept on the result.

    Returns:
        dict: A JSON-safe result with ``type`` set to ``"tool_result"``.

    Example:
        >>> tool_result("No such file", is_error=True)["is_error"]
        True
    """
    result = dict(extra)
    result["type"] = "tool_result"
    result["text"] = str(text)
    result["is_error"] = bool(is_error)
    return result


def run_with_timeout(fn, timeout_s):
    """
    Run ``fn`` and stop waiting after ``timeout_s`` seconds.

    The call runs on a daemon thread. Python cannot kill that thread, so a
    timeout means the caller stops waiting while the function may still be
    running. A ``ThreadPoolExecutor`` is not used, because its worker threads
    can keep the process from exiting.

    Args:
        fn (callable): Zero-argument function to run.
        timeout_s (float): Seconds to wait.

    Returns:
        The return value of ``fn``.

    Raises:
        TimeoutError: When ``fn`` is still running after ``timeout_s``.
        Exception: Whatever ``fn`` raised.

    Example:
        >>> run_with_timeout(lambda: 3, 1)
        3
    """
    box = {}

    def target():
        """Run the function and keep either its result or its error."""
        try:
            box["result"] = fn()
        except Exception as exc:
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise TimeoutError(
            "timed out after {} seconds; it may still be running".format(timeout_s)
        )
    if "error" in box:
        raise box["error"]
    return box.get("result")


class TOOL:
    """
    An LLM-selectable capability with a schema.

    TOOL wraps a callable and attaches metadata (name, description, parameter
    schema) so that an LLM can discover it, reason about when to use it, and
    generate the correct arguments. The framework then executes the tool and
    feeds the result back to the LLM.

    The parameter schema uses a JSON-Schema-compatible dict format. This is the
    same format that OpenAI, Anthropic, and other providers expect in their
    function-calling APIs.

    Attributes:
        name (str): Unique identifier for this tool. Sent to the LLM as the
            function name.
        description (str): Human-readable explanation of what this tool does.
            Sent to the LLM to help it decide when to use the tool.
        parameters (dict): JSON Schema dict describing the tool's input
            parameters. Example: {"type": "object", "properties": {...}}.
        fn (callable): The function to execute when the tool is called.
        id (str): Unique identifier for this tool instance (event_stamp).
        last_result: The most recent result from executing this tool.
        last_error: The most recent error, if any.
        execution_count (int): Number of times this tool has been executed.

    Example:
        >>> def search_web(query, max_results=3):
        ...     return {"results": ["result1", "result2"]}
        ...
        >>> tool = TOOL(
        ...     name="web_search",
        ...     description="Search the web for current information.",
        ...     parameters={
        ...         "type": "object",
        ...         "properties": {
        ...             "query": {"type": "string", "description": "Search query"},
        ...             "max_results": {"type": "integer", "description": "Max"},
        ...         },
        ...         "required": ["query"],
        ...     },
        ...     fn=search_web,
        ... )
        >>> schema = tool.to_schema()
        >>> result = tool({"query": "latest news"})
    """

    def __init__(
        self,
        name,
        description,
        parameters,
        fn,
        needs_context=False,
        concurrent_safe=False,
        mutating=False,
        timeout_s=None,
        max_result_chars=None,
    ):
        """
        Initialize a TOOL with a name, description, parameter schema, and function.

        Args:
            name (str): Unique identifier for this tool. This is the name the
                LLM will use when requesting a tool call.
            description (str): Human-readable description of what this tool does.
                This helps the LLM decide when to use the tool.
            parameters (dict): JSON-Schema-compatible dict describing the tool's
                input parameters. Should include "type", "properties", and
                optionally "required". If a simpler dict of just property
                definitions is passed, it will be wrapped automatically.
            fn (callable): The function to execute. It receives keyword arguments
                matching the parameter names the LLM provides.
            needs_context (bool): When True, ``fn`` also receives a ``context``
                keyword argument (a dict such as ``{"call_id", "memory",
                "agent"}`` supplied by the agent loop; ``None`` when called
                directly). Context never appears in the schema and is not part
                of the recorded request signature.
            concurrent_safe (bool): True when this tool may run beside other
                safe tools. The agent uses that only when it is also given
                ``max_parallel_tools``. Default False.
            mutating (bool): True when this tool can change state. Default False.
            timeout_s (float, optional): Seconds this tool waits. ``None``
                waits with no limit, as today. A late success after the timeout
                is ignored.
            max_result_chars (int, optional): Cap the agent applies to the
                result text. ``None`` leaves the result unchanged, as today.
        """
        self.name = name
        self.needs_context = needs_context
        self.concurrent_safe = bool(concurrent_safe)
        self.mutating = bool(mutating)
        self.timeout_s = _positive_number(timeout_s, "timeout_s")
        self.max_result_chars = _positive_int(max_result_chars, "max_result_chars")
        self.id = event_stamp()
        self.description = description
        self.parameters = self._normalize_parameters(parameters)
        self.fn = fn
        self.last_result = None
        self.last_error = None
        self.execution_count = 0
        self.execution_history = []
        self._record_memory = None
        self._record_lock = threading.Lock()

    def record(self, memory):
        """
        Start recording every execution of this tool into ``memory``.

        Mirrors ``LLM.record(memory)`` and ``EMBED.record(memory)``: each call
        appends an exchange event (``kind='tool'``) keyed by a deterministic
        hash of ``(tool.name, arguments)``. Pair with ``tool.replay(memory)``
        so offline tests never re-fire external side effects (tickets, refunds,
        MCP calls) or drift on stateful IDs.

        Args:
            memory: A MEMORY instance, or ``None`` to stop recording.

        Returns:
            TOOL: ``self`` (for chaining).
        """
        self._record_memory = memory
        return self

    def _request_signature(self, arguments):
        """Build the canonical ``(key, request)`` pair for a tool exchange."""
        clean_args = dict(arguments or {})
        request = {"tool": self.name, "arguments": clean_args}
        return exchange_key("tool", self.name, request), request

    def replay(self, memory, on_miss="raise"):
        """
        Build a ``ReplayTOOL`` that serves outputs recorded in ``memory``.

        Args:
            memory: A MEMORY containing recorded ``kind='tool'`` exchanges.
            on_miss: ``'raise'`` (default) to raise ``ReplayMissError`` on an
                unrecorded call, ``'live'`` to fall through to ``self`` (time-
                travel splice mode), or any callable ``fn(arguments)``.

        Returns:
            ReplayTOOL: A drop-in ``TOOL`` with identical name and schema.
        """
        return ReplayTOOL(self, memory, on_miss=on_miss)

    @classmethod
    def replay_all(cls, tools, memory, on_miss="raise"):
        """
        Wrap an iterable of ``TOOL`` instances into ``ReplayTOOL`` instances
        backed by ``memory``.
        """
        return [t.replay(memory, on_miss=on_miss) for t in tools]

    def _normalize_parameters(self, parameters):
        """
        Ensure parameters follow JSON Schema object format.

        If the caller provides a flat dict of property definitions (without
        the wrapping "type": "object"), this method wraps it automatically.
        This keeps the constructor ergonomic for simple cases.

        Args:
            parameters (dict): Raw parameter spec from the constructor.

        Returns:
            dict: A properly structured JSON Schema object.
        """
        if not parameters:
            return {"type": "object", "properties": {}}

        # Already properly structured
        if parameters.get("type") == "object" and "properties" in parameters:
            return parameters

        # Flat dict of property defs — wrap it
        if all(isinstance(v, dict) for v in parameters.values()):
            has_schema_keys = any(
                "type" in v or "description" in v
                for v in parameters.values()
            )
            if has_schema_keys:
                return {"type": "object", "properties": parameters}

        # Already structured but missing explicit "type"
        if "properties" in parameters:
            return {"type": "object", **parameters}

        return {"type": "object", "properties": parameters}

    def __call__(self, arguments=None, context=None):
        """
        Execute the tool with the given arguments.

        This is normally called by the agent loop, not by the user directly.
        The arguments dict comes from the LLM's tool-call request and is
        unpacked as keyword arguments to the wrapped function.

        Args:
            arguments (dict, optional): Keyword arguments for the function,
                as provided by the LLM. Defaults to {}.
            context (dict, optional): Runtime context forwarded to ``fn`` as
                ``context=`` only when the tool was built with
                ``needs_context=True``.

        Returns:
            The result of executing the wrapped function.

        Raises:
            TimeoutError: When ``timeout_s`` is set and the function is still
                running after that many seconds. The function may still finish
                later. That late result is ignored.
            Exception: Whatever the wrapped function raised.

        Example:
            >>> tool = TOOL("add", "Add numbers", {...}, lambda a, b: a + b)
            >>> tool({"a": 2, "b": 3})
            5
        """
        arguments = arguments or {}
        start_time = time_module.time()
        self.execution_count += 1
        rec_mem = self._record_memory
        rec_key = rec_request = None
        if rec_mem is not None:
            rec_key, rec_request = self._request_signature(arguments)

        try:
            result = self._invoke(arguments, context)
            self._store_success(result, start_time, rec_mem, rec_key, rec_request)
            return result
        except Exception as e:
            self._store_failure(e, start_time, rec_mem, rec_key, rec_request)
            raise

    def _invoke(self, arguments, context):
        """
        Run the wrapped function, waiting only up to ``timeout_s`` when set.

        The wait happens here so recording stays on the caller thread. A
        function that finishes after the timeout cannot write a later success.

        Args:
            arguments (dict): Keyword arguments for the function.
            context: Runtime context forwarded when ``needs_context`` is True.

        Returns:
            The return value of the wrapped function.
        """
        def invoke():
            """Call the wrapped function with or without context."""
            if self.needs_context:
                return self.fn(context=context, **arguments)
            return self.fn(**arguments)

        timeout_s = self.timeout_s
        if timeout_s is None:
            return invoke()
        # Assignment after construction, such as ``tool.timeout_s = 30``, skips
        # the constructor check. Validate here so a bad value cannot skip the wait.
        timeout_s = _positive_number(timeout_s, "timeout_s")
        return run_with_timeout(invoke, timeout_s)

    def _store_success(self, result, start_time, rec_mem, rec_key, rec_request):
        """
        Record a successful call on the tool and, when recording, in memory.

        Args:
            result: The value returned by the wrapped function.
            start_time (float): ``time.time()`` reading from the start of the call.
            rec_mem: MEMORY being recorded into, or ``None``.
            rec_key: Exchange key for this call, or ``None``.
            rec_request: Request dict for this call, or ``None``.
        """
        self.last_result = result
        self.last_error = None
        duration_ms = (time_module.time() - start_time) * 1000
        self.execution_history.append({
            'stamp': event_stamp(),
            'duration_ms': duration_ms,
            'success': True,
            'error': None,
        })
        if rec_mem is None:
            return
        with self._record_lock:
            threshold = getattr(rec_mem, "object_threshold", 10000)
            if (
                threshold is not None
                and hasattr(rec_mem, "set_obj")
                and estimate_size(result) > threshold
            ):
                obj_stamp = rec_mem.set_obj(copy.deepcopy(result))
                rec_entry = {"ok": True, "result_obj_ref": obj_stamp}
            else:
                rec_entry = {"ok": True, "result": copy.deepcopy(result)}
            rec_mem.add_exchange(
                kind="tool",
                key=rec_key,
                service="tool",
                model=self.name,
                request=copy.deepcopy(rec_request),
                response=[rec_entry],
            )

    def _store_failure(self, error, start_time, rec_mem, rec_key, rec_request):
        """
        Record a failed call, including a timeout, on the tool and in memory.

        Args:
            error (Exception): The error raised by the call or the timeout.
            start_time (float): ``time.time()`` reading from the start of the call.
            rec_mem: MEMORY being recorded into, or ``None``.
            rec_key: Exchange key for this call, or ``None``.
            rec_request: Request dict for this call, or ``None``.
        """
        self.last_error = error
        duration_ms = (time_module.time() - start_time) * 1000
        self.execution_history.append({
            'stamp': event_stamp(),
            'duration_ms': duration_ms,
            'success': False,
            'error': str(error),
        })
        if rec_mem is None:
            return
        with self._record_lock:
            rec_mem.add_exchange(
                kind="tool",
                key=rec_key,
                service="tool",
                model=self.name,
                request=rec_request,
                response=[
                    {
                        "ok": False,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                ],
            )

    def to_schema(self):
        """
        Return the tool schema in OpenAI function-calling format.

        This is the canonical format used by the AGENT class when building
        the tools array for an LLM call. Other provider formats (Anthropic,
        Gemini, etc.) are derived from this canonical form by the AGENT.

        Returns:
            dict: OpenAI-compatible function-calling schema.

        Example:
            >>> tool.to_schema()
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web.",
                    "parameters": {"type": "object", "properties": {...}}
                }
            }
        """
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    @classmethod
    def from_action(cls, action, description=None, parameters=None, memory=None, **options):
        """
        Create a TOOL from an existing ACTION instance.

        This bridges the imperative ACTION world (your code calls it) with the
        declarative TOOL world (the LLM selects it). The resulting TOOL declares
        ``needs_context=True``: when an agent loop passes ``context={"memory": m}``
        (or ``context=m``), the ACTION receives that memory; otherwise it uses
        any ``memory=`` bound at ``from_action`` time.

        Args:
            action (ACTION): The ACTION instance to promote.
            description (str, optional): Override description. Defaults to
                the ACTION's existing description.
            parameters (dict, optional): JSON Schema for the tool's parameters.
            memory (MEMORY, optional): Default bound ``MEMORY`` used when the
                tool is invoked outside an ``AGENT`` context.
            **options: Extra ``TOOL`` options, such as ``timeout_s``.

        Returns:
            TOOL: A new TOOL instance wrapping the ACTION's function.
        """
        default_desc = 'Tool: {}'.format(action.name)
        desc = description or getattr(action, 'description', default_desc)
        params = parameters or {"type": "object", "properties": {}}
        name = action.name

        raw_fn = action.fn
        bound_memory = memory

        def tool_fn(context=None, **kwargs):
            """Wrapper that calls the ACTION's fn with context or bound memory plus action.config."""
            if isinstance(context, dict):
                active_mem = context.get("memory")
            else:
                active_mem = context
            if active_mem is None:
                active_mem = bound_memory
            merged_kwargs = {**(getattr(action, "config", None) or {}), **kwargs}
            return raw_fn(active_mem, **merged_kwargs)

        # Preserve the original function name for debugging
        tool_fn.__name__ = getattr(raw_fn, '__name__', name)
        tool_fn.__qualname__ = getattr(raw_fn, '__qualname__', name)
        tool_fn._source_action = action

        return cls(
            name=name,
            description=desc,
            parameters=params,
            fn=tool_fn,
            needs_context=True,
            **options
        )

    def to_dict(self):
        """
        Return a serializable dictionary representation of this tool.

        The function itself cannot be serialized, so it is represented by
        name only. Use from_dict() with a function registry to reconstruct.

        Returns:
            dict: Serializable representation.
        """
        data = {
            "name": self.name,
            "id": self.id,
            "description": self.description,
            "parameters": self.parameters,
            "fn_name": getattr(self.fn, '__name__', self.name),
            "execution_count": self.execution_count,
            "needs_context": self.needs_context,
        }
        # Defaults stay out of the dict, so a plain tool serializes as before.
        if self.concurrent_safe:
            data["concurrent_safe"] = True
        if self.mutating:
            data["mutating"] = True
        if self.timeout_s is not None:
            data["timeout_s"] = self.timeout_s
        if self.max_result_chars is not None:
            data["max_result_chars"] = self.max_result_chars
        return data

    @classmethod
    def from_dict(cls, data, fn_registry):
        """
        Reconstruct a TOOL from a dictionary representation.

        Args:
            data (dict): Dictionary from to_dict().
            fn_registry (dict): Maps function names to callable objects.

        Returns:
            TOOL: Reconstructed TOOL instance.

        Raises:
            KeyError: If the function name is not found in the registry.
        """
        fn_name = data["fn_name"]
        if fn_name not in fn_registry:
            raise KeyError("Function '{}' not found in registry".format(fn_name))

        tool = cls(
            name=data["name"],
            description=data["description"],
            parameters=data["parameters"],
            fn=fn_registry[fn_name],
            needs_context=data.get("needs_context", False),
            concurrent_safe=data.get("concurrent_safe", False),
            mutating=data.get("mutating", False),
            timeout_s=data.get("timeout_s"),
            max_result_chars=data.get("max_result_chars"),
        )
        if data.get("id"):
            tool.id = data["id"]
        tool.execution_count = data.get("execution_count", 0)
        return tool

    def __str__(self):
        """Return a concise string representation."""
        return "TOOL({}, executions={})".format(self.name, self.execution_count)

    def __repr__(self):
        """Return a detailed string representation."""
        props = self.parameters.get("properties", {})
        param_keys = list(props.keys())
        return "TOOL(name='{}', description='{}', params={})".format(
            self.name, self.description[:50], param_keys
        )


class ReplayTOOL(TOOL):
    """
    Drop-in ``TOOL`` that serves recorded outputs from a ``MEMORY`` instance.

    Completes ThoughtFlow's hermetic replay triad alongside ``ReplayLLM`` and
    ``ReplayEMBED``: offline tests reproduce exact stateful tool outputs (such
    as created ticket IDs or remote MCP responses) without touching external
    systems. Pass ``on_miss='live'`` (or a callable) for time-travel splice
    debugging where recorded prefix calls replay offline and diverged calls
    fall through to the live tool.
    """

    def __init__(self, source_tool, memory, on_miss="raise"):
        """
        Initialize a ReplayTOOL over ``source_tool`` and recorded ``memory`` exchanges.

        Args:
            source_tool (TOOL): Live tool providing ``name``, ``description``,
                ``parameters``, ``needs_context``, and optional live fallback.
            memory (MEMORY): Memory containing recorded ``kind='tool'`` exchanges.
            on_miss (str | callable): ``'raise'`` (default), ``'live'`` (time-travel
                splice fallback to ``source_tool``), or a custom ``fn(arguments)``.
        """
        super().__init__(
            name=source_tool.name,
            description=source_tool.description,
            parameters=source_tool.parameters,
            fn=source_tool.fn,
            needs_context=source_tool.needs_context,
            concurrent_safe=getattr(source_tool, "concurrent_safe", False),
            mutating=getattr(source_tool, "mutating", False),
            timeout_s=getattr(source_tool, "timeout_s", None),
            max_result_chars=getattr(source_tool, "max_result_chars", None),
        )
        self._source_tool = source_tool
        self._memory = memory
        self.on_miss = on_miss
        self._lock = threading.Lock()
        self._responses = {}
        self._cursor = {}

        for ex in memory.get_exchanges(kind="tool"):
            if ex.get("model") != self.name:
                continue
            key = ex.get("key")
            payload = ex.get("response") or []
            if key and payload:
                self._responses.setdefault(key, []).append(payload[0])
                self._cursor.setdefault(key, 0)

    def __call__(self, arguments=None, context=None):
        """
        Serve the next recorded output (or recorded exception) matching ``arguments``.

        Advances a thread-safe per-signature cursor and returns a deep copy of
        the recorded result (decompressing ``result_obj_ref`` blobs from
        ``memory.objects`` when needed) so caller mutations never corrupt the tape.
        """
        arguments = arguments or {}
        key, _request = self._request_signature(arguments)

        entry = None
        with self._lock:
            bucket = self._responses.get(key)
            if bucket:
                idx = min(self._cursor[key], len(bucket) - 1)
                self._cursor[key] += 1
                entry = bucket[idx]

        if entry is None:
            if self.on_miss == "raise" or self.on_miss is None:
                from thoughtflow.llm import ReplayMissError

                raise ReplayMissError(
                    "No recorded output for tool '{}' (key={}). The flow has "
                    "drifted from the recording. Re-record the session, or "
                    "pass on_miss='live' to fall back to the live tool.".format(
                        self.name, key
                    )
                )
            if self.on_miss == "live":
                return self._source_tool(arguments, context=context)
            if callable(self.on_miss):
                return self.on_miss(arguments)
            raise ValueError("Unsupported on_miss policy: {!r}".format(self.on_miss))

        self.execution_count += 1
        if not entry.get("ok", True):
            err = RuntimeError(
                "{}: {}".format(entry.get("error_type", "Error"), entry.get("error", ""))
            )
            self.last_error = err
            self.execution_history.append({
                "stamp": event_stamp(),
                "duration_ms": 0.0,
                "success": False,
                "error": str(err),
            })
            raise err

        if "result_obj_ref" in entry and hasattr(self._memory, "get_obj"):
            result = copy.deepcopy(self._memory.get_obj(entry["result_obj_ref"]))
        else:
            result = copy.deepcopy(entry.get("result"))
        self.last_result = result
        self.last_error = None
        self.execution_history.append({
            "stamp": event_stamp(),
            "duration_ms": 0.0,
            "success": True,
            "error": None,
        })
        return result


__all__ = [
    "TOOL",
    "ReplayTOOL",
    "tool_result",
    "run_with_timeout",
]
