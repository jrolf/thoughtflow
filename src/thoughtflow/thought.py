"""
THOUGHT class for ThoughtFlow.

The THOUGHT class represents a single, modular reasoning or action step within an agentic 
workflow. It is the atomic unit of cognition in the ThoughtFlow framework.
"""

from __future__ import annotations

import json
import re

from thoughtflow._util import (
    event_stamp,
    construct_prompt,
    construct_msgs,
    render_template,
    valid_extract,
    ValidExtractError,
    extract_balanced_json,
    extract_raw_object,
    humanize_schema_error,
    format_schema_annotation,
    scan_none_exemplars,
    TemplateRenderError,
    is_obj_ref,
    validate_json_schema_basic,
)
from thoughtflow.llm import ReplayMissError
from thoughtflow.llm_chat import ChatError


_TEMPLATE_FIELD_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)")


class _PrebuiltContext(dict):
    """
    Internal dict marker passed from ``build_msgs`` to ``build_prompt`` so
    ``build_prompt`` skips a second ``get_context(memory)`` pass without
    mutating any shared instance attribute across concurrent threads.
    """


class THOUGHT:
    """
    The THOUGHT class represents a single, modular reasoning or action step within an agentic 
    workflow. It is designed to operate on MEMORY objects, orchestrating LLM calls, memory queries, 
    and variable manipulations in a composable and traceable manner. 
    THOUGHTs are the atomic units of reasoning, planning, and execution in the ThoughtFlow framework, 
    and can be chained or composed to build complex agent behaviors.

    CONCEPT:
    A thought is a self-contained, modular process of (1) creating a structured prompt for an LLM, 
    (2) Executing the LLM request, (3) cleaning / validating the LLM response, and (4) retry execution 
    if it is necesary. It is the discrete unit of cognition. It is the execution of a single cognitive task. 
    In-so-doing, we have created the fundamental component of architecting multi-step cognitive systems.

    The Simple Equation of a Thought:
    Thoughts = Prompt + Context + LLM + Parsing + Validation


    COMPONENTS:

    1. PROMPT
    The Prompt() object is essentially the structured template which may contain certain parameters to fill-out. 
    This defines the structure and the rules for executing the LLM request.

    2. CONTEXT
    This is the relevant context which comes from a Memory() object. It is passed to a prompt object in the 
    structure of a dictionary containing the variables required / optional. Any context that is given, but 
    does not exist as a variable in the prompt, will be excluded.

    3. LLM REQUEST
    This is the simple transaction of submitting a structured Messages object to an LLM in order to receive 
    a response. The messages object may include a system prompt and a series of historical user / assistant 
    interactions. Passed in this request is also parameters like temperature.

    4. PARSING
    It is often that LLMs offer extra text even if they are told not to. For this reason, it is important 
    to parse the response such that we are only handling the content that was requested, and nothing more. 
    So if we are asking for a Python List, the parsed response should begin with "[" and end with "]".

    5. VALIDATION
    It is possible that even if a response was successfully parsed that it is not valid, given the constraints 
    of the Thought. For this reason, it is helpful to have a validation routine that stamps the response as valid 
    according to a fixed list of rules. "max_retries" is a param that tells the Thought how many times it can 
    retry the prompt before returning an error.


    Supported Operations:
        - llm_call: Execute an LLM request with prompt and context (default)
        - memory_query: Query memory state and return variables/data without LLM
        - variable_set: Set or compute memory variables from context
        - conditional: Execute logic based on memory conditions

    Key Features:
        - Callable interface: mem = thought(mem) or mem = thought(mem, vars)
        - Automatic retry with configurable attempts and repair prompts
        - Schema-based response parsing via valid_extract or custom parsers
        - Multiple validators: has_keys, list_min_len, custom callables
        - Pre/post hooks for custom processing
        - Full execution tracing and history
        - Serialization support via to_dict()/from_dict()
        - Channel support for message tracking

    Parameters:
        name (str): Unique identifier for this thought
        llm (LLM): LLM instance for execution (required for llm_call operation)
        prompt (str|dict): Prompt template with {variable} placeholders
        operation (str): Type of operation ('llm_call', 'memory_query', 'variable_set', 'conditional')
        system_prompt (str): Optional system prompt for LLM context (via config)
        parser (str|callable): Response parser ('text', 'json', 'list', or callable)
        parsing_rules (dict): Schema for valid_extract parsing (e.g., {'kind': 'python', 'format': []}).
            Keys ending in '?' are optional. For branch-shaped responses, use the optional
            oneOf dialect: {'format': {'oneOf': [{...}, {...}]}}. Schema validation runs
            inside parse_response before the validation callable unless validation_mode='rescue'.
        validation (str|callable): Response validator — canonical spelling. Accepts a
            callable returning (bool, why) or a bare bool (coerced automatically), or a
            built-in string ('any', 'has_keys:k1,k2', 'list_min_len:N', 'summary_v1').
        validation_mode (str): 'strict' (default) or 'rescue'. In rescue mode, a callable
            validation may accept payloads that fail schema parsing.
        strict_schema (bool): When True, raise at construction if parsing_rules uses bare
            None exemplars (opt-in guardrail for production harnesses).
        on_failure (callable): Optional hook invoked on each failed parse/validation attempt:
            on_failure(thought, attempt, failure_kind, reason, raw_response=None).
        hold_msg (bool): When True, assistant messages are held until parse+validate
            succeed (failed attempts are not written to MEMORY).
        repair_target (str): For dict prompts, which section key receives repair suffix text.
        template_mode (str): Prompt rendering mode: format (default) or substitute.
        include_history (bool): Whether to include projected MEMORY history. Default True.
        validator (str|callable): Config-style alias for `validation`; behaves identically
        max_retries (int): Maximum retry attempts (default: 1)
        retry_delay (float): Delay between retries in seconds (default: 0)
        required_vars (list): Variables required from memory
        optional_vars (list): Optional variables from memory
        output_var (str): Variable name for storing result (default: '{name}_result')
        pre_hook (callable): Function called before execution: fn(thought, memory, vars, **kwargs)
        post_hook (callable): Function called after execution: fn(thought, memory, result, error)
        on_token (callable): When set, the LLM response is streamed and this
            hook receives each text chunk as it arrives: fn(chunk). The full
            text still flows through parsing/validation normally.
        channel (str): Channel for message tracking (default: 'system')
        add_reflection (bool): Whether to add reflection on success (default: True)

    Example usage:
        # Basic LLM call with result storage
        mem = MEMORY()
        llm = LLM("openai:gpt-4o-mini", key="...")
        thought = THOUGHT(
            name="summarize",
            llm=llm,
            prompt="Summarize the last user message: {last_user_msg}",
            operation="llm_call"
        )
        mem = thought(mem)  # Executes the thought, updates memory with result
        result = mem.get_var("summarize_result")

        # Schema-based parsing example
        thought = THOUGHT(
            name="extract_info",
            llm=llm,
            prompt="Extract name and age from: {text}",
            parsing_rules={"kind": "python", "format": {"name": str, "age?": int}}
        )

        # Memory query example (no LLM)
        thought = THOUGHT(
            name="get_context",
            operation="memory_query",
            required_vars=["user_name", "session_id"]
        )

        # Variable set example
        thought = THOUGHT(
            name="init_session",
            operation="variable_set",
            prompt={"session_active": True, "start_time": None}  # dict of values to set
        )


    !!! IMPORTANT !!!
    The resulting functionality from this class must enable the following pattern:
    mem = thought(mem) # where mem is a MEMORY object
    or
    mem = thought(mem,vars) # where vars (optional)is a dictionary of variables to pass to the thought

    THOUGHT OPERATIONS MUST BE CALLABLE.

    """

    # Discoverable list of built-in template variables populated automatically
    # from MEMORY in get_context() alongside user variables.
    BUILTIN_TEMPLATE_VARS = ("last_user_msg", "last_asst_msg", "messages")

    def __init__(self, name=None, llm=None, prompt=None, operation=None, **kwargs):
        """
        Initialize a THOUGHT instance.

        THOUGHT is callable: ``memory = thought(memory)`` or ``memory = thought(memory, vars)``.
        For ``llm_call``, the execution order is fixed: build messages, call LLM,
        ``parse_response`` (schema via ``valid_extract`` when ``parsing_rules`` set),
        then ``validate`` (callable or built-in). Schema and callable validation run
        sequentially, not in parallel. Test callables through the full THOUGHT path,
        not in isolation.

        Args:
            name (str): Unique identifier. Drives ``{name}_result``, ``{name}_last_error``,
                and log event labels.
            llm: LLM instance. Required for ``llm_call``; ignored for other operations.
            prompt (str|dict): Template with ``{variable}`` placeholders for llm_call,
                or a dict of values for ``variable_set``.
            operation (str): One of ``llm_call`` (default), ``memory_query``,
                ``variable_set``, ``conditional``.

        Keyword args (stored in ``self.config`` unless noted):
            parsing_rules (dict): Schema for ``valid_extract``. Use ``'key?'`` for optional
                keys. Optional ``oneOf`` dialect for branch-shaped responses.
            validation (str|callable): Canonical validator. Callable may return ``(bool, why)``
                or bare ``bool`` (coerced). Built-ins: ``any``, ``has_keys:k1,k2``,
                ``list_min_len:N``, ``summary_v1``. Alias: ``validator=``.
            validation_mode (str): ``strict`` (default) or ``rescue``. Rescue lets a callable
                accept payloads that fail schema when structurally parseable.
            strict_schema (bool): When True, raise at construction if format uses bare
                ``None`` exemplars (opt-in CI guardrail).
            on_failure (callable): ``fn(thought, attempt, failure_kind, reason, raw_response=None)``
                invoked on each failed parse/validation attempt.
            hold_msg (bool): When True, assistant messages are held until parse+validate
                succeed. Default False preserves prior behavior (failed attempts still
                write assistant turns to MEMORY).
            repair_target (str): For dict prompts, which section key receives repair suffix.
            template_mode (str): ``format`` (default) or ``substitute``.
            include_history (bool): Include projected MEMORY history. Default True.
            parser (str|callable): ``text``, ``json``, ``list``, or custom callable.
            max_retries (int): Retry attempts after parse/validation failure. Default 1.
            retry_delay (float): Seconds between retries.
            required_vars, optional_vars (list): Variables pulled from MEMORY for context.
            output_var (str): Where to store result. Default ``{name}_result``.
            pre_hook, post_hook (callable): Before/after execution hooks.
            on_token (callable): Streaming hook ``fn(chunk)`` when LLM supports streaming.
            channel (str): Message channel for assistant turns. Default ``api``.
            add_reflection (bool): Write reasoning trace on success. Default True.

        Raises:
            ValueError: When ``strict_schema=True`` and ``parsing_rules`` contain bare
                ``None`` exemplars (None means value must be null, not optional field).
        """
        self.name = name
        self.id = event_stamp()
        self.llm = llm
        self.prompt = prompt
        self.operation = operation

        # Store any additional configuration parameters
        self.config = kwargs.copy()
        if self.config.get("parse") and not self.config.get("parser"):
            self.config["parser"] = self.config["parse"]

        # Optionally, store a description or docstring if provided
        self.description = kwargs.get("description", None)

        # Optionally, store validation rules, parsing functions, etc.
        self.validation = kwargs.get("validation", None)
        self.parse_fn = kwargs.get("parse_fn", None)
        self.max_retries = kwargs.get("max_retries", 1)
        self.retry_delay = kwargs.get("retry_delay", 0)

        # Native structured output JSON Schema and per-call reasoning effort (#38)
        output_schema = kwargs.get("output_schema", None)
        if output_schema is not None and not isinstance(output_schema, dict):
            raise ValueError(
                "output_schema must be a JSON Schema dict or None, got: {}".format(
                    type(output_schema).__name__
                )
            )
        self.output_schema = output_schema

        raw_reasoning = kwargs.get("reasoning", None)
        raw_effort = kwargs.get("reasoning_effort", None)
        if raw_reasoning is None and raw_effort is not None:
            raw_reasoning = {"effort": raw_effort}
        self.reasoning = raw_reasoning
        self._schema_fallback_active = False

        # Optionally, store default context variables or requirements
        self.required_vars = kwargs.get("required_vars", [])
        self.optional_vars = kwargs.get("optional_vars", [])

        # Optionally, store output variable name
        self.output_var = kwargs.get(
            "output_var", "{}_result".format(self.name) if self.name else None
        )

        # Internal state for tracking last result, errors, etc.
        self.last_result = None
        self.last_error = None
        self.last_outcome = None
        self.last_prompt = None
        self.last_msgs = None
        self.last_response = None

        # Allow for custom hooks (pre/post processing)
        self.pre_hook = kwargs.get("pre_hook", None)
        self.post_hook = kwargs.get("post_hook", None)
        self.on_failure = kwargs.get("on_failure", None)

        # Opt-in production-lane settings (hold_msg defaults True so failed drafts
        # do not pollute conversation history unless explicitly requested)
        self.validation_mode = kwargs.get("validation_mode", "strict")
        self.strict_schema = kwargs.get("strict_schema", False)
        self.hold_msg = kwargs.get("hold_msg", True)
        self.instruct_schema = kwargs.get("instruct_schema", True)
        self.record_prompt = kwargs.get("record_prompt", False)
        visibility = kwargs.get("visibility", "public")
        if visibility not in ("public", "internal", "silent"):
            raise ValueError(
                "visibility must be 'public', 'internal', or 'silent', got: {!r}".format(visibility)
            )
        self.visibility = visibility
        retry = dict(kwargs.get("retry") or {})
        retry.setdefault("on", {})
        retry.setdefault("backoff_base", 0.5)
        retry.setdefault("max_backoff", 8.0)
        retry.setdefault("fallback_llm", None)
        self.retry = retry
        self._used_fallback_llm = False

        template_mode = kwargs.get("template_mode", "format")
        if template_mode not in ("format", "substitute"):
            raise ValueError(
                "template_mode must be 'format' or 'substitute', got: {!r}".format(
                    template_mode
                )
            )
        self.template_mode = template_mode
        include_history = kwargs.get("include_history", True)
        if not isinstance(include_history, bool):
            raise ValueError(
                "include_history must be a bool, got: {!r}".format(include_history)
            )
        self.include_history = include_history

        # Transient state for rescue-mode schema errors (per execution)
        self._pending_schema_error = None
        self._failure_attempts = []

        if self.strict_schema:
            self._check_strict_schema()

        # Execution history tracking
        self.execution_history = []

    def _check_strict_schema(self):
        """
        Raise at construction when opt-in strict_schema finds None exemplars.

        Bare None in a format dict means the field value must be null — a common
        author mistake when they meant optional presence. Use key? or omit the key.
        """
        parsing_rules = self.config.get("parsing_rules")
        if not parsing_rules:
            return
        schema = parsing_rules.get("format")
        if schema is None:
            return
        paths = scan_none_exemplars(schema)
        if paths:
            raise ValueError(
                "strict_schema=True: bare None exemplar at {}. None means the value must "
                "be null, not optional. Use 'key?' for optional presence, omit the key, "
                "or use validation_mode='rescue'.".format(", ".join(paths))
            )

    def _validation_mode(self):
        return self.config.get("validation_mode", self.validation_mode)

    def _hold_msg(self):
        return self.config.get("hold_msg", self.hold_msg)

    def _template_mode(self):
        mode = self.config.get("template_mode", self.template_mode)
        if mode not in ("format", "substitute"):
            raise ValueError(
                "template_mode must be 'format' or 'substitute', got: {!r}".format(mode)
            )
        return mode

    def _include_history(self):
        include_history = self.config.get(
            "include_history",
            self.include_history,
        )
        if not isinstance(include_history, bool):
            raise ValueError(
                "include_history must be a bool, got: {!r}".format(include_history)
            )
        return include_history

    def _render_template_value(self, template, ctx):
        """
        Render a configured prompt value without touching MEMORY messages.

        String templates use the selected rendering mode. Dict templates retain
        legacy format-mode behavior, while substitute mode renders each string
        section before assembly. Historical message content is never passed
        through this helper.
        """
        mode = self._template_mode()
        if isinstance(template, dict):
            if mode == "format":
                return construct_prompt(template)
            rendered = {}
            for key, text in template.items():
                if isinstance(text, str):
                    rendered[key] = render_template(text, ctx, mode)
                else:
                    rendered[key] = text
            return construct_prompt(rendered)
        if isinstance(template, str):
            return render_template(template, ctx, mode)
        return str(template)

    def _prepare_and_validate(self, parsed_result):
        """
        Prepare and validate one parsed result.

        The base implementation preserves the public subclass contract by
        calling ``self.validate(parsed_result)`` polymorphically and returning
        the parsed value unchanged. PLAN overrides this protected seam to
        normalize once before its internal plan checks.

        Args:
            parsed_result: Parsed output from the model response.

        Returns:
            tuple: ``(prepared_result, is_valid, reason_string)``.
        """
        valid, why = self.validate(parsed_result)
        return parsed_result, valid, why

    def _normalize_validator_result(self, result):
        """
        Coerce validator return values to (bool, str).

        Callable validators should return ``(bool, why)``, but bare ``bool`` returns
        are valid Python and are coerced automatically. Without coercion, a bare
        ``True`` crashed tuple unpack and sent THOUGHT into silent retry loops.

        Args:
            result: Validator return — ``(bool, str)``, bare ``bool``, or other truthy/falsy.

        Returns:
            tuple: ``(is_valid, reason_string)``
        """
        if isinstance(result, tuple) and len(result) == 2:
            return bool(result[0]), str(result[1])
        if isinstance(result, bool):
            return result, "validator returned bool"
        return bool(result), "validator returned {!r}".format(result)

    def _record_failure(self, memory, attempt, failure_kind, reason, raw_response=None):
        """
        Write structured failure visibility to MEMORY and optional on_failure hook.

        Every failed parse or validation attempt calls this before retry or exhaustion.
        Default lane always writes:
          - JSON log event with ``event: thought_failure``
          - ``{name}_last_error`` var (reason, failure_kind, full attempts list)
          - ``{name}_attempts`` var (integer count)

        Production lane may also pass ``on_failure=`` for metrics or external tracing.

        Args:
            memory: MEMORY instance being updated.
            attempt (int): 1-based attempt number within this execution.
            failure_kind (str): One of ``schema``, ``validation``, ``contract``,
                ``exception``, ``extract``.
            reason (str): Human-oriented failure message (may be humanized for repair).
            raw_response (str, optional): LLM text preview (truncated to 500 chars in log).
        """
        event = {
            "event": "thought_failure",
            "thought_name": self.name,
            "attempt": attempt,
            "failure_kind": failure_kind,
            "reason": reason,
        }
        if raw_response is not None:
            preview = str(raw_response)
            if len(preview) > 500:
                preview = preview[:500] + "..."
            event["raw_response_preview"] = preview

        self._failure_attempts.append(event)
        if hasattr(self, "_validation_messages") and isinstance(self._validation_messages, list):
            self._validation_messages.append(reason)

        if hasattr(memory, "add_log") and callable(getattr(memory, "add_log", None)):
            memory.add_log(json.dumps(event))

        if self.name:
            if hasattr(memory, "set_var") and callable(getattr(memory, "set_var", None)):
                memory.set_var(
                    "{}_last_error".format(self.name),
                    {
                        "reason": reason,
                        "failure_kind": failure_kind,
                        "attempts": list(self._failure_attempts),
                    },
                    desc="Last error for thought: {}".format(self.name),
                )
                memory.set_var(
                    "{}_attempts".format(self.name),
                    attempt,
                    desc="Attempts for thought: {}".format(self.name),
                )

        if self.on_failure and callable(self.on_failure):
            self.on_failure(self, attempt, failure_kind, reason, raw_response)

    def _format_repair_reason(self, why):
        """Build model-friendly repair text from an internal failure reason."""
        text = str(why)
        if text.startswith("Schema-based parsing failed:"):
            text = text[len("Schema-based parsing failed:"):].strip()
        parsing_rules = self.config.get("parsing_rules")
        schema = None
        if parsing_rules:
            schema = parsing_rules.get("format")
        friendly = humanize_schema_error(text, schema)
        if schema is not None and "Expected schema:" not in friendly:
            return "{} Expected format: {}".format(
                friendly, format_schema_annotation(schema)
            )
        return friendly

    def _add_assistant_msg(self, memory, response, channel):
        """Write the assistant turn unless visibility is 'internal' or 'silent'."""
        if self.visibility != "public":
            return
        memory.add_msg("assistant", response, channel=channel)

    def _schema_instruction(self):
        """Return the first-attempt 'Expected format' line, or '' when not applicable."""
        parsing_rules = self.config.get("parsing_rules")
        if not self.instruct_schema or not parsing_rules:
            return ""
        schema = parsing_rules.get("format")
        if schema is None:
            return ""
        return "\n\nExpected format: {}".format(format_schema_annotation(schema))

    def _backoff_sleep(self, failure_count):
        """Sleep with exponential backoff after a transport failure when enabled."""
        import time as time_module

        if self.retry["on"].get("http") != "backoff":
            return
        delay = min(
            float(self.retry["max_backoff"]),
            float(self.retry["backoff_base"]) * (2 ** max(0, failure_count - 1)),
        )
        if delay > 0:
            time_module.sleep(delay)

    def _build_outcome(
        self,
        ok,
        attempts,
        error_class=None,
        error=None,
        finish_reason=None,
        usage=None,
        validation_messages=None,
    ):
        """Construct the plain JSON-safe outcome dict stored at {name}_outcome."""
        outcome = {
            "ok": bool(ok),
            "error_class": None if ok else error_class,
            "error": None if ok else error,
            "finish_reason": finish_reason,
            "usage": dict(usage) if isinstance(usage, dict) else None,
            "attempts": int(attempts),
            "validation_messages": list(validation_messages or []),
        }
        if self._used_fallback_llm:
            outcome["used_fallback_llm"] = True
        return outcome

    def _write_extra_outcome_vars(self, memory):
        """Hook for subclasses (e.g. DECIDE) to write extra outcome vars before emits/hooks."""
        return None

    def run(self, vars=None, memory=None, **kwargs):
        """
        Execute this thought on a fresh (or supplied) ``MEMORY`` and return the parsed result.

        Replaces repetitive ``mem = MEMORY(); mem.set_var(...); mem = thought(mem);
        mem.get_var(...)`` boilerplate for standalone extraction, classification,
        and planning calls.

        Args:
            vars (dict, optional): Variables seeded onto ``memory`` via ``set_var``
                before execution.
            memory (MEMORY, optional): Existing ``MEMORY`` instance to update.
                When omitted, a fresh ``MEMORY()`` is created.
            **kwargs: Forwarded to ``self(memory, **kwargs)``.

        Returns:
            object: Parsed result stored in ``self.output_var`` (or ``self.last_result``
            when ``self.output_var`` is ``None``).

        Example:
            >>> result = thought.run({"question": "What is 2+2?", "facts": "2+2=4"})
        """
        from thoughtflow.memory import MEMORY

        mem = memory if memory is not None else MEMORY()
        if isinstance(vars, dict):
            for key, val in vars.items():
                if hasattr(mem, "set_var") and callable(getattr(mem, "set_var", None)):
                    mem.set_var(key, val)
        mem = self(mem, vars=vars, **kwargs)
        if self.output_var and hasattr(mem, "get_var") and callable(getattr(mem, "get_var", None)):
            return mem.get_var(self.output_var)
        return self.last_result

    def __call__(self, memory, vars={}, **kwargs):
        """
        Execute the thought on the given MEMORY object.

        Args:
            memory: MEMORY object.
            vars: Optional dictionary of variables to pass to the thought.
            **kwargs: Additional parameters for execution.
        Returns:
            Updated MEMORY object with result stored (if applicable).
        """
        import time as time_module
        
        start_time = time_module.time()
        
        # Allow vars to be None
        if vars is None:
            vars = {}
        
        # Pre-hook
        if self.pre_hook and callable(self.pre_hook):
            self.pre_hook(self, memory, vars, **kwargs)

        # Determine operation type
        operation = self.operation or 'llm_call'
        self._failure_attempts = []
        self._last_finish_reason = None
        self._last_call_usage = None
        self._validation_messages = []
        self._used_fallback_llm = False
        
        # Dispatch to appropriate handler based on operation type
        if operation == 'llm_call':
            result, last_error, attempts_made = self._execute_llm_call(memory, vars, **kwargs)
        elif operation == 'memory_query':
            result, last_error, attempts_made = self._execute_memory_query(memory, vars, **kwargs)
        elif operation == 'variable_set':
            result, last_error, attempts_made = self._execute_variable_set(memory, vars, **kwargs)
        elif operation == 'conditional':
            result, last_error, attempts_made = self._execute_conditional(memory, vars, **kwargs)
        else:
            raise ValueError("Unknown operation: {}. Valid operations: {}".format(operation, self.VALID_OPERATIONS))
        
        # Calculate execution duration
        duration_ms = (time_module.time() - start_time) * 1000
        
        # Build execution event and structured outcome
        failed = result is None and last_error is not None
        failure_kind = (
            self._failure_attempts[-1]['failure_kind']
            if (failed and self._failure_attempts)
            else ('exception' if failed else None)
        )
        outcome = self._build_outcome(
            ok=not failed,
            attempts=attempts_made,
            error_class=failure_kind,
            error=last_error,
            finish_reason=self._last_finish_reason,
            usage=self._last_call_usage,
            validation_messages=self._validation_messages,
        )
        # Known only for an llm built with raise_errors, so no new key otherwise
        if failed and getattr(self, "_error_kind", None):
            outcome["error_kind"] = self._error_kind
        self.last_outcome = outcome

        execution_event = {
            'thought_name': self.name,
            'thought_id': self.id,
            'operation': operation,
            'attempts': attempts_made,
            'success': not failed,
            'failed': failed,
            'duration_ms': round(duration_ms, 2),
            'output_var': self.output_var
        }

        if failed:
            execution_event['error'] = last_error
            execution_event['failure_kind'] = failure_kind or 'unknown'
            if hasattr(memory, "add_log") and callable(getattr(memory, "add_log", None)):
                memory.add_log("Thought execution failed: " + json.dumps(execution_event))
            self.update_memory(memory, None)
        else:
            if hasattr(memory, "add_log") and callable(getattr(memory, "add_log", None)):
                memory.add_log("Thought execution complete: " + json.dumps(execution_event))
            self.update_memory(memory, result)

        # Record total attempts and structured outcome on MEMORY
        if self.name and hasattr(memory, "set_var") and callable(getattr(memory, "set_var", None)):
            memory.set_var(
                "{}_attempts".format(self.name),
                attempts_made,
                desc="Total attempts for thought: {}".format(self.name),
            )
            memory.set_var(
                "{}_outcome".format(self.name),
                dict(self.last_outcome),
                desc="Structured outcome for thought: {}".format(self.name),
            )
            self._write_extra_outcome_vars(memory)
        if hasattr(memory, "emit") and callable(getattr(memory, "emit", None)):
            emit_kind = "thought_failed" if failed else "thought_completed"
            emit_payload = {
                "thought_name": self.name,
                "thought_id": self.id,
                "operation": operation,
                "ok": bool(self.last_outcome.get("ok")),
                "error_class": self.last_outcome.get("error_class"),
                "finish_reason": self.last_outcome.get("finish_reason"),
                "attempts": attempts_made,
                "duration_ms": round(duration_ms, 2),
            }
            memory.emit(emit_kind, emit_payload)
        
        # Track execution history on the THOUGHT instance
        self.execution_history.append({
            'stamp': event_stamp(),
            'memory_id': getattr(memory, 'id', None),
            'operation': operation,
            'duration_ms': duration_ms,
            'success': not failed,
            'failed': failed,
            'attempts': attempts_made,
            'error': self.last_error
        })

        # Post-hook
        if self.post_hook and callable(self.post_hook):
            self.post_hook(self, memory, self.last_result, self.last_error)

        return memory

    def _build_repair_suffix(self, why):
        """
        Build the repair suffix for retry attempts.

        Subclasses (e.g. PLAN) override this to add domain-specific constraints.
        Base THOUGHT appends humanized failure reason from _format_repair_reason,
        which includes schema annotation when parsing_rules are set.

        Args:
            why (str): Reason the previous attempt failed.

        Returns:
            str: Suffix appended to prompt for the next LLM attempt.
        """
        return "\n(Please return only the requested format; your last answer failed: {})".format(
            self._format_repair_reason(why)
        )

    def _append_repair_suffix(self, original_prompt, working_prompt, repair_suffix):
        """
        Append repair suffix to str or dict prompt, honoring repair_target.

        For dict prompts, repair text goes on ``repair_target`` if set, otherwise
        the last key. This keeps multi-section prompts from polluting the wrong
        section on retry.

        Args:
            original_prompt: Immutable baseline (never mutated).
            working_prompt: Current prompt copy for this retry iteration.
            repair_suffix (str): Model-friendly repair text from _build_repair_suffix.

        Returns:
            Updated prompt (str or dict) for the next attempt.
        """
        import copy as copy_module

        if isinstance(original_prompt, str):
            return original_prompt.rstrip() + repair_suffix
        if isinstance(original_prompt, dict):
            updated = copy_module.deepcopy(original_prompt)
            target = self.config.get("repair_target")
            if target and target in updated:
                key = target
            else:
                key = list(updated.keys())[-1]
            updated[key] = updated[key].rstrip() + repair_suffix
            return updated
        return working_prompt

    def _execute_llm_call(self, memory, vars, **kwargs):
        """
        Execute an llm_call with parse-validate-retry loop.

        Pipeline per attempt (order is fixed):
          1. Build messages from working_prompt + MEMORY context
          2. Call LLM
          3. parse_response — schema (valid_extract) runs here, not in validate()
          4. Prepare/normalize if needed, then validate polymorphically
          5. On success: write assistant msg (unless already held), reflection, break
          6. On failure: _record_failure, append repair suffix, retry

        hold_msg: when True, assistant messages from failed attempts are skipped so
        retry pollution does not reach downstream context staging.

        Returns:
            tuple: (result, last_error, attempts_made). result is None when all
            retries exhausted; caller stores None on MEMORY and logs failed event.
        """
        import copy as copy_module
        import time as time_module

        retries_left = self.max_retries
        last_error = None
        result = None
        attempts_made = 0
        self._pending_schema_error = None
        self._failure_attempts = []
        self._schema_fallback_active = False
        self._error_kind = None
        had_schema_rejection = False
        first_failed_keys = None

        # Store original prompt to avoid mutation - work with a copy
        original_prompt = copy_module.deepcopy(self.prompt)
        working_prompt = copy_module.deepcopy(self.prompt)
        # Keep repair text separate for string prompts so format-mode rendering
        # never tries to .format() braces inside schema annotations on retry.
        pending_repair = None

        primary_llm = self.llm
        http_failures = 0
        attempt_max_tokens = None
        double_on_length = self.retry["on"].get("length") == "double_budget"

        while True:
            if retries_left <= 0:
                fallback = self.retry.get("fallback_llm")
                if fallback is not None and not self._used_fallback_llm:
                    self._used_fallback_llm = True
                    self.llm = fallback
                    retries_left = 1
                else:
                    break
            attempts_made += 1
            self._pending_schema_error = None
            response = None
            try:
                # Stage 1: prompt + context — working_prompt may carry repair suffix (dict prompts)
                self.prompt = working_prompt
                msgs = self.build_msgs(memory, vars)
                instruction = self._schema_instruction() if attempts_made == 1 else ""
                if instruction and instruction.strip() not in str(self.last_prompt or ""):
                    if msgs and msgs[-1].get("role") == "user" and isinstance(msgs[-1].get("content"), str):
                        msgs[-1]["content"] = msgs[-1]["content"].rstrip() + instruction
                        if isinstance(self.last_prompt, str):
                            self.last_prompt = self.last_prompt.rstrip() + instruction
                        self.last_msgs = msgs
                if pending_repair and isinstance(original_prompt, str):
                    if isinstance(self.last_prompt, str) and self.last_prompt:
                        self.last_prompt = self.last_prompt.rstrip() + pending_repair
                    else:
                        self.last_prompt = pending_repair
                    if msgs and msgs[-1].get("role") == "user":
                        msgs[-1]["content"] = msgs[-1]["content"].rstrip() + pending_repair
                    else:
                        msgs.append({"role": "user", "content": pending_repair})
                    self.last_msgs = msgs

                # Stage 2: LLM call
                llm_kwargs = dict(self.config.get("llm_params", {}))
                llm_kwargs.update(kwargs)
                if attempt_max_tokens is not None:
                    llm_kwargs["max_tokens"] = attempt_max_tokens
                response = self.run_llm(msgs, **llm_kwargs)
                self.last_response = response
                self._last_finish_reason = getattr(self.llm, "last_finish_reason", None)
                llm_usage = getattr(self.llm, "last_usage", None)
                if isinstance(llm_usage, dict):
                    self._emit_usage_event(memory, llm_usage, client=self.llm)
                    if self._last_call_usage is None:
                        self._last_call_usage = dict(llm_usage)
                    else:
                        self._last_call_usage["prompt_tokens"] = (
                            self._last_call_usage.get("prompt_tokens", 0)
                            + llm_usage.get("prompt_tokens", 0)
                        )
                        self._last_call_usage["completion_tokens"] = (
                            self._last_call_usage.get("completion_tokens", 0)
                            + llm_usage.get("completion_tokens", 0)
                        )
                        if "cost" in llm_usage and llm_usage["cost"] is not None:
                            self._last_call_usage["cost"] = (
                                (self._last_call_usage.get("cost") or 0) + llm_usage["cost"]
                            )

                channel = self.config.get("channel", "api")

                llm_err = getattr(self.llm, "last_error", None)
                if llm_err and (response is None or response == ""):
                    last_error = str(llm_err)
                    self.last_error = last_error
                    self._record_failure(
                        memory,
                        attempts_made,
                        "http",
                        last_error,
                        raw_response=response,
                    )
                    if hasattr(memory, "add_log") and callable(
                        getattr(memory, "add_log", None)
                    ):
                        memory.add_log(
                            "Thought '{}' HTTP/provider error: {}".format(self.name, last_error)
                        )
                    retries_left -= 1
                    http_failures += 1
                    self._backoff_sleep(http_failures)
                    if self.retry_delay:
                        time_module.sleep(self.retry_delay)
                    continue

                if self._last_finish_reason == "length":
                    if double_on_length:
                        base_budget = (
                            attempt_max_tokens
                            or llm_kwargs.get("max_tokens")
                            or (getattr(self.llm, "default_params", None) or {}).get("max_tokens")
                            or getattr(self.llm, "max_tokens", None)
                            or 1024
                        )
                        attempt_max_tokens = int(base_budget) * 2
                    why_len = "Model output truncated at max_tokens (finish_reason='length')"
                    last_error = why_len
                    self.last_error = last_error
                    self._record_failure(
                        memory,
                        attempts_made,
                        "length",
                        why_len,
                        raw_response=response,
                    )
                    if not self._hold_msg() and response is not None:
                        if hasattr(memory, "add_msg") and callable(
                            getattr(memory, "add_msg", None)
                        ):
                            self._add_assistant_msg(memory, response, channel)
                    if hasattr(memory, "add_log") and callable(
                        getattr(memory, "add_log", None)
                    ):
                        memory.add_log(
                            "Thought '{}' truncated: {}".format(self.name, why_len)
                        )
                    repair_suffix = self._build_repair_suffix(why_len)
                    if isinstance(original_prompt, str):
                        pending_repair = repair_suffix
                    else:
                        working_prompt = self._append_repair_suffix(
                            original_prompt, working_prompt, repair_suffix
                        )
                    retries_left -= 1
                    if self.retry_delay:
                        time_module.sleep(self.retry_delay)
                    continue

                if response is None or (isinstance(response, str) and response.strip() == ""):
                    why_empty = "Model returned an empty response"
                    last_error = why_empty
                    self.last_error = last_error
                    self._record_failure(
                        memory,
                        attempts_made,
                        "empty",
                        why_empty,
                        raw_response=response,
                    )
                    if hasattr(memory, "add_log") and callable(
                        getattr(memory, "add_log", None)
                    ):
                        memory.add_log(
                            "Thought '{}' empty response".format(self.name)
                        )
                    repair_suffix = self._build_repair_suffix(why_empty)
                    if isinstance(original_prompt, str):
                        pending_repair = repair_suffix
                    else:
                        working_prompt = self._append_repair_suffix(
                            original_prompt, working_prompt, repair_suffix
                        )
                    retries_left -= 1
                    if self.retry_delay:
                        time_module.sleep(self.retry_delay)
                    continue

                # Stage 3: parse — schema validation lives here (valid_extract).
                # Rescue mode may set _pending_schema_error and return raw object.
                parsed = self.parse_response(response)

                # Stage 3b: prepare/normalize, then validate. The returned value
                # is the exact value tracked and stored on successful validation.
                try:
                    prepared, valid, why = self._prepare_and_validate(parsed)
                except Exception as e:
                    last_error = str(e)
                    self.last_error = last_error
                    self._record_failure(
                        memory,
                        attempts_made,
                        "validation",
                        last_error,
                        raw_response=response,
                    )
                    if not self._hold_msg():
                        if hasattr(memory, "add_msg") and callable(
                            getattr(memory, "add_msg", None)
                        ):
                            self._add_assistant_msg(memory, response, channel)
                    repair_suffix = self._build_repair_suffix(last_error)
                    if isinstance(original_prompt, str):
                        pending_repair = repair_suffix
                    else:
                        working_prompt = self._append_repair_suffix(
                            original_prompt, working_prompt, repair_suffix
                        )
                    retries_left -= 1
                    if self.retry_delay:
                        time_module.sleep(self.retry_delay)
                    continue

                self.last_result = prepared

                if valid:
                    result = prepared
                    self.last_error = None
                    # Log recovery when rescue mode accepted a schema miss
                    if had_schema_rejection and hasattr(memory, "add_log"):
                        recovery = {
                            "event": "thought_recovery",
                            "thought_name": self.name,
                            "recovered_after_schema_rejection": True,
                        }
                        if first_failed_keys is not None and isinstance(prepared, dict):
                            recovery["fields_dropped"] = [
                                k for k in first_failed_keys if k not in prepared
                            ]
                        memory.add_log(json.dumps(recovery))
                    # Success path: write assistant turn
                    if hasattr(memory, "add_msg") and callable(
                        getattr(memory, "add_msg", None)
                    ):
                        self._add_assistant_msg(memory, response, channel)
                    # Add reflection only when explicitly requested (default False
                    # to avoid duplicating the assistant reply on every turn, #17)
                    if self.config.get("add_reflection", False):
                        if hasattr(memory, "add_ref") and callable(
                            getattr(memory, "add_ref", None)
                        ):
                            response_preview = str(response)[:300]
                            if len(str(response)) > 300:
                                response_preview += "..."
                            memory.add_ref(
                                "Thought '{}': {}".format(self.name, response_preview)
                            )
                    break
                else:
                    last_error = why
                    self.last_error = why
                    failure_kind = (
                        "contract"
                        if why.startswith("validator returned")
                        else "validation"
                    )
                    self._record_failure(
                        memory, attempts_made, failure_kind, why, raw_response=response
                    )
                    if hasattr(memory, "add_log") and callable(
                        getattr(memory, "add_log", None)
                    ):
                        memory.add_log(
                            "Thought '{}' validation failed: {}".format(self.name, why)
                        )
                    repair_suffix = self._build_repair_suffix(why)
                    if isinstance(original_prompt, str):
                        pending_repair = repair_suffix
                    else:
                        working_prompt = self._append_repair_suffix(
                            original_prompt, working_prompt, repair_suffix
                        )
                    # Failed attempt: record assistant msg unless hold_msg=True
                    if not self._hold_msg():
                        if hasattr(memory, "add_msg") and callable(
                            getattr(memory, "add_msg", None)
                        ):
                            self._add_assistant_msg(memory, response, channel)
            except TemplateRenderError as e:
                # Deterministic template/variable errors cannot heal across retries;
                # record once and exit before sleeping or calling the LLM.
                last_error = str(e)
                self.last_error = last_error
                self._record_failure(
                    memory,
                    attempts_made,
                    "template",
                    last_error,
                    raw_response=None,
                )
                if hasattr(memory, "add_log") and callable(
                    getattr(memory, "add_log", None)
                ):
                    memory.add_log(
                        "Thought '{}' error: {}".format(self.name, last_error)
                    )
                break
            except ReplayMissError as e:
                last_error = str(e)
                self.last_error = last_error
                self._record_failure(
                    memory,
                    attempts_made,
                    "replay_miss",
                    last_error,
                    raw_response=None,
                )
                if hasattr(memory, "add_log") and callable(
                    getattr(memory, "add_log", None)
                ):
                    memory.add_log(
                        "Thought '{}' replay miss: {}".format(self.name, last_error)
                    )
                break
            except Exception as e:
                last_error = str(e)
                self.last_error = last_error
                # Parse failures surface as ValueError with "Schema-based parsing failed"
                if isinstance(e, ChatError):
                    failure_kind = "http"
                elif "Schema-based parsing failed" in last_error:
                    failure_kind = "schema"
                else:
                    failure_kind = "exception"
                if failure_kind == "schema":
                    had_schema_rejection = True
                if failure_kind == "http":
                    http_failures += 1
                    self._backoff_sleep(http_failures)
                self._record_failure(
                    memory,
                    attempts_made,
                    failure_kind,
                    last_error,
                    raw_response=response,
                )
                if not self._hold_msg():
                    if (
                        response is not None
                        and hasattr(memory, "add_msg")
                        and callable(getattr(memory, "add_msg", None))
                    ):
                        self._add_assistant_msg(memory, response, channel)
                if hasattr(memory, "add_log") and callable(
                    getattr(memory, "add_log", None)
                ):
                    memory.add_log(
                        "Thought '{}' error: {}".format(self.name, last_error)
                    )
                repair_suffix = self._build_repair_suffix(last_error)
                if isinstance(original_prompt, str):
                    pending_repair = repair_suffix
                else:
                    working_prompt = self._append_repair_suffix(
                        original_prompt, working_prompt, repair_suffix
                    )
            retries_left -= 1
            if self.retry_delay:
                time_module.sleep(self.retry_delay)

        # Restore original prompt and primary llm after execution
        self.prompt = original_prompt
        self.llm = primary_llm

        if self.record_prompt and self.name and result is not None and self.last_prompt is not None:
            if hasattr(memory, "set_var") and callable(getattr(memory, "set_var", None)):
                memory.set_var(
                    "{}_prompt".format(self.name),
                    self.last_prompt,
                    desc="Rendered prompt for thought: {}".format(self.name),
                )

        return result, last_error, attempts_made

    def _execute_memory_query(self, memory, vars, **kwargs):
        """
        Execute a memory query operation (no LLM involved).
        Retrieves specified variables from memory and returns them as a dict.
        
        Returns:
            tuple: (result, last_error, attempts_made)
        """
        try:
            result = {}
            
            # Get required variables
            for var in self.required_vars:
                if hasattr(memory, "get_var") and callable(getattr(memory, "get_var", None)):
                    val = memory.get_var(var)
                else:
                    val = getattr(memory, var, None)
                
                if val is None:
                    return None, "Required variable '{}' not found in memory".format(var), 1
                result[var] = val
            
            # Get optional variables
            for var in self.optional_vars:
                if hasattr(memory, "get_var") and callable(getattr(memory, "get_var", None)):
                    val = memory.get_var(var)
                else:
                    val = getattr(memory, var, None)
                
                if val is not None:
                    result[var] = val
            
            # Include any vars passed directly
            result.update(vars)
            
            self.last_result = result
            self.last_error = None
            
            if hasattr(memory, "add_log") and callable(getattr(memory, "add_log", None)):
                memory.add_log("Thought '{}' memory query completed".format(self.name))
            
            return result, None, 1
            
        except Exception as e:
            self.last_error = str(e)
            return None, str(e), 1

    def _execute_variable_set(self, memory, vars, **kwargs):
        """
        Execute a variable set operation.
        Sets variables in memory from the prompt (as dict) or vars parameter.
        
        Returns:
            tuple: (result, last_error, attempts_made)
        """
        try:
            values_to_set = {}
            
            # If prompt is a dict, use it as the values to set
            if isinstance(self.prompt, dict):
                values_to_set.update(self.prompt)
            
            # Override/add with vars parameter
            values_to_set.update(vars)
            
            # Set each variable in memory
            for key, value in values_to_set.items():
                if hasattr(memory, "set_var") and callable(getattr(memory, "set_var", None)):
                    desc = self.config.get("var_descriptions", {}).get(key, "Set by thought: {}".format(self.name))
                    memory.set_var(key, value, desc=desc)
                elif hasattr(memory, "vars"):
                    if key not in memory.vars:
                        memory.vars[key] = []
                    stamp = event_stamp(value)
                    memory.vars[key].append([stamp, value])
            
            self.last_result = values_to_set
            self.last_error = None
            
            if hasattr(memory, "add_log") and callable(getattr(memory, "add_log", None)):
                memory.add_log("Thought '{}' set {} variables".format(self.name, len(values_to_set)))
            
            return values_to_set, None, 1
            
        except Exception as e:
            self.last_error = str(e)
            return None, str(e), 1

    def _execute_conditional(self, memory, vars, **kwargs):
        """
        Execute a conditional operation.
        Evaluates a condition from config and returns the appropriate result.
        
        Config options:
            condition (callable): Function that takes (memory, vars) and returns bool
            if_true: Value/action if condition is true
            if_false: Value/action if condition is false
        
        Returns:
            tuple: (result, last_error, attempts_made)
        """
        try:
            condition_fn = self.config.get("condition")
            if_true = self.config.get("if_true")
            if_false = self.config.get("if_false")
            
            if condition_fn is None:
                return None, "No condition function provided for conditional operation", 1
            
            if not callable(condition_fn):
                return None, "Condition must be callable", 1
            
            # Evaluate condition
            ctx = self.get_context(memory)
            ctx.update(vars)
            condition_result = condition_fn(memory, ctx)
            
            # Return appropriate value
            if condition_result:
                result = if_true
                if callable(if_true):
                    result = if_true(memory, ctx)
            else:
                result = if_false
                if callable(if_false):
                    result = if_false(memory, ctx)
            
            self.last_result = result
            self.last_error = None
            
            if hasattr(memory, "add_log") and callable(getattr(memory, "add_log", None)):
                memory.add_log("Thought '{}' conditional evaluated to {}".format(self.name, bool(condition_result)))
            
            return result, None, 1
            
        except Exception as e:
            self.last_error = str(e)
            return None, str(e), 1

    def _validate_required_vars(self, ctx):
        """Raise TemplateRenderError if any configured required_vars are missing or None."""
        missing = [
            var for var in (self.required_vars or [])
            if var not in ctx or ctx[var] is None
        ]
        if missing:
            raise TemplateRenderError(
                "Required prompt variables missing: {}".format(", ".join(missing))
            )

    def build_prompt(self, memory, context_vars=None):
        """
        Build the prompt for the LLM from the configured template and context.

        Template rendering is separate from conversation history. Only the
        configured prompt template is rendered here; MEMORY message content is
        never rewritten during this step.

        Args:
            memory: MEMORY object providing context.
            context_vars (dict): Optional context variables to fill the prompt.

        Returns:
            str: The constructed prompt string.
        """
        if isinstance(context_vars, _PrebuiltContext):
            ctx = dict(context_vars)
        else:
            ctx = self.get_context(memory)
            if context_vars:
                ctx.update(context_vars)
        self._validate_required_vars(ctx)
        prompt = self._render_template_value(self.prompt, ctx)
        self.last_prompt = prompt
        return prompt

    def _emit_usage_event(self, memory, usage, client=None):
        """Emit a normalized ``'usage'`` event onto ``memory`` without double-counting ``record`` memory."""
        if not isinstance(usage, dict) or not usage:
            return
        if not (hasattr(memory, "emit") and callable(getattr(memory, "emit", None))):
            return
        model_client = client if client is not None else self.llm
        rec_mem = getattr(model_client, "_record_memory", None)
        mem_root = getattr(memory, "base", memory)
        rec_root = getattr(rec_mem, "base", rec_mem) if rec_mem is not None else None
        if rec_root is not None and mem_root is rec_root:
            return
        payload = dict(usage)
        if self.name:
            payload.setdefault("thought", self.name)
        memory.emit("usage", payload)

    def _render_prompts(self, memory, ctx):
        """
        Render ``system_prompt`` and ``prompt`` together under a single render decision.

        Neither ``self.last_prompt`` nor ``self.last_msgs`` is mutated until both
        surfaces succeed, so a missing placeholder in one surface never leaves
        the thought in a half-rendered state.
        """
        raw_sys = self.config.get("system_prompt", "")
        if raw_sys:
            try:
                sys_prompt = self._render_template_value(raw_sys, ctx)
            except TemplateRenderError as exc:
                raise TemplateRenderError("system_prompt: {}".format(exc)) from exc
        else:
            sys_prompt = ""

        try:
            usr_prompt = self.build_prompt(memory, _PrebuiltContext(ctx))
        except TemplateRenderError as exc:
            raise TemplateRenderError("prompt: {}".format(exc)) from exc

        return sys_prompt, usr_prompt

    def build_msgs(self, memory, context_vars=None):
        """
        Build the messages list for the LLM.

        Conversation history and prompt rendering are separate concerns.
        When ``include_history`` is True (default), prior turns come from
        ``MEMORY.get_llm_msgs()`` and are forwarded without template substitution.
        When False, only the configured system prompt plus one rendered user
        prompt are sent.

        Args:
            memory: MEMORY object providing context.
            context_vars (dict): Optional context variables to fill the prompt.

        Returns:
            list: List of message dicts for LLM input.
        """
        ctx = self.get_context(memory)
        if context_vars:
            ctx.update(context_vars)

        self._validate_required_vars(ctx)
        sys_prompt, usr_prompt = self._render_prompts(memory, ctx)

        msgs = []
        if self._include_history():
            if hasattr(memory, "get_llm_msgs") and callable(
                getattr(memory, "get_llm_msgs", None)
            ):
                msgs = list(memory.get_llm_msgs())
            elif hasattr(memory, "get_msgs") and callable(
                getattr(memory, "get_msgs", None)
            ):
                raw_events = memory.get_msgs(repr="list")
                msgs = [
                    {
                        "role": event.get("role", "user"),
                        "content": event.get("content", ""),
                    }
                    for event in raw_events
                ]

        # The rendered prompt already carries the latest user message when the
        # template references {last_user_msg}; drop the history copy so the
        # model does not see it twice.
        referenced = self._referenced_template_vars()
        if (
            msgs
            and msgs[-1].get("role") == "user"
            and referenced is not None
            and "last_user_msg" in referenced
            and msgs[-1].get("content") == ctx.get("last_user_msg")
        ):
            msgs = msgs[:-1]

        msgs_out = construct_msgs(
            usr_prompt=usr_prompt,
            vars={},
            sys_prompt=sys_prompt,
            msgs=msgs,
        )
        self.last_msgs = msgs_out
        return msgs_out

    def _referenced_template_vars(self):
        """
        Return the set of variable identifiers referenced by this thought's
        templates and explicit var lists, or ``None`` when all variables may be
        needed (e.g. ``memory_query`` or ``conditional`` operations).

        Used by ``get_context`` so compressed large objects (``{'_obj_ref': ...}``)
        stored in MEMORY are only decompressed when actually referenced.
        """
        op = self.operation or "llm_call"
        if op in ("memory_query", "conditional") or callable(self.prompt):
            return None

        referenced = set(self.required_vars or []) | set(self.optional_vars or [])
        sys_tpl = self.config.get("system_prompt")
        if isinstance(sys_tpl, str):
            referenced.update(_TEMPLATE_FIELD_RE.findall(sys_tpl))

        if isinstance(self.prompt, str):
            referenced.update(_TEMPLATE_FIELD_RE.findall(self.prompt))
        elif isinstance(self.prompt, dict):
            for section in self.prompt.values():
                if isinstance(section, str):
                    referenced.update(_TEMPLATE_FIELD_RE.findall(section))
        elif self.prompt is not None:
            return None

        return referenced

    @staticmethod
    def _raw_var_is_obj_ref(memory, var_name):
        """Return True when the latest stored entry for ``var_name`` is a compressed object ref."""
        vars_map = getattr(memory, "vars", None)
        if not isinstance(vars_map, dict):
            return False
        history = vars_map.get(var_name)
        if not isinstance(history, list) or not history:
            return False
        last_entry = history[-1]
        if isinstance(last_entry, (list, tuple)) and len(last_entry) >= 2:
            return is_obj_ref(last_entry[1])
        return False

    def get_context(self, memory):
        """
        Extract relevant context from the MEMORY object for this thought.

        Plain scalar/collection variables are copied into context directly, while
        compressed large-object references (``_obj_ref``) are decompressed lazily
        only when referenced by ``prompt``, ``system_prompt``, ``required_vars``,
        or ``optional_vars``.

        Args:
            memory: MEMORY object.

        Returns:
            dict: Context variables for prompt filling.
        """
        ctx = {}
        needed_vars = self._referenced_template_vars()
        # If required_vars is specified, try to get those from memory
        if hasattr(self, "required_vars") and self.required_vars:
            for var in self.required_vars:
                # Try to get from memory.get_var if available
                if hasattr(memory, "get_var") and callable(
                    getattr(memory, "get_var", None)
                ):
                    val = memory.get_var(var)
                else:
                    val = getattr(memory, var, None)
                if val is not None:
                    ctx[var] = val
        # Optionally, add optional_vars if present in memory (default to empty
        # string when unset so {opt} placeholders in format mode still render)
        if hasattr(self, "optional_vars") and self.optional_vars:
            for var in self.optional_vars:
                if hasattr(memory, "get_var") and callable(
                    getattr(memory, "get_var", None)
                ):
                    val = memory.get_var(var)
                else:
                    val = getattr(memory, var, None)
                ctx[var] = val if val is not None else ""
        # Add some common context keys if available (content_only=True for prompt templates)
        if hasattr(memory, "last_user_msg") and callable(
            getattr(memory, "last_user_msg", None)
        ):
            ctx["last_user_msg"] = memory.last_user_msg(content_only=True)
        if hasattr(memory, "last_asst_msg") and callable(
            getattr(memory, "last_asst_msg", None)
        ):
            ctx["last_asst_msg"] = memory.last_asst_msg(content_only=True)
        if hasattr(memory, "get_msgs") and callable(getattr(memory, "get_msgs", None)):
            try:
                ctx["messages"] = memory.get_msgs(
                    include=["system", "user", "assistant", "tool"],
                    repr="str",
                )
            except TypeError:
                ctx["messages"] = memory.get_msgs(repr="str")
        if hasattr(memory, "vars"):
            for var_name in memory.vars:
                if var_name in ctx:
                    continue
                if (
                    needed_vars is not None
                    and var_name not in needed_vars
                    and self._raw_var_is_obj_ref(memory, var_name)
                ):
                    continue
                if hasattr(memory, "get_var") and callable(
                    getattr(memory, "get_var", None)
                ):
                    val = memory.get_var(var_name)
                else:
                    val = memory.vars.get(var_name)
                if val is not None:
                    ctx[var_name] = val
        return ctx

    @staticmethod
    def _msgs_with_schema_prompt(msgs, schema):
        """Return a copy of ``msgs`` with a JSON Schema system instruction appended."""
        schema_msg = {
            "role": "system",
            "content": (
                "You must respond with ONLY valid JSON (no markdown, no explanation) "
                "conforming to this JSON Schema:\n"
                + json.dumps(schema, separators=(",", ":"))
            ),
        }
        return [dict(m) for m in msgs] + [schema_msg]

    @staticmethod
    def _is_schema_rejection_error(err_text):
        """Return ``True`` when a provider HTTP error indicates structured output rejection."""
        if not err_text:
            return False
        low = str(err_text).lower()
        cues = (
            "response_format",
            "json_schema",
            "structured_output",
            "structured output",
        )
        return any(cue in low for cue in cues)

    def run_llm(self, msgs, **llm_kwargs):
        """
        Execute the LLM call with the given messages.
        !!! USE THE EXISTING LLM CLASS !!!

        When ``self.output_schema`` is configured, forwards ``output_schema`` to
        ``LLM.call()`` so providers enforce structured JSON natively, degrading
        transparently to prompt-guided JSON + ``THOUGHT`` parse-and-repair when
        a mock or model endpoint does not support native structured output.
        When ``self.reasoning`` is configured, injects ``reasoning`` into
        ``llm_kwargs`` unless overridden per-call.

        When an ``on_token`` callable is set in the thought's config, the LLM
        response is streamed: the hook is invoked with each text chunk as it
        arrives, and the complete joined text then flows through the normal
        parse/validate/store pipeline. The memory contract is unchanged —
        the thought still returns only when complete.

        Args:
            msgs (list): List of message dicts.
            **llm_kwargs: Additional LLM parameters.

        Returns:
            str: Raw LLM response.
        """
        if self.llm is None:
            raise ValueError("No LLM instance provided to this THOUGHT.")

        if (
            self.reasoning is not None
            and "reasoning" not in llm_kwargs
            and "reasoning_effort" not in llm_kwargs
        ):
            llm_kwargs["reasoning"] = (
                dict(self.reasoning) if isinstance(self.reasoning, dict) else self.reasoning
            )

        active_schema = self.output_schema if not self._schema_fallback_active else None
        effective_msgs = (
            self._msgs_with_schema_prompt(msgs, self.output_schema)
            if (self.output_schema and self._schema_fallback_active)
            else msgs
        )

        # Streaming path: when on_token is configured and the LLM supports
        # streaming, feed chunks to the hook and join the full text.
        on_token = self.config.get("on_token", None)
        if on_token and callable(on_token) and hasattr(self.llm, "call"):
            try:
                chunks = []
                stream_kwargs = {"stream": True}
                if active_schema is not None:
                    stream_kwargs["output_schema"] = active_schema
                try:
                    for chunk in self.llm.call(effective_msgs, llm_kwargs, **stream_kwargs):
                        chunks.append(chunk)
                        on_token(chunk)
                except ChatError as exc:
                    self._absorb_llm_error(exc)
                return "".join(chunks)
            except TypeError:
                # LLM.call() does not accept stream= or output_schema= — fall through
                # to the standard non-streaming call below.
                pass

        # The LLM class is expected to be callable: llm(msgs, **kwargs)
        # If LLM is a class with .call, use that (standard interface)
        if hasattr(self.llm, "call") and callable(getattr(self.llm, "call", None)):
            if active_schema is not None:
                try:
                    response = self._call_llm(
                        effective_msgs, llm_kwargs, output_schema=active_schema
                    )
                except TypeError:
                    self._schema_fallback_active = True
                    fallback_msgs = self._msgs_with_schema_prompt(msgs, self.output_schema)
                    response = self._call_llm(fallback_msgs, llm_kwargs)
                else:
                    empty_reply = (
                        response is None
                        or response == ""
                        or (isinstance(response, list) and (not response or not response[0]))
                    )
                    err_text = getattr(self.llm, "last_error", None)
                    if empty_reply and self._is_schema_rejection_error(err_text):
                        try:
                            self.llm.last_error = None
                        except Exception:
                            pass
                        self._schema_fallback_active = True
                        fallback_msgs = self._msgs_with_schema_prompt(msgs, self.output_schema)
                        response = self._call_llm(fallback_msgs, llm_kwargs)
            else:
                response = self._call_llm(effective_msgs, llm_kwargs)
        elif hasattr(self.llm, "chat") and callable(getattr(self.llm, "chat", None)):
            response = self.llm.chat(effective_msgs, **llm_kwargs)
        else:
            response = self.llm(effective_msgs, **llm_kwargs)

        # Handle list response from LLM.call() - it returns a list of choices
        if isinstance(response, list):
            response = response[0] if response else ""

        # If response is a dict with 'content', extract it
        if isinstance(response, dict) and "content" in response:
            return response["content"]

        return response

    def _call_llm(self, msgs, llm_kwargs, **extra):
        """
        Run ``self.llm.call``, treating a raised failure like a returned one.

        An llm built with ``raise_errors=True`` raises where it would otherwise
        return nothing. Turning that back into an empty reply keeps schema
        fallback, retries, and backoff identical for both kinds of client.

        Returns:
            list or object: The reply from ``call``, or ``[]`` after a failure.
        """
        try:
            return self.llm.call(msgs, llm_kwargs, **extra)
        except ChatError as exc:
            self._absorb_llm_error(exc)
            return []

    def _absorb_llm_error(self, exc):
        """
        Remember the kind of an opted-in LLM failure, or re-raise any other.

        Args:
            exc (ChatError): The error raised by ``self.llm.call``.
        """
        if getattr(self.llm, "raise_errors", False) is not True:
            raise exc
        self._error_kind = exc.kind

    def parse_response(self, response):
        """
        Parse the LLM response to extract the desired content.

        Resolution order:
          1. Custom ``parse_fn`` if provided
          2. ``parsing_rules`` via ``valid_extract`` (schema validation happens here)
          3. ``output_schema`` JSON extraction + JSON Schema check (when no explicit
             ``parser`` or ``parsing_rules`` override is set)
          4. Built-in ``parser``: ``text``, ``json`` (balanced extraction), ``list``
          5. Default: return raw string

        When ``parsing_rules`` are set, callable ``validation=`` does **not** run for
        payloads that fail schema unless ``validation_mode='rescue'``. In rescue mode,
        ``extract_raw_object`` may return a structurally parsed object and stash the
        schema error in ``_pending_schema_error`` for ``validate()`` to consider.

        Args:
            response (str): Raw LLM response text.

        Returns:
            object: Parsed result (str, list, dict, etc.).

        Raises:
            ValueError: When schema parsing fails and rescue does not recover.
        """
        # Use custom parse_fn if provided
        if self.parse_fn and callable(self.parse_fn):
            return self.parse_fn(response)
        
        # Schema path: valid_extract enforces parsing_rules before validate() runs
        parsing_rules = self.config.get("parsing_rules")
        if parsing_rules:
            try:
                return valid_extract(response, parsing_rules)
            except ValidExtractError as e:
                # Rescue lane: parse structure without schema, let callable validator decide
                if self._validation_mode() == "rescue" and self._has_callable_validation():
                    try:
                        parsed = extract_raw_object(response, parsing_rules)
                        self._pending_schema_error = str(e)
                        return parsed
                    except ValidExtractError:
                        pass
                raise ValueError("Schema-based parsing failed: {}".format(e))
        
        # Use built-in parser based on config
        parser = self.config.get("parser", None)
        if parser is None and self.output_schema is not None:
            if isinstance(response, (dict, list)):
                parsed_json = response
            else:
                text = str(response or "").strip()
                fence_match = re.match(
                    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
                    text,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                if fence_match:
                    text = fence_match.group(1).strip()
                json_str = extract_balanced_json(text)
                if not json_str:
                    raise ValueError(
                        "Schema-based parsing failed: No JSON object or array found in response."
                    )
                try:
                    parsed_json = json.loads(json_str)
                except json.JSONDecodeError as exc:
                    raise ValueError("Schema-based parsing failed: {}".format(exc)) from exc
            ok, why = validate_json_schema_basic(parsed_json, self.output_schema)
            if not ok:
                raise ValueError("Schema-based parsing failed: {}".format(why))
            return parsed_json

        if parser is None:
            # Default: return as string
            return response
        if parser == "text":
            return response
        elif parser == "json":
            # Balanced extraction avoids greedy regex spanning unrelated prose
            text = response.strip()
            fence_match = re.match(
                r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
                text,
                flags=re.DOTALL | re.IGNORECASE,
            )
            if fence_match:
                text = fence_match.group(1).strip()
            json_str = extract_balanced_json(text)
            if json_str:
                return json.loads(json_str)
            raise ValueError("No JSON object or array found in response.")
        elif parser == "list":
            import ast
            # Find first list literal
            match = re.search(r"(\[.*\])", response, re.DOTALL)
            if match:
                list_str = match.group(1)
                return ast.literal_eval(list_str)
            else:
                raise ValueError("No list found in response.")
        elif callable(parser):
            return parser(response)
        else:
            # Unknown parser, return as is
            return response

    def _has_callable_validation(self):
        validator = self.validation if self.validation is not None else self.config.get("validator", None)
        return validator is not None and callable(validator)

    @staticmethod
    def _evaluate_declarative_rules(parsed_result, rules):
        """
        Evaluate a JSON-serializable list of declarative validation rule dicts.

        Supported rule ops:
          - ``{"op": "in", "field": "k", "allowed": [...]}``
          - ``{"op": "non_empty", "field": "k"}``
          - ``{"op": "range", "field": "k", "min": 0, "max": 100}``
          - ``{"op": "regex", "field": "k", "pattern": "^...$"}``
          - ``{"op": "has_keys", "keys": ["k1", "k2"]}``

        When ``field`` is omitted on ``in``, ``non_empty``, ``range``, or
        ``regex``, the rule validates ``parsed_result`` directly rather than a
        dict field, enabling pure-JSON portable THOUGHT definitions without
        unserializable Python lambdas.
        """
        for rule in rules:
            if not isinstance(rule, dict) or "op" not in rule:
                return False, "Invalid declarative validation rule: {!r}".format(rule)
            op = rule["op"]
            if op == "has_keys":
                req_keys = rule.get("keys") or []
                if not isinstance(parsed_result, dict):
                    return False, "Result is not a dict"
                missing = [k for k in req_keys if k not in parsed_result]
                if missing:
                    return False, "Missing keys: {}".format(missing)
                continue

            field = rule.get("field")
            if field is not None:
                if not isinstance(parsed_result, dict):
                    return False, "Expected dict to validate field '{}'".format(field)
                val = parsed_result.get(field)
                label = field
            else:
                val = parsed_result
                label = "value"

            if op == "in":
                allowed = rule.get("allowed") or []
                if val not in allowed:
                    return False, "{}={!r} must be one of {}".format(label, val, allowed)
            elif op == "non_empty":
                if val is None or (isinstance(val, (str, list, dict)) and len(val.strip() if isinstance(val, str) else val) == 0):
                    return False, "{} must be non-empty".format(label)
            elif op == "range":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    return False, "{}={!r} must be numeric".format(label, val)
                low = rule.get("min")
                high = rule.get("max")
                if low is not None and val < low:
                    return False, "{}={!r} must be >= {}".format(label, val, low)
                if high is not None and val > high:
                    return False, "{}={!r} must be <= {}".format(label, val, high)
            elif op == "regex":
                pattern = rule.get("pattern", "")
                if not isinstance(val, str) or re.search(pattern, val) is None:
                    return False, "{}={!r} must match pattern {!r}".format(label, val, pattern)
            else:
                return False, "Unknown declarative validation op {!r}".format(op)
        return True, ""

    def validate(self, parsed_result):
        """
        Validate the parsed result according to the thought's rules.

        The canonical spelling is the ``validation=`` constructor kwarg, which
        accepts a callable returning ``(bool, why)`` or bare ``bool``, one of
        the built-in validator strings (``'any'``, ``'has_keys:k1,k2'``,
        ``'list_min_len:N'``, ``'summary_v1'``), or a JSON-serializable list of
        declarative rule dicts (``in``, ``non_empty``, ``range``, ``regex``,
        ``has_keys``). The ``validator=`` config key behaves identically.

        When validation_mode='rescue' and schema parsing failed but left a
        pending schema error, the callable validator may accept the payload.

        Args:
            parsed_result: The parsed output from the LLM.

        Returns:
            (bool, why): True if valid, False otherwise, and reason string.
        """
        # Resolve the validation spec: validation= kwarg takes precedence,
        # then the validator= config key.
        validator = self.validation if self.validation is not None else self.config.get("validator", None)

        if validator is not None and callable(validator):
            try:
                if self._pending_schema_error and self._validation_mode() == "rescue":
                    try:
                        result = validator(parsed_result, self._pending_schema_error)
                    except TypeError:
                        result = validator(parsed_result)
                else:
                    result = validator(parsed_result)
                valid, why = self._normalize_validator_result(result)
                if valid and self._pending_schema_error:
                    why = "rescued: {}".format(self._pending_schema_error)
                return valid, why
            except Exception as e:
                return False, "Validation exception: {}".format(e)
        if validator is None or validator == "any":
            return True, ""
        if isinstance(validator, (list, tuple)):
            return self._evaluate_declarative_rules(parsed_result, validator)
        elif isinstance(validator, str):
            if validator.startswith("has_keys:"):
                keys = [k.strip() for k in validator.split(":", 1)[1].split(",")]
                if isinstance(parsed_result, dict):
                    missing = [k for k in keys if k not in parsed_result]
                    if not missing:
                        return True, ""
                    else:
                        return False, "Missing keys: {}".format(missing)
                else:
                    return False, "Result is not a dict"
            elif validator.startswith("list_min_len:"):
                try:
                    min_len = int(validator.split(":", 1)[1])
                except Exception:
                    min_len = 1
                if isinstance(parsed_result, list) and len(parsed_result) >= min_len:
                    return True, ""
                else:
                    return False, "List too short (min {})".format(min_len)
            elif validator == "summary_v1":
                # Example: summary must be a string of at least 10 chars
                if isinstance(parsed_result, str) and len(parsed_result.strip()) >= 10:
                    return True, ""
                else:
                    return False, "Summary too short"
            else:
                return True, ""
        else:
            return True, ""

    def update_memory(self, memory, result):
        """
        Update the MEMORY object with the result of this thought.

        Args:
            memory: MEMORY object.
            result: The result to store.

        Returns:
            MEMORY: Updated memory object.
        """
        # Store result in vars or via set_var if available
        varname = self.output_var or ("{}_result".format(self.name) if self.name else "thought_result")
        if hasattr(memory, "set_var") and callable(getattr(memory, "set_var", None)):
            memory.set_var(varname, result, desc="Result of thought: {}".format(self.name))
        elif hasattr(memory, "vars"):
            # Fallback: directly access vars dict if set_var not available
            if varname not in memory.vars:
                memory.vars[varname] = []
            stamp = event_stamp(result) if 'event_stamp' in globals() else 'no_stamp'
            memory.vars[varname].append({'object': result, 'stamp': stamp})
        else:
            setattr(memory, varname, result)
        return memory

    _TYPE_TO_EXEMPLAR = {
        str: "",
        int: 0,
        float: 0.0,
        bool: False,
        list: [],
        dict: {},
        type(None): None,
    }

    @staticmethod
    def _sanitize_for_json(value):
        """
        Recursively strip callables and convert Python schema marker types
        (``str``, ``int``, ``float``, ``bool``, ``list``, ``dict``) into their
        equivalent JSON exemplars so ``json.dumps(thought.to_dict())`` succeeds
        on both exemplar-style and type-style ``parsing_rules`` schemas.
        """
        if isinstance(value, type):
            if value in THOUGHT._TYPE_TO_EXEMPLAR:
                exemplar = THOUGHT._TYPE_TO_EXEMPLAR[value]
                return list(exemplar) if isinstance(exemplar, list) else (dict(exemplar) if isinstance(exemplar, dict) else exemplar)
            return value.__name__
        if callable(value):
            return None
        if isinstance(value, dict):
            cleaned = {}
            for k, v in value.items():
                if callable(v) and not isinstance(v, type):
                    continue
                cleaned[k] = THOUGHT._sanitize_for_json(v)
            return cleaned
        if isinstance(value, (list, tuple)):
            return [
                THOUGHT._sanitize_for_json(item)
                for item in value
                if not (callable(item) and not isinstance(item, type))
            ]
        return value

    def to_dict(self):
        """
        Return a JSON-serializable dictionary representation of this THOUGHT.
        
        Callables (``llm``, ``parse_fn``, callable ``validation``, ``on_failure``,
        ``on_token``, ``pre_hook``, ``post_hook``) are omitted from ``config``
        and summarized via ``has_*`` boolean flags so ``json.dumps(thought.to_dict())``
        never fails. Declarative ``validation`` rules (lists of rule dicts or
        built-in validator strings) are preserved in full.
        
        Returns:
            dict: Serializable representation of this thought.
        """
        config = dict(self.config)
        if isinstance(config.get("retry"), dict):
            # LLM objects are never serialized; has_fallback_llm records the fact.
            config["retry"] = {k: v for k, v in config["retry"].items() if k != "fallback_llm"}
        clean_config = self._sanitize_for_json(config)
        serializable_validation = (
            self.validation
            if self.validation is not None and not callable(self.validation)
            else None
        )
        return {
            "name": self.name,
            "id": self.id,
            "prompt": self.prompt,
            "operation": self.operation,
            "config": clean_config,
            "description": self.description,
            "max_retries": self.max_retries,
            "retry_delay": self.retry_delay,
            "output_var": self.output_var,
            "required_vars": self.required_vars,
            "optional_vars": self.optional_vars,
            "output_schema": self._sanitize_for_json(self.output_schema),
            "reasoning": self._sanitize_for_json(self.reasoning),
            "validation": serializable_validation,
            "execution_history": self.execution_history,
            # Store metadata about non-serializable items
            "llm_type": type(self.llm).__name__ if self.llm else None,
            "has_fallback_llm": self.retry.get("fallback_llm") is not None,
            "has_parse_fn": self.parse_fn is not None,
            "has_validation": self.validation is not None,
            "has_pre_hook": self.pre_hook is not None,
            "has_post_hook": self.post_hook is not None,
        }

    @classmethod
    def from_dict(cls, data, llm=None, parse_fn=None, validation=None, pre_hook=None, post_hook=None, fallback_llm=None):
        """
        Reconstruct a THOUGHT from a dictionary representation.
        
        Args:
            data (dict): Dictionary representation of a THOUGHT.
            llm: LLM instance to use (required for execution).
            parse_fn: Optional custom parse function.
            validation: Optional custom validation function (overrides any
                declarative validation stored in ``data`` when provided).
            pre_hook: Optional pre-execution hook.
            post_hook: Optional post-execution hook.
            fallback_llm: Optional LLM for ``retry['fallback_llm']`` (LLM objects
                are not serialized; ``has_fallback_llm`` in the dict says one was set).
            
        Returns:
            THOUGHT: Reconstructed THOUGHT object.
        """
        # Pop keys passed explicitly below so **config never raises
        # TypeError: got multiple values for keyword argument '...'.
        config = dict(data.get("config") or {})
        explicit_keys = (
            "name",
            "llm",
            "prompt",
            "operation",
            "description",
            "max_retries",
            "retry_delay",
            "output_var",
            "required_vars",
            "optional_vars",
            "parse_fn",
            "validation",
            "pre_hook",
            "post_hook",
        )
        config_validation = config.pop("validation", None)
        for key in explicit_keys:
            config.pop(key, None)
        if data.get("output_schema") is not None and "output_schema" not in config:
            config["output_schema"] = data["output_schema"]
        if data.get("reasoning") is not None and "reasoning" not in config:
            config["reasoning"] = data["reasoning"]

        effective_validation = (
            validation
            if validation is not None
            else (data.get("validation") if data.get("validation") is not None else config_validation)
        )
        
        thought = cls(
            name=data.get("name"),
            llm=llm,
            prompt=data.get("prompt"),
            operation=data.get("operation"),
            description=data.get("description"),
            max_retries=data.get("max_retries", 1),
            retry_delay=data.get("retry_delay", 0),
            output_var=data.get("output_var"),
            required_vars=data.get("required_vars", []),
            optional_vars=data.get("optional_vars", []),
            parse_fn=parse_fn,
            validation=effective_validation,
            pre_hook=pre_hook,
            post_hook=post_hook,
            **config
        )
        
        if fallback_llm is not None:
            thought.retry["fallback_llm"] = fallback_llm

        # Restore ID if provided
        if data.get("id"):
            thought.id = data["id"]
        
        # Restore execution history
        thought.execution_history = data.get("execution_history", [])
        
        return thought

    def _copy_config(self):
        """Deep-copy config, sharing (not copying) the fallback LLM object."""
        import copy as copy_module

        config = dict(self.config)
        retry = config.pop("retry", None)
        copied = copy_module.deepcopy(config)
        if retry is not None:
            fallback = retry.get("fallback_llm")
            copied["retry"] = dict(copy_module.deepcopy(
                {k: v for k, v in retry.items() if k != "fallback_llm"}
            ), fallback_llm=fallback)
        return copied

    def copy(self):
        """
        Return a deep copy of this THOUGHT.
        
        Note: The LLM instance is shallow-copied (same reference), as LLM
        instances typically should be shared. All other attributes are deep-copied.
        
        Returns:
            THOUGHT: A new THOUGHT instance with copied attributes.
        """
        import copy as copy_module
        
        new_thought = THOUGHT(
            name=self.name,
            llm=self.llm,  # Shallow copy - same LLM instance
            prompt=copy_module.deepcopy(self.prompt),
            operation=self.operation,
            description=self.description,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay,
            output_var=self.output_var,
            required_vars=copy_module.deepcopy(self.required_vars),
            optional_vars=copy_module.deepcopy(self.optional_vars),
            parse_fn=self.parse_fn,
            validation=self.validation,
            pre_hook=self.pre_hook,
            post_hook=self.post_hook,
            **self._copy_config()
        )
        
        new_thought.visibility = self.visibility
        new_thought.instruct_schema = self.instruct_schema
        new_thought.record_prompt = self.record_prompt
        new_thought.retry = dict(self.retry)

        # Copy internal state
        new_thought.id = event_stamp()  # Generate new ID for the copy
        new_thought.execution_history = copy_module.deepcopy(self.execution_history)
        new_thought.last_result = copy_module.deepcopy(self.last_result)
        new_thought.last_error = self.last_error
        new_thought.last_prompt = self.last_prompt
        new_thought.last_msgs = copy_module.deepcopy(self.last_msgs)
        new_thought.last_response = self.last_response
        
        return new_thought

    def __repr__(self):
        """
        Return a detailed string representation of this THOUGHT.
        
        Returns:
            str: Detailed representation including key attributes.
        """
        return ("THOUGHT(name='{}', operation='{}', "
                "max_retries={}, output_var='{}')".format(
                    self.name, self.operation, self.max_retries, self.output_var))

    def __str__(self):
        """
        Return a human-readable string representation of this THOUGHT.
        
        Returns:
            str: Simple description of the thought.
        """
        return "Thought: {}".format(self.name or 'unnamed')


ThoughtClassTests = """
# --- THOUGHT Class Tests ---

# Test 1: Basic THOUGHT instantiation and attributes
>>> from thoughtflow import THOUGHT, MEMORY, event_stamp
>>> t = THOUGHT(name="test_thought", prompt="Hello {name}", max_retries=3)
>>> t.name
'test_thought'
>>> t.max_retries
3
>>> t.output_var
'test_thought_result'
>>> t.operation is None  # Defaults to None, which means 'llm_call'
True
>>> len(t.execution_history)
0

# Test 2: Serialization round-trip with to_dict/from_dict
>>> t1 = THOUGHT(name="serialize_test", prompt="test prompt", max_retries=3, output_var="my_output")
>>> data = t1.to_dict()
>>> data['name']
'serialize_test'
>>> data['max_retries']
3
>>> data['output_var']
'my_output'
>>> t2 = THOUGHT.from_dict(data)
>>> t2.name == t1.name
True
>>> t2.max_retries == t1.max_retries
True
>>> t2.output_var == t1.output_var
True

# Test 3: Copy creates independent instance
>>> t1 = THOUGHT(name="copy_test", prompt="original prompt")
>>> t2 = t1.copy()
>>> t2.name = "modified"
>>> t1.name
'copy_test'
>>> t2.name
'modified'
>>> t1.id != t2.id  # Copy gets new ID
True

# Test 4: __repr__ and __str__
>>> t = THOUGHT(name="repr_test", operation="llm_call", max_retries=2, output_var="result")
>>> "repr_test" in repr(t)
True
>>> "llm_call" in repr(t)
True
>>> str(t)
'Thought: repr_test'
>>> t2 = THOUGHT()  # unnamed
>>> str(t2)
'Thought: unnamed'

# Test 5: Memory query operation (no LLM)
>>> mem = MEMORY()
>>> mem.set_var("user_name", "Alice", desc="Test user")
>>> mem.set_var("session_id", "sess123", desc="Test session")
>>> t = THOUGHT(
...     name="query_test",
...     operation="memory_query",
...     required_vars=["user_name", "session_id"]
... )
>>> mem2 = t(mem)
>>> result = mem2.get_var("query_test_result")
>>> result['user_name']
'Alice'
>>> result['session_id']
'sess123'

# Test 6: Variable set operation
>>> mem = MEMORY()
>>> t = THOUGHT(
...     name="setvar_test",
...     operation="variable_set",
...     prompt={"status": "active", "count": 42}
... )
>>> mem2 = t(mem)
>>> mem2.get_var("status")
'active'
>>> mem2.get_var("count")
42

# Test 7: Execution history tracking
>>> mem = MEMORY()
>>> t = THOUGHT(name="history_test", operation="memory_query", required_vars=[])
>>> len(t.execution_history)
0
>>> mem = t(mem)
>>> len(t.execution_history)
1
>>> t.execution_history[0]['success']
True
>>> 'duration_ms' in t.execution_history[0]
True
>>> 'stamp' in t.execution_history[0]
True

# Test 8: Conditional operation
>>> mem = MEMORY()
>>> mem.set_var("threshold", 50)
>>> t = THOUGHT(
...     name="cond_test",
...     operation="conditional",
...     condition=lambda m, ctx: ctx.get('value', 0) > ctx.get('threshold', 0),
...     if_true="above",
...     if_false="below"
... )
>>> mem2 = t(mem, vars={'value': 75})
>>> mem2.get_var("cond_test_result")
'above'
>>> mem3 = t(mem, vars={'value': 25})
>>> mem3.get_var("cond_test_result")
'below'

# Test 9: VALID_OPERATIONS class attribute
>>> 'llm_call' in THOUGHT.VALID_OPERATIONS
True
>>> 'memory_query' in THOUGHT.VALID_OPERATIONS
True
>>> 'variable_set' in THOUGHT.VALID_OPERATIONS
True
>>> 'conditional' in THOUGHT.VALID_OPERATIONS
True

# Test 10: Parse response with parsing_rules (valid_extract integration)
>>> t = THOUGHT(name="parse_test", parsing_rules={"kind": "python", "format": []})
>>> t.parse_response("Here is the list: [1, 2, 3]")
[1, 2, 3]
>>> t2 = THOUGHT(name="parse_dict", parsing_rules={"kind": "python", "format": {"name": "", "count": 0}})
>>> t2.parse_response("Result: {'name': 'test', 'count': 5}")
{'name': 'test', 'count': 5}

# Test 11: Built-in parsers
>>> t = THOUGHT(name="json_test", parser="json")
>>> t.parse_response('Here is JSON: {"key": "value"}')
{'key': 'value'}
>>> t2 = THOUGHT(name="list_test", parser="list")
>>> t2.parse_response("Numbers: [1, 2, 3, 4, 5]")
[1, 2, 3, 4, 5]
>>> t3 = THOUGHT(name="text_test", parser="text")
>>> t3.parse_response("plain text")
'plain text'

# Test 12: Built-in validators
>>> t = THOUGHT(name="val_test", validator="has_keys:name,age")
>>> t.validate({"name": "Alice", "age": 30})
(True, '')
>>> t.validate({"name": "Bob"})
(False, 'Missing keys: [\\'age\\']')
>>> t2 = THOUGHT(name="list_val", validator="list_min_len:3")
>>> t2.validate([1, 2, 3])
(True, '')
>>> t2.validate([1, 2])
(False, 'List too short (min 3)')

"""
