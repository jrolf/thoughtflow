"""
AGENT class for ThoughtFlow.

AGENT is the autonomous execution loop — the primitive that makes an LLM into
an agent. It combines an LLM, a set of TOOLs, and a MEMORY, and runs the cycle:

    call LLM → LLM requests tool calls → execute tools → feed results back → repeat

This continues until the LLM produces a final text response (no tool calls)
or a configurable iteration limit is reached.

AGENT is the base class. Subclasses (ReactAgent, ReflectAgent, PlanActAgent) override specific
parts of the loop to implement different agentic methodologies.
"""

from __future__ import annotations

import collections
import copy
import json
import re
import time

from thoughtflow._util import event_stamp
from thoughtflow.llm import LLM
from thoughtflow.llm_chat import CHAT_SERVICES
from thoughtflow.tool import run_with_timeout

_FENCED_JSON_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)
_LENGTH_RETRY_NOTICE = (
    "Your previous reply was cut off at the output limit. Continue with a tool call "
    "for large output or give a short answer; do not paste an entire file as text."
)
_TRUNCATED_TOOL_ERROR = (
    "Error: the reply hit the output limit, so these arguments may be incomplete. "
    "Call the tool again."
)
_FILTERED_TOOL_ERROR = (
    "Error: the reply was blocked by a content filter, so this tool call was not run."
)
_CUT_OFF_REASONS = ("length", "max_tokens")


def _now():
    """Return a monotonic clock reading. Tests replace this function."""
    return time.monotonic()


_WARN_NOTICE = (
    "You are near a run limit. Finish with the best answer you can give now."
)
_LAST_CALL_NOTICE = (
    "This is the last allowed model call. Answer now with what you have."
)
HOOK_NAMES = (
    "build_messages",
    "before_model",
    "after_model",
    "before_tool",
    "after_tool",
    "on_finish",
    "on_stop",
    "before_first_mutation",
)


class _ToolErrorText(str):
    """
    An error string from ``_execute_tool``.

    It compares and prints like the plain string callers already see. The
    subclass lets the loop count a failed tool without changing that text.
    """


class AGENT:
    """
    Autonomous tool-use loop for LLM-driven agents.

    AGENT orchestrates the core agentic cycle: call the LLM with tool schemas,
    parse any tool-call requests from the response, execute those tools, inject
    results back into the conversation, and repeat until the LLM produces a
    final response or the iteration limit is reached.

    Preserves the ThoughtFlow contract: memory = agent(memory).

    Attributes:
        name (str): Identifier for this agent.
        llm: The LLM instance to use for generation.
        tools (list[TOOL]): Available tools the LLM can select from.
        system_prompt (str): System prompt providing the agent's role/instructions.
        max_iterations (int): Maximum tool-use loop iterations before stopping.
        on_tool_call (callable, optional): Hook called before each tool execution.
            Receives (tool_name, arguments) and can return False to block execution.
        merge_augments (bool): When True, fold augmenting memory events into user
            messages for LLM calls only (via ``MEMORY.get_llm_msgs``). Default
            False preserves separate system/context messages in the LLM payload.
        id (str): Unique identifier for this agent instance.
        iteration_count (int): Number of iterations in the most recent run.
        LLM_ROLES (set): Class-level set of MEMORY roles that should be forwarded
            to the LLM.  Roles not in this set (e.g. 'reflection', 'query',
            'logger') are filtered out by _build_messages().  Subclasses can
            override this to include additional roles.

    Example:
        >>> from thoughtflow import LLM, MEMORY, TOOL, AGENT
        >>> llm = LLM("openai:gpt-4o", key="sk-...")
        >>> tools = [TOOL("search", "Search the web", {...}, search_fn)]
        >>> agent = AGENT(llm=llm, tools=tools, system_prompt="You are helpful.")
        >>> memory = MEMORY()
        >>> memory.add_msg("user", "What is the weather in Paris?")
        >>> memory = agent(memory)
        >>> print(memory.last_asst_msg())
    """

    # MEMORY roles that are relevant for LLM conversation context.
    # The LLM's _prepare_messages() handles translating these into
    # provider-native role strings (e.g. "action" → "tool" for OpenAI).
    LLM_ROLES = {'user', 'assistant', 'system', 'action', 'result'}

    def __init__(
        self,
        llm=None,
        tools=None,
        system_prompt="You are a helpful assistant.",
        max_iterations=10,
        name="agent",
        on_tool_call=None,
        merge_augments=False,
        allow=None,
        policy=None,
        budget=None,
        checkpoint=None,
        protocol="auto",
        max_length_retries=None,
        max_result_chars=None,
        params=None,
        on_event=None,
        cancel=None,
        hooks=None,
        max_parallel_tools=None,
    ):
        """
        Initialize an AGENT with an LLM, tools, and configuration.

        Args:
            llm: An LLM instance for making model calls. Required.
            tools (list[TOOL], optional): Tools available to the agent.
            system_prompt (str): System-level instructions for the agent.
            max_iterations (int): Max tool-use iterations before forced stop.
                Prevents runaway loops. Defaults to 10.
            name (str): Identifier for logging and tracing.
            on_tool_call (callable, optional): Pre-execution hook. Called as
                on_tool_call(tool_name, arguments). Return False to block.
            merge_augments (bool): Fold augmenting memory events into user
                messages for LLM calls only. Default False.
            allow (list[str], optional): Tool names the model may run. Calls to
                any other tool get an error ``tool`` message instead.
            policy (dict or callable, optional): Governance per tool. A dict maps
                tool name (or ``"*"``) to ``"allow"``, ``"deny"``, ``"approve"``,
                or ``{"mode": "approve_over", "field": "amount", "limit": 100}``.
                A callable ``policy(name, arguments)`` returns the same values.
                ``{"mode": "deny", "halt": True}`` ends the run as ``vetoed``.
            budget (dict, optional): Hard limits ``max_model_calls``,
                ``max_tool_calls``, ``max_tokens`` (prompt + completion),
                ``max_seconds``, and ``max_cost``. ``warn_at`` adds one notice
                near a limit. Unknown keys are ignored.
            checkpoint (callable, optional): ``checkpoint(memory)`` called after
                the assistant tool_calls are written and after every tool result.
            protocol (str): ``"native"`` (``llm.chat`` tool calls), ``"text"``
                (JSON tool calls parsed from ``llm.call`` text), or ``"auto"``
                (native when the llm has ``chat``, otherwise text). Governance
                options need the native protocol.
            max_length_retries (int, optional): Turns on finish-reason handling
                in the native loop. With the default ``None`` the loop does not
                act on ``finish_reason``. Any integer, 0 included, stops on a
                content filter and treats a reply cut off at the output limit
                as incomplete: its tool calls are not run, and the model is
                asked again up to this many times. The reason is recorded in
                ``{name}_outcome["finish_reason"]`` either way.
            max_result_chars (int, optional): Default cap on tool result text
                for tools that do not set their own. ``None`` leaves results
                unchanged.
            params (dict, optional): Passed to every ``llm.chat`` call. ``None``
                sends no extra params.
            on_event (callable, optional): Receives stream events. Setting it
                makes the loop stream. ``None`` does not stream.
            cancel (threading.Event, optional): Set it to end the run with
                status ``cancelled``. Clear it before reusing the agent.
            hooks (dict, optional): Callables keyed by hook name. ``None``
                runs no hooks. See ``HOOK_NAMES``.
            max_parallel_tools (int, optional): Run safe tools together, up to
                this many at a time. ``None`` keeps every tool serial. ``1``
                is also serial.
        """
        if protocol not in ("auto", "native", "text"):
            raise ValueError("protocol must be 'auto', 'native', or 'text', got: {!r}".format(protocol))
        if max_length_retries is not None and (
            not isinstance(max_length_retries, int)
            or isinstance(max_length_retries, bool)
            or max_length_retries < 0
        ):
            raise ValueError("max_length_retries must be a non-negative integer")
        if max_result_chars is not None and (
            isinstance(max_result_chars, bool)
            or not isinstance(max_result_chars, int)
            or max_result_chars <= 0
        ):
            raise ValueError("max_result_chars must be a positive integer")
        self.allow = list(allow) if allow is not None else None
        self.policy = policy
        self.budget = dict(budget or {})
        warn_at = self.budget.get("warn_at")
        if warn_at is not None and (
            isinstance(warn_at, bool)
            or not isinstance(warn_at, (int, float))
            or warn_at <= 0
            or warn_at >= 1
        ):
            raise ValueError("warn_at must be a number above 0 and below 1")
        self.checkpoint = checkpoint
        self.protocol = protocol
        self.name = name
        self.id = event_stamp()
        self.llm = llm
        self.tools = tools or []
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations
        self.max_length_retries = max_length_retries
        self.max_result_chars = max_result_chars
        self.on_tool_call = on_tool_call
        self.merge_augments = merge_augments
        self.iteration_count = 0
        self._tool_map = {t.name: t for t in self.tools}
        # Only the options the caller set. Public names are left alone so a
        # subclass that already uses self.params or self.cancel keeps working.
        self._loop_options = {}
        if params is not None:
            self._loop_options["params"] = params
        if on_event is not None:
            self._loop_options["on_event"] = on_event
        if cancel is not None:
            self._loop_options["cancel"] = cancel
        if hooks is not None:
            self._loop_options["hooks"] = self._checked_hooks(hooks)
        if max_parallel_tools is not None:
            if (
                isinstance(max_parallel_tools, bool)
                or not isinstance(max_parallel_tools, int)
                or max_parallel_tools < 1
            ):
                raise ValueError("max_parallel_tools must be an integer of at least 1")
            self._loop_options["max_parallel_tools"] = max_parallel_tools
        # deque append and popleft are atomic, so post() needs no lock.
        # A lock would also stop the agent from being copied.
        self._inbox = collections.deque()

    def _governed(self):
        """True when any governance option needs the native protocol."""
        return bool(
            self.allow is not None or self.policy or self.budget or self.checkpoint
        )

    def _checked_hooks(self, hooks):
        """
        Return a copy of ``hooks`` after checking names and callables.

        Raises:
            ValueError: When ``hooks`` is not a dict, a name is unknown, or a
                value is not callable.
        """
        if not isinstance(hooks, dict):
            raise ValueError("hooks must be a dict, got {}".format(type(hooks).__name__))
        unknown = sorted(set(hooks) - set(HOOK_NAMES))
        if unknown:
            raise ValueError(
                "Unknown hooks: {}. Valid names: {}".format(
                    ", ".join(unknown), ", ".join(HOOK_NAMES)
                )
            )
        checked = {}
        for name, hook in hooks.items():
            if not callable(hook):
                raise ValueError("hook '{}' must be callable".format(name))
            checked[name] = hook
        return checked

    def _hook(self, name):
        """Return one hook, or ``None`` when it was not set."""
        hooks = self._loop_options.get("hooks") or {}
        return hooks.get(name)

    def _observe(self, memory, name, *args):
        """
        Run an observing hook and log a failure without stopping the run.

        Args:
            memory: MEMORY for this run.
            name (str): Hook name.
            *args: Arguments before ``memory``.
        """
        hook = self._hook(name)
        if hook is None:
            return
        try:
            hook(*(args + (memory,)))
        except Exception as exc:
            memory.add_log("Agent '{}' hook '{}' error: {}".format(self.name, name, exc))

    def _option_names(self):
        """Return the loop option names the caller set, in a stable order."""
        return ", ".join(sorted(self._loop_options))

    def _needs_native(self):
        """True when governance or a loop option needs native tool calls."""
        return self._governed() or bool(self._loop_options)

    def _use_native(self):
        """Resolve ``protocol`` to a boolean for this run."""
        if self.protocol == "native":
            return True
        if self.protocol == "text":
            if self._loop_options:
                raise ValueError(
                    "{} need native tool calls".format(self._option_names())
                )
            return False
        # A client may answer for itself; only a real True or False counts
        supports = getattr(self.llm, "supports_chat", None)
        if supports is True:
            return True
        if supports is not False and callable(getattr(self.llm, "chat", None)):
            # ThoughtFlow's LLM has chat() for every service, but only some
            # services support it; unknown custom objects with chat() are trusted.
            service = getattr(self.llm, "service", None)
            if service is None or service in CHAT_SERVICES:
                return True
            # These have chat() too, but auto keeps them on the text protocol
            # as before, unless governance or a loop option needs native calls
            native = isinstance(self.llm, LLM) and service in ("anthropic", "gemini")
            if native and self._needs_native():
                return True
        if self._loop_options and not self._governed():
            raise ValueError(
                "{} need native tool calls, but this llm has no usable chat()".format(
                    self._option_names()
                )
            )
        if self._governed():
            raise ValueError(
                "allow/policy/budget/checkpoint need native tool calls, but this llm has no "
                "usable chat() (LLM.chat supports the openai, openrouter, groq and ollama "
                "services). "
                "Use one of those or drop the governance options."
            )
        if self._loop_options:
            raise ValueError(
                "{} need native tool calls, but this llm has no usable chat()".format(
                    self._option_names()
                )
            )
        return False

    def post(self, text, source="user"):
        """
        Queue a message for the next model call.

        Safe to call from another thread while the agent is running. Posts
        that arrive after the last model call wait for the next run.

        Args:
            text: Message text.
            source (str): Who sent it. ``"user"`` is the default. Any other
                source marks the delivered message as internal.

        Example:
            >>> agent = AGENT(llm=None)
            >>> agent.post("Use the other file.")
        """
        self._inbox.append({"text": str(text), "source": str(source)})

    def _deliver_posts(self, memory):
        """
        Deliver every waiting post as one user message.

        Does nothing when the inbox is empty, so a plain run writes no extra
        message and no emit.
        """
        items = []
        while True:
            try:
                items.append(self._inbox.popleft())
            except IndexError:
                break
        if not items:
            return
        texts = []
        sources = []
        for item in items:
            texts.append(item["text"])
            sources.append(item["source"])
        metadata = {"inbox": sources}
        if "user" not in sources:
            metadata["internal"] = True
        memory.add_msg("user", "\n\n".join(texts), metadata=metadata)
        memory.emit("notices_delivered", {"agent": self.name, "count": len(items)})

    def _cancel_set(self):
        """True when the caller set a cancel event and that event is set."""
        cancel = self._loop_options.get("cancel")
        return cancel is not None and cancel.is_set()

    def _chat_kwargs(self, tools):
        """
        Build the keywords for one ``llm.chat`` call.

        ``tools`` is always passed. ``params``, ``cancel``, and ``on_event``
        are passed only when the caller set them, so a client with the old
        signature still works.
        """
        kwargs = {"tools": tools}
        if "params" in self._loop_options:
            kwargs["params"] = dict(self._loop_options["params"])
        if "cancel" in self._loop_options:
            kwargs["cancel"] = self._loop_options["cancel"]
        if "on_event" in self._loop_options:
            kwargs["on_event"] = self._loop_options["on_event"]
        return kwargs

    def _tool_context(self, call_id, memory):
        """Context passed to a tool. ``cancel`` is included only when set."""
        context = {"call_id": call_id, "memory": memory, "agent": self}
        if "cancel" in self._loop_options:
            context["cancel"] = self._loop_options["cancel"]
        return context

    def __call__(self, memory, decision=None):
        """
        Run the agent loop; native tool calls when available, else text JSON.

        Args:
            memory: A MEMORY instance with the conversation so far.
            decision (dict, optional): Resolution for a suspended run, for
                example ``{"approve": True}``. Only used by the native protocol.

        Returns:
            MEMORY: The updated memory. ``{name}_status`` records how the run
            ended: final, suspended, max_iterations, budget_exhausted, vetoed,
            length, content_filter, cancelled, or error.
        """
        if self._use_native():
            return self._run_native(memory, decision)
        return self._run_text(memory)

    def _run_text(self, memory):
        """
        Run the legacy text-protocol agent loop on the given memory.

        The loop:
        1. Build messages from memory (system prompt + conversation history)
        2. Call the LLM with tool schemas
        3. If the LLM requests tool calls, execute them and add results to memory
        4. Repeat from step 1 until the LLM responds without tool calls or
           max_iterations is reached

        Args:
            memory: A MEMORY instance with the conversation so far.

        Returns:
            MEMORY: The updated memory with the agent's response and any
                tool call/result history added.
        """
        self.iteration_count = 0

        for _ in range(self.max_iterations):
            self.iteration_count += 1
            self._deliver_posts(memory)

            messages = self._build_messages(memory)
            params = self._build_params()

            response = self.llm.call(messages, params)
            self._emit_usage_on_memory(memory, getattr(self.llm, "last_usage", None))

            # The LLM returns a list; take the first response
            raw_response = response[0] if response else ""

            # Check if the response contains tool calls
            tool_calls = self._parse_tool_calls(raw_response)

            if not tool_calls:
                # No tool calls — this is the final response
                if hasattr(memory, "add_msg"):
                    memory.add_msg("assistant", raw_response)
                if hasattr(memory, "set_var"):
                    memory.set_var(
                        "{}_result".format(self.name), raw_response,
                        desc="Final response from agent: {}".format(self.name)
                    )
                break

            # Execute each tool call and add results to memory
            for tc in tool_calls:
                tool_name = tc.get("name", "")
                arguments = tc.get("arguments", {})

                # Run pre-execution hook
                if self.on_tool_call:
                    proceed = self.on_tool_call(tool_name, arguments)
                    if proceed is False:
                        if hasattr(memory, "add_log"):
                            msg = "Tool call blocked by hook: {}".format(tool_name)
                            memory.add_log(msg)
                        continue

                result = self._execute_tool(
                    tool_name,
                    arguments,
                    context={"call_id": None, "memory": memory, "agent": self},
                )

                # Add the tool interaction to memory for context.
                # Uses "action" role for the tool request and "result" role
                # for the tool output — these are valid MEMORY roles.
                if hasattr(memory, "add_msg"):
                    shown, stamp = self._shown_tool_text(memory, tool_name, result)
                    result_body = {"name": tool_name, "result": shown}
                    if stamp is not None:
                        result_body["full_result"] = stamp
                    memory.add_msg("action", json.dumps({
                        "tool_call": {"name": tool_name, "arguments": arguments}
                    }))
                    memory.add_msg("result", json.dumps(result_body))
        else:
            # Max iterations reached without a final response
            if hasattr(memory, "add_log"):
                memory.add_log("Agent '{}' reached max iterations ({}).".format(
                    self.name, self.max_iterations
                ))

        return memory

    def _iter_memory_msgs_for_llm(self, memory):
        """
        Yield (role, content) pairs from memory for LLM conversation context.

        When ``merge_augments`` is True and memory supports ``get_llm_msgs``,
        augmenting events are folded into user messages for the LLM view only.
        """
        if self.merge_augments and hasattr(memory, "get_llm_msgs"):
            source = memory.get_llm_msgs(merge_augments=True)
        elif hasattr(memory, "get_msgs"):
            source = [
                {'role': msg.get('role', 'user'), 'content': msg.get('content', '')}
                for msg in memory.get_msgs()
            ]
        else:
            return

        for msg in source:
            role = msg.get('role', 'user')
            if role in self.LLM_ROLES:
                yield role, msg.get('content', '')

    def _build_messages(self, memory):
        """
        Construct the message list for the LLM from memory.

        Builds the conversation context: system prompt first, then messages
        from memory whose role is in LLM_ROLES.  Messages with roles outside
        that set (e.g. 'reflection', 'query', 'logger') are intentionally
        omitted — MEMORY may store many role types, but only conversation-
        relevant ones should be forwarded to the LLM.

        Subclasses can override this to inject methodology-specific prompts
        (e.g., ReAct formatting), or override LLM_ROLES to include
        additional roles.

        Args:
            memory: The MEMORY instance.

        Returns:
            list[dict]: Messages in LLM-ready format.
        """
        messages = []

        # System prompt
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        for role, content in self._iter_memory_msgs_for_llm(memory):
            messages.append({"role": role, "content": content})

        return messages

    def _build_params(self):
        """
        Build LLM call parameters, including tool schemas.

        Formats the tool list into the 'tools' parameter that OpenAI-compatible
        APIs expect. Subclasses can override to add methodology-specific params.

        Returns:
            dict: Parameters for the LLM call.
        """
        params = {}
        if self.tools:
            params["tools"] = [t.to_schema() for t in self.tools]
        return params

    @staticmethod
    def _strip_markdown_fences(response):
        """
        Strip wrapping markdown code fences from an LLM response.

        Only removes outer ``` / ```json fences. Inline backticks inside JSON
        string values are left untouched.
        """
        if not response:
            return response

        match = _FENCED_JSON_RE.match(response)
        if match:
            return match.group(1).strip()

        return response

    def _parse_tool_calls(self, response):
        """
        Extract tool-call requests from an LLM response.

        LLMs may embed tool calls in different formats. This method tries:
        1. JSON with a "tool_call" or "tool_calls" key
        2. JSON with a "name" and "arguments" structure
        3. Plain text (no tool calls)

        Subclasses can override for methodology-specific parsing.

        Args:
            response (str): The raw LLM response text.

        Returns:
            list[dict]: Tool call requests, each with 'name' and 'arguments'.
                Empty list if no tool calls are found.
        """
        if not response:
            return []

        response = self._strip_markdown_fences(response)

        # Try to parse as JSON
        try:
            data = json.loads(response)
        except (json.JSONDecodeError, TypeError):
            return []

        # Format: {"tool_calls": [{"name": "...", "arguments": {...}}, ...]}
        if isinstance(data, dict) and "tool_calls" in data:
            calls = data["tool_calls"]
            if isinstance(calls, list):
                return calls

        # Format: {"tool_call": {"name": "...", "arguments": {...}}}
        if isinstance(data, dict) and "tool_call" in data:
            tc = data["tool_call"]
            if isinstance(tc, dict) and "name" in tc:
                return [tc]

        # Format: {"name": "...", "arguments": {...}} (single tool call)
        if isinstance(data, dict) and "name" in data and "arguments" in data:
            return [data]

        return []

    def _execute_tool(self, tool_name, arguments, context=None):
        """
        Execute a single tool by name with the given arguments.

        Looks up the tool in the agent's tool map and calls it. If the tool
        is not found, returns an error message.

        Args:
            tool_name (str): Name of the tool to execute.
            arguments (dict): Arguments for the tool.

        Returns:
            The tool's result, or an error string if the tool is not found
            or execution fails.
        """
        tool = self._tool_map.get(tool_name)
        if not tool:
            return _ToolErrorText("Error: Tool '{}' not found.".format(tool_name))

        try:
            timeout_s = getattr(tool, "timeout_s", None)
            if isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool):
                def invoke():
                    """Call the tool so the timeout wrapper can run it."""
                    return tool(arguments, context=context)

                return run_with_timeout(invoke, timeout_s)
            return tool(arguments, context=context)
        except Exception as e:
            return _ToolErrorText(
                "Error executing tool '{}': {}".format(tool_name, str(e))
            )

    # ------------------------------------------------------------------
    # Native tool-call protocol (write-ahead, governed, resumable)
    # ------------------------------------------------------------------

    def _run_native(self, memory, decision=None):
        """
        Run the native ``llm.chat`` tool loop.

        Contract: the assistant message with its ``tool_calls`` is written to
        MEMORY before any tool runs, every ``tool_call_id`` is answered (even
        when vetoed), and pending work is derived from the transcript, so a
        crashed or suspended run resumes exactly where it stopped.
        """
        state = self._load_run_state(memory)
        self.iteration_count = 0
        self._cost_unmeasured = False
        self._active_started = _now()
        status = None

        if memory.is_suspended():
            if decision is None:
                return self._finish(memory, "suspended", state)
            record = memory.resolve_suspension(decision)["suspension"]
            decision = record.get("decision") if record else decision

        pending = self._unanswered_calls(memory)
        if pending:
            status = self._process_calls(memory, pending, decision, state)

        iterations = 0
        while status is None:
            if self._cancel_set():
                status = "cancelled"
                break
            if self._time_exhausted(state):
                status = "budget_exhausted"
                state["budget"] = "max_seconds"
                break
            if iterations >= self.max_iterations:
                status = "max_iterations"
                memory.add_log("Agent '{}' reached max iterations ({}).".format(
                    self.name, self.max_iterations
                ))
                break
            if self._over_budget(state, "max_model_calls", "model_calls", extra=0):
                status = "budget_exhausted"
                state["budget"] = "max_model_calls"
                break
            iterations += 1
            self.iteration_count = iterations
            self._maybe_warn(memory, state, iterations)
            self._deliver_posts(memory)

            try:
                messages = self._native_messages(memory)
                params = dict(self._loop_options.get("params") or {})
                before_model = self._hook("before_model")
                if before_model is not None:
                    changed = before_model(messages, params, memory)
                    if changed is not None:
                        messages, params = changed
            except Exception as e:
                memory.add_log("Agent '{}' model error: {}".format(self.name, e))
                state["error"] = str(e)
                status = "error"
                break
            tools = [t.to_schema() for t in self.tools] or None
            chat_kwargs = self._chat_kwargs(tools)
            if before_model is not None or "params" in self._loop_options:
                chat_kwargs["params"] = params
            try:
                message = self.llm.chat(messages, **chat_kwargs)
            except Exception as e:
                if self._cancel_set():
                    status = "cancelled"
                    break
                memory.add_log("Agent '{}' model error: {}".format(self.name, e))
                state["error"] = str(e)
                status = "error"
                break
            state["model_calls"] += 1
            self._add_usage(state, message.get("usage"))
            self._note_cost(memory, state, message.get("usage"))
            self._emit_usage_on_memory(memory, message.get("usage"))
            self._observe(memory, "after_model", message)

            calls = list(message.get("tool_calls") or [])
            content = message.get("content") or ""
            finish_reason = message.get("finish_reason")
            if isinstance(finish_reason, str):
                finish_reason = finish_reason.lower()
            else:
                finish_reason = None
            state["finish_reason"] = finish_reason

            # An aborted reply is a cancel only when the caller asked to cancel.
            # A complete reply that arrives as cancel is set is handled normally.
            if self._cancel_set() and finish_reason == "aborted":
                if content:
                    memory.add_msg("assistant", content)
                status = "cancelled"
                break

            # Acting on the reason is opt-in; without max_length_retries the
            # reply is handled by what it contains, whatever stopped it
            handles_finish = self.max_length_retries is not None

            if handles_finish and finish_reason == "content_filter":
                self._store_unrun_calls(
                    memory, content, calls, _FILTERED_TOOL_ERROR, self._provider_state_of(message))
                if content:
                    memory.set_var(
                        "{}_result".format(self.name), content,
                        desc="Partial response from agent: {}".format(self.name),
                    )
                status = "content_filter"
                break

            if handles_finish and finish_reason in _CUT_OFF_REASONS:
                self._store_unrun_calls(
                    memory, content, calls, _TRUNCATED_TOOL_ERROR, self._provider_state_of(message))
                state["length_hits"] += 1
                if not calls:
                    memory.set_var(
                        "{}_result".format(self.name), content,
                        desc="Partial response from agent: {}".format(self.name),
                    )
                retries_left = state["length_hits"] <= self.max_length_retries
                if not retries_left:
                    status = "length"
                    break
                memory.add_msg(
                    "user", _LENGTH_RETRY_NOTICE, metadata={"internal": True}
                )
                continue

            if not calls:
                note = self._finish_note(content, memory, state, iterations)
                if note is not None:
                    memory.add_msg("assistant", content)
                    memory.add_msg("user", note, metadata={"internal": True})
                    continue
                memory.add_msg("assistant", content)
                memory.set_var(
                    "{}_result".format(self.name), content,
                    desc="Final response from agent: {}".format(self.name),
                )
                status = "final"
                break

            stamp = event_stamp()[:8]
            for idx, call in enumerate(calls):
                if not call.get("id"):
                    call["id"] = "call_{}_{}".format(stamp, idx)
            memory.add_msg("assistant", content, tool_calls=calls, **self._provider_state_of(message))
            self._run_checkpoint(memory)
            if self._over_budget(state, "max_tokens", "total_tokens", extra=0):
                self._answer_remaining(memory, calls, "Error: token budget exhausted.")
                status = "budget_exhausted"
                state["budget"] = "max_tokens"
                break
            if self._cost_exhausted(state):
                self._answer_remaining(memory, calls, "Error: cost budget exhausted.")
                status = "budget_exhausted"
                state["budget"] = "max_cost"
                break
            status = self._process_calls(memory, self._unanswered_calls(memory), None, state)

        return self._finish(memory, status, state)

    def _finish_note(self, content, memory, state, iterations):
        """
        Ask ``on_finish`` whether a final reply should be refused.

        Returns:
            str or None: The note to send back to the model, or ``None`` to
            accept the reply. A missing hook, a raised hook, a reached
            refusal limit, or no remaining model call all accept.
        """
        hook = self._hook("on_finish")
        if hook is None:
            return None
        state["finish_refusals"] = state.get("finish_refusals", 0)
        try:
            note = hook(content, memory)
        except Exception as exc:
            memory.add_log("Agent '{}' hook 'on_finish' error: {}".format(self.name, exc))
            return None
        if not isinstance(note, str) or not note:
            return None
        limit = self.budget.get("max_finish_refusals", 1)
        if state["finish_refusals"] >= limit:
            return None
        # Do not refuse when the loop cannot ask the model again.
        if iterations >= self.max_iterations:
            return None
        if self._over_budget(state, "max_model_calls", "model_calls", extra=0):
            return None
        state["finish_refusals"] += 1
        return note

    def _native_messages(self, memory):
        """System prompt plus provider-valid history for ``llm.chat``."""
        build_messages = self._hook("build_messages")
        if build_messages is not None:
            return build_messages(memory)
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.extend(
            memory.get_llm_msgs(format="openai", merge_augments=self.merge_augments)
        )
        return messages

    @staticmethod
    def _unanswered_calls(memory):
        """Tool calls in the latest assistant tool_calls message with no tool result yet."""
        msgs = memory.get_msgs(include=["assistant", "tool"])
        last_idx = None
        for i, msg in enumerate(msgs):
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                last_idx = i
        if last_idx is None:
            return []
        answered = {
            m.get("tool_call_id") for m in msgs[last_idx + 1:] if m.get("role") == "tool"
        }
        return [tc for tc in msgs[last_idx]["tool_calls"] if tc.get("id") not in answered]

    def _load_run_state(self, memory):
        """Counters for budgets; carried over when resuming a suspended run."""
        state = {
            "model_calls": 0, "tool_calls": 0, "total_tokens": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "vetoed": 0,
            "length_hits": 0, "error": None, "finish_reason": None,
        }
        prior = memory.get_var("{}_outcome".format(self.name)) or {}
        if prior.get("status") == "suspended":
            for key in state:
                if key in prior and key != "error":
                    state[key] = prior[key]
            # Present only after a tool has failed, so a clean run stays clean.
            if "tool_errors" in prior:
                state["tool_errors"] = prior["tool_errors"]
            if "finish_refusals" in prior:
                state["finish_refusals"] = prior["finish_refusals"]
            if "seconds" in prior:
                state["seconds"] = prior["seconds"]
            if "cost" in prior:
                state["cost"] = prior["cost"]
            if prior.get("mutation_seen"):
                state["mutation_seen"] = True
            if prior.get("warned"):
                state["warned"] = True
            if prior.get("last_notice"):
                state["last_notice"] = True
        if "max_seconds" in self.budget:
            state.setdefault("seconds", 0)
        if "max_cost" in self.budget:
            state.setdefault("cost", 0)
        return state

    def _emit_usage_on_memory(self, memory, usage):
        """Emit a ``'usage'`` event onto ``memory`` unless already emitted via ``llm.record(memory)``."""
        if not isinstance(usage, dict) or not usage:
            return
        if not hasattr(memory, "emit") or not callable(getattr(memory, "emit", None)):
            return
        rec_mem = getattr(self.llm, "_record_memory", None)
        root_mem = getattr(memory, "base", memory)
        root_rec = getattr(rec_mem, "base", rec_mem) if rec_mem is not None else None
        if root_rec is not None and root_mem is root_rec:
            return
        payload = dict(usage)
        payload["agent"] = self.name
        memory.emit("usage", payload)

    @staticmethod
    def _add_usage(state, usage):
        """Accumulate provider usage into run state."""
        if not isinstance(usage, dict):
            return
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        state["prompt_tokens"] += prompt
        state["completion_tokens"] += completion
        state["total_tokens"] += prompt + completion

    def _elapsed(self, state):
        """Add active time since the last check to ``state["seconds"]``."""
        if "max_seconds" not in self.budget:
            return 0
        now = _now()
        started = getattr(self, "_active_started", now)
        state["seconds"] = state.get("seconds", 0) + (now - started)
        self._active_started = now
        return state["seconds"]

    def _time_exhausted(self, state):
        """True when ``max_seconds`` is set and active time has reached it."""
        limit = self.budget.get("max_seconds")
        if limit is None:
            return False
        return self._elapsed(state) >= limit

    def _note_cost(self, memory, state, usage):
        """Add reply cost when ``max_cost`` is set, or log that it cannot be measured."""
        if "max_cost" not in self.budget:
            return
        cost = None
        if isinstance(usage, dict):
            cost = usage.get("cost")
        if cost is None:
            if not self._cost_unmeasured:
                memory.add_log(
                    "Agent '{}' cannot measure max_cost because the reply has no cost. "
                    "Set LLM(prices=...) or use a provider that reports cost.".format(self.name)
                )
                self._cost_unmeasured = True
            return
        state["cost"] = state.get("cost", 0) + float(cost)

    def _cost_exhausted(self, state):
        """True when ``max_cost`` is set and accumulated cost has reached it."""
        limit = self.budget.get("max_cost")
        if limit is None:
            return False
        return state.get("cost", 0) >= limit

    def _maybe_warn(self, memory, state, iterations):
        """Add at most one budget notice before a model call."""
        warn_at = self.budget.get("warn_at")
        if warn_at is None:
            return
        last_call = iterations >= self.max_iterations
        if last_call and not state.get("last_notice"):
            memory.add_msg("user", _LAST_CALL_NOTICE, metadata={"internal": True})
            state["last_notice"] = True
            return
        if state.get("warned") or state.get("last_notice"):
            return
        fraction = self._budget_fraction(state, iterations)
        if fraction >= warn_at:
            memory.add_msg("user", _WARN_NOTICE, metadata={"internal": True})
            state["warned"] = True

    def _budget_fraction(self, state, iterations):
        """Largest used fraction across max_iterations and every set limit."""
        fractions = []
        if self.max_iterations:
            fractions.append(iterations / float(self.max_iterations))
        pairs = (
            ("max_model_calls", "model_calls"),
            ("max_tool_calls", "tool_calls"),
            ("max_tokens", "total_tokens"),
            ("max_seconds", "seconds"),
            ("max_cost", "cost"),
        )
        if "max_seconds" in self.budget:
            self._elapsed(state)
        for limit_key, counter_key in pairs:
            limit = self.budget.get(limit_key)
            if limit:
                fractions.append(state.get(counter_key, 0) / float(limit))
        if not fractions:
            return 0
        return max(fractions)

    def _over_budget(self, state, limit_key, counter_key, extra=0):
        """True when ``counter + extra`` would exceed the configured limit."""
        limit = self.budget.get(limit_key)
        if limit is None:
            return False
        return state[counter_key] + extra >= limit

    def _run_checkpoint(self, memory):
        """Invoke the user checkpoint hook, never letting it break the run."""
        if self.checkpoint is None:
            return
        try:
            self.checkpoint(memory)
        except Exception as e:
            memory.add_log("Agent '{}' checkpoint error: {}".format(self.name, e))

    @staticmethod
    def _provider_state_of(message):
        """
        Keyword args that keep a reply's ``provider_state`` with its tool calls.

        Empty when there is none, so memory objects without the parameter work.
        """
        state = message.get("provider_state") if isinstance(message, dict) else None
        return {} if state is None else {"provider_state": state}

    def _store_unrun_calls(self, memory, content, calls, error_text, extra=None):
        """
        Record a reply whose tool calls must not run, and answer those calls.

        Used when the model was cut off or filtered. The assistant message keeps
        its ``tool_calls`` so the transcript stays complete, and each call gets
        an error tool result. The tools themselves are not executed.

        Args:
            memory: MEMORY for this run.
            content (str): Assistant text from the reply.
            calls (list): Tool calls from the reply, possibly empty.
            error_text (str): Tool result written for each unanswered call.
            extra (dict, optional): More ``add_msg`` keywords for the reply.
        """
        if calls:
            stamp = event_stamp()[:8]
            for idx, call in enumerate(calls):
                if not call.get("id"):
                    call["id"] = "call_{}_{}".format(stamp, idx)
            memory.add_msg("assistant", content, tool_calls=calls, **(extra or {}))
            self._run_checkpoint(memory)
            self._answer_remaining(memory, calls, error_text)
            return
        memory.add_msg("assistant", content)

    def _answer_remaining(self, memory, calls, text):
        """Give every still-unanswered call a tool message (strict providers need it)."""
        answered = {
            m.get("tool_call_id") for m in memory.get_msgs(include=["tool"])
        }
        for call in calls:
            if call.get("id") not in answered:
                memory.add_msg("tool", text, tool_call_id=call["id"], name=call.get("name"))
        self._run_checkpoint(memory)

    def _policy_for(self, name, arguments):
        """Resolve the policy entry for one call into ``(mode, spec)``."""
        entry = None
        if callable(self.policy):
            entry = self.policy(name, arguments)
        elif isinstance(self.policy, dict):
            entry = self.policy.get(name, self.policy.get("*"))
        if entry is None:
            return "allow", {}
        if isinstance(entry, str):
            return entry, {}
        return entry.get("mode", "allow"), entry

    def _needs_approval(self, mode, spec, arguments):
        """True when the policy mode demands a human decision for these arguments."""
        if mode == "approve":
            return True
        if mode == "approve_over":
            try:
                return float((arguments or {}).get(spec.get("field"), 0)) > float(spec.get("limit", 0))
            except (TypeError, ValueError):
                return True
        return False

    @staticmethod
    def _approved(decision, call_id):
        """Interpret a resume decision for one call id."""
        if not isinstance(decision, dict) or "approve" not in decision:
            return None
        verdict = decision["approve"]
        if isinstance(verdict, dict):
            return verdict.get(call_id)
        if isinstance(verdict, (list, tuple, set)):
            return call_id in verdict
        return bool(verdict)

    def _read_call(self, call):
        """
        Normalize one tool call into id, name, arguments, and error.

        Accepts the ``chat()`` shape (``name`` and ``arguments``) and the
        OpenAI wire shape (``function.name`` and ``function.arguments``).
        A wire call whose arguments are not JSON keeps the parse error in
        ``error`` so the gate can answer it without running the tool.

        Args:
            call (dict): One tool call from the assistant message.

        Returns:
            dict: ``{"id", "name", "arguments", "error"}``.

        Example:
            >>> AGENT(llm=None)._read_call({"id": "c1", "name": "add", "arguments": {"a": 1}})
            {'id': 'c1', 'name': 'add', 'arguments': {'a': 1}, 'error': None}
        """
        name = call.get("name", "")
        arguments = call.get("arguments") or {}
        error = call.get("arguments_error")
        if isinstance(call.get("function"), dict):
            # Wire-format call (hand-built or imported transcript).
            name = call["function"].get("name", "")
            raw = call["function"].get("arguments", "")
            try:
                if isinstance(raw, str) and raw.strip():
                    arguments = json.loads(raw)
                else:
                    arguments = raw or {}
            except ValueError as exc:
                error = str(exc)
        return {
            "id": call.get("id"),
            "name": name,
            "arguments": arguments,
            "error": error,
        }

    def _gate_call(self, memory, call, decision, state, planned=0):
        """
        Decide whether one normalized call may run.

        Checks run in the same order as before this split: argument error,
        availability, ``on_tool_call``, policy, approval, then the tool
        budget. The gate may write a log and may increment ``state["vetoed"]``.
        It never writes a tool message or a suspension; the caller does that
        from the verdict.

        Args:
            memory: MEMORY for this run. Used only for the block log.
            call (dict): A call from ``_read_call``.
            decision (dict, optional): Resume decision for an approval.
            state (dict): Run counters.
            planned (int): Calls already accepted in this batch and not yet
                counted in ``state["tool_calls"]``. Added to the budget check.

        Returns:
            dict: One of ``{"action": "run"}``, ``{"action": "answer", "text"}``,
            ``{"action": "suspend"}``, ``{"action": "halt", "text"}``, or
            ``{"action": "budget"}``.

        Example:
            >>> agent = AGENT(llm=None, tools=[])
            >>> agent._gate_call(None, {"id": "c1", "name": "x", "arguments": {}, "error": None}, None, {"vetoed": 0, "tool_calls": 0})
            {'action': 'answer', 'text': "Error: tool 'x' is not available."}
        """
        name = call["name"]
        arguments = call["arguments"]
        if call.get("error"):
            text = "Error: invalid arguments for '{}': {}".format(name, call["error"])
            return {"action": "answer", "text": text}
        before_tool = self._hook("before_tool")
        if before_tool is not None:
            try:
                offered = {
                    "id": call["id"],
                    "name": call["name"],
                    "arguments": copy.deepcopy(call["arguments"]),
                }
                replacement = before_tool(offered, memory)
            except Exception as exc:
                text = "Error: before_tool failed for '{}': {}".format(call["name"], exc)
                return {"action": "answer", "text": text}
            if replacement is False:
                text = "Blocked: '{}' was not permitted by the host.".format(call["name"])
                return {"action": "answer", "text": text}
            if isinstance(replacement, dict):
                new_name = replacement.get("name", call["name"])
                new_arguments = replacement.get("arguments", call["arguments"])
                if new_name != call["name"] or new_arguments != call["arguments"]:
                    memory.add_log(
                        "Agent '{}' before_tool changed call '{}'.".format(self.name, call["id"])
                    )
                call["name"] = new_name
                call["arguments"] = new_arguments
        name = call["name"]
        arguments = call["arguments"]
        if name not in self._tool_map or (self.allow is not None and name not in self.allow):
            text = "Error: tool '{}' is not available.".format(name)
            return {"action": "answer", "text": text}
        if self.on_tool_call and self.on_tool_call(name, arguments) is False:
            state["vetoed"] += 1
            memory.add_log("Tool call blocked by hook: {}".format(name))
            text = "Blocked: '{}' was not permitted by the host.".format(name)
            return {"action": "answer", "text": text}

        mode, spec = self._policy_for(name, arguments)
        if mode == "deny":
            state["vetoed"] += 1
            text = "Denied: policy does not allow '{}'.".format(name)
            if spec.get("halt"):
                return {"action": "halt", "text": text}
            return {"action": "answer", "text": text}
        if self._needs_approval(mode, spec, arguments):
            approved = self._approved(decision, call["id"])
            if approved is None:
                return {"action": "suspend"}
            if not approved:
                state["vetoed"] += 1
                text = "Denied: approver rejected '{}'.".format(name)
                return {"action": "answer", "text": text}

        if self._over_budget(state, "max_tool_calls", "tool_calls", extra=planned):
            return {"action": "budget"}
        return {"action": "run"}

    def _as_outcome(self, result):
        """
        Turn a tool return value into text and an error flag.

        A dict counts as a structured result only when ``type`` is
        ``"tool_result"``. Any other dict is still sent as JSON, as today.

        Args:
            result: The value returned by the tool.

        Returns:
            dict: ``text``, ``is_error``, and any extra keys from a structured result.

        Example:
            >>> AGENT(llm=None)._as_outcome("ok")["text"]
            'ok'
        """
        if isinstance(result, dict) and result.get("type") == "tool_result":
            outcome = dict(result)
            outcome["text"] = str(outcome.get("text", ""))
            outcome["is_error"] = bool(outcome.get("is_error"))
            return outcome
        if isinstance(result, str):
            return {
                "text": result,
                "is_error": isinstance(result, _ToolErrorText),
            }
        return {
            "text": json.dumps(result, default=str),
            "is_error": False,
        }

    def _result_limit(self, tool_name):
        """
        Return the result cap for one tool, or ``None`` when there is none.

        The tool's own ``max_result_chars`` wins. Otherwise the agent's
        default is used. A tool that does not set the attribute is treated
        as having no cap of its own.
        """
        tool = self._tool_map.get(tool_name)
        if tool is not None:
            own = getattr(tool, "max_result_chars", None)
            if isinstance(own, int) and not isinstance(own, bool):
                return own
        return self.max_result_chars

    def _cap_text(self, memory, tool_name, text):
        """
        Shorten ``text`` when a result cap applies, and keep the full text.

        Args:
            memory: MEMORY that can store the full text with ``set_obj``.
            tool_name (str): Tool whose cap is consulted.
            text (str): Result text after it has been turned into a string.

        Returns:
            tuple: ``(shown_text, stamp)``. ``stamp`` is ``None`` when the
            text was not cut, or when memory cannot store objects.

        Example:
            >>> AGENT(llm=None)._cap_text(None, "read", "short")
            ('short', None)
        """
        limit = self._result_limit(tool_name)
        if limit is None or len(text) <= limit:
            return text, None

        stamp = None
        if hasattr(memory, "set_obj"):
            stamp = memory.set_obj(text)

        head_len = limit // 2
        tail_len = limit - head_len
        head = text[:head_len]
        tail = text[-tail_len:] if tail_len else ""
        if stamp is None:
            note = "[cut: {} of {} characters shown]".format(limit, len(text))
        else:
            note = "[cut: {} of {} characters shown; full text stored as object {}]".format(
                limit, len(text), stamp
            )
        shown = head + "\n" + note + "\n" + tail
        return shown, stamp

    def _shown_tool_text(self, memory, tool_name, result):
        """
        Return the text a text-protocol loop should store for one result.

        Plain results keep ``str(result)``, which is what those loops stored
        before. A structured result, or any result under a cap, uses the
        outcome text and the cap.

        Returns:
            tuple: ``(text, stamp)``.
        """
        structured = isinstance(result, dict) and result.get("type") == "tool_result"
        if not structured and self._result_limit(tool_name) is None:
            return str(result), None
        outcome = self._as_outcome(result)
        return self._cap_text(memory, tool_name, outcome["text"])

    def _answer_call(self, memory, call, text, metadata=None, outcome=None):
        """
        Write one tool answer and run the checkpoint hook.

        Args:
            memory: MEMORY for this run.
            call (dict): A call from ``_read_call``.
            text (str): The answer the model will see.
            metadata (dict, optional): Stored only when given, for a capped result.
            outcome (dict, optional): What ``after_tool`` sees. Defaults to the text.

        Example:
            >>> # agent._answer_call(memory, call, "5")  # doctest: +SKIP
        """
        if metadata:
            memory.add_msg(
                "tool", text, tool_call_id=call["id"], name=call["name"], metadata=metadata
            )
        else:
            memory.add_msg("tool", text, tool_call_id=call["id"], name=call["name"])
        self._run_checkpoint(memory)
        if outcome is None:
            outcome = {"text": text, "is_error": False}
        self._observe(memory, "after_tool", call, outcome)

    def _can_join_batch(self, call):
        """
        True when this call may run beside other safe calls.

        The tool must say it is concurrent safe, must not be mutating, and
        must not be recording, because MEMORY has no lock.
        """
        tool = self._tool_map.get(call["name"])
        if tool is None:
            return False
        if getattr(tool, "concurrent_safe", False) is not True:
            return False
        if getattr(tool, "mutating", False):
            return False
        if getattr(tool, "_record_memory", None) is not None:
            return False
        return True

    def _run_snapshot(self, memory, call, state):
        """
        Run ``before_first_mutation`` once, before the first mutating tool.

        Returns:
            str or None: An error answer when the hook raises, otherwise None.
        """
        hook = self._hook("before_first_mutation")
        if hook is None or state.get("mutation_seen"):
            return None
        tool = self._tool_map.get(call["name"])
        if tool is None or not getattr(tool, "mutating", False):
            return None
        try:
            hook(memory)
        except Exception as exc:
            return "Error: before_first_mutation failed: {}".format(exc)
        state["mutation_seen"] = True
        return None

    def _finish_tool_result(self, memory, call, result, state):
        """Count, cap, and answer one tool result on the caller thread."""
        state["tool_calls"] += 1
        outcome = self._as_outcome(result)
        if outcome["is_error"]:
            state["tool_errors"] = state.get("tool_errors", 0) + 1
        text, stamp = self._cap_text(memory, call["name"], outcome["text"])
        metadata = None
        if stamp is not None:
            metadata = {"full_result": stamp}
        outcome["text"] = text
        self._answer_call(memory, call, text, metadata=metadata, outcome=outcome)

    def _run_tool_batch(self, memory, batch, state):
        """
        Run a batch of safe calls and write the answers in request order.

        Workers only execute tools. A batch of one runs on the caller thread.
        """
        limit = self._loop_options.get("max_parallel_tools") or 1
        results = [None] * len(batch)

        def run_one(index):
            """Execute one call, or skip it if cancel landed first."""
            call = batch[index]
            if self._cancel_set():
                return _ToolErrorText("Error: run cancelled.")
            return self._execute_tool(
                call["name"],
                call["arguments"],
                context=self._tool_context(call["id"], memory),
            )

        if len(batch) == 1 or limit == 1:
            results[0] = run_one(0)
        else:
            from concurrent.futures import ThreadPoolExecutor

            workers = min(len(batch), limit)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = []
                for index in range(len(batch)):
                    futures.append(pool.submit(run_one, index))
                for index, future in enumerate(futures):
                    results[index] = future.result()

        for index, call in enumerate(batch):
            self._finish_tool_result(memory, call, results[index], state)

    def _process_calls(self, memory, calls, decision, state):
        """
        Answer each pending tool call; return a terminal status or ``None``.

        ``None`` means every call was answered and the model should run again.
        With ``max_parallel_tools`` unset, every call stays serial.
        """
        if "max_parallel_tools" in self._loop_options:
            return self._process_calls_parallel(memory, calls, decision, state)
        return self._process_calls_serial(memory, calls, decision, state)

    def _process_calls_parallel(self, memory, calls, decision, state):
        """Run safe calls in batches and keep every other call serial."""
        batch = []
        for idx, raw in enumerate(calls):
            call = self._read_call(raw)
            if batch and not self._can_join_batch(call):
                self._run_tool_batch(memory, batch, state)
                batch = []
            if self._cancel_set():
                if batch:
                    self._run_tool_batch(memory, batch, state)
                    batch = []
                self._answer_remaining(memory, calls[idx:], "Error: run cancelled.")
                return "cancelled"
            if self._time_exhausted(state):
                if batch:
                    self._run_tool_batch(memory, batch, state)
                    batch = []
                self._answer_remaining(memory, calls[idx:], "Error: time budget exhausted.")
                state["budget"] = "max_seconds"
                return "budget_exhausted"

            verdict = self._gate_call(memory, call, decision, state, planned=len(batch))
            action = verdict["action"]
            if action == "run" and self._can_join_batch(call):
                batch.append(call)
                continue

            if batch:
                self._run_tool_batch(memory, batch, state)
                batch = []
            if action == "answer":
                self._answer_call(
                    memory, call, verdict["text"],
                    outcome={"text": verdict["text"], "is_error": True},
                )
                continue
            if action == "halt":
                self._answer_call(
                    memory, call, verdict["text"],
                    outcome={"text": verdict["text"], "is_error": True},
                )
                self._answer_remaining(memory, calls[idx + 1:], "Error: run halted by policy.")
                return "vetoed"
            if action == "suspend":
                memory.suspend(
                    "approval_required",
                    pending={
                        "call_id": call["id"],
                        "name": call["name"],
                        "arguments": call["arguments"],
                        "remaining": [item.get("id") for item in calls[idx + 1:]],
                    },
                )
                return "suspended"
            if action == "budget":
                self._answer_remaining(memory, calls[idx:], "Error: tool budget exhausted.")
                state["budget"] = "max_tool_calls"
                return "budget_exhausted"

            snapshot_error = self._run_snapshot(memory, call, state)
            if snapshot_error is not None:
                self._answer_call(
                    memory, call, snapshot_error,
                    outcome={"text": snapshot_error, "is_error": True},
                )
                continue
            result = self._execute_tool(
                call["name"],
                call["arguments"],
                context=self._tool_context(call["id"], memory),
            )
            self._finish_tool_result(memory, call, result, state)

        if batch:
            self._run_tool_batch(memory, batch, state)
        return None

    def _process_calls_serial(self, memory, calls, decision, state):
        """Answer calls one at a time, in request order."""
        for idx, raw in enumerate(calls):
            if self._cancel_set():
                self._answer_remaining(memory, calls[idx:], "Error: run cancelled.")
                return "cancelled"
            if self._time_exhausted(state):
                self._answer_remaining(memory, calls[idx:], "Error: time budget exhausted.")
                state["budget"] = "max_seconds"
                return "budget_exhausted"
            call = self._read_call(raw)
            verdict = self._gate_call(memory, call, decision, state)
            action = verdict["action"]

            if action == "answer":
                self._answer_call(
                    memory, call, verdict["text"],
                    outcome={"text": verdict["text"], "is_error": True},
                )
                continue
            if action == "halt":
                self._answer_call(
                    memory, call, verdict["text"],
                    outcome={"text": verdict["text"], "is_error": True},
                )
                self._answer_remaining(memory, calls[idx + 1:], "Error: run halted by policy.")
                return "vetoed"
            if action == "suspend":
                memory.suspend(
                    "approval_required",
                    pending={
                        "call_id": call["id"],
                        "name": call["name"],
                        "arguments": call["arguments"],
                        "remaining": [item.get("id") for item in calls[idx + 1:]],
                    },
                )
                return "suspended"
            if action == "budget":
                self._answer_remaining(memory, calls[idx:], "Error: tool budget exhausted.")
                state["budget"] = "max_tool_calls"
                return "budget_exhausted"

            snapshot_error = self._run_snapshot(memory, call, state)
            if snapshot_error is not None:
                self._answer_call(
                    memory, call, snapshot_error,
                    outcome={"text": snapshot_error, "is_error": True},
                )
                continue
            result = self._execute_tool(
                call["name"],
                call["arguments"],
                context=self._tool_context(call["id"], memory),
            )
            self._finish_tool_result(memory, call, result, state)
        return None

    def _finish(self, memory, status, state):
        """Record status and outcome on MEMORY and return it."""
        status = status or "error"
        if "max_seconds" in self.budget:
            self._elapsed(state)
        outcome = dict(state)
        outcome["status"] = status
        outcome["iterations"] = self.iteration_count
        outcome["ok"] = status == "final"
        memory.set_var("{}_status".format(self.name), status,
                       desc="Run status for agent: {}".format(self.name))
        memory.set_var("{}_outcome".format(self.name), outcome,
                       desc="Structured outcome for agent: {}".format(self.name))
        self._observe(memory, "on_stop", status)
        return memory

    def __str__(self):
        """Return a concise string representation."""
        return "AGENT({}, tools={})".format(self.name, len(self.tools))

    def __repr__(self):
        """Return a detailed string representation."""
        tool_names = [t.name for t in self.tools]
        return "AGENT(name='{}', tools={}, max_iterations={})".format(
            self.name, tool_names, self.max_iterations
        )


def tool_loop(
    memory,
    llm,
    tools,
    system_prompt="You are a helpful assistant.",
    policy=None,
    budget=None,
    allow=None,
    checkpoint=None,
    decision=None,
    name="agent",
    max_iterations=10,
    max_length_retries=None,
    **options,
):
    """
    Run a governed, write-ahead tool loop in one call.

    A thin helper over ``AGENT``: build an agent with the given governance
    options and run it on ``memory``. Pass ``decision={"approve": True}`` with a
    rehydrated MEMORY to resume a run that suspended for approval.

    Args:
        max_length_retries (int, optional): Extra attempts after a cut-off
            reply. ``None`` (default) leaves finish reasons unhandled; see
            ``AGENT``.
        **options: Other ``AGENT`` options, such as ``on_event`` or ``cancel``.

    Returns:
        MEMORY: The updated memory; read ``{name}_status`` and ``{name}_outcome``.
    """
    agent = AGENT(
        llm=llm,
        tools=tools,
        system_prompt=system_prompt,
        max_iterations=max_iterations,
        max_length_retries=max_length_retries,
        name=name,
        allow=allow,
        policy=policy,
        budget=budget,
        checkpoint=checkpoint,
        protocol="native",
        **options,
    )
    return agent(memory, decision=decision)
