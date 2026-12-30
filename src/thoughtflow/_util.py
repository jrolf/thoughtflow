"""
Internal utilities for ThoughtFlow.

This module contains helper functions and classes used by ThoughtFlow.
"""

from __future__ import annotations

#############################################################################
#############################################################################

### IMPORTS AND SETTINGS

import time, pickle, json
import re, ast
from typing import Mapping, Any, Iterable, Optional, Tuple, Union

import hashlib
from random import randint
from functools import reduce
from threading import Lock

from zoneinfo import ZoneInfo

tz_bog = ZoneInfo("America/Bogota")
tz_utc = ZoneInfo("UTC")


#############################################################################
#############################################################################

### EVENT STAMP LOGIC

class EventStamp:
    """
    Generates and decodes deterministic event stamps using Base62 encoding.
    
    Event stamps combine encoded time, a per-process sequence, and a
    document/random code into a compact 16-character identifier.
    
    Usage:
        EventStamp.stamp()           # Generate a new stamp
        EventStamp.decode_time(s)    # Decode timestamp from stamp
        EventStamp.hashify("text")   # Generate deterministic hash
    """
    
    CHARSET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
    _stamp_lock = Lock()
    _last_stamp_tick = None
    _stamp_sequence = -1
    
    def sha256_hash(input_string):
        """Generate a SHA-256 hash and return it as an integer."""
        hash_bytes = hashlib.sha256(input_string.encode("utf-8")).digest()
        return int.from_bytes(hash_bytes, byteorder="big")
    
    def base62_encode(number, length):
        """Encode an integer into a fixed-length Base62 string."""
        base = len(EventStamp.CHARSET)
        encoded = []
        for _ in range(length):
            number, remainder = divmod(number, base)
            encoded.append(EventStamp.CHARSET[remainder])
        return ''.join(encoded[::-1])  # Reverse to get correct order
    
    def hashify(input_string, length=32):
        """Generate a deterministic hash using all uppercase/lowercase letters and digits."""
        hashed_int = EventStamp.sha256_hash(input_string)
        return EventStamp.base62_encode(hashed_int, length)
    
    def encode_num(num, charset=None):
        """Encode a number in the given base/charset."""
        if charset is None:
            charset = EventStamp.CHARSET
        base = len(charset)
        if num < base:
            return charset[num]
        else:
            return EventStamp.encode_num(num // base, charset) + charset[num % base]
    
    def decode_num(encoded_str, charset=None):
        """Decode a base-encoded string back to an integer."""
        if charset is None:
            charset = EventStamp.CHARSET
        base = len(charset)
        char_to_value = {c: i for i, c in enumerate(charset)}
        return reduce(lambda num, c: num * base + char_to_value[c], encoded_str, 0)
    
    def encode_time(unix_time=0):
        """Encode current or given unix time."""
        if unix_time == 0:
            t = int(time.time() * 10000)
        else:
            t = int(unix_time * 10000)
        return EventStamp.encode_num(t)
    
    def encode_doc(doc={}):
        """Encode a document/value to a 5-character hash."""
        return EventStamp.hashify(str(doc), 5)
    
    def encode_rando(length=3):
        """Generate a random code of specified length."""
        n = randint(300000, 900000)
        c = '000' + EventStamp.encode_num(n)
        return c[-length:]
    
    def stamp(doc={}):
        """
        Generate an event stamp.
        
        The sequence keeps stamps issued by one process in creation order
        when their encoded times fall in the same 100-microsecond tick.
        The document/random code keeps independently generated stamps
        unlikely to collide.
        """
        time_code = EventStamp.encode_time()
        time_tick = EventStamp.decode_num(time_code)
        with EventStamp._stamp_lock:
            if EventStamp._last_stamp_tick is not None and time_tick <= EventStamp._last_stamp_tick:
                time_tick = EventStamp._last_stamp_tick
                sequence = EventStamp._stamp_sequence + 1
            else:
                sequence = 0
            if sequence >= len(EventStamp.CHARSET) ** 3:
                time_tick += 1
                sequence = 0
            EventStamp._last_stamp_tick = time_tick
            EventStamp._stamp_sequence = sequence
            time_code = EventStamp.base62_encode(time_tick, 8)
            sequence_code = EventStamp.base62_encode(sequence, 3)

        rando_code = EventStamp.encode_rando()
        if len(str(doc)) > 2:
            doc_seed = "{}:{}".format(doc, rando_code)
        else:
            doc_seed = "{}:{}".format(time_code, rando_code)
        doc_code = EventStamp.encode_doc(doc_seed)
        return time_code + sequence_code + doc_code
    
    def decode_time(stamp, charset=None):
        """Decode the time component from an event stamp."""
        if charset is None:
            charset = EventStamp.CHARSET
        stamp_prefix = stamp[:8]
        scaled_time = EventStamp.decode_num(stamp_prefix, charset)
        unix_time_seconds = scaled_time / 10000
        return unix_time_seconds


# Backwards compatibility aliases
event_stamp = EventStamp.stamp
hashify = EventStamp.hashify
encode_num = EventStamp.encode_num
decode_num = EventStamp.decode_num


# Param keys that describe transport (where to send a request), not content
# (what is being asked). Excluded from exchange keys so a session recorded
# against one endpoint replays cleanly against any other.
TRANSPORT_PARAM_KEYS = frozenset({
    'account_id', 'base_url', 'extra_headers', 'ollama_url', 'referer', 'title',
})


def exchange_key(service, model, request):
    """
    Compute a deterministic content hash for an LLM/EMBED exchange.

    Used by the record/replay system: the same logical request always
    produces the same key, so a recorded response can be looked up at
    replay time without any session or ordering machinery.

    Args:
        service: Provider name (e.g. 'openai').
        model: Model name.
        request: JSON-serializable dict describing the request content
            (messages/texts, params, output_schema). Transport-only param
            keys should already be removed by the caller.

    Returns:
        str: Deterministic hash key.
    """
    canonical = json.dumps(
        {'service': service, 'model': model, 'request': request},
        sort_keys=True, separators=(',', ':'), default=str,
    )
    return hashify(canonical)

#############################################################################
#############################################################################

### HELPER FUNCTIONS


default_header = '''
Markers like <start … l4zk> and </end … l4zk> 
indicate where a text section begins and ends.
Never mix boundaries. Each block is separate. 
This is to improve your ease-of-reading.
'''

_SUBSTITUTE_TOKEN_RE = re.compile(r"\{\{|\}\}|\{([^{}]+)\}")
_SUBSTITUTE_ROOT_IDENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:$|[.\[])")
_FORMATTER = None


def _get_formatter():
    """Lazily construct and reuse one ``string.Formatter`` instance."""
    global _FORMATTER
    if _FORMATTER is None:
        import string as _string_mod
        _FORMATTER = _string_mod.Formatter()
    return _FORMATTER


def substitute_placeholders(text, ctx):
    """
    Replace ``{key}`` placeholders when ``key`` (or its root identifier) is in ``ctx``.

    Unifies escape and field-access behavior with ``format`` mode while staying
    tolerant of raw JSON literals and unknown placeholders:
      - Doubled braces ``{{`` and ``}}`` unescape to literal ``{`` and ``}``.
      - Direct keys ``{var}`` present in ``ctx`` render ``str(ctx[var])``.
      - Dotted/indexed lookups and format specs (``{user[name]}``, ``{items[0]}``,
        ``{score:.2f}``) render when the root identifier is in ``ctx``.
      - Unknown placeholders and unescaped JSON braces (``{"status": "ok"}``) are
        left untouched.

    Args:
        text (str): Template string.
        ctx (dict): Context variables available for substitution.

    Returns:
        str: Rendered string.

    Example:
        >>> substitute_placeholders('Keep {{"a": 1}} and {"b": 2} for {user[name]}', {"user": {"name": "Ada"}})
        'Keep {"a": 1} and {"b": 2} for Ada'
    """
    if not isinstance(text, str):
        return str(text)

    def replacer(match):
        whole = match.group(0)
        if whole == "{{":
            return "{"
        if whole == "}}":
            return "}"

        expr = match.group(1)
        if expr in ctx:
            return str(ctx[expr])

        try:
            formatter = _get_formatter()
            parsed = list(formatter.parse(whole))
            if len(parsed) != 1:
                return whole
            _, field_name, format_spec, conversion = parsed[0]
            if not field_name:
                return whole
            root_match = _SUBSTITUTE_ROOT_IDENT_RE.match(field_name)
            if not root_match:
                return whole
            root_key = root_match.group(1)
            if root_key not in ctx:
                return whole
            obj, _ = formatter.get_field(field_name, (), ctx)
            if conversion:
                obj = formatter.convert_field(obj, conversion)
            return formatter.format_field(obj, format_spec or "")
        except (KeyError, IndexError, AttributeError, TypeError, ValueError):
            return whole

    return _SUBSTITUTE_TOKEN_RE.sub(replacer, text)


class TemplateRenderError(ValueError):
    """Raised when a configured prompt template cannot be rendered safely."""


def render_template(template, ctx, mode="format"):
    """
    Render a prompt template using the selected template mode.

    ``format`` uses ``str.format(**ctx)`` and raises ``TemplateRenderError`` when
    formatting fails (missing placeholders, malformed braces, or type/index
    errors). ``substitute`` replaces only explicit ``{key}`` placeholders for
    keys present in ``ctx``.

    Args:
        template (str): Prompt template string.
        ctx (dict): Context variables for rendering.
        mode (str): ``format`` or ``substitute``.

    Returns:
        str: Rendered prompt text.

    Raises:
        ValueError: When ``mode`` is not ``format`` or ``substitute``.
        TemplateRenderError: When ``mode`` is ``format`` and ``str.format`` fails.
    """
    if mode not in ("format", "substitute"):
        raise ValueError(
            "template_mode must be 'format' or 'substitute', got: {!r}".format(mode)
        )

    if not isinstance(template, str):
        return str(template)

    if mode == "substitute":
        return substitute_placeholders(template, ctx)

    try:
        return template.format(**ctx)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as exc:
        raise TemplateRenderError(
            "Prompt template could not be rendered: {}".format(exc)
        ) from exc


def construct_prompt(
    prompt_obj = {},
    order = [],
    header = '',
    ):
    """
    Assemble a multi-section dict prompt into a stamped XML-like prompt string.

    Each section key in ``prompt_obj`` is wrapped with a unique per-call random
    stamp (``<start section_name a12bc> ... </end section_name a12bc>``) so
    untrusted content inside a section cannot spoof closing delimiters.

    Args:
        prompt_obj (dict): Mapping of section names to text blocks.
        order (list, optional): Explicit ordering of section keys.
        header (str, optional): Optional preamble text (or ``'default'``).

    Returns:
        str: Assembled prompt string with stamped section boundaries.
    """
    if order: sections = list(order) 
    else: sections = [a for a in prompt_obj]
    rnum = str(randint(1,9))
    stamp = event_stamp()[-4:].lower() 
    stamp = stamp[:2]+rnum+stamp[2:]
    L = []
    if header: 
        if header=='default': 
            L.append(default_header+'\n')
        else: 
            L.append(header+'\n\n')  
    L.append('<start prompt stamp>\n\n') 
    for s in sections:
        text = prompt_obj[s]
        s2 = s.strip().replace(' ','_')  
        label1 = "<start "+s2+" stamp>\n"
        label2 = "\n</end "+s2+" stamp>\n\n"
        block = label1 + text + label2
        L.append(block) 
    L.append('</end prompt stamp>')
    prompt = ''.join(L).replace(' stamp>',' '+stamp+'>')  
    return prompt 

def construct_msgs(
    usr_prompt = '',
    vars       = {},
    sys_prompt = '',
    msgs       = [],
    ):
    """
    Build an LLM-ready message list from optional system prompt, history, and user prompt.

    Prepends ``sys_prompt`` as ``role='system'``, preserves middle ``msgs``
    (converting dict prompts via ``construct_prompt``), appends ``usr_prompt``
    as ``role='user'``, and applies literal key replacements from ``vars`` on a
    shallow copy of each message dict so caller lists are not mutated in place.

    Args:
        usr_prompt (str | dict): Final user prompt text or section dict.
        vars (dict): Optional literal placeholder replacements (e.g. ``{'{k}': 'v'}``).
        sys_prompt (str | dict): Optional system prompt text or section dict.
        msgs (list[dict]): Prior conversation messages.

    Returns:
        list[dict]: Ordered list of ``{'role', 'content', ...}`` message dicts.
    """
    if sys_prompt:
        if type(sys_prompt)==dict:
            sys_prompt = construct_prompt(sys_prompt) 
        m = {'role':'system','content':sys_prompt} 
        msgs.insert(0,m) 
    if usr_prompt:
        if type(usr_prompt)==dict:
            usr_prompt = construct_prompt(usr_prompt) 
        m = {'role':'user','content':usr_prompt} 
        msgs.append(m) 
    msgs2 = []
    for m in msgs:
        m_copy = dict(m)
        if isinstance(m_copy.get("content"), str):
            for k, v in vars.items():
                m_copy["content"] = m_copy["content"].replace(k, str(v))
        msgs2.append(m_copy)
    return msgs2



#############################################################################

class ValidExtractError(ValueError):
    """
    Raised when extraction or schema validation fails in valid_extract.

    THOUGHT catches this in parse_response and re-raises as ValueError with
    prefix "Schema-based parsing failed:" so _execute_llm_call can classify
    failure_kind as schema and humanize repair text.
    """

def valid_extract(raw_text: str, parsing_rules: Mapping[str, Any]) -> Any:
    """
    Extract and validate a target Python structure from noisy LLM text.

    Parameters
    ----------
    raw_text : str
        The original model output (may include extra prose, code fences, etc.).
    parsing_rules : dict
        Rules controlling extraction/validation. Required keys:
          - 'kind': currently supports 'python' (default). ('json' also supported.)
          - 'format': schema describing the expected structure, e.g. [], {}, {'name': ''}, {'num_list': [], 'info': {}}

        Schema language:
          * []          : list of anything
          * [schema]    : list of items matching 'schema'
          * {}          : dict of anything
          * {'k': sch}  : dict with required key 'k' matching 'sch'
          * {'k?': sch} : OPTIONAL key 'k' (if present, must match 'sch')
          * {'oneOf': [sch1, sch2, ...]} : optional dialect; first matching branch wins
          * '' or str   : str
          * 0 or int    : int
          * 0.0 or float: float
          * True/False or bool: bool
          * None        : NoneType (value must be null — not "optional field"; use 'k?' instead)

    Returns
    -------
    Any
        The parsed Python object that satisfies the schema.

    Raises
    ------
    ValidExtractError
        If extraction fails or the parsed object does not validate against the schema.

    Examples
    --------
    >>> rules = {'kind': 'python', 'format': []}
    >>> txt = "Here you go:\\n```python\\n[1, 2, 3]\\n```\\nLet me know!"
    >>> valid_extract(txt, rules)
    [1, 2, 3]

    >>> rules = {'kind': 'python', 'format': {'num_list': [], 'my_info': {}, 'name': ''}}
    >>> txt = "noise { 'num_list':[1,2], 'my_info':{'x':1}, 'name':'Ada' } trailing"
    >>> valid_extract(txt, rules)
    {'num_list': [1, 2], 'my_info': {'x': 1}, 'name': 'Ada'}

    Branch-shaped classification (oneOf dialect — first matching branch wins):

    >>> rules = {
    ...     'kind': 'python',
    ...     'format': {
    ...         'oneOf': [
    ...             {'verdict': 'found', 'matched_span': ''},
    ...             {'verdict': 'absent', 'note': ''},
    ...         ]
    ...     }
    ... }
    >>> valid_extract("{'verdict': 'absent', 'note': 'gone'}", rules)
    {'verdict': 'absent', 'note': 'gone'}
    """
    if not isinstance(parsing_rules, Mapping):
        raise ValidExtractError("parsing_rules must be a mapping.")

    kind = parsing_rules.get("kind", "python")
    schema = parsing_rules.get("format", None)
    if schema is None:
        raise ValidExtractError("parsing_rules['format'] is required.")

    # 1) Collect candidate text segments in a robust order.
    candidates: Iterable[str] = _candidate_segments(raw_text, schema, prefer_fences_first=True)

    last_err: Optional[Exception] = None
    for segment in candidates:
        try:
            obj = _parse_segment(segment, kind=kind)
        except Exception as e:
            last_err = e
            continue

        ok, msg = _validate_schema(obj, schema)
        if ok:
            return obj
        last_err = ValidExtractError(
            humanize_schema_error("Validation failed for candidate: {}".format(msg), schema)
        )

    # Bare-word answers for a top-level enum (e.g. reply was just: positive).
    if _is_enum_schema(schema):
        bare = str(raw_text).strip().strip("`\"'.").strip()
        if bare in list(schema["enum"]):
            return bare

    # If we got here, nothing parsed+validated.
    if last_err:
        raise ValidExtractError(str(last_err))
    raise ValidExtractError("No parseable candidates found.")

# ----------------------------
# Parsing helpers
# ----------------------------

# --- Replace the fence regex with this (accepts inline fences) ---
_FENCE_RE = re.compile(
    r"```(?P<lang>[a-zA-Z0-9_\-\.]*)\s*\n?(?P<body>.*?)```",
    re.DOTALL
)

def _candidate_segments(raw_text: str, schema: Any, prefer_fences_first: bool = True) -> Iterable[str]:
    """
    Yield candidate substrings likely to contain the target structure.

    Strategy:
      1) Fenced code blocks (```) first, in order, if requested.
      2) Balanced slice for the top-level delimiter suggested by the schema.
      3) As a fallback, return raw_text itself (last resort).
    """
    # 1) From code fences
    if prefer_fences_first:
        for m in _FENCE_RE.finditer(raw_text):
            body = m.group("body")
            # If the fence declares "python" or "json", prioritize; otherwise still try.
            yield body

    # 2) From balanced slice based on schema's top-level delimiter
    opener, closer = _delims_for_schema(schema)
    if opener and closer:
        slice_ = _balanced_slice(raw_text, opener, closer)
        if slice_ is not None:
            yield slice_

    # 3) Whole text (very last resort)
    yield raw_text

def _parse_segment(segment: str, kind: str = "python") -> Any:
    """
    Parse a segment into a Python object according to 'kind'.
    - python: ast.literal_eval
    - json: json.loads (with fallback: try literal_eval if JSON fails, for LLM single-quote dicts)
    """
    text = segment.strip()

    if kind == "python":
        # Remove leading language hints often kept when copying from fences
        if text.startswith("python\n"):
            text = text[len("python\n") :].lstrip()
        return ast.literal_eval(text)

    if kind == "json":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # LLMs often return Python-style dicts (single quotes). Try literal_eval as a fallback.
            return ast.literal_eval(text)

    raise ValidExtractError("Unsupported kind: {!r}".format(kind))

_TYPE_NAMES = {
    "str": str, "string": str,
    "int": int, "integer": int,
    "float": float, "number": (int, float),
    "bool": bool, "boolean": bool,
    "null": type(None), "none": type(None),
    "list": list, "array": list,
    "dict": dict, "object": dict,
}


def _is_enum_schema(schema: Any) -> bool:
    """Return True for the ``{"enum": [...]}`` literal-set dialect."""
    return isinstance(schema, dict) and set(schema.keys()) == {"enum"} and isinstance(schema["enum"], (list, tuple))


def _typename_union(schema: Any) -> Optional[Tuple[type, ...]]:
    """
    Parse a type-name string such as ``"int"`` or ``"str|null"``.

    Returns a flat tuple of Python types when every pipe-separated part is a
    known type name, else None (so ordinary exemplar strings like ``'hello'``
    keep their old meaning: any str).
    """
    if not isinstance(schema, str) or not schema.strip():
        return None
    parts = [part.strip().lower() for part in schema.split("|")]
    types: list = []
    for part in parts:
        if part not in _TYPE_NAMES:
            return None
        mapped = _TYPE_NAMES[part]
        types.extend(mapped if isinstance(mapped, tuple) else (mapped,))
    return tuple(types)


def _is_oneof_schema(schema: Any) -> bool:
    """Return True when schema uses the optional oneOf dialect."""
    return isinstance(schema, dict) and "oneOf" in schema and isinstance(schema["oneOf"], list)


def _delims_for_schema(schema: Any) -> Tuple[Optional[str], Optional[str]]:
    """
    Infer top-level delimiters from the schema.
    - list-like → [ ]
    - dict-like → { }
    - oneOf → { } (branches are usually dict-shaped)
    - tuple-like (if used) → ( )
    - string/number/bool/None → no delimiters (None, None)
    """
    if _is_oneof_schema(schema):
        return "{", "}"
    if _is_enum_schema(schema):
        return None, None
    # list
    if isinstance(schema, list):
        return "[", "]"
    # dict
    if isinstance(schema, dict):
        return "{", "}"
    # tuple schema (rare, but supported)
    if isinstance(schema, tuple):
        return "(", ")"
    # primitives: cannot infer a unique delimiter—return None
    return None, None


def _balanced_slice(text: str, open_ch: str, close_ch: str) -> Optional[str]:
    """
    Return the first balanced substring between open_ch and close_ch,
    scanning from the *first occurrence of open_ch* (so prose apostrophes
    before the opener don't confuse quote tracking).
    """
    start = text.find(open_ch)
    if start == -1:
        return None

    depth = 0
    in_str: Optional[str] = None  # quote char if inside ' or "
    escape = False
    i = start

    while i < len(text):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"'):
                in_str = ch
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch and depth > 0:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        i += 1
    return None


# ----------------------------
# Schema validation
# ----------------------------

def _is_optional_key(k: str) -> Tuple[str, bool]:
    """Return (base_key, optional_flag) for keys with a trailing '?'."""
    if isinstance(k, str) and k.endswith("?"):
        return k[:-1], True
    return k, False

def _schema_type(schema: Any) -> Union[type, Tuple[type, ...], None]:
    """
    Map schema exemplars to Python types.
    Accepts either exemplar values ('' -> str, 0 -> int, 0.0 -> float, True -> bool, None -> NoneType)
    OR actual types (str, int, float, bool).
    """
    if schema is None:
        return type(None)
    if schema is str or isinstance(schema, str):
        return str
    if schema is int or (isinstance(schema, int) and not isinstance(schema, bool)):
        return int
    if schema is float or isinstance(schema, float):
        return float
    if schema is bool or isinstance(schema, bool):
        return bool
    if schema is list:
        return list
    if schema is dict:
        return dict
    if schema is tuple:
        return tuple
    return None  # composite or unknown marker

def format_schema_annotation(schema: Any) -> str:
    """
    Render a compact schema summary for error and repair messages.

    Used by humanize_schema_error and THOUGHT repair suffixes so authors and
    models see which keys are required vs optional without reading source.
    Optional keys appear with a trailing ``?``. oneOf branches are labeled
    ``branch 0``, ``branch 1``, etc.

    Args:
        schema: A valid_extract format schema (dict, list, or primitive exemplar).

    Returns:
        str: Compact annotation, e.g. ``{verdict: str, matched_span?: str}``.
    """
    if _is_oneof_schema(schema):
        branches = []
        for i, branch in enumerate(schema["oneOf"]):
            branches.append("branch {}: {}".format(i, format_schema_annotation(branch)))
        return "oneOf [{}]".format("; ".join(branches))
    if _is_enum_schema(schema):
        return "one of {}".format(list(schema["enum"]))
    if _typename_union(schema) is not None:
        return str(schema)
    if isinstance(schema, dict):
        parts = []
        for key, subschema in schema.items():
            base_key, optional = _is_optional_key(key)
            label = base_key + ("?" if optional else "")
            t = _schema_type(subschema)
            if _is_enum_schema(subschema) or _typename_union(subschema) is not None:
                parts.append("{}: {}".format(label, format_schema_annotation(subschema)))
            elif t is not None and t not in (list, dict, tuple):
                parts.append("{}: {}".format(label, t.__name__))
            elif isinstance(subschema, dict):
                parts.append("{}: {{...}}".format(label))
            elif isinstance(subschema, list):
                parts.append("{}: [...]".format(label))
            else:
                parts.append("{}: ...".format(label))
        return "{" + ", ".join(parts) + "}"
    if isinstance(schema, list):
        if len(schema) == 0:
            return "[]"
        if len(schema) == 1:
            return "[{}]".format(format_schema_annotation(schema[0]))
        return "[...]"
    t = _schema_type(schema)
    if t is not None:
        return t.__name__
    return repr(schema)


def humanize_schema_error(message: str, schema: Any = None) -> str:
    """
    Turn internal schema errors into author-friendly text.

    Transforms:
      - JSONPath-style ``$.field`` prefixes into plain field names
      - ``NoneType`` into ``null`` for model-facing repair text
      - The None exemplar trap into guidance to use ``key?`` or omit the key
      - Missing required key errors into ``?`` suffix reminders

    When schema is provided, appends ``Expected schema: ...`` from
    format_schema_annotation so repair prompts carry a compact shape hint.

    Args:
        message (str): Raw error from _validate_schema or ValidExtractError.
        schema: Optional format schema for annotation suffix.

    Returns:
        str: Human-oriented message suitable for logs and repair suffixes.
    """
    text = re.sub(r" at 0x[0-9a-fA-F]+", "", message)
    if text.startswith("$."):
        text = text[2:]
    elif text.startswith("$:"):
        text = text[2:].lstrip()

    text = text.replace("NoneType", "null")
    text = re.sub(r"^([^:]+): expected null, got dict", r"Field '\1' must be null but received an object. If the field is optional, use a '?' suffix on the key (e.g. '\1?') or omit it from the format dict. A bare None exemplar means the value must be null, not that the field is optional.", text)
    text = re.sub(r"^([^:]+): expected null, got (\w+)", r"Field '\1' must be null but got \2", text)

    if "missing required key" in text and "Mark optional keys" not in text:
        key_match = re.search(r"missing required key '([^']+)'", text)
        if key_match:
            key = key_match.group(1)
            text = (
                "Required key '{}' is missing. Mark optional keys with a '?' suffix "
                "(e.g. '{}?'). {}".format(key, key, text)
            )

    if schema is not None and "Expected schema:" not in text:
        text = "{}. Expected schema: {}".format(text, format_schema_annotation(schema))

    return text


def scan_none_exemplars(schema: Any, path: str = "format") -> list:
    """
    Find format paths where a bare None exemplar appears.

    None exemplars mean the value must be Python null — almost always a mistake
    when authors intended optional presence. Used by THOUGHT ``strict_schema=True``
    construction check to fail fast in CI before production harnesses hit confusing
    retry loops.

    Args:
        schema: Format dict/list from parsing_rules.
        path (str): Dot-path prefix for error messages (internal recursion).

    Returns:
        list: Paths like ``format.wish`` or ``format.oneOf[1].note``.
    """
    found = []
    if schema is None:
        return found
    if isinstance(schema, dict):
        if _is_oneof_schema(schema):
            for i, branch in enumerate(schema["oneOf"]):
                found.extend(scan_none_exemplars(branch, "{}.oneOf[{}]".format(path, i)))
            return found
        for key, subschema in schema.items():
            child_path = "{}.{}".format(path, key)
            if subschema is None:
                found.append(child_path)
            else:
                found.extend(scan_none_exemplars(subschema, child_path))
    elif isinstance(schema, list):
        for i, subschema in enumerate(schema):
            found.extend(scan_none_exemplars(subschema, "{}[{}]".format(path, i)))
    return found


def extract_balanced_json(text: str) -> Optional[str]:
    """
    Return the first balanced JSON object or array substring from text.

    Shared balanced scanner with valid_extract. THOUGHT ``parser='json'`` uses
    this instead of greedy regex so prose with multiple braces does not produce
    invalid spans from an early ``{`` to a distant ``}``.

    Args:
        text (str): Raw text, optionally after fence stripping.

    Returns:
        str or None: Balanced ``{...}`` or ``[...]`` substring, or None if not found.
    """
    text = text.strip()
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        if start == -1:
            continue
        slice_ = _balanced_slice(text, open_ch, close_ch)
        if slice_ is not None:
            return slice_
    return None


def extract_json(text, prefer="first"):
    """
    Return a balanced JSON object or array substring from text.

    Unlike ``valid_extract``, this returns the raw substring, not a parsed
    value. Call ``json.loads`` on the result when you need the object.
    ``prefer="first"`` matches ``extract_balanced_json``. ``prefer="last"``
    returns the last value that parses, preferring an outer object over one
    nested inside it.

    Args:
        text (str): Raw text that may contain prose around JSON.
        prefer (str): ``"first"`` or ``"last"``.

    Returns:
        str or None: The JSON substring, or None if none is found.

    Raises:
        ValueError: If ``prefer`` is not ``"first"`` or ``"last"``.

    Example:
        >>> import json
        >>> extract_json('note {"a": 1} then {"b": 2}', prefer="last")
        '{"b": 2}'
        >>> json.loads(_)
        {'b': 2}
    """
    if prefer == "first":
        return extract_balanced_json(text)
    if prefer != "last":
        raise ValueError("prefer must be 'first' or 'last'")

    starts = []
    for index, char in enumerate(text):
        if char == "{" or char == "[":
            starts.append(index)

    best = None
    best_end = None
    for start in reversed(starts):
        open_ch = text[start]
        close_ch = "}" if open_ch == "{" else "]"
        slice_ = _balanced_slice(text[start:], open_ch, close_ch)
        if slice_ is None:
            continue
        try:
            json.loads(slice_)
        except ValueError:
            continue
        end = start + len(slice_)
        # Keep moving left while an earlier start covers this candidate.
        if best is None or end >= best_end:
            best = slice_
            best_end = end
        elif start + len(slice_) < best_end:
            # An earlier candidate that ends before the current one is a
            # separate earlier value, so the later value stays the answer.
            break
    return best


def extract_raw_object(raw_text: str, parsing_rules: Mapping[str, Any]) -> Any:
    """
    Parse the first candidate segment without schema validation.

    Rescue lane helper: when valid_extract rejects a structurally correct payload
    (e.g. rigid schema, branch mismatch), THOUGHT may parse the object and defer
    acceptance to the callable validator via validation_mode='rescue'.

    Uses the same candidate-segment strategy as valid_extract (fences, balanced
    slice, whole text) but skips _validate_schema.

    Args:
        raw_text (str): Raw LLM output.
        parsing_rules (dict): Same shape as valid_extract (kind, format).

    Returns:
        Any: Parsed Python object.

    Raises:
        ValidExtractError: When no segment parses.
    """
    if not isinstance(parsing_rules, Mapping):
        raise ValidExtractError("parsing_rules must be a mapping.")

    kind = parsing_rules.get("kind", "python")
    schema = parsing_rules.get("format", None)
    if schema is None:
        raise ValidExtractError("parsing_rules['format'] is required.")

    last_err = None
    for segment in _candidate_segments(raw_text, schema, prefer_fences_first=True):
        try:
            return _parse_segment(segment, kind=kind)
        except Exception as e:
            last_err = e
            continue

    if last_err:
        raise ValidExtractError(str(last_err))
    raise ValidExtractError("No parseable candidates found.")


def _validate_schema(obj: Any, schema: Any, path: str = "$") -> Tuple[bool, str]:
    """
    Recursively validate obj against a valid_extract format schema.

    Supports optional-key ``?`` suffix, composite dict/list schemas, primitive
    exemplars (``''`` -> str, ``0`` -> int), and the optional ``oneOf`` dialect
    where the first matching branch wins.

    Args:
        obj: Parsed Python object from LLM output.
        schema: Format schema from parsing_rules.
        path (str): JSONPath-style location for error messages.

    Returns:
        tuple: (ok, message). message is ``ok`` on success or a path-qualified reason.
    """
    # Optional oneOf dialect — first matching branch wins (classification thoughts)
    if _is_oneof_schema(schema):
        errors = []
        for i, branch in enumerate(schema["oneOf"]):
            ok, msg = _validate_schema(obj, branch, path)
            if ok:
                return True, "ok"
            errors.append("branch {}: {}".format(i, msg))
        return False, "no oneOf branch matched ({})".format("; ".join(errors))

    # Literal-set dialect: {"enum": ["a", "b"]}
    if _is_enum_schema(schema):
        if obj in list(schema["enum"]):
            return True, "ok"
        return False, "{}: expected one of {!r}, got {!r}".format(path, list(schema["enum"]), obj)

    # Type-name strings and pipe unions: "int", "str|null"
    union = _typename_union(schema)
    if union is not None:
        if isinstance(obj, bool) and bool not in union:
            return False, "{}: expected {}, got bool".format(path, schema)
        if isinstance(obj, union):
            return True, "ok"
        return False, "{}: expected {}, got {}".format(path, schema, type(obj).__name__)

    # 1) Primitive types via exemplar or type
    t = _schema_type(schema)
    if t is not None and t not in (list, dict, tuple):
        if isinstance(obj, t):
            return True, "ok"
        return False, "{}: expected {}, got {}".format(path, t.__name__, type(obj).__name__)

    # 2) List schemas
    if isinstance(schema, list):
        if not isinstance(obj, list):
            return False, "{}: expected list, got {}".format(path, type(obj).__name__)
        # If schema is [], any list passes
        if len(schema) == 0:
            return True, "ok"
        # If schema is [subschema], every element must match subschema
        if len(schema) == 1:
            subschema = schema[0]
            for i, el in enumerate(obj):
                ok, msg = _validate_schema(el, subschema, "{}[{}]".format(path, i))
                if not ok:
                    return ok, msg
            return True, "ok"
        # Otherwise treat as "structure-by-position" (rare)
        if len(obj) != len(schema):
            return False, "{}: expected list length {}, got {}".format(path, len(schema), len(obj))
        for i, (el, subschema) in enumerate(zip(obj, schema)):
            ok, msg = _validate_schema(el, subschema, "{}[{}]".format(path, i))
            if not ok:
                return ok, msg
        return True, "ok"

    # 3) Dict schemas
    if isinstance(schema, dict):
        if not isinstance(obj, dict):
            return False, "{}: expected dict, got {}".format(path, type(obj).__name__)

        # Check required/optional keys in schema
        for skey, subschema in schema.items():
            base_key, optional = _is_optional_key(skey)
            if base_key not in obj:
                if optional:
                    continue
                hint = (
                    "{}: missing required key '{}'. Mark optional keys with a '?' suffix "
                    "(e.g. '{}?').".format(path, base_key, base_key)
                )
                return False, hint
            ok, msg = _validate_schema(obj[base_key], subschema, "{}.{}".format(path, base_key))
            if not ok:
                if subschema is None and "expected null" in msg:
                    msg = (
                        "{}. A bare None exemplar means the value must be null, not that the "
                        "field is optional. Use '{}?' for optional presence or omit the key.".format(
                            msg, base_key
                        )
                    )
                return ok, msg
        return True, "ok"

    # 4) Tuple schemas (optional)
    if isinstance(schema, tuple):
        if not isinstance(obj, tuple):
            return False, "{}: expected tuple, got {}".format(path, type(obj).__name__)
        if len(schema) == 0:
            return True, "ok"
        if len(schema) == 1:
            subschema = schema[0]
            for i, el in enumerate(obj):
                ok, msg = _validate_schema(el, subschema, "{}[{}]".format(path, i))
                if not ok:
                    return ok, msg
            return True, "ok"
        if len(obj) != len(schema):
            return False, "{}: expected tuple length {}, got {}".format(path, len(schema), len(obj))
        for i, (el, subschema) in enumerate(zip(obj, schema)):
            ok, msg = _validate_schema(el, subschema, "{}[{}]".format(path, i))
            if not ok:
                return ok, msg
        return True, "ok"

    # 5) If schema is a type object (e.g., list, dict) we handled above; unknown markers:
    st = type(schema).__name__
    return False, "{}: unsupported schema marker of type {!r}".format(path, st)


ParsingExamples = """

# Examples showing how to use the valid_extract function
#------------------------------------------------------------------

# Basic list
txt = "Noise before ```python\n[1, 2, 3]\n``` noise after"
rules = {"kind": "python", "format": []}
assert valid_extract(txt, rules) == [1, 2, 3]

# Basic dict
txt2 = "Header\n{ 'a': 1, 'b': 2 }\nFooter"
rules2 = {"kind": "python", "format": {}}
assert valid_extract(txt2, rules2) == {"a": 1, "b": 2}

# Nested dict with types
txt3 = "reply: { 'num_list':[1,2,3], 'my_info':{'x':1}, 'name':'Ada' } ok."
rules3 = {"kind": "python",
            "format": {'num_list': [int], 'my_info': {}, 'name': ''}}
assert valid_extract(txt3, rules3)["name"] == "Ada"

# Optional key example
txt4 = ''' I think this is how I'd answer: ``` {'a': 1}``` is this good enough?'''
rules4 = {"kind": "python", "format": {'a': int, 'b?': ''}}
assert valid_extract(txt4, rules4) == {'a': 1}

txt = " I think this is how I'd answer: ``` {'a': 1}``` is this good enough?"
rules = {"kind": "python", "format": {"a": int, "b?": ""}}
assert valid_extract(txt, rules) == {"a": 1}

txt2 = "noise before {'a': 1} and after"
assert valid_extract(txt2, rules) == {"a": 1}

txt3 = "ok ```python\n[1,2,3]\n``` end"
assert valid_extract(txt3, {"kind": "python", "format": []}) == [1,2,3]

txt4 = "inline ```[{'k': 'v'}]```"
assert valid_extract(txt4, {"kind": "python", "format": [{"k": ""}]}) == [{"k": "v"}]

"""


#############################################################################
#############################################################################

### VAR_DELETED SENTINEL

# Sentinel class to mark deleted variables
class _VarDeleted:
    """Sentinel value indicating a variable has been deleted."""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __repr__(self):
        return '<DELETED>'
    
    def __str__(self):
        return '<DELETED>'

# Singleton instance for deleted marker
VAR_DELETED = _VarDeleted()


#############################################################################
#############################################################################

### OBJECT COMPRESSION UTILITIES

import zlib
import base64

def compress_to_json(data, content_type='auto'):
    """
    Compress data to a JSON-serializable dict.
    
    Args:
        data: bytes, str, or JSON-serializable object
        content_type: 'bytes', 'text', 'json', 'pickle', or 'auto'
    
    Returns:
        dict with 'data' (base64 string), sizes, and content_type
    """
    # Convert to bytes based on type
    if content_type == 'auto':
        if isinstance(data, bytes):
            content_type = 'bytes'
            raw_bytes = data
        elif isinstance(data, str):
            content_type = 'text'
            raw_bytes = data.encode('utf-8')
        else:
            # Try JSON first, fall back to pickle
            try:
                content_type = 'json'
                raw_bytes = json.dumps(data).encode('utf-8')
            except (TypeError, ValueError):
                content_type = 'pickle'
                raw_bytes = pickle.dumps(data)
    elif content_type == 'bytes':
        raw_bytes = data
    elif content_type == 'text':
        raw_bytes = data.encode('utf-8')
    elif content_type == 'json':
        raw_bytes = json.dumps(data).encode('utf-8')
    elif content_type == 'pickle':
        raw_bytes = pickle.dumps(data)
    else:
        raise ValueError("Unknown content_type: {}".format(content_type))
    
    # Compress and base64 encode
    compressed = zlib.compress(raw_bytes, level=9)
    encoded = base64.b64encode(compressed).decode('ascii')
    
    return {
        'data': encoded,
        'size_original': len(raw_bytes),
        'size_compressed': len(compressed),
        'content_type': content_type,
    }


def decompress_from_json(obj_dict):
    """
    Decompress data from JSON-serializable dict.
    
    Args:
        obj_dict: dict from compress_to_json
    
    Returns:
        Original data in its original type
    """
    encoded = obj_dict['data']
    content_type = obj_dict['content_type']
    
    # Decode and decompress
    compressed = base64.b64decode(encoded)
    raw_bytes = zlib.decompress(compressed)
    
    # Convert back to original type
    if content_type == 'bytes':
        return raw_bytes
    elif content_type == 'text':
        return raw_bytes.decode('utf-8')
    elif content_type == 'json':
        return json.loads(raw_bytes.decode('utf-8'))
    elif content_type == 'pickle':
        return pickle.loads(raw_bytes)
    else:
        raise ValueError("Unknown content_type: {}".format(content_type))


def estimate_size(value):
    """
    Estimate the serialized size of a value in bytes.
    
    Args:
        value: Any value
        
    Returns:
        int: Estimated size in bytes
    """
    if isinstance(value, bytes):
        return len(value)
    elif isinstance(value, str):
        return len(value.encode('utf-8'))
    else:
        try:
            return len(json.dumps(value).encode('utf-8'))
        except (TypeError, ValueError):
            return len(pickle.dumps(value))


def is_obj_ref(value):
    """
    Check if a value is an object reference.
    
    Args:
        value: Any value
        
    Returns:
        bool: True if value is an object reference dict
    """
    return isinstance(value, dict) and '_obj_ref' in value


def truncate_content(content, stamp, threshold=500, header_len=200, footer_len=200):
    """
    Truncate long content by keeping header and footer with an expandable marker.
    
    If content is shorter than threshold, returns content unchanged.
    Otherwise, keeps the first header_len chars and last footer_len chars,
    with a marker in between indicating truncation and providing the stamp
    for expansion.
    
    Args:
        content: The text content to potentially truncate
        stamp: The event stamp (ID) for the content, used in expansion marker
        threshold: Minimum length before truncation applies (default 500)
        header_len: Characters to keep from start (default 200)
        footer_len: Characters to keep from end (default 200)
    
    Returns:
        str: Original content if short enough, or truncated content with marker
    
    Example:
        truncated = truncate_content(long_text, 'ABC123', threshold=500)
        # Returns: "First 200 chars...\n\n[...TRUNCATED: 1,847 chars omitted. To expand, request stamp: ABC123...]\n\n...last 200 chars"
    """
    if len(content) <= threshold:
        return content
    
    # Calculate how much we're removing
    chars_omitted = len(content) - header_len - footer_len
    
    # Build the truncation marker
    marker = "\n\n[...TRUNCATED: {:,} chars omitted. To expand, request stamp: {}...]\n\n".format(chars_omitted, stamp)
    
    # Extract header and footer
    header = content[:header_len]
    footer = content[-footer_len:]
    
    return header + marker + footer


#############################################################################
#############################################################################

### PROMPT VARIABLE RENDERING AND GROUNDED QUOTE VALIDATION


def render_vars(source, keys=None, empty="(none)", include_desc=False):
    """
    Format a mapping or ``MEMORY`` variable store into clean prompt text lines.

    Accepts either a plain ``dict`` or any object exposing ``get_all_vars()``
    (such as ``MEMORY`` or ``_MemoryScope``). Scalar values are formatted as
    strings; nested dicts, lists, and tuples are serialized as compact JSON so
    the model sees unambiguous structured values.

    Args:
        source (dict or MEMORY): Mapping of variable names to values, or a
            ``MEMORY`` / ``_MemoryScope`` instance.
        keys (list, optional): Explicit ordered list of variable names to
            include. Missing or ``None`` keys are omitted. Defaults to all
            present variables in ``source``.
        empty (str): Fallback string returned when zero variables match
            (default ``'(none)'``).
        include_desc (bool): When ``True`` and ``source`` exposes
            ``get_var_desc(key)``, include non-empty variable descriptions in
            parentheses next to the variable name.

    Returns:
        str: Newline-joined ``- key: value`` lines, or ``empty`` when no
        variables are available.

    Example:
        >>> render_vars({"topic": "mars", "facts": ["cold", "dry"]})
        '- topic: mars\\n- facts: ["cold", "dry"]'
    """
    if source is None:
        return empty

    if isinstance(source, Mapping):
        values_map = dict(source)
    elif hasattr(source, "get_all_vars") and callable(getattr(source, "get_all_vars", None)):
        values_map = source.get_all_vars()
    else:
        raise TypeError(
            "render_vars expected a dict or MEMORY-like object, got {}".format(
                type(source).__name__
            )
        )

    ordered_keys = list(keys) if keys is not None else list(values_map.keys())
    has_desc_fn = include_desc and hasattr(source, "get_var_desc") and callable(
        getattr(source, "get_var_desc", None)
    )

    lines = []
    for key in ordered_keys:
        if key not in values_map:
            continue
        val = values_map[key]
        if val is None or val is VAR_DELETED:
            continue
        if isinstance(val, (dict, list, tuple)):
            rendered_val = json.dumps(val, ensure_ascii=False, default=str)
        else:
            rendered_val = str(val)

        label = str(key)
        if has_desc_fn:
            desc = (source.get_var_desc(key) or "").strip()
            if desc and desc != "No description found.":
                label = "{} ({})".format(label, desc)

        lines.append("- {}: {}".format(label, rendered_val))

    if not lines:
        return empty
    return "\n".join(lines)


_QUOTED_SPAN_RE = re.compile(r'"([^"\n]{1,1000})"|\u201c([^\u201d\n]{1,1000})\u201d')


def _normalize_quote_ws(text):
    """Collapse runs of whitespace to single spaces for resilient substring matching."""
    return " ".join(str(text).split())


def _extract_quote_candidates(target, min_length):
    """Extract candidate quote strings from a string, list of strings, or dict."""
    if target is None:
        return []

    if isinstance(target, (list, tuple)):
        candidates = []
        for item in target:
            if not isinstance(item, str):
                continue
            cleaned = item.strip().strip('"').strip("\u201c\u201d").strip()
            if len(cleaned) >= min_length:
                candidates.append(cleaned)
        return candidates

    if isinstance(target, str):
        candidates = []
        for match in _QUOTED_SPAN_RE.finditer(target):
            span = (match.group(1) or match.group(2) or "").strip()
            if len(span) >= min_length:
                candidates.append(span)
        return candidates

    if isinstance(target, dict):
        if isinstance(target.get("quotes"), (list, tuple)):
            return _extract_quote_candidates(target["quotes"], min_length)
        joined_strings = []
        for val in target.values():
            if isinstance(val, str):
                joined_strings.append(val)
            elif isinstance(val, (list, tuple)):
                for sub in val:
                    if isinstance(sub, str):
                        joined_strings.append('"{}"'.format(sub))
        return _extract_quote_candidates("\n".join(joined_strings), min_length)

    return []


def require_grounded_quotes(
    source,
    field=None,
    min_quotes=1,
    min_length=8,
    case_sensitive=False,
):
    """
    Build a ``THOUGHT`` validator requiring verbatim quotes grounded in ``source``.

    Returns a plain ``validator(parsed_result) -> (bool, reason)`` callable
    suitable for ``THOUGHT(validation=require_grounded_quotes(...))``. Both the
    source corpus and extracted quotes are whitespace-normalized so line wraps
    inside source documents do not cause false rejections.

    Args:
        source (str, list[str], or callable): Ground-truth text corpus, list of
            passage strings, or a zero-argument callable returning either.
        field (str, optional): Dict key on ``parsed_result`` holding quotes
            (either a ``list[str]`` of quote strings or prose containing
            ``"..."`` spans). When ``None``, inspects ``parsed_result["quotes"]``
            if present on a dict, or scans ``parsed_result`` directly.
        min_quotes (int): Minimum number of grounded quotes required (default ``1``).
        min_length (int): Minimum character length for a span to count as a
            substantive quote (default ``8``).
        case_sensitive (bool): Match case strictly when ``True`` (default ``False``).

    Returns:
        callable: Validator function ``(parsed_result) -> (bool, str)``.

    Example:
        >>> check = require_grounded_quotes("Mars has a thin CO2 atmosphere.")
        >>> check('Evidence: "Mars has a thin CO2 atmosphere."')
        (True, '')
    """
    def _resolve_corpus():
        raw = source() if callable(source) else source
        if isinstance(raw, (list, tuple)):
            corpus_text = "\n".join(str(part) for part in raw)
        else:
            corpus_text = str(raw or "")
        normalized = _normalize_quote_ws(corpus_text)
        return normalized if case_sensitive else normalized.lower()

    def validator(parsed_result):
        corpus = _resolve_corpus()
        if not corpus:
            return False, "Source text for quote verification is empty."

        if field is not None:
            if not isinstance(parsed_result, dict):
                return False, "Expected dict output containing field '{}'.".format(field)
            target = parsed_result.get(field)
        else:
            target = parsed_result

        quotes = _extract_quote_candidates(target, min_length=min_length)
        if len(quotes) < min_quotes:
            return (
                False,
                "Expected at least {} verbatim quote(s) of >= {} chars from the source text, found {}.".format(
                    min_quotes, min_length, len(quotes)
                ),
            )

        for quote in quotes:
            norm_quote = _normalize_quote_ws(quote)
            needle = norm_quote if case_sensitive else norm_quote.lower()
            if needle not in corpus:
                return (
                    False,
                    "Quote is not grounded verbatim in source text: {!r}".format(quote),
                )

        return True, ""

    return validator


_JSON_SCHEMA_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def validate_json_schema_basic(obj, schema, path="$"):
    """
    Validate ``obj`` against core JSON Schema keywords (``type``, ``required``,
    ``properties``, ``enum``, ``items``) using only the Python standard library.

    Used by ``THOUGHT(output_schema=...)`` so providers or fallback paths that
    rely on prompt-guided JSON still enforce schema shape and feed descriptive
    repair messages into ``THOUGHT``'s retry loop.

    Args:
        obj: Parsed JSON value.
        schema (dict): JSON Schema mapping.
        path (str): JSONPath location for error reporting.

    Returns:
        tuple: ``(is_valid, reason_string)``.
    """
    if not isinstance(schema, Mapping):
        return True, "ok"

    if "enum" in schema and isinstance(schema["enum"], (list, tuple)):
        if obj not in schema["enum"]:
            return False, "{}: expected one of {!r}, got {!r}".format(path, list(schema["enum"]), obj)

    expected_type = schema.get("type")
    if expected_type is not None:
        type_list = expected_type if isinstance(expected_type, (list, tuple)) else [expected_type]
        matched_type = False
        for tname in type_list:
            py_type = _JSON_SCHEMA_TYPES.get(tname)
            if py_type is None:
                matched_type = True
                continue
            if tname in ("integer", "number") and isinstance(obj, bool):
                continue
            if isinstance(obj, py_type):
                matched_type = True
                break
        if not matched_type:
            return False, "{}: expected JSON type {!r}, got {}".format(
                path, expected_type, type(obj).__name__
            )

    if isinstance(obj, dict):
        required = schema.get("required") or []
        for req_key in required:
            if req_key not in obj:
                return False, "{}: missing required key {!r}".format(path, req_key)
        properties = schema.get("properties")
        if isinstance(properties, Mapping):
            for prop_key, prop_schema in properties.items():
                if prop_key in obj:
                    ok, why = validate_json_schema_basic(
                        obj[prop_key], prop_schema, "{}.{}".format(path, prop_key)
                    )
                    if not ok:
                        return False, why

    if isinstance(obj, list) and isinstance(schema.get("items"), Mapping):
        item_schema = schema["items"]
        for idx, item in enumerate(obj):
            ok, why = validate_json_schema_basic(item, item_schema, "{}[{}]".format(path, idx))
            if not ok:
                return False, why

    return True, "ok"

