"""
EMBED class for ThoughtFlow.

A unified interface for calling various text embedding services.
Mirrors the LLM class architecture but targets embedding endpoints
instead of chat completion endpoints.
"""

from __future__ import annotations

import json
import math
import urllib.request
import urllib.error

from thoughtflow._util import exchange_key, TRANSPORT_PARAM_KEYS


def cosine_similarity(vec_a, vec_b):
    """
    Compute cosine similarity between two numeric vectors using the standard library.

    Decoupled from ``EMBED`` so callers can score precomputed, cached, or
    replayed vectors without instantiating a client or loading NumPy.

    Args:
        vec_a (Sequence[float]): First non-empty numeric vector.
        vec_b (Sequence[float]): Second numeric vector of equal length.

    Returns:
        float: Similarity score in ``[-1.0, 1.0]`` (returns ``0.0`` when either
        vector has zero Euclidean norm).

    Raises:
        ValueError: When either vector is empty or lengths differ.

    Example:
        >>> cosine_similarity([1.0, 0.0], [1.0, 0.0])
        1.0
    """
    if len(vec_a) == 0 or len(vec_b) == 0:
        raise ValueError("Vectors must be non-empty.")
    if len(vec_a) != len(vec_b):
        raise ValueError(
            "Vector dimension mismatch: {} vs {}.".format(len(vec_a), len(vec_b))
        )

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a_sq += fa * fa
        norm_b_sq += fb * fb

    if norm_a_sq == 0.0 or norm_b_sq == 0.0:
        return 0.0

    score = dot / (math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq))
    if score > 1.0:
        return 1.0
    if score < -1.0:
        return -1.0
    return score


def _item_vector(item, idx, key):
    """
    Return the vector stored on one retrieval item.

    The lookup order matches the original ``cosine_retrieve`` contract:
    a callable key, a dict field name, ``embedding`` or ``vector``, a
    ``(item, vector)`` pair, or the item itself.
    """
    if callable(key):
        return key(item)
    if isinstance(key, str) and isinstance(item, dict):
        return item[key]
    if isinstance(item, dict):
        if "embedding" in item:
            return item["embedding"]
        if "vector" in item:
            return item["vector"]
        raise KeyError(
            "Dict item at index {} has neither 'embedding' nor 'vector'; pass key=.".format(idx)
        )
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], (list, tuple)):
        return item[1]
    return item


def _cosine_scores_numpy(query_vec, vectors):
    """
    Score every vector against ``query_vec`` with NumPy, or return None.

    Returns None when NumPy is missing, there are fewer than 64 vectors,
    or the vectors cannot be stacked into a dense matrix of the query
    width. A zero-norm query or row scores 0.0, matching ``cosine_similarity``.
    """
    if len(vectors) < 64:
        return None
    try:
        import numpy
    except ImportError:
        return None
    try:
        matrix = numpy.asarray(vectors, dtype=float)
        query = numpy.asarray(query_vec, dtype=float)
    except (TypeError, ValueError):
        return None
    if matrix.ndim != 2 or query.ndim != 1 or matrix.shape[1] != query.shape[0]:
        return None

    query_norm = float(numpy.linalg.norm(query))
    row_norms = numpy.linalg.norm(matrix, axis=1)
    if query_norm == 0.0:
        return [0.0] * len(vectors)

    dots = matrix.dot(query)
    scores = []
    for index, row_norm in enumerate(row_norms.tolist()):
        if row_norm == 0.0:
            scores.append(0.0)
            continue
        score = float(dots[index]) / (query_norm * float(row_norm))
        if score > 1.0:
            score = 1.0
        elif score < -1.0:
            score = -1.0
        scores.append(score)
    return scores


def cosine_retrieve(query_vec, items, key=None, top_k=5, min_score=None):
    """
    Rank and retrieve the top-K items closest to ``query_vec`` by cosine similarity.

    Accepts flexible item shapes without forcing a wrapper document class:
      - ``list[dict]`` containing an ``'embedding'`` or ``'vector'`` key (or a
        custom dict field name passed via ``key='my_vec'``)
      - ``list[tuple[item, vector]]`` 2-tuples
      - ``list[list[float]]`` raw vectors
      - arbitrary objects when ``key`` is a callable ``fn(item) -> vector``

    Args:
        query_vec (Sequence[float]): Query embedding vector.
        items (Iterable): Candidate items to score.
        key (str or callable, optional): Dict key name or ``fn(item) -> vector``.
        top_k (int): Maximum matches to return (default 5).
        min_score (float, optional): Minimum similarity cutoff (inclusive).

    Returns:
        list[dict]: Ranked matches ``[{'score': float, 'index': int, 'item': Any}, ...]``
        ordered from highest score to lowest (ties broken by input index).
        When NumPy is importable and there are at least 64 items, scores are
        computed with one matrix multiply. NumPy is never required.

    Example:
        >>> docs = [{"text": "dogs", "embedding": [1.0, 0.0]}, {"text": "math", "embedding": [0.0, 1.0]}]
        >>> hits = cosine_retrieve([0.9, 0.1], docs, top_k=1)
        >>> hits[0]["item"]["text"]
        'dogs'
    """
    if top_k <= 0:
        return []

    items = list(items)
    vectors = []
    for idx, item in enumerate(items):
        vectors.append(_item_vector(item, idx, key))

    scores = _cosine_scores_numpy(query_vec, vectors)
    scored = []
    for idx, item in enumerate(items):
        if scores is None:
            sim = cosine_similarity(query_vec, vectors[idx])
        else:
            sim = scores[idx]
        if min_score is not None and sim < float(min_score):
            continue
        scored.append({"score": sim, "index": idx, "item": item})

    scored.sort(key=lambda entry: (-entry["score"], entry["index"]))
    return scored[:top_k]


class EMBED:
    """
    Unified interface for text embedding across multiple providers.

    EMBED is the embedding counterpart to LLM. Where LLM sends messages to a
    text generation endpoint and returns a completion, EMBED sends text to an
    embedding endpoint and returns a vector (list of floats). It follows the
    same multi-provider pattern as LLM — a single class that routes to OpenAI,
    Groq, Ollama, Gemini, or OpenRouter based on a model_id string.

    Attributes:
        service (str): The provider name (e.g., 'openai', 'ollama', 'gemini').
        model (str): The specific embedding model to use.
        api_key (str): The API key for authentication.
        api_secret (str): Optional API secret for additional authentication.
        last_params (dict): Parameters used in the most recent call.
        last_meta (dict): Metadata from the most recent call (dimensions,
            token count, etc.) when the provider supplies it.

    Example:
        >>> embed = EMBED("openai:text-embedding-3-small", key="sk-...")
        >>> vector = embed.call("Hello world")
        >>> len(vector)  # e.g., 1536
        1536

        >>> vectors = embed.call(["Hello", "World"])
        >>> len(vectors)
        2

        >>> embed = EMBED("ollama:nomic-embed-text")
        >>> vector = embed.call("Local embedding")
    """

    def __init__(self, model_id='', key='API_KEY', secret='API_SECRET', **kwargs):
        """
        Initialize an EMBED instance with a model ID and credentials.

        The model_id uses the same 'service:model' format as LLM. The service
        prefix determines which provider API to call; the model suffix is
        passed to the provider's embedding endpoint.

        Args:
            model_id (str): Provider and model in 'service:model' format.
                Examples: 'openai:text-embedding-3-small', 'ollama:nomic-embed-text'.
                Defaults to 'openai:text-embedding-3-small' if no colon is present.
            key (str): API key for the provider.
            secret (str): Optional API secret for additional authentication.
            **kwargs: Default parameters applied to every call (e.g. base_url,
                extra_headers, dimensions).  Per-call params override these.
        """
        if ':' not in model_id:
            model_id = 'openai:text-embedding-3-small'

        parts = model_id.split(':')
        self.service = parts[0]
        self.model = ':'.join(parts[1:])
        self.api_key = key
        self.api_secret = secret
        self.last_params = {}
        self.last_meta = {}
        self.last_error = None
        self.default_params = {}

        # Optional MEMORY that receives a record of every exchange
        self._record_memory = kwargs.pop('record', None)

        for k, v in kwargs.items():
            if v is not None:
                self.default_params[k] = v

        self.__call__ = self.call

    def record(self, memory):
        """
        Start recording every embedding exchange into the given MEMORY.

        Mirrors LLM.record(): each call() appends an exchange event keyed by
        content hash, enabling deterministic replay via EMBED.replay().

        Args:
            memory: A MEMORY instance, or None to stop recording.

        Returns:
            self (for chaining).
        """
        self._record_memory = memory
        return self

    def _request_signature(self, texts, params):
        """Build the canonical (key, request) pair for an embedding exchange."""
        clean_params = {
            k: v for k, v in params.items() if k not in TRANSPORT_PARAM_KEYS
        }
        request = {'texts': list(texts), 'params': clean_params}
        key = exchange_key(self.service, self.model, request)
        return key, request

    @classmethod
    def replay(cls, memory, on_miss='raise', model_id=None):
        """
        Build a ReplayEMBED that serves vectors recorded in the given MEMORY.

        Args:
            memory: A MEMORY containing recorded embed exchanges.
            on_miss: 'raise' (default) to fail loudly on an unrecorded
                request, or a live EMBED instance to fall back to.
            model_id: 'service:model' to replay as. Only needed when the
                memory contains recordings from more than one embedding model.

        Returns:
            ReplayEMBED
        """
        return ReplayEMBED(memory, on_miss=on_miss, model_id=model_id)

    def call(self, text, params=None):
        """
        Generate embeddings for the given text input.

        Accepts a single string or a list of strings. Returns a single vector
        (list of floats) for a single string, or a list of vectors for a list
        of strings.

        Args:
            text (str or list[str]): The text(s) to embed.
            params (dict, optional): Additional parameters passed to the
                provider (e.g., dimensions, encoding_format). Defaults to {}.

        Returns:
            list[float]: A single embedding vector when text is a string.
            list[list[float]]: A list of embedding vectors when text is a list.

        Example:
            >>> embed = EMBED("openai:text-embedding-3-small", key="sk-...")
            >>> v = embed.call("Hello")
            >>> isinstance(v[0], float)
            True
            >>> vs = embed.call(["Hello", "World"])
            >>> len(vs)
            2
        """
        params = {**self.default_params, **(params or {})}
        self.last_params = dict(params)
        self.last_meta = {}

        # Track whether the caller passed a single string so we can unwrap
        single_input = isinstance(text, str)
        texts = [text] if single_input else list(text)

        # Compute the exchange signature up front (params are mutated by the
        # provider methods) so recording sees the canonical request.
        recording = self._record_memory is not None
        if recording:
            key, request = self._request_signature(texts, params)

        if self.service == 'openai':
            vectors = self._call_openai(texts, params)
        elif self.service == 'ollama':
            vectors = self._call_ollama(texts, params)
        elif self.service == 'gemini':
            vectors = self._call_gemini(texts, params)
        elif self.service == 'groq':
            vectors = self._call_groq(texts, params)
        elif self.service == 'openrouter':
            vectors = self._call_openrouter(texts, params)
        else:
            raise ValueError("Unsupported embedding service '{}'.".format(self.service))

        if recording:
            self._record_memory.add_exchange(
                kind='embed',
                key=key,
                service=self.service,
                model=self.model,
                request=request,
                response=vectors,
            )

        if single_input and vectors:
            return vectors[0]
        return vectors

    # ------------------------------------------------------------------ #
    # Provider-specific implementations
    # ------------------------------------------------------------------ #

    def _call_openai(self, texts, params):
        """
        Call the OpenAI (or OpenAI-compatible) embeddings endpoint.

        Uses the /v1/embeddings endpoint. Supports the 'dimensions' parameter
        for models that allow truncated embeddings (e.g., text-embedding-3-*).
        When base_url is provided, targets that server instead of cloud OpenAI.

        Args:
            texts (list[str]): Texts to embed.
            params (dict): Additional API parameters.

        Returns:
            list[list[float]]: Embedding vectors ordered by input index.
        """
        base_url = params.pop('base_url', None)
        extra_headers = params.pop('extra_headers', None)

        if base_url:
            url = base_url.rstrip('/') + '/embeddings'
        else:
            url = "https://api.openai.com/v1/embeddings"

        payload = {
            "model": self.model,
            "input": texts,
        }
        for key in ("dimensions", "encoding_format"):
            if key in params:
                payload[key] = params[key]

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        res = self._send_request(url, data, headers)
        return self._parse_openai_response(res)

    def _call_groq(self, texts, params):
        """
        Call the Groq embeddings endpoint (OpenAI-compatible format).

        Args:
            texts (list[str]): Texts to embed.
            params (dict): Additional API parameters.

        Returns:
            list[list[float]]: Embedding vectors ordered by input index.
        """
        base_url = params.get("base_url") or "https://api.groq.com/openai/v1"
        url = base_url.rstrip("/") + "/embeddings"
        payload = {
            "model": self.model,
            "input": texts,
        }
        for key in ("dimensions", "encoding_format"):
            if key in params:
                payload[key] = params[key]

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            # Groq sits behind Cloudflare; missing User-Agent triggers HTTP 1010.
            "User-Agent": "Groq/Python 0.9.0",
        }
        res = self._send_request(url, data, headers)
        return self._parse_openai_response(res)

    def _call_openrouter(self, texts, params):
        """
        Call the OpenRouter embeddings endpoint (OpenAI-compatible format).

        Args:
            texts (list[str]): Texts to embed.
            params (dict): Additional API parameters.

        Returns:
            list[list[float]]: Embedding vectors ordered by input index.
        """
        base_url = params.get("base_url") or "https://openrouter.ai/api/v1"
        url = base_url.rstrip("/") + "/embeddings"
        payload = {
            "model": self.model,
            "input": texts,
        }
        for key in ("dimensions", "encoding_format"):
            if key in params:
                payload[key] = params[key]

        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
            "HTTP-Referer": params.get("referer", "https://your-app.com"),
            "X-Title": params.get("title", "ThoughtFlow"),
        }
        res = self._send_request(url, data, headers)
        return self._parse_openai_response(res)

    def _call_ollama(self, texts, params):
        """
        Call a local Ollama embedding endpoint.

        Ollama's /api/embed endpoint accepts a list of texts and returns
        embeddings for each. No authentication required for local instances.

        Args:
            texts (list[str]): Texts to embed.
            params (dict): Additional parameters. Supports 'ollama_url' to
                override the default localhost address.

        Returns:
            list[list[float]]: Embedding vectors.
        """
        base_url = params.get("ollama_url", "http://localhost:11434")
        url = base_url.rstrip('/') + "/api/embed"
        payload = {
            "model": self.model,
            "input": texts,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        res = self._send_request(url, data, headers)

        # Ollama returns {"embeddings": [[...], [...]], ...}
        vectors = res.get("embeddings", [])
        self.last_meta = {
            "total_duration": res.get("total_duration"),
            "load_duration": res.get("load_duration"),
            "prompt_eval_count": res.get("prompt_eval_count"),
        }
        return vectors

    def _call_gemini(self, texts, params):
        """
        Call the Google Gemini embedding endpoint.

        Uses the batchEmbedContents method for efficient batch embedding.

        Args:
            texts (list[str]): Texts to embed.
            params (dict): Additional API parameters. Supports 'task_type'
                (e.g., 'RETRIEVAL_DOCUMENT', 'RETRIEVAL_QUERY').

        Returns:
            list[list[float]]: Embedding vectors.
        """
        # Google renamed the public embedding slug; keep the older doc name working.
        model = self.model
        if model == "text-embedding-004":
            model = "gemini-embedding-001"

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "{}:batchEmbedContents?key={}".format(model, self.api_key)
        )
        task_type = params.get("task_type", "RETRIEVAL_DOCUMENT")

        requests_list = []
        for t in texts:
            requests_list.append({
                "model": "models/" + model,
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
            })

        payload = {"requests": requests_list}
        data = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        res = self._send_request(url, data, headers)

        # Gemini returns {"embeddings": [{"values": [...]}, ...]}
        vectors = []
        for emb in res.get("embeddings", []):
            vectors.append(emb.get("values", []))
        return vectors

    # ------------------------------------------------------------------ #
    # Shared helpers
    # ------------------------------------------------------------------ #

    def _parse_openai_response(self, res):
        """
        Parse an OpenAI-format embedding response.

        OpenAI, Groq, and OpenRouter all return the same response shape:
        {"data": [{"embedding": [...], "index": 0}, ...], "usage": {...}}.
        Vectors are sorted by index to match input order.

        Args:
            res (dict): The raw JSON response from the provider.

        Returns:
            list[list[float]]: Embedding vectors ordered by input index.
        """
        if isinstance(res, dict) and "error" in res:
            self.last_error = str(res["error"])[:500]
            return []

        items = res.get("data", [])
        # Sort by index to guarantee input order
        items.sort(key=lambda x: x.get("index", 0))
        vectors = [item.get("embedding", []) for item in items]

        # Capture metadata
        usage = res.get("usage", {})
        self.last_meta = {
            "prompt_tokens": usage.get("prompt_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "model": res.get("model"),
        }
        return vectors

    def _send_request(self, url, data, headers):
        """
        Send an HTTP POST request and return the parsed JSON response.

        Mirrors the LLM class's _send_request method. Handles JSON parsing
        errors and HTTP errors gracefully.

        Args:
            url (str): The endpoint URL.
            data (bytes): The JSON-encoded request body.
            headers (dict): HTTP headers.

        Returns:
            dict: Parsed JSON response, or an error dict on failure.
        """
        try:
            req = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(req) as response:
                response_data = response.read().decode("utf-8")
                try:
                    parsed = json.loads(response_data)
                except json.JSONDecodeError:
                    self.last_error = "Non-JSON response"
                    return {
                        "error": "Non-JSON response",
                        "response_data": response_data,
                    }

                if isinstance(parsed, dict) and "error" in parsed:
                    self.last_error = str(parsed["error"])[:500]
                else:
                    self.last_error = None
                return parsed

        except urllib.error.HTTPError as e:
            error_msg = e.read().decode("utf-8")
            try:
                parsed = {"error": json.loads(error_msg)}
            except (json.JSONDecodeError, ValueError):
                parsed = {"error": error_msg or "Unknown HTTP error"}
            self.last_error = str(parsed["error"])[:500]
            return parsed
        except Exception as e:
            self.last_error = str(e)[:500]
            return {"error": str(e)}

    def __str__(self):
        """Return a concise string representation."""
        return "EMBED({}:{})".format(self.service, self.model)

    def __repr__(self):
        """Return a detailed string representation."""
        return "EMBED(service='{}', model='{}')".format(self.service, self.model)


class ReplayEMBED(EMBED):
    """
    An EMBED that serves recorded vectors instead of calling the network.

    Mirror of ReplayLLM for the embedding boundary. Construct via
    EMBED.replay(memory) or directly.
    """

    def __init__(self, memory, on_miss='raise', model_id=None):
        """
        Args:
            memory: MEMORY containing recorded 'embed' exchanges.
            on_miss: 'raise' to raise ReplayMissError on unrecorded requests,
                or a live EMBED instance to fall back to.
            model_id: 'service:model' to replay as. Optional when the memory
                contains recordings from exactly one embedding model.
        """
        from thoughtflow.llm import ReplayMissError  # shared exception
        self._miss_error = ReplayMissError

        exchanges = memory.get_exchanges(kind='embed')

        identities = {(e.get('service'), e.get('model')) for e in exchanges}
        if model_id is not None:
            parts = model_id.split(':')
            service, model = parts[0], ':'.join(parts[1:])
        elif len(identities) == 1:
            service, model = next(iter(identities))
        elif len(identities) == 0:
            service, model = 'replay', 'empty'
        else:
            raise ValueError(
                "Memory contains embed recordings from multiple models ({}). "
                "Pass model_id='service:model' to choose one.".format(
                    ", ".join(sorted("{}:{}".format(s, m) for s, m in identities))
                )
            )

        super().__init__(model_id="{}:{}".format(service, model), key='replay')
        self.on_miss = on_miss

        self._responses = {}
        for e in exchanges:
            if (e.get('service'), e.get('model')) != (service, model):
                continue
            # Last recording wins for identical embed requests (embeddings
            # for the same input are expected to be stable).
            self._responses[e['key']] = e.get('response', [])

    def call(self, text, params=None):
        """Serve recorded vectors for the given text(s)."""
        params = {**self.default_params, **(params or {})}
        self.last_params = dict(params)
        self.last_meta = {}

        single_input = isinstance(text, str)
        texts = [text] if single_input else list(text)

        key, _request = self._request_signature(texts, params)
        vectors = self._responses.get(key)

        if vectors is None:
            if self.on_miss == 'raise' or self.on_miss is None:
                raise self._miss_error(
                    "No recorded embedding for this request (key={}). "
                    "Re-record the session, or construct ReplayEMBED with "
                    "on_miss=<live EMBED> to fall back.".format(key)
                )
            return self.on_miss.call(text, params=params)

        if single_input and vectors:
            return vectors[0]
        return list(vectors)


__all__ = [
    "EMBED",
    "ReplayEMBED",
    "cosine_similarity",
    "cosine_retrieve",
]
