"""
Opt-in retries, deadlines, and rejected-parameter recovery for ``LLM``.

Nothing here runs unless the caller asked for it with ``retry=``,
``deadline_s=``, ``stall_s=``, or ``on_rejected_param=``. A plain ``LLM``
sends one request through ``urllib`` or ``http.client`` and reports what came
back.

``llm.py`` decides when to use these pieces; each one is small and works on
plain dicts and callables.
"""

from __future__ import annotations

import io
import re
import time
import urllib.error

from thoughtflow.llm_chat import (
    ChatError,
    expiry_error,
    open_chat_request,
    shutdown_connection,
)

# Every key ``retry={...}`` accepts, with the value used when it is left out.
RETRY_DEFAULTS = {
    "max": 0,
    "rate_limit_max": None,
    "backoff_s": 1.0,
    "max_backoff_s": 30.0,
    "honor_retry_after": True,
    "on_timeout": False,
}

# Parts of a request that are never removed to satisfy a provider complaint.
PROTECTED_PARAMS = frozenset({"model", "messages", "tools", "stream"})


def parse_retry(value):
    """
    Turn the ``retry=`` option into a complete policy dict.

    Args:
        value (None, int, or dict): None for no retries, a number of retries,
            or a dict using the keys of ``RETRY_DEFAULTS``. ``rate_limit_max``
            defaults to ``max``.

    Returns:
        dict or None: The policy, or None when retries are off.

    Raises:
        ValueError: Unknown key, or a count that is not a non-negative integer.

    Example:
        >>> parse_retry(2)["rate_limit_max"]
        2
    """
    if value is None:
        return None
    policy = dict(RETRY_DEFAULTS)
    if isinstance(value, dict):
        unknown = sorted(set(value) - set(RETRY_DEFAULTS))
        if unknown:
            raise ValueError("Unknown retry keys: {}.".format(", ".join(unknown)))
        policy.update(value)
    else:
        policy["max"] = value
    if policy["rate_limit_max"] is None:
        policy["rate_limit_max"] = policy["max"]

    for name in ("max", "rate_limit_max"):
        count = policy[name]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("retry {!r} must be a non-negative integer".format(name))
    return policy


def check_seconds(name, value):
    """
    Validate an optional duration option.

    Args:
        name (str): Option name, used in the error.
        value (float or None): Seconds, or None when the option is off.

    Returns:
        float or None: ``value`` unchanged.

    Raises:
        ValueError: When the value is not a positive number.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError("{} must be a positive number of seconds".format(name))
    return value


def with_retries(policy, attempt, cancel=None, deadline=None):
    """
    Run ``attempt`` until it succeeds or the policy gives up.

    Args:
        policy (dict or None): From ``parse_retry``. None runs ``attempt`` once.
        attempt (callable): Zero-argument function that returns a result or
            raises ``ChatError``.
        cancel (threading.Event, optional): Ends a backoff wait early.
        deadline (float, optional): ``time.monotonic`` value that no wait may
            pass.

    Returns:
        object: Whatever ``attempt`` returned.

    Raises:
        ChatError: The last failure, or one with status ``"aborted"`` when
            ``cancel`` was set during a wait.
    """
    if policy is None:
        return attempt()

    # Rate limits are counted apart, because waiting usually cures them
    used = {"rate_limit": 0, "other": 0}
    limits = {"rate_limit": policy["rate_limit_max"], "other": policy["max"]}
    while True:
        try:
            return attempt()
        except ChatError as exc:
            if not exc.retryable:
                raise
            if exc.kind == "timeout" and not policy["on_timeout"]:
                raise
            bucket = "rate_limit" if exc.kind == "rate_limit" else "other"
            if used[bucket] >= limits[bucket]:
                raise

            retries_so_far = used["rate_limit"] + used["other"]
            delay = min(policy["backoff_s"] * 2 ** retries_so_far, policy["max_backoff_s"])
            if policy["honor_retry_after"] and exc.retry_after:
                delay = max(delay, exc.retry_after)
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise

            used[bucket] += 1
            if cancel is None:
                time.sleep(delay)
            elif cancel.wait(delay):
                raise ChatError("aborted", status="aborted")


def find_rejected_param(exc, wire):
    """
    Name the caller-set parameter that a bad-request error complains about.

    Args:
        exc (ChatError): The failure.
        wire (dict): Wire parameters of the request.

    Returns:
        str or None: A key of ``wire`` named in the error body, if any.

    Example:
        >>> error = ChatError("x", status=400, body="'top_k' is not supported")
        >>> find_rejected_param(error, {"top_k": 5, "temperature": 1})
        'top_k'
    """
    if exc.kind != "bad_request":
        return None
    text = exc.body or str(exc)
    for name in wire:
        # Private keys steer ThoughtFlow itself and are never sent
        if name in PROTECTED_PARAMS or name.startswith("_"):
            continue
        # Whole words only, so "n" or "stop" do not match inside other names
        pattern = r"(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])".format(re.escape(name))
        if re.search(pattern, text):
            return name
    return None


class WatchedResponse:
    """
    A response opened through ``open_chat_request``, read like ``urlopen``'s.

    ``call()`` normally uses ``urllib``, which exposes no socket to shut down.
    When a deadline or stall limit is set it reads through this instead.
    """

    def __init__(self, connection, response, finished, watch):
        """Hold the live connection and the watch dict that limits it."""
        self._connection = connection
        self._response = response
        self._finished = finished
        self._watch = watch

    def read(self, size=-1):
        """
        Read the whole body, or with ``size`` whatever has arrived up to it.

        Raises:
            ChatError: The deadline passed, the stream stalled, or the network
                failed.
        """
        # Only the time spent waiting on the server counts as a stall
        self._watch["last"] = time.monotonic()
        try:
            if size is None or size < 0:
                data = self._response.read()
            else:
                data = self._response.read1(size)
        except Exception as exc:
            raise expiry_error(self._watch) or ChatError(
                "Network error: {}".format(exc), retryable=True, kind="network")
        finally:
            self._watch["last"] = None
        # A socket shut by the watcher can look like a normal end of body
        if self._watch["reason"]:
            raise expiry_error(self._watch)
        return data

    def close(self):
        """Stop the watcher and drop the connection."""
        self._finished.set()
        shutdown_connection(self._connection)

    def __enter__(self):
        """Support ``with`` like a ``urlopen`` response."""
        return self

    def __exit__(self, exc_type, exc, tb):
        """Close on the way out; never swallow errors."""
        self.close()
        return False


def open_watched(request, timeout, watch):
    """
    Send a ``urllib.request.Request`` under a deadline or stall watch.

    Environment proxy settings are not honored here, as with ``chat()``.

    Args:
        request (urllib.request.Request): The prepared POST.
        timeout (float or None): Socket timeout before the deadline is applied.
        watch (dict): From ``new_watch``.

    Returns:
        WatchedResponse: Readable response.

    Raises:
        urllib.error.HTTPError: HTTP failure, shaped as ``urlopen`` raises it.
        ChatError: Network failure or expiry.
    """
    try:
        connection, response, finished = open_chat_request(
            request.full_url, dict(request.header_items()), request.data,
            timeout, None, watch)
    except ChatError as exc:
        if not isinstance(exc.status, int):
            raise
        headers = {}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(exc.retry_after)
        raise urllib.error.HTTPError(
            request.full_url, exc.status, str(exc), headers, io.BytesIO(exc.body.encode("utf-8")))
    return WatchedResponse(connection, response, finished, watch)
