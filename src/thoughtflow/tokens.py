"""
Rough token counts without a tokenizer, and a way to tighten them.

A real tokenizer is a heavy, model-specific dependency. These helpers divide
character counts by a ratio, and ``TokenCalibrator`` learns that ratio from the
usage numbers providers send back.

Nothing here changes how ``MEMORY`` budgets by default. Pass
``calibrator.counter(model)`` as ``token_counter=`` to use a learned ratio.
"""

from __future__ import annotations

import json
import math
import threading


def prompt_chars(messages, tools=None):
    """
    Count the characters a request would put in front of the model.

    Args:
        messages (str or list): Text, or message dicts (content may be a string
            or a list of parts; ``tool_calls`` are included) or strings.
        tools (list, optional): Tool declarations.

    Returns:
        int: Characters of text and serialized tool material. Images and other
        non-text parts are not counted.

    Example:
        >>> prompt_chars([{"role": "user", "content": "hello"}])
        5
    """
    if isinstance(messages, str):
        messages = [messages]

    total = 0
    for message in messages or []:
        if not isinstance(message, dict):
            total += len(str(message))
            continue
        content = message.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total += len(str(part.get("text") or ""))
                else:
                    total += len(str(part))
        if message.get("tool_calls"):
            total += len(json.dumps(message["tool_calls"], default=str))

    if tools:
        total += len(json.dumps(tools, default=str))
    return total


def estimate_tokens(messages, tools=None, ratio=4.0):
    """
    Estimate the token count of a string or a message list.

    Args:
        messages (str or list): See ``prompt_chars``.
        tools (list, optional): Tool declarations.
        ratio (float): Characters per token.

    Returns:
        int: The estimate, rounded up.

    Example:
        >>> estimate_tokens("abcdefgh")
        2
    """
    return int(math.ceil(prompt_chars(messages, tools) / float(ratio)))


class TokenCalibrator:
    """
    Learn characters-per-token for each model from observed usage.

    Each observation moves the model's ratio part of the way (``alpha``) toward
    what was just seen, within ``bounds`` so one odd request cannot skew it.

    Example:
        >>> calibrator = TokenCalibrator()
        >>> llm = LLM("openai:gpt-4o", key="sk-...", calibrator=calibrator)
        >>> llm.call(messages)
        >>> budgeted = memory.get_llm_msgs(
        ...     max_tokens=8000, token_counter=calibrator.counter("gpt-4o"))
    """

    def __init__(self, initial_ratio=3.5, alpha=0.3, bounds=(2.2, 5.5)):
        """
        Args:
            initial_ratio (float): Ratio used for a model not yet observed.
            alpha (float): Weight of the newest observation, from 0 to 1.
            bounds (tuple): Lowest and highest ratio an observation may claim.
        """
        self.initial_ratio = initial_ratio
        self.alpha = alpha
        self.bounds = bounds
        self._ratios = {}
        self._lock = threading.Lock()

    def observe(self, model, prompt_chars, prompt_tokens):
        """
        Fold one request's real token count into the model's ratio.

        Args:
            model (str): Model name.
            prompt_chars (int): Characters sent.
            prompt_tokens (int): Input tokens the provider reported.

        Observations without both numbers are ignored.
        """
        if not prompt_chars or not prompt_tokens or prompt_chars < 0 or prompt_tokens < 0:
            return
        low, high = self.bounds
        sample = min(max(prompt_chars / float(prompt_tokens), low), high)
        with self._lock:
            current = self._ratios.get(model, self.initial_ratio)
            self._ratios[model] = self.alpha * sample + (1 - self.alpha) * current

    def ratio_for(self, model):
        """Characters per token currently assumed for ``model``."""
        with self._lock:
            return self._ratios.get(model, self.initial_ratio)

    def counter(self, model):
        """
        Return ``fn(text) -> int`` for ``MEMORY.get_llm_msgs(token_counter=...)``.

        The ratio is read on every count, so the function keeps learning.
        """
        def count(text):
            """Estimate the tokens in one piece of text."""
            return max(1, estimate_tokens(str(text or ""), ratio=self.ratio_for(model)))

        return count
