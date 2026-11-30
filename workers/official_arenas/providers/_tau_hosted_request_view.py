"""Keep native Banking retrieval clocks in traces, not hosted agent prompts."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

_TIMED_TOOLS = frozenset(("KB_search", "KB_search_bm25", "KB_search_dense"))
_DISPLAY_CLOCK = re.compile(
    r"\n\n\[Timing: retrieval=\d+ms(?:, reranking=\d+ms)?, total=\d+ms\]\Z"
)


def model_messages(messages: Iterable[Any]) -> list[Any]:
    """Remove just the native clock on an assistant's successful KB result.

    Match the result by its declared tool call ID and name within the
    conversation. Preserve the original objects for the evaluator and
    native trace. Do not clean user text, failed tool output, or other tools.
    """
    calls: dict[str, str | None] = {}
    view = []
    for message in messages:
        role = getattr(message, "role", None)
        if role == "assistant":
            for call in getattr(message, "tool_calls", None) or ():
                ident = getattr(call, "id", None)
                if isinstance(ident, str) and ident:
                    # Reused IDs are ambiguous even if the names agree.
                    calls[ident] = getattr(call, "name", None) if ident not in calls else None
        elif (
            role == "tool"
            and getattr(message, "requestor", None) == "assistant"
            and getattr(message, "error", True) is False
            and calls.get(getattr(message, "id", None)) in _TIMED_TOOLS
        ):
            text = getattr(message, "content", None)
            if isinstance(text, str):
                changed = _DISPLAY_CLOCK.sub("", text, count=1)
                if changed != text:
                    message = message.model_copy(update={"content": changed})
        view.append(message)
    return view
