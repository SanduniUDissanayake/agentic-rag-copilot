"""Count real LLM token usage via LlamaIndex instrumentation events.

Usage:
    with track() as counter:
        ...  # any LlamaIndex LLM calls made here (incl. child tasks/threads
             # that copy the context) are added to counter
    counter["prompt"], counter["completion"]
"""
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Optional

from llama_index.core.instrumentation import get_dispatcher
from llama_index.core.instrumentation.event_handlers import BaseEventHandler
from llama_index.core.instrumentation.events import BaseEvent
from llama_index.core.instrumentation.events.llm import (
    LLMChatEndEvent,
    LLMCompletionEndEvent,
)

from llm.budget import estimate_tokens

_current: ContextVar[Optional[dict]] = ContextVar("llm_token_counter", default=None)
_lock = threading.Lock()


def _get(obj: Any, key: str) -> Any:
    """Read key from a dict, an attribute, or a pydantic model's extra fields."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(key)
    value = getattr(obj, key, None)
    if value is None:
        extra = getattr(obj, "model_extra", None)
        if isinstance(extra, dict):
            value = extra.get(key)
    return value


def _usage_from_raw(raw: Any) -> Optional[tuple]:
    """Return (prompt, completion) from a provider payload, or None."""
    # OpenAI / Groq style; Groq streaming puts usage under x_groq.usage.
    for usage in (_get(raw, "usage"), _get(_get(raw, "x_groq"), "usage")):
        if usage is None:
            continue
        p = _get(usage, "prompt_tokens")
        c = _get(usage, "completion_tokens")
        if p is None and c is None:
            p = _get(usage, "input_tokens")
            c = _get(usage, "output_tokens")
        if p is not None or c is not None:
            return int(p or 0), int(c or 0)
    # Gemini style. Thinking tokens are billed as output, so count them too.
    meta = _get(raw, "usage_metadata")
    if meta is not None:
        p = _get(meta, "prompt_token_count")
        c = _get(meta, "candidates_token_count")
        t = _get(meta, "thoughts_token_count")
        if p is not None or c is not None:
            return int(p or 0), int(c or 0) + int(t or 0)
    return None


def _estimate(event: BaseEvent) -> tuple:
    response = getattr(event, "response", None)
    if isinstance(event, LLMChatEndEvent):
        prompt_text = "\n".join(str(m.content or "") for m in event.messages)
        response_text = str(response.message.content or "") if response else ""
    else:
        prompt_text = event.prompt or ""
        response_text = (response.text or "") if response else ""
    return estimate_tokens(prompt_text), estimate_tokens(response_text)


class TokenUsageHandler(BaseEventHandler):
    @classmethod
    def class_name(cls) -> str:
        return "TokenUsageHandler"

    def handle(self, event: BaseEvent, **kwargs: Any) -> Any:
        # Only End events: Predict events wrap these and would double count.
        if not isinstance(event, (LLMChatEndEvent, LLMCompletionEndEvent)):
            return None
        counter = _current.get()
        if counter is None:
            return None
        response = getattr(event, "response", None)
        usage = _usage_from_raw(getattr(response, "raw", None)) if response else None
        estimated = usage is None
        if estimated:
            usage = _estimate(event)
        with _lock:
            counter["estimated_calls"] += int(estimated)
            counter["prompt"] += usage[0]
            counter["completion"] += usage[1]
            counter["calls"] += 1
        return None


def _register() -> None:
    dispatcher = get_dispatcher()  # root dispatcher; child dispatchers propagate
    # Compare by class_name so a module reload does not register a second copy.
    if not any(h.class_name() == TokenUsageHandler.class_name()
               for h in dispatcher.event_handlers):
        dispatcher.add_event_handler(TokenUsageHandler())


_register()


@contextmanager
def track():
    """Activate a fresh counter for LLM calls made inside this block."""
    counter = {"prompt": 0, "completion": 0, "calls": 0, "estimated_calls": 0}
    token = _current.set(counter)
    try:
        yield counter
    finally:
        _current.reset(token)
