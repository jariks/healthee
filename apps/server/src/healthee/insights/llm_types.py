"""What an LLM transport takes and returns — shared by every transport.

Split out of ``client.py`` when a second transport (``codex_client``) needed the same
shapes: two definitions of "one assistant turn" is how two transports start to disagree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class LLMDeadlineExceeded(TimeoutError):  # noqa: N818 — named to match `transport_health`'s lookup
    """One completion ran past `Settings.llm_deadline_s` of WALL-CLOCK time.

    A `TimeoutError`, the family `openai.APITimeoutError` is diagnosed as too — every
    handler here catches broad `Exception` at its supervised boundary (`jobs/chain.py`,
    `api/routers/coach.py`) rather than the SDK's own class, so nothing had to change
    there; `transport_health.classify` names it by class name for the same reason.
    Raised by `client_stream.accumulate`/`watchdog_accumulate` as an injected
    `deadline_exc`, not imported, so that module never has to import this one back.
    """


@dataclass(frozen=True)
class Usage:
    """Provider-COUNTED tokens for one completion — the measured number, not an estimate.

    ``reasoning_tokens`` is carried separately because it is the field that made a live
    bug unreadable: a reasoning model spends its thinking out of the same ``max_tokens``
    budget as its visible answer, so 892 of 1068 completion tokens were invisible and the
    coach's answers stopped mid-citation (VERIFICATION_2026_08_01 §6). That was diagnosed
    by instrumenting this call by hand; keeping the number costs nothing and makes the
    diagnosis repeatable — including by the grounding eval harness, which reads it
    through an injected client to report what an answer actually cost.

    ``cached_prompt_tokens`` is the same kind of field for the other half of the bill.
    The coach's system turn — persona, the owner's context and the evidence block — is
    built ONCE per request and re-sent unchanged on every round, ~40,000 tokens of it.
    Whether the provider serves that from its cache is the difference between a round
    that re-reads the corpus and one that does not, and it decides which lever makes
    the coach faster. Nothing recorded it, so "is the prompt the problem?" could only
    be answered by guessing.

    ``cost`` is OpenRouter's own BILLED dollar figure for this completion — not the
    published-rate estimate `tests/grounding_eval/report.py` computes from token counts,
    which is wrong whenever a provider's actual price differs from the rate table (or
    the table is stale). Requesting it costs nothing extra; ``None`` means the provider
    didn't report one, same "unknown, not zero" rule as every other field here.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_prompt_tokens: int = 0
    cost: float | None = None


@dataclass(frozen=True)
class ChatResponse:
    """A single assistant turn: its text plus any tool calls it requested.

    ``tool_calls`` is a list of ``client_stream.ToolCall`` (or None) — reassembled from
    the streamed deltas, but carrying the same ``.id`` / ``.function.name`` /
    ``.function.arguments`` shape the coach tool-loop (WP5b) always read off a
    non-streamed response, so nothing downstream of this type changed. Insight
    surfaces use only ``text``.

    ``usage`` is None when the provider (or a test stub) reported none — "we don't know"
    and "zero tokens" are different states and stay distinguishable.
    """

    text: str
    tool_calls: list[Any] | None = None
    usage: Usage | None = None


class LLMClient(Protocol):
    """The one method the choke point needs. A stub implements this in tests."""

    def complete(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        response_format: dict | None = None,
    ) -> ChatResponse: ...
