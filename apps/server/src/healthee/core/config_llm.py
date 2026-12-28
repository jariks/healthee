"""The AI layer's settings — a base class of `core.config.Settings`, never used alone.

Split out when a second transport pushed `core/config.py` past the 400-line gate.
Inherited rather than nested so every field keeps its flat env name, and each is still
declared exactly once. The combinations that are refused live in `core.config_guards`.
"""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings


class LlmSettings(BaseSettings):
    """How this deployment reaches a language model, and what bounds each call."""

    # ── Which transport answers (insights/client.get_client) ───────────────
    #   "openrouter": pay per use with `openrouter_api_key` (the default).
    #   "codex": the operator's own ChatGPT subscription, through OpenAI's `codex` CLI
    #     (insights/codex_client). Explicit rather than inferred from a sign-in being
    #     present, so where an owner's data is sent is always something written down.
    llm_provider: Literal["openrouter", "codex"] = "openrouter"
    # Where `codex` keeps its sign-in. A volume in prod, shared by the api and the
    # scheduler: the CLI rotates its refresh token, so two copies log each other out.
    codex_home: str = "/var/lib/healthee/codex"

    # ── OpenRouter (optional — grounded LLM insights) ──────────────────────
    openrouter_api_key: str = ""
    # LLM model ids — kept in env (DEFAULT_MODEL / COACH_MODEL), NOT hardcoded, so the
    # source never reveals which models we run. Blank here (nothing leaked to git);
    # real values live in the deploy env / a local .env. default_model = the cheap
    # high-volume tier; coach_model = the stronger tier for the interactive coach.
    # Blank is legal ONLY while the key above is blank too — `_require_model_ids_when_
    # ai_key_is_set` below refuses the half-configured state, which is a dead AI layer
    # behind a green /healthz.
    default_model: str = ""
    coach_model: str = ""
    # Where the coach spends THINKING (decode-time output, measured 2.7–3.7k tokens per
    # question; two of three rounds only pick a tool): "on" every round (as shipped),
    # "off" none, "answer_only" = off while tools are in play, on for the answer.
    # `insights/coach_loop.reasoning_for_round` applies it; lowercase, or boot refuses.
    coach_reasoning: Literal["on", "off", "answer_only"] = "on"
    # How long ONE LLM HTTP call may take before it is abandoned, and how many times
    # the SDK may retry it. Both are explicit because the SDK's defaults are
    # catastrophic here: `openai` defaults to a 600 s read timeout with 2 retries, so
    # a single stuck call can hang for 3 × 600 s = 30 MINUTES. Since 6.4c the
    # scheduler is a single-threaded tick loop iterating `active_users()`, so that one
    # call blocks EVERY later owner's chain for half an hour — silently, because the
    # tick that would have run them is simply still waiting.
    #
    # 60 s: ~10× a Flash-class call's expected worst case (PRICING.md section 3.1) —
    # generous enough that a slow-but-fine call still returns, short enough that a hang is a hang.
    # 1 retry: retries MULTIPLY the timeout, which is what turns a bad call into an
    # outage — the SDK's 2 keep the worst case at 3 × 60 s = 3 min, one keeps it at
    # 2 min while preserving recovery from a transient 429/5xx. The scheduler's own
    # `_ATTEMPT_BUDGET` and tomorrow's tick are the outer retries.
    llm_timeout_s: float = 60.0

    # The WALL-CLOCK cap on ONE completion, streamed or not — a different failure mode
    # than the read timeout above, which only fires when the socket goes silent.
    # OpenRouter's keepalive bytes during a long generation mean it often never is:
    # measured, one coach question ran 594 s across 3 calls under the 60 s "cap" above.
    llm_deadline_s: float = 120.0

    # ── How long one grounded run may spend GATHERING before it must answer ──
    #
    # ⛔ The bound that was missing. `insights/coach.py` allows 20 tool rounds and
    # nothing bounded how long they take, so a slow model turned a generous ceiling
    # into a run longer than any caller waits. Production, 2026-09-10: ~103 s a
    # round meant a worst case over half an hour against the app's own 360 s, and
    # ZERO coach requests had ever completed — the server answered a closed socket
    # every time.
    #
    # The number is arithmetic, not a round figure. The app waits 360 s
    # (`core/env.dart`'s `coachTimeout`). After gathering stops, the run still has
    # to ANSWER, and that is up to `validation_retries() + 1` more model calls —
    # two, at the same ~100 s a round was measured taking. 360 − 200 = 160, so 150
    # leaves the answer inside the caller's wait with a little room.
    #
    # ⚠ It is a safety net and not a fix. At ~100 s a round it buys ONE gathering
    # round, which is thin for a question like "design me a training programme".
    # The real lever is the ~30,000 tokens re-sent every round — 74% of it the
    # evidence block — and that is measured work, not a constant to nudge.
    gathering_deadline_s: float = 150.0
    llm_max_retries: int = 1
    # Dollars remaining on the OpenRouter account below which the scheduler's watcher
    # warns (`jobs.llm_watch`, read through `insights.credits.balance_state`). It is a
    # WARNING line, never a refusal — nothing in the app declines to spend because of
    # it, because a health companion going quiet on its own is the failure mode this
    # product exists to avoid.
    #
    # 20 is roughly a fortnight of the measured spend at one owner (PRICING.md §3.1's
    # box: ~$22 on the day the eval harness and production shared a key). Set it to a
    # multiple of YOUR daily spend, not of the balance: the number that matters is how
    # many days of warning it buys. 0 disables the warning and leaves only the
    # `exhausted` alert, which is the one that fires when it is already too late.
    llm_low_balance_usd: float = 20.0
    # How many NUDGED REWRITES one generated answer gets before the honest fallback ships
    # (`insights.pipeline.validation_retries`). It was hardcoded to 1, chosen when a retry
    # cost real money on the tier we ran then; on a flash tier three attempts cost a
    # fraction of one attempt on the tier above, and the failures a retry fixes are
    # citation/format wording, which is what a nudge naming the exact issue repairs.
    #
    # Deliberately ONE number rather than a per-model table. A price-scaled budget would
    # need model ids in git to key on, and `insights/client` keeps them out of git on
    # purpose (they resolve from DEFAULT_MODEL / COACH_MODEL); a table that must be edited
    # every time the env changes is a second, staler statement of which model we run. An
    # operator who switches to an expensive tier turns this down; that is honest and it is
    # one line.
    #
    # 0 is legal and means "one attempt, then the fallback". It cannot weaken the floor:
    # unvalidated text never ships at any value.
    llm_validation_retries: int = 2
    # COACH-TIER provider routing (enforced in `insights/client`; the default tier is a
    # different model most of these providers do not host, so a blanket rule would take
    # the nightly chain down). Fallbacks stay ON — a preference, never a restriction.
    #   llm_provider_order: comma-separated provider tags from
    #     `/api/v1/models/{id}/endpoints` (`baidu/fp8`, `fireworks`), walked in order.
    #   llm_provider_sort: what OpenRouter sorts by when no order is given —
    #     "throughput" | "latency" | "price" | "" (its default, PRICE-weighted).
    # Measured 2026-09-19: our coach model has 21 providers at 10–164 tok/s, the two
    # cheapest are the two slowest, and price-weighted routing put 6 of 65 questions
    # under 15 tok/s (the 594 s worst case). Throughput-first is the shipped default;
    # an order, when set, wins over the sort.
    llm_provider_order: str = ""
    llm_provider_sort: Literal["throughput", "latency", "price", ""] = "throughput"

    @property
    def ai_configured(self) -> bool:
        """Whether this deployment runs the AI layer at all. Off is a valid choice."""
        return self.llm_provider == "codex" or bool(self.openrouter_api_key.strip())
