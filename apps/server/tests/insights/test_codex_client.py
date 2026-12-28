"""The Codex transport — a real subprocess, but a FAKE `codex`.

The fake records how it was called and prints a scripted event stream in the shape the
real CLI (0.180.0) was observed to emit, so the argv, the environment and the parsing are
all exercised without a network call or a subscription.
"""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from healthee.core.config import get_settings
from healthee.insights import client as llm_client
from healthee.insights import codex_client, credits
from healthee.insights import transport_health as th
from healthee.insights.codex_client import (
    CodexClient,
    CodexError,
    CodexSignInError,
    CodexUsageLimitError,
)
from healthee.insights.llm_types import LLMDeadlineExceeded

_MESSAGES = [
    {"role": "system", "content": "PERSONA"},
    {"role": "user", "content": "How is my HRV?"},
]
_TOOLS = [{"type": "function", "function": {"name": "get_metric", "parameters": {}}}]
_USAGE = {
    "input_tokens": 100,
    "cached_input_tokens": 40,
    "output_tokens": 20,
    "reasoning_output_tokens": 5,
}

_FAKE = """#!{python}
import json, os, pathlib, sys, time
args = sys.argv[1:]
read = lambda flag: pathlib.Path(args[args.index(flag) + 1]).read_text() if flag in args else None
config = [args[i + 1] for i, a in enumerate(args) if a == "-c"]
path = next(json.loads(c.split("=", 1)[1]) for c in config if c.startswith("model_instructions"))
pathlib.Path({seen!r}).write_text(json.dumps({{
    "args": args, "env": dict(os.environ), "stdin": sys.stdin.read(),
    "instructions": pathlib.Path(path).read_text(), "instructions_path": path,
    "schema": read("--output-schema"),
    "workdir": os.listdir(args[args.index("--cd") + 1]),
}}))
time.sleep({sleep})
sys.stderr.write({stderr!r})
print({stdout!r})
sys.exit({code})
"""


def _message(text: str) -> dict:
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text}}


def _events(*events: dict) -> str:
    return "\n".join(json.dumps(e) for e in events)


def _answer(text: str) -> str:
    notice = {"type": "item.completed", "item": {"type": "error", "message": "notice"}}
    return _events(notice, _message(text), {"type": "turn.completed", "usage": _USAGE})


class _Bed:
    def __init__(self, tmp_path: Path) -> None:
        self._tmp = tmp_path
        self._seen = tmp_path / "seen.json"

    def client(
        self, stdout: str, *, code: int = 0, stderr: str = "", sleep: float = 0
    ) -> CodexClient:
        script = self._tmp / "codex"
        script.write_text(
            _FAKE.format(
                python=sys.executable,
                seen=str(self._seen),
                stdout=stdout,
                stderr=stderr,
                code=code,
                sleep=sleep,
            )
        )
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        return CodexClient(binary=str(script))

    @property
    def seen(self) -> dict[str, Any]:
        return json.loads(self._seen.read_text())


@pytest.fixture
def bed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)  # never a developer's real .env
    monkeypatch.setenv("POSTGRES_PASSWORD", "database-secret")
    monkeypatch.setenv("ALLOW_ADMIN_DB_FALLBACK", "true")
    monkeypatch.setenv("LLM_PROVIDER", "codex")
    monkeypatch.setenv("SELF_HOST_UNLOCKED", "true")
    monkeypatch.setenv("DEFAULT_MODEL", "cheap-model")
    monkeypatch.setenv("COACH_MODEL", "strong-model")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "home"))
    get_settings.cache_clear()
    llm_client.get_client.cache_clear()
    credits.reset_cache()
    th.reset()
    yield _Bed(tmp_path)
    get_settings.cache_clear()
    llm_client.get_client.cache_clear()
    credits.reset_cache()
    th.reset()


# ── a completion ──────────────────────────────────────────────────────────────


def test_a_plain_completion_returns_the_text_and_the_counted_tokens(bed: _Bed) -> None:
    response = bed.client(_answer("Steady [note].")).complete(_MESSAGES)
    assert response.text == "Steady [note]."
    assert response.tool_calls is None
    assert response.usage is not None
    assert response.usage.prompt_tokens == 100
    assert response.usage.cached_prompt_tokens == 40
    assert response.usage.cost is None, "a subscription call has no price, and 0 would be a claim"
    assert th.snapshot().status == th.OK


def test_our_system_turn_is_the_instructions_and_the_rest_is_data(bed: _Bed) -> None:
    bed.client(_answer("ok")).complete(_MESSAGES)
    assert bed.seen["instructions"].startswith("PERSONA")
    assert "no working built-in tools" in bed.seen["instructions"]
    assert "PERSONA" not in bed.seen["stdin"]
    turns = json.loads(bed.seen["stdin"].split("\n\n", 1)[1])
    assert turns == [_MESSAGES[1]]


def test_health_context_never_reaches_argv_and_its_file_is_removed(bed: _Bed) -> None:
    bed.client(_answer("ok")).complete(_MESSAGES)
    assert not any("PERSONA" in a or "HRV" in a for a in bed.seen["args"])
    assert not Path(bed.seen["instructions_path"]).exists()


def test_the_model_and_effort_follow_the_caller(bed: _Bed) -> None:
    client = bed.client(_answer("ok"))
    client.complete(_MESSAGES)
    assert bed.seen["args"][bed.seen["args"].index("--model") + 1] == "cheap-model"
    assert "--effort" not in bed.seen["args"]
    client.complete(_MESSAGES, model="strong-model", reasoning=False)
    args = bed.seen["args"]
    assert args[args.index("--model") + 1] == "strong-model"
    assert args[args.index("--effort") + 1] == "low"


def test_a_json_surface_is_asked_for_one_json_object(bed: _Bed) -> None:
    bed.client(_answer("{}")).complete(_MESSAGES, response_format={"type": "json_object"})
    assert "exactly one JSON object" in bed.seen["instructions"]
    assert bed.seen["schema"] is None


# ── the coach's tools ─────────────────────────────────────────────────────────


def test_a_tool_round_returns_calls_the_coach_loop_can_run(bed: _Bed) -> None:
    call = {"name": "get_metric", "arguments": '{"metric":"hrv"}'}
    reply = json.dumps({"answer": "", "tool_calls": [call, call]})
    response = bed.client(_answer(reply)).complete(_MESSAGES, tools=_TOOLS)
    assert response.tool_calls is not None
    first, second = response.tool_calls
    assert (first.function.name, first.function.arguments) == ("get_metric", '{"metric":"hrv"}')
    assert first.id and first.id != second.id
    assert "get_metric" in bed.seen["instructions"]
    assert json.loads(bed.seen["schema"])["required"] == ["answer", "tool_calls"]


def test_a_tool_round_may_answer_instead(bed: _Bed) -> None:
    reply = json.dumps({"answer": "Steady.", "tool_calls": []})
    response = bed.client(_answer(reply)).complete(_MESSAGES, tools=_TOOLS)
    assert response.text == "Steady."
    assert response.tool_calls is None


@pytest.mark.parametrize("reply", ["prose", "[]", '{"answer": "x"}'])
def test_a_reply_that_breaks_the_schema_is_judged_as_an_answer(bed: _Bed, reply: str) -> None:
    response = bed.client(_answer(reply)).complete(_MESSAGES, tools=_TOOLS)
    assert response.text == reply
    assert response.tool_calls is None


# ── Codex must not be an agent here ───────────────────────────────────────────


def test_the_process_never_sees_this_servers_environment(bed: _Bed) -> None:
    bed.client(_answer("ok")).complete(_MESSAGES)
    assert "database-secret" not in json.dumps(bed.seen["env"])
    assert not [name for name in bed.seen["env"] if name.startswith("POSTGRES")]
    assert bed.seen["env"]["CODEX_HOME"].endswith("home")


def test_the_agent_features_are_switched_off_in_an_empty_directory(bed: _Bed) -> None:
    bed.client(_answer("ok")).complete(_MESSAGES)
    args = bed.seen["args"]
    disabled = {args[i + 1] for i, a in enumerate(args) if a == "--disable"}
    assert {"shell_tool", "unified_exec", "code_mode_host", "view_image", "apps"} <= disabled
    assert args[args.index("--sandbox") + 1] == "read-only"
    assert args[args.index("--web-search") + 1] == "disabled"
    assert "--ephemeral" in args
    assert bed.seen["workdir"] == []


@pytest.mark.parametrize("item", ["command_execution", "file_change", "web_search", "new_thing"])
def test_an_answer_that_used_a_codex_tool_is_refused(bed: _Bed, item: str) -> None:
    output = _events({"type": "item.started", "item": {"type": item}}, _message("done"))
    with pytest.raises(CodexError, match="must not have"):
        bed.client(output).complete(_MESSAGES)
    assert th.snapshot().consecutive_failures == 1


# ── failures ──────────────────────────────────────────────────────────────────


def _failed(message: str) -> str:
    return _events({"type": "turn.failed", "error": {"message": message}})


@pytest.mark.parametrize(
    ("stdout", "stderr", "expected", "kind"),
    [
        ("", "Error: Not logged in. Run `codex login`", CodexSignInError, th.AUTH),
        (_failed("Please log in again."), "", CodexSignInError, th.AUTH),
        (_failed("You've reached your usage limit."), "", CodexUsageLimitError, th.RATE_LIMIT),
        (_failed("The 'cheap-model' model is not supported"), "", CodexError, th.UNCLASSIFIED),
        ("", "error: unexpected argument", CodexError, th.UNCLASSIFIED),
    ],
)
def test_a_failure_is_diagnosed_without_quoting_the_provider(
    bed: _Bed, stdout: str, stderr: str, expected: type[Exception], kind: str
) -> None:
    with pytest.raises(CodexError) as caught:
        bed.client(stdout, stderr=stderr, code=1).complete(_MESSAGES)
    assert type(caught.value) is expected
    assert "cheap-model" not in str(caught.value), "the model id must not reach a log line"
    assert th.snapshot().last_error_kind == kind


def test_a_failed_turn_is_an_error_even_with_exit_code_zero(bed: _Bed) -> None:
    with pytest.raises(CodexError):
        bed.client(_message_then_failure()).complete(_MESSAGES)


def _message_then_failure() -> str:
    return _events(_message("half"), {"type": "turn.failed", "error": {"message": "lost"}})


def test_no_answer_is_an_error_not_an_empty_string(bed: _Bed) -> None:
    with pytest.raises(CodexError, match="without an answer"):
        bed.client(_events({"type": "turn.completed", "usage": _USAGE})).complete(_MESSAGES)


def test_the_wall_clock_deadline_kills_the_process(
    bed: _Bed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_DEADLINE_S", "0.5")
    get_settings.cache_clear()
    with pytest.raises(LLMDeadlineExceeded):
        bed.client(_answer("late"), sleep=30).complete(_MESSAGES)
    assert th.snapshot().last_error_kind == th.TIMEOUT


def test_a_missing_binary_says_to_rebuild(bed: _Bed) -> None:
    with pytest.raises(CodexError, match="not installed"):
        CodexClient(binary="/nonexistent/codex").complete(_MESSAGES)


# ── choosing it ───────────────────────────────────────────────────────────────


def test_the_provider_setting_picks_the_transport(
    bed: _Bed, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(llm_client.get_client(), codex_client.CodexClient)
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    get_settings.cache_clear()
    llm_client.get_client.cache_clear()
    assert isinstance(llm_client.get_client(), llm_client.OpenRouterClient)


def test_a_leftover_openrouter_key_is_not_polled(
    bed: _Bed, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-leftover")
    get_settings.cache_clear()

    def forbidden(*_a: Any, **_k: Any) -> None:
        raise AssertionError("asked OpenRouter for a balance this deployment does not use")

    monkeypatch.setattr(credits.httpx, "get", forbidden)
    assert credits.read_balance(force=True).status == credits.UNCONFIGURED
    assert get_settings().ai_configured
