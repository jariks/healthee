"""A ChatGPT subscription as the LLM transport, through OpenAI's own ``codex`` CLI.

The alternative to OpenRouter for somebody running their own box: ``codex exec`` signed
in with ChatGPT, one short-lived process per completion. It is a TRANSPORT and nothing
more. It returns the same ``ChatResponse`` as ``client.OpenRouterClient``, so every
grounding, citation and safety gate in ``pipeline.py`` judges its answers unchanged.

The CLI is used, not the endpoint behind it: the CLI is the supported way to spend a
subscription from a script, and it owns the token refresh.

## Codex is an agent, and here it must not be one

Out of the box it can run shell commands and read files, in a container that holds the
database password. Three independent limits, because one flag is one regression away:

* every tool-bearing feature is switched off (:data:`_DISABLED_FEATURES`), in a
  read-only sandbox, in an empty directory;
* the process gets a minimal environment, never this server's own (no DB credentials);
* any event that is not a message or reasoning fails the completion
  (:data:`_SAFE_ITEMS`), so a future CLI that ignores a flag is refused, not trusted.

## Application tools

``codex exec`` cannot offer a caller's own function tools, so a round that has tools
describes them in the instructions and constrains the reply with an output schema: an
answer, or a list of calls. They come back as ``client_stream.ToolCall``, which is what
the coach loop already runs, so WHICH tools exist and what they may do is still decided
there.

## What differs from OpenRouter

* No live draft: the CLI reports whole messages, so ``on_text`` is never called and the
  coach's text appears at the end of the round.
* No temperature, and no cost: a subscription bills no dollars per call, and
  ``Usage.cost`` stays None ("not reported") rather than a made-up zero.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from healthee.core.config import get_settings
from healthee.core.logging import get_logger
from healthee.insights import transport_health
from healthee.insights.client import tier_of
from healthee.insights.client_stream import ToolCall, ToolCallFunction
from healthee.insights.llm_types import ChatResponse, LLMDeadlineExceeded, Usage

log = get_logger(__name__)

# Everything in the pinned CLI (infra/docker/Dockerfile.server) that hands the model a
# tool, outside content, or another agent. `codex features list` prints the full set;
# re-check it when the pinned version moves.
_DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "code_mode_host",
    "view_image",
    "image_generation",
    "apps",
    "plugins",
    "remote_plugin",
    "hooks",
    "goals",
    "memories",
    "multi_agent",
    "browser_use",
    "computer_use",
    "in_app_browser",
    "tool_suggest",
    "sleep_tool",
    "shell_snapshot",
    "workspace_dependencies",
    "model_catalog_lookup",
    "model_catalog_in_context",
)
# `error` items are the CLI's own notices (e.g. "Code Mode is unavailable", which is the
# point). A completion that really failed says so with `turn.failed`.
_SAFE_ITEMS = frozenset({"agent_message", "reasoning", "error"})

_USAGE_LIMIT_HINTS = ("usage limit", "out of credits")
_SIGN_IN_HINTS = (
    "not logged in",
    "log in again",
    "sign in again",
    "refresh token",
    "401 unauthorized",
)

_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

_TOOL_REPLY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["answer", "tool_calls"],
    "additionalProperties": False,
}

_TOOL_PROTOCOL = (
    "\n\n## Application functions\n"
    "The application can run the functions below for you. They are the only ones that "
    "exist. Reply with one JSON object holding `answer` and `tool_calls`. To call "
    "functions, list them in `tool_calls` (`arguments` is a JSON object encoded as a "
    "string) and leave `answer` empty; their results arrive in the next turn. To answer, "
    "put your complete reply, in exactly the format required above, in `answer` and leave "
    "`tool_calls` empty.\n\n"
)
# The CLI still SHOWS the model an `exec` tool after code mode is disabled; calling it only
# returns an error, and :data:`_SAFE_ITEMS` then refuses the whole answer. Saying so up
# front is what keeps an ordinary question from being lost to that.
_NO_BUILT_IN_TOOLS = (
    "\n\nYou have no working built-in tools here: no code execution, shell, files or web. "
    "Never call `exec`, `wait` or `request_user_input_async`; reply with text only."
)
_JSON_ONLY = "\n\nReply with exactly one JSON object and nothing else: no prose, no code fence."
_PROMPT = (
    "Below is the conversation so far as a JSON array of turns, oldest first. "
    "Write the next assistant turn.\n\n"
)


class CodexError(RuntimeError):
    """A completion the CLI did not deliver. Carries no provider text: it is free text we
    do not control, and a refused model id arrives in it verbatim (``client.tier_of``)."""


class CodexSignInError(CodexError):
    """Not signed in, or the sign-in was revoked. Only the operator can fix it."""


class CodexUsageLimitError(CodexError):
    """The subscription's usage window is spent. It reopens by itself."""


class CodexClient:
    """One ``codex exec`` per completion. Holds no state, so it is thread-safe."""

    def __init__(self, binary: str = "codex") -> None:
        self._binary = binary

    def complete(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        model: str | None = None,
        response_format: dict | None = None,
        reasoning: bool | None = None,
        on_text: Callable[[str], None] | None = None,  # noqa: ARG002 — module docstring
    ) -> ChatResponse:
        """One completion. Errors propagate, recorded, exactly as OpenRouter's do.

        ``reasoning=False`` asks for the lowest effort, the closest the CLI has to "do
        not think"; ``None`` leaves the model's own default.
        """
        settings = get_settings()
        model = model or settings.default_model
        effort = "low" if reasoning is False else None
        started = time.monotonic()
        try:
            output = self._run(
                _instructions(messages, tools, response_format),
                messages,
                model=model,
                effort=effort,
                with_tools=bool(tools),
            )
            text, usage = _read_events(output)
        except Exception as exc:  # recorded on the health surface, then re-raised untouched
            transport_health.record_failure(exc)
            raise
        transport_health.record_success()
        # The tier, never the id; counts and seconds, never content (see client.py).
        log.info(
            "llm completion (codex): tier=%s tools=%d in %.1fs "
            "(prompt=%d cached=%d completion=%d reasoning=%d)",
            tier_of(model),
            len(tools or []),
            time.monotonic() - started,
            usage.prompt_tokens if usage else -1,
            usage.cached_prompt_tokens if usage else -1,
            usage.completion_tokens if usage else -1,
            usage.reasoning_tokens if usage else -1,
        )
        if not tools:
            return ChatResponse(text=text, usage=usage)
        answer, calls = _split_tool_reply(text)
        return ChatResponse(text=answer, tool_calls=calls or None, usage=usage)

    def _run(
        self,
        instructions: str,
        messages: list[dict],
        *,
        model: str,
        effort: str | None,
        with_tools: bool,
    ) -> str:
        """Run the CLI in a private temp directory and return its JSONL events.

        The instructions carry the owner's context, so they go through a file that only
        this user can read and that is gone afterwards, never through ``argv``, which any
        process on the box can list.
        """
        settings = get_settings()
        with tempfile.TemporaryDirectory(prefix="healthee-codex-") as tmp:
            root = Path(tmp)
            workdir = root / "empty"
            workdir.mkdir()
            instructions_file = root / "instructions.md"
            instructions_file.write_text(instructions, encoding="utf-8")
            command = _command(self._binary, model, workdir, instructions_file)
            if effort:
                command += ["--effort", effort]
            if with_tools:
                schema_file = root / "schema.json"
                schema_file.write_text(json.dumps(_TOOL_REPLY_SCHEMA), encoding="utf-8")
                command += ["--output-schema", str(schema_file)]
            return _execute(
                [*command, "-"],
                stdin=_PROMPT + json.dumps(_turns(messages), ensure_ascii=False),
                env={"PATH": _PATH, "HOME": settings.codex_home, "CODEX_HOME": settings.codex_home},
                deadline_s=settings.llm_deadline_s,
            )


def _command(binary: str, model: str, workdir: Path, instructions_file: Path) -> list[str]:
    """The locked-down invocation. ``--strict-config`` turns a renamed key into an error."""
    command = [
        binary, "exec", "--json", "--ephemeral", "--strict-config",
        "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
        "--sandbox", "read-only", "--web-search", "disabled", "--no-subagents",
        "--cd", str(workdir), "--model", model,
        "-c", 'approval_policy="never"',
        "-c", f"model_instructions_file={json.dumps(str(instructions_file))}",
        "-c", "include_environment_context=false",
        "-c", "skills.bundled.enabled=false",
    ]  # fmt: skip
    for feature in _DISABLED_FEATURES:
        command += ["--disable", feature]
    return command


def _execute(command: list[str], *, stdin: str, env: dict[str, str], deadline_s: float) -> str:
    """Run to completion or to the wall-clock deadline, killing the whole process group."""
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,  # read to classify a failure, never logged
            env=env,
            text=True,
            encoding="utf-8",
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise CodexError(
            "the codex command is not installed in this image; rebuild it with LLM_PROVIDER=codex"
        ) from exc
    try:
        output, errors = process.communicate(stdin, timeout=deadline_s)
    except subprocess.TimeoutExpired as exc:
        raise LLMDeadlineExceeded(
            f"LLM completion exceeded its {deadline_s:.0f}s wall-clock deadline"
        ) from exc
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
    if process.returncode != 0:
        raise _failure(output, process.returncode, errors)
    return output


def _events(output: str) -> list[dict]:
    """The JSONL events, skipping any line that is not one."""
    events: list[dict] = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            log.warning("codex printed a line that is not JSON — ignored")
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def _read_events(output: str) -> tuple[str, Usage | None]:
    """The final message and its token counts, or an error if the turn was not clean."""
    text: str | None = None
    usage: Usage | None = None
    for event in _events(output):
        kind = event.get("type")
        if kind == "turn.failed":
            raise _failure(output, 0)
        if kind == "turn.completed":
            usage = _usage(event.get("usage"))
        item = event.get("item")
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        if item_type not in _SAFE_ITEMS:
            raise CodexError(f"codex used a tool it must not have ({item_type}); answer refused")
        if item_type == "agent_message" and kind == "item.completed":
            text = item.get("text") or ""
    if text is None:
        raise CodexError("codex finished without an answer")
    return text, usage


def _failure(output: str, returncode: int, errors: str = "") -> CodexError:
    """Name what went wrong from the CLI's words, without repeating them.

    ``errors`` is its stderr: a missing sign-in is reported there alone, before any event.
    """
    failed = [event for event in _events(output) if event.get("type") in ("error", "turn.failed")]
    said = f"{json.dumps(failed)} {errors}".lower()
    if any(hint in said for hint in _USAGE_LIMIT_HINTS):
        return CodexUsageLimitError("the ChatGPT plan's Codex usage limit is reached")
    if any(hint in said for hint in _SIGN_IN_HINTS):
        return CodexSignInError(
            "codex is not signed in; run `codex login --device-auth` in the api container"
        )
    return CodexError(f"codex could not complete the request (exit {returncode})")


def _usage(raw: Any) -> Usage | None:
    """The CLI's token counts, or None when it reported none."""
    if not isinstance(raw, dict):
        return None
    return Usage(
        prompt_tokens=raw.get("input_tokens") or 0,
        completion_tokens=raw.get("output_tokens") or 0,
        reasoning_tokens=raw.get("reasoning_output_tokens") or 0,
        cached_prompt_tokens=raw.get("cached_input_tokens") or 0,
    )


def _instructions(
    messages: list[dict], tools: list[dict] | None, response_format: dict | None
) -> str:
    """Our system turns, which REPLACE Codex's own, plus how to shape this reply."""
    system = "\n\n".join(str(m.get("content") or "") for m in messages if m["role"] == "system")
    system += _NO_BUILT_IN_TOOLS
    if tools:
        specs = [tool["function"] for tool in tools]
        return system + _TOOL_PROTOCOL + json.dumps(specs, ensure_ascii=False)
    if response_format and response_format.get("type") == "json_object":
        return system + _JSON_ONLY
    return system


def _turns(messages: list[dict]) -> list[dict]:
    """Every non-system turn, as data. JSON, so quoted text cannot pose as a new turn."""
    return [m for m in messages if m["role"] != "system"]


def _split_tool_reply(text: str) -> tuple[str, list[ToolCall]]:
    """The schema-constrained reply as ``(answer, calls)``.

    A reply that broke the schema is handed on as an answer: the pipeline's structure
    gate refuses it and asks again, which beats a second, private retry policy here.
    """
    try:
        reply = json.loads(text)
        answer, requested = reply["answer"], reply["tool_calls"]
        calls = [
            ToolCall(
                id=f"call_{uuid.uuid4().hex}",
                function=ToolCallFunction(name=call["name"], arguments=call["arguments"]),
            )
            for call in requested
        ]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        log.warning("codex reply broke the tool schema (%s) — judged as an answer", exc)
        return text, []
    return answer, calls
