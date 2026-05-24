"""
Claude Code SDK provider — runs agents through Claude Code using your
subscription auth rather than a raw Anthropic API key.

Set TALON_PROVIDER=claude-code in .env to activate.
Optional: set CLAUDE_CODE_MODEL=claude-sonnet-4-6 to pin a model.

Only the subagent role uses this provider. Orchestrator / refiner / reviewer
remain on LiteLLM because the Claude Code SDK wraps the model in an
interactive coding-assistant persona that prevents reliable JSON output.
"""

from __future__ import annotations

import os
import re

from claude_code_sdk import (
    AssistantMessage,
    ClaudeCodeOptions,
    ResultMessage,
    TextBlock,
    query,
)

from talon.providers.base import ProviderResponse, ToolResult

_SUBAGENT_TOOLS = ["Read", "Write", "Edit", "MultiEdit", "Bash", "Glob", "Grep", "LS"]

_SKIP = object()


def _patch_sdk_parser() -> None:
    """Make the SDK tolerant of unknown message types (e.g. rate_limit_event).

    client.py imports parse_message by name so we must patch the binding
    there, not on the message_parser module itself.
    """
    import claude_code_sdk._internal.client as _client
    from claude_code_sdk._errors import MessageParseError

    _original = _client.parse_message

    def _lenient(data: dict):  # type: ignore[misc]
        try:
            return _original(data)
        except MessageParseError:
            return _SKIP

    _client.parse_message = _lenient


_patch_sdk_parser()


def _extract_working_dir(messages: list[dict]) -> str | None:
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            m = re.search(r"Working directory:\s*(\S+)", content)
            if m:
                return m.group(1)
    return None


def _build_prompt(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str) and content.strip():
            parts.append(content)
    return "\n\n".join(parts)


class ClaudeCodeProvider:
    """
    Provider backed by the Claude Code SDK.

    Runs a full Claude Code session for the subagent role. The SDK handles the
    entire tool-use loop internally, so Talon's own dispatch loop exits after
    the first turn (we always return stop_reason="end_turn").
    """

    def __init__(self, role: str = "subagent") -> None:
        self._role = role

    async def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        max_tokens: int | None = None,
        response_format: dict | None = None,
    ) -> ProviderResponse:
        prompt = _build_prompt(messages)
        cwd = _extract_working_dir(messages)
        model = os.getenv("CLAUDE_CODE_MODEL") or None
        result = await self._session(prompt, system, cwd, model)
        return ProviderResponse(text=result, tool_calls=[], stop_reason="end_turn", raw=None)

    async def _session(
        self,
        prompt: str,
        system: str,
        cwd: str | None,
        model: str | None,
    ) -> str:
        """Full tool-use session — Claude Code handles the entire loop internally."""
        max_turns = int(os.getenv("AGENT_MAX_TURNS", "40"))
        opts = ClaudeCodeOptions(
            append_system_prompt=system,
            allowed_tools=_SUBAGENT_TOOLS,
            permission_mode="bypassPermissions",
            cwd=cwd,
            max_turns=max_turns,
            model=model,
        )
        return await self._collect(prompt, opts)

    @staticmethod
    async def _collect(prompt: str, opts: ClaudeCodeOptions) -> str:
        """Drain the SDK stream and return the final result text.

        ResultMessage.result (the session's final verdict) takes priority.
        AssistantMessage text is tracked across turns as a fallback.
        """
        result_text = ""
        last_assistant_text = ""
        async for message in query(prompt=prompt, options=opts):
            if message is _SKIP:
                continue
            if isinstance(message, ResultMessage):
                if not message.is_error:
                    result_text = message.result or ""
            elif isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        last_assistant_text = block.text
        return result_text or last_assistant_text

    def append_assistant(self, messages: list[dict], response: ProviderResponse) -> None:
        messages.append({"role": "assistant", "content": response.text or ""})

    def append_tool_results(self, messages: list[dict], results: list[ToolResult]) -> None:
        pass  # Claude Code handles tool dispatch internally; no-op here
