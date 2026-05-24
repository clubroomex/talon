"""
Provider factory.

  get_provider(role)  →  provider configured for that role.

Set TALON_PROVIDER=claude-code in .env to route code-writing sub-agents
through the Claude Code SDK (uses your subscription auth).

Roles that produce structured JSON (orchestrator, refiner, reviewer) still
use LiteLLM because the Claude Code SDK wraps the model in an interactive
coding-assistant persona that resists pure JSON output. These roles are
cheap (small, fast models) so the API cost is minimal.
"""

from __future__ import annotations

import os

from talon.providers.base import BaseProvider

# Only the subagent role is delegated to Claude Code SDK when TALON_PROVIDER=claude-code.
# Orchestrator / refiner / reviewer stay on LiteLLM for reliable JSON output.
_CC_ROLES = {"subagent"}


def get_provider(role: str = "subagent") -> BaseProvider:
    if os.getenv("TALON_PROVIDER", "").lower() == "claude-code" and role in _CC_ROLES:
        from talon.providers.claude_code_p import ClaudeCodeProvider

        return ClaudeCodeProvider(role=role)

    from talon.config import resolve_model
    from talon.providers.litellm_p import LiteLLMProvider

    return LiteLLMProvider(model=resolve_model(role))
