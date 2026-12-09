"""Adapter for the existing 079 topic/intent classifier.

The existing classifier remains the authority. This module only maps its
already-produced intent label to one of the three v2 cognitive branches.
"""
from __future__ import annotations

INTENT_BRANCHES = {
    "calculate": "arithmetic_logic",
    "arithmetic": "arithmetic_logic",
    "math": "arithmetic_logic",
    "terminal_info": "code_execution",
    "command": "code_execution",
    "code": "code_execution",
    "python": "code_execution",
    "programming": "code_execution",
}


def route_primary(existing_intent: str) -> str:
    """Map an existing 079 intent label; never re-classify the user message."""
    return INTENT_BRANCHES.get(str(existing_intent).strip().lower(),
                               "vocabulary_conversations")
