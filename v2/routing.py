"""Adapter for the existing 079 topic/intent classifier.

The existing classifier remains the authority. This module only maps its
already-produced intent label and topic path into the v2 branch tree.
"""
from __future__ import annotations

import re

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


def route_primary(existing_intent: str, topic_path: str | None = None) -> str:
    """Map existing classifier output; do not classify the message again."""
    root = INTENT_BRANCHES.get(str(existing_intent).strip().lower(),
                               "vocabulary_conversations")
    if not topic_path:
        return root
    parts = [
        re.sub(r"[^a-z0-9_-]+", "_", part.lower()).strip("_")
        for part in str(topic_path).strip("/").split("/")
    ]
    suffix = "/".join(part for part in parts if part)
    return root + ("/" + suffix if suffix else "")
