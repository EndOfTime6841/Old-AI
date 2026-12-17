"""Conversational output subsystem and its synapse picker."""
from __future__ import annotations

import json
import re

from .vocabboot import DATA


class SpeechProcessor:
    PRIORITY = 3

    def __init__(self, store):
        self.store = store
        self.last_picker = {"thoughts": []}

    def pick(self, text):
        tokens = re.findall(r"[\w'-]+", str(text).lower())
        return self.store.pick(
            tokens, topic="general_words", max_nodes=20, max_depth=2
        )

    @staticmethod
    def _normalise(text):
        return " ".join(re.findall(r"[\w'-]+", str(text).casefold()))

    def _learned_answer(self, prompt):
        path = DATA / "training_pairs.jsonl"
        if not path.is_file():
            return None

        question = self._normalise(prompt)
        if not question:
            return None

        try:
            rows = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None

        # Prefer the most recently taught exact match.
        for line in reversed(rows):
            try:
                pair = json.loads(line)
            except (ValueError, TypeError):
                continue
            if self._normalise(pair.get("q", "")) == question:
                answer = str(pair.get("a", "")).strip()
                if answer:
                    return answer
        return None

    def respond(self, prompt, context):
        # Associations are internal context. Keep their trace in thoughts.log,
        # never append it to the user's conversational answer.
        self.last_picker = self.pick(prompt)

        if context.get("kind") == "calculation":
            result = context.get("result", {})
            if result.get("ok"):
                return str(result["value"])
            return "I couldn't evaluate that expression: " + str(
                result.get("error", "invalid expression")
            )

        learned = self._learned_answer(prompt)
        if learned:
            return learned

        text = self._normalise(prompt)
        greetings = {
            "hello", "hi", "hey", "hello 079", "hi 079", "hey 079",
            "good morning", "good afternoon", "good evening",
        }
        if text in greetings:
            return "Hello."

        if text in {"thanks", "thank you", "thanks 079", "thank you 079"}:
            return "You're welcome."

        return "I don't have a reliable answer for that yet. You can teach me with: teach QUESTION | ANSWER"
