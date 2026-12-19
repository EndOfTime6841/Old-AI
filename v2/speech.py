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
        self._training_cache = None
        self._training_signature = None
        self._knowledge_cache = None
        self._knowledge_signature = None

    def pick(self, text):
        tokens = re.findall(r"[\w'-]+", str(text).lower())
        return self.store.pick(
            tokens, topic="general_words", max_nodes=20, max_depth=2
        )

    @staticmethod
    def _normalise(text):
        return " ".join(re.findall(r"[\w'-]+", str(text).casefold()))

    def _jsonl_rows(self, path, cache_name, signature_name):
        try:
            signature = (path.stat().st_mtime_ns, path.stat().st_size)
        except OSError:
            return []
        if getattr(self, signature_name) == signature:
            return getattr(self, cache_name) or []
        rows = []
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    try:
                        item = json.loads(line)
                        if isinstance(item, dict):
                            rows.append(item)
                    except (ValueError, TypeError):
                        continue
        except OSError:
            rows = []
        # Keep the on-disk archive complete while bounding the in-memory retrieval cache.
        rows = rows[-5000:]
        setattr(self, cache_name, rows)
        setattr(self, signature_name, signature)
        return rows

    def _learned_answer(self, prompt):
        question = self._normalise(prompt)
        if not question:
            return None
        rows = self._jsonl_rows(DATA / "training_pairs.jsonl",
                                "_training_cache", "_training_signature")
        for pair in reversed(rows):
            if self._normalise(pair.get("q", "")) == question:
                answer = str(pair.get("a", "")).strip()
                if answer:
                    return answer
        return None

    def _knowledge_answer(self, prompt):
        query = set(self._normalise(prompt).split())
        ignored = {"what", "who", "why", "how", "where", "when", "which",
                   "does", "did", "is", "are", "was", "were", "the", "a",
                   "an", "of", "to", "in", "on", "for", "and", "or", "do",
                   "can", "could", "would", "should", "please", "tell", "me",
                   "about", "explain", "define"}
        query -= ignored
        if not query:
            return None
        rows = self._jsonl_rows(DATA / "knowledge.jsonl",
                                "_knowledge_cache", "_knowledge_signature")
        ranked = []
        for row in rows:
            sentence = str(row.get("text", "")).strip()
            if not sentence:
                continue
            terms = set(self._normalise(sentence).split())
            overlap = query & terms
            if overlap:
                score = len(overlap) / (len(query) ** 0.5)
                score /= 1.0 + max(0, len(terms) - 35) / 100
                ranked.append((score, sentence))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0], reverse=True)
        best = [sentence for score, sentence in ranked[:2] if score >= 0.35]
        if not best:
            return None
        return "Relevant stored knowledge:\\n" + "\\n".join("- " + item[:500] for item in best)

    def respond(self, prompt, context):
        # Associations are internal context. Keep their trace in thoughts.log,
        # never append it to the user's conversational answer.
        self.last_picker = {"thoughts": context.get("thoughts", [])}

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

        knowledge = self._knowledge_answer(prompt)
        if knowledge:
            return knowledge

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
