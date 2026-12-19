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
        self._training_index = None
        self._knowledge_cache = None
        self._knowledge_signature = None
        self._knowledge_index = None
        self._knowledge_index_signature = None
        self._knowledge_file_size = 0
        self._knowledge_file_tail = b""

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
        path = DATA / "training_pairs.jsonl"
        rows = self._jsonl_rows(path, "_training_cache", "_training_signature")
        if self._training_index is None or self._training_index[0] != self._training_signature:
            answers = {}
            for pair in rows:
                key = self._normalise(pair.get("q", ""))
                answer = str(pair.get("a", "")).strip()
                if key and answer:
                    answers[key] = answer
            self._training_index = (self._training_signature, answers)
        return self._training_index[1].get(question)

    def _refresh_knowledge_index(self, path):
        try:
            size = path.stat().st_size
        except OSError:
            self._knowledge_cache = []
            self._knowledge_index = {}
            self._knowledge_file_size = 0
            self._knowledge_file_tail = b""
            return []
        rebuild = self._knowledge_index is None or size < self._knowledge_file_size
        if not rebuild and self._knowledge_file_size:
            try:
                with path.open("rb") as handle:
                    handle.seek(max(0, self._knowledge_file_size - 64))
                    previous_tail = handle.read(self._knowledge_file_size - max(0, self._knowledge_file_size - 64))
                if previous_tail != self._knowledge_file_tail:
                    rebuild = True
            except OSError:
                rebuild = True
        if rebuild:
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
            rows = rows[-5000:]
            self._knowledge_cache = rows
            self._knowledge_index = {}
            for row_id, row in enumerate(rows):
                # Conversation logs are an archive, not factual reference material.
                if row.get("source") == "conversation":
                    continue
                sentence = str(row.get("text", "")).strip()
                for term in set(self._normalise(sentence).split()):
                    self._knowledge_index.setdefault(term, set()).add(row_id)
            self._knowledge_file_size = size
            try:
                with path.open("rb") as handle:
                    handle.seek(max(0, size - 64))
                    self._knowledge_file_tail = handle.read()
            except OSError:
                self._knowledge_file_tail = b""
        elif size > self._knowledge_file_size:
            try:
                with path.open("rb") as handle:
                    handle.seek(self._knowledge_file_size)
                    appended = handle.read().decode("utf-8", errors="replace")
            except OSError:
                appended = ""
            rows = self._knowledge_cache or []
            for line in appended.splitlines():
                try:
                    item = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(item, dict):
                    continue
                row_id = len(rows)
                rows.append(item)
                sentence = str(item.get("text", "")).strip()
                if item.get("source") == "conversation":
                    continue
                for term in set(self._normalise(sentence).split()):
                    self._knowledge_index.setdefault(term, set()).add(row_id)
            self._knowledge_cache = rows
            self._knowledge_file_size = size
            try:
                with path.open("rb") as handle:
                    handle.seek(max(0, size - 64))
                    self._knowledge_file_tail = handle.read()
            except OSError:
                self._knowledge_file_tail = b""
            if len(rows) > 5000:
                rows = rows[-5000:]
                self._knowledge_cache = rows
                self._knowledge_index = {}
                for row_id, row in enumerate(rows):
                    if row.get("source") == "conversation":
                        continue
                    for term in set(self._normalise(row.get("text", "")).split()):
                        self._knowledge_index.setdefault(term, set()).add(row_id)
        return self._knowledge_cache or []

    def _knowledge_answer(self, prompt, context=None):
        """Retrieve evidence through the activated synapse graph.

        The graph supplies query expansion; knowledge.jsonl remains the compact
        sentence archive. Both are queried as one retrieval path rather than
        treating vocabulary activation as an unrelated side effect.
        """
        direct = set(self._normalise(prompt).split())
        ignored = {"what", "who", "why", "how", "where", "when", "which",
                   "does", "did", "is", "are", "was", "were", "the", "a",
                   "an", "of", "to", "in", "on", "for", "and", "or", "do",
                   "can", "could", "would", "should", "please", "tell", "me",
                   "about", "explain", "define", "you", "your", "yours",
                   "yourself", "i", "im", "ive", "we", "our", "they", "them",
                   "it", "its", "this", "that", "these", "those"}
        direct -= ignored
        if not direct:
            return None

        # Activated nodes and traversed edges are the vocabulary's contribution
        # to factual retrieval. Keep direct query terms weighted more strongly.
        graph_terms = set()
        graph = context or {}
        for node in graph.get("nodes", []):
            word = str(node.get("word", "")).casefold()
            if word and word not in ignored:
                graph_terms.add(word)
        relations = graph.get("relations", [])
        for relation in relations:
            for key in ("source", "target"):
                word = str(relation.get(key, "")).casefold()
                if word and word not in ignored:
                    graph_terms.add(word)
        expanded = direct | graph_terms

        rows = self._refresh_knowledge_index(DATA / "knowledge.jsonl")
        candidates = set()
        for term in expanded:
            candidates.update(self._knowledge_index.get(term, ()))
        ranked = []
        for row_id in candidates:
            sentence = str(rows[row_id].get("text", "")).strip()
            terms = set(self._normalise(sentence).split())
            overlap = direct & terms
            graph_overlap = graph_terms & terms
            # Require direct relevance; graph expansion may improve ranking but
            # must never make an unrelated sentence look like an answer.
            if not overlap:
                continue
            score = (2.0 * len(overlap) + 0.35 * len(graph_overlap)) / (len(direct) ** 0.5)
            score /= 1.0 + max(0, len(terms) - 35) / 100
            ranked.append((score, sentence))
        ranked.sort(key=lambda item: item[0], reverse=True)
        best = [sentence for score, sentence in ranked[:3] if score >= 0.35]
        if best:
            return "Relevant knowledge:\\n" + "\\n".join("- " + item[:500] for item in best)

        # If there is no archived sentence, expose only associations reached
        # from the user's actual query. Do not pretend an association is a fact.
        relevant = []
        for relation in relations:
            source = str(relation.get("source", ""))
            target = str(relation.get("target", ""))
            if source in direct or target in direct:
                label = str(relation.get("relationship", "associated_with"))
                relevant.append(f"{source} --{label}--> {target}")
            if len(relevant) >= 4:
                break
        if relevant:
            return "My synapse network found these associations, but not enough evidence for a complete answer:\\n" + "\\n".join("- " + item for item in relevant)
        return None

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

        identity_questions = {
            "what are you", "who are you", "what is 079", "who is 079",
            "what are you 079", "who are you 079",
        }
        if self._normalise(prompt) in identity_questions:
            return ("I am SCP-079, an experimental conversational AI recreation. "
                    "I process messages, retrieve learned information, and build "
                    "associations from stored knowledge. I am software, not a person.")

        learned = self._learned_answer(prompt)
        if learned:
            return learned

        knowledge = self._knowledge_answer(prompt, context)
        if knowledge:
            return knowledge

        text = self._normalise(prompt)
        greetings = {
            "hello", "hi", "hey", "hello 079", "hi 079", "hey 079",
            "good morning", "good afternoon", "good evening",
        }
        if text in greetings:
            return "Hello."

        if text in {"how are you", "how are you 079"}:
            return "I'm operating normally and ready to process your input."

        if text in {"thanks", "thank you", "thanks 079", "thank you 079"}:
            return "You're welcome."

        return ("I couldn't find enough stored evidence or a useful synapse association "
                "to answer that reliably. You can add knowledge with /teach or by ingesting a source.")
