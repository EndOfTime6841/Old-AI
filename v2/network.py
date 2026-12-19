"""Storage and traversal for the v2 directed associative graph."""
from __future__ import annotations

import json
import re
from collections import deque
import time
from pathlib import Path
from typing import Iterable

from .vocabboot import DATA, VOCAB, TOP_BRANCHES, bootstrap

TOKEN_RE = re.compile(r"[\w'-]+", re.UNICODE)


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def _atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def clean_path(value: str) -> str:
    parts = [re.sub(r"[^a-z0-9_-]+", "_", p.lower()).strip("_") for p in value.split("/")]
    return "/".join(p for p in parts if p)


def _node_id_map(nodes: dict) -> dict[int, str]:
    return {int(node["id"]): word for word, node in nodes.items() if "id" in node}


class AssociativeNetwork:
    def __init__(self):
        bootstrap()
        self._id_cache = None

    def _branch_file(self, branch: str) -> Path:
        branch = clean_path(branch)
        if not branch:
            branch = "vocabulary_conversations"
        top = branch.split("/", 1)[0]
        if top not in TOP_BRANCHES:
            top = "vocabulary_conversations"
            branch = top + "/" + branch
        path = VOCAB / branch
        path.mkdir(parents=True, exist_ok=True)
        index_path = path / "index.json"
        nodes_path = path / "nodes.json"
        if not index_path.exists():
            _atomic_json(index_path, {
                "label": branch.rsplit("/", 1)[-1].replace("_", " ").title(),
                "children": {}, "node_files": ["nodes.json"],
            })
        if not nodes_path.exists():
            _atomic_json(nodes_path, {"nodes": {}})
        parent = VOCAB / top
        rel = branch[len(top):].strip("/")
        if rel:
            current = parent
            for segment in rel.split("/"):
                parent_index = current / "index.json"
                index = _read(parent_index, {"children": {}, "node_files": ["nodes.json"]})
                children = index.setdefault("children", {})
                if segment not in children:
                    children[segment] = {"path": str((current / segment).relative_to(VOCAB))}
                    _atomic_json(parent_index, index)
                current = current / segment
                current.mkdir(parents=True, exist_ok=True)
                child_index = current / "index.json"
                child_nodes = current / "nodes.json"
                if not child_index.exists():
                    _atomic_json(child_index, {
                        "label": segment.replace("_", " ").title(),
                        "children": {}, "node_files": ["nodes.json"],
                    })
                if not child_nodes.exists():
                    _atomic_json(child_nodes, {"nodes": {}})
        return nodes_path

    def connect_many(self, pairs: Iterable[tuple[str, str]], branch: str,
                     weight: float = 0.5) -> int:
        """Apply many same-branch edges with one branch load and one save."""
        branch = clean_path(branch) or "vocabulary_conversations"
        normalized = []
        for pair in pairs:
            if len(pair) < 2:
                continue
            source, target = str(pair[0]).strip().lower(), str(pair[1]).strip().lower()
            strength = float(pair[2]) if len(pair) > 2 else float(weight)
            if source and target:
                normalized.append((source, target, max(0.0, min(1.0, strength))))
        if not normalized:
            return 0
        nodes = self._load_nodes(branch)
        missing = {word for source, target, _strength in normalized for word in (source, target) if word not in nodes}
        if missing:
            next_path = DATA / "next_id.json"
            state = _read(next_path, {"next_id": 1})
            next_id = int(state.get("next_id", 1))
            now = time.time()
            for word in sorted(missing):
                nodes[word] = {
                    "id": next_id, "name": word, "entry": {}, "exit": {},
                    "created_at": now, "last_used": 0.0, "use_count": 0,
                }
                next_id += 1
            _atomic_json(next_path, {"next_id": next_id})
        changed = 0
        for source, target, strength in normalized:
            if source == target:
                continue
            a, b = nodes[source], nodes[target]
            target_id, source_id = str(b["id"]), str(a["id"])
            old = float(a.setdefault("exit", {}).get(target_id, 0.0))
            new = max(old, strength)
            if new != old:
                a["exit"][target_id] = new
                b.setdefault("entry", {})[source_id] = max(
                    float(b.setdefault("entry", {}).get(source_id, 0.0)), new)
                changed += 1
        if changed or missing:
            self._save_nodes(branch, nodes)
        return changed

    @staticmethod
    def _normalize_node(word: str, node: dict) -> dict:
        """Upgrade legacy incoming/outgoing/weights nodes without losing their links."""
        node_id = int(node.get("id", 0))
        old_in = node.get("incoming", [])
        old_out = node.get("outgoing", [])
        old_weights = node.get("weights", {})
        entry = node.get("entry", {})
        exit_links = node.get("exit", {})
        if not isinstance(entry, dict):
            entry = {str(i): 0.7 for i in entry}
        if not isinstance(exit_links, dict):
            exit_links = {str(i): float(old_weights.get(str(i), 0.7)) for i in exit_links}
        for source_id in old_in:
            entry.setdefault(str(source_id), 0.7)
        for target_id in old_out:
            exit_links.setdefault(str(target_id), float(old_weights.get(str(target_id), 0.7)))
        return {
            "id": node_id,
            "name": str(node.get("name", node.get("word", word))),
            "entry": {str(k): max(0.0, min(1.0, float(v))) for k, v in entry.items()},
            "exit": {str(k): max(0.0, min(1.0, float(v))) for k, v in exit_links.items()},
            "created_at": float(node.get("created_at", time.time())),
            "last_used": float(node.get("last_used", 0.0)),
            "use_count": int(node.get("use_count", 0)),
        }

    def _load_nodes(self, branch: str) -> dict:
        path = self._branch_file(branch)
        data = _read(path, {"nodes": {}})
        nodes = data.setdefault("nodes", {})
        changed = False
        for word, node in list(nodes.items()):
            normalized = self._normalize_node(word, node)
            if normalized != node:
                nodes[word] = normalized
                changed = True
        if changed:
            _atomic_json(path, {"nodes": nodes})
        return nodes

    def _save_nodes(self, branch: str, nodes: dict) -> None:
        _atomic_json(self._branch_file(branch), {"nodes": nodes})
        self._id_cache = None

    def _next_id(self) -> int:
        path = DATA / "next_id.json"
        state = _read(path, {"next_id": 1})
        value = int(state.get("next_id", 1))
        state["next_id"] = value + 1
        _atomic_json(path, state)
        return value

    def add_word(self, word: str, branch: str = "vocabulary_conversations") -> int:
        word = word.strip().lower()
        if not word:
            raise ValueError("word cannot be empty")
        nodes = self._load_nodes(branch)
        if word in nodes:
            return int(nodes[word]["id"])
        node_id = self._next_id()
        nodes[word] = {
            "id": node_id, "name": word, "entry": {}, "exit": {},
            "created_at": time.time(), "last_used": 0.0, "use_count": 0,
        }
        self._save_nodes(branch, nodes)
        return node_id

    def find_word(self, word: str) -> tuple[str, dict] | None:
        target = word.lower()
        for file in VOCAB.rglob("nodes.json"):
            nodes = _read(file, {"nodes": {}}).get("nodes", {})
            node = nodes.get(target)
            if node:
                return str(file.parent.relative_to(VOCAB)), self._normalize_node(target, node)
        return None

    def connect(self, source: str, target: str, branch: str,
                target_branch: str | None = None, weight: float = 1.0) -> None:
        target_branch = target_branch or branch
        weight = max(0.0, min(1.0, float(weight)))
        source, target = source.strip().lower(), target.strip().lower()
        source_id = self.add_word(source, branch)
        target_id = self.add_word(target, target_branch)
        source_nodes = self._load_nodes(branch)
        target_nodes = source_nodes if target_branch == branch else self._load_nodes(target_branch)
        if source_id == target_id:
            return
        source_node = source_nodes[source]
        target_node = target_nodes[target]
        source_node.setdefault("exit", {})[str(target_id)] = max(
            weight, float(source_node.get("exit", {}).get(str(target_id), 0.0)))
        target_node.setdefault("entry", {})[str(source_id)] = max(
            weight, float(target_node.get("entry", {}).get(str(source_id), 0.0)))
        self._save_nodes(branch, source_nodes)
        if target_branch != branch:
            self._save_nodes(target_branch, target_nodes)
            path = DATA / "cross_links.json"
            data = _read(path, {"links": []})
            key = (source_id, target_id)
            existing = next((x for x in data["links"] if (x["from"], x["to"]) == key), None)
            if existing:
                existing["weight"] = max(float(existing.get("weight", 0)), weight)
            else:
                data.setdefault("links", []).append({
                    "from": source_id, "to": target_id, "from_branch": branch,
                    "to_branch": target_branch, "weight": weight,
                })
            _atomic_json(path, data)

    def activate(self, seeds: Iterable[str], primary_branch: str,
                 max_nodes: int = 40, max_depth: int = 3) -> list[dict]:
        """Spread bounded activation through weighted outgoing synapses."""
        queue = deque((word.lower(), primary_branch, 1.0, 0) for word in seeds)
        visited: dict[int, dict] = {}
        branch_cache = {}
        changed_branches = set()
        cross = _read(DATA / "cross_links.json", {"links": []}).get("links", [])
        cross_by_id: dict[int, list] = {}
        for link in cross:
            cross_by_id.setdefault(int(link["from"]), []).append(link)
        while queue and len(visited) < max_nodes:
            word, branch, activation, depth = queue.popleft()
            if branch not in branch_cache:
                branch_cache[branch] = self._load_nodes(branch)
            node = branch_cache[branch].get(word)
            if not node or depth > max_depth:
                continue
            node_id = int(node["id"])
            if node_id in visited and visited[node_id]["activation"] >= activation:
                continue
            visited[node_id] = {"id": node_id, "word": word, "branch": branch,
                                "activation": activation, "depth": depth}
            node["use_count"] = int(node.get("use_count", 0)) + 1
            node["last_used"] = time.time()
            changed_branches.add(branch)
            if depth == max_depth:
                continue
            for target_id, edge_weight in node.get("exit", {}).items():
                other = self._find_id(int(target_id))
                if other:
                    next_word, next_branch, _ = other
                    queue.append((next_word, next_branch, activation * float(edge_weight) * 0.7, depth + 1))
            for link in cross_by_id.get(node_id, []):
                other = self._find_id(int(link["to"]))
                if other:
                    next_word, next_branch, _ = other
                    queue.append((next_word, next_branch, activation * float(link["weight"]) * 0.65, depth + 1))
        for changed in changed_branches:
            self._save_nodes(changed, branch_cache[changed])
        return sorted(visited.values(), key=lambda x: x["activation"], reverse=True)

    def _find_id(self, node_id: int):
        if self._id_cache is None:
            self._id_cache = {}
            for file in VOCAB.rglob("nodes.json"):
                nodes = _read(file, {"nodes": {}}).get("nodes", {})
                branch = str(file.parent.relative_to(VOCAB))
                for word, node in nodes.items():
                    self._id_cache[int(node.get("id", -1))] = (word, branch, node)
        return self._id_cache.get(int(node_id))

    def stats(self) -> dict:
        count = edges = 0
        branches = set()
        for file in VOCAB.rglob("nodes.json"):
            nodes = _read(file, {"nodes": {}}).get("nodes", {})
            count += len(nodes)
            edges += sum(len(n.get("exit", n.get("outgoing", []))) for n in nodes.values())
            branches.add(str(file.parent.relative_to(VOCAB)))
        cross = _read(DATA / "cross_links.json", {"links": []}).get("links", [])
        return {"words": count, "directed_connections": edges,
                "cross_branch_connections": len(cross), "branches": sorted(branches)}


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if len(t) > 1]
