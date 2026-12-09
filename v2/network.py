"""Storage and traversal for the v2 directed associative graph."""
from __future__ import annotations

import json
import re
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
        _atomic_json(path / "index.json", _read(path / "index.json", {
            "label": branch.rsplit("/", 1)[-1].replace("_", " ").title(),
            "children": {},
            "node_files": ["nodes.json"],
        }))
        _atomic_json(path / "nodes.json", _read(path / "nodes.json", {"nodes": {}}))
        # Register each newly-created branch in its parent's index.
        parent = VOCAB / top
        rel = branch[len(top):].strip("/")
        if rel:
            current = parent
            segments = rel.split("/")
            for segment in segments:
                index_path = current / "index.json"
                index = _read(index_path, {"children": {}, "node_files": ["nodes.json"]})
                index.setdefault("children", {})[segment] = {"path": str((current / segment).relative_to(VOCAB))}
                _atomic_json(index_path, index)
                current = current / segment
                current.mkdir(parents=True, exist_ok=True)
                _atomic_json(current / "index.json", _read(current / "index.json", {
                    "label": segment.replace("_", " ").title(), "children": {}, "node_files": ["nodes.json"]
                }))
                _atomic_json(current / "nodes.json", _read(current / "nodes.json", {"nodes": {}}))
        return path / "nodes.json"

    def _load_nodes(self, branch: str) -> dict:
        return _read(self._branch_file(branch), {"nodes": {}}).setdefault("nodes", {})

    def _save_nodes(self, branch: str, nodes: dict) -> None:
        _atomic_json(self._branch_file(branch), {"nodes": nodes})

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
            "word": word,
            "created_at": __import__("time").time(),
            "last_used": 0.0,
            "use_count": 0,
            "incoming": [],
            "id": node_id,
            "outgoing": [],
            "weights": {},
        }
        self._save_nodes(branch, nodes)
        self._id_cache = None
        return node_id

    def find_word(self, word: str) -> tuple[str, dict] | None:
        target = word.lower()
        for file in VOCAB.rglob("nodes.json"):
            data = _read(file, {"nodes": {}})
            node = data.get("nodes", {}).get(target)
            if node:
                return str(file.parent.relative_to(VOCAB)), node
        return None

    def connect(self, source: str, target: str, branch: str,
                target_branch: str | None = None, weight: float = 1.0) -> None:
        target_branch = target_branch or branch
        source_id = self.add_word(source, branch)
        target_id = self.add_word(target, target_branch)
        source_nodes = self._load_nodes(branch)
        target_nodes = self._load_nodes(target_branch)
        if source_id != target_id:
            if target_id not in source_nodes[source.lower()]["outgoing"]:
                source_nodes[source.lower()]["outgoing"].append(target_id)
            if source_id not in target_nodes[target.lower()]["incoming"]:
                target_nodes[target.lower()]["incoming"].append(source_id)
            source_weights = source_nodes[source.lower()].setdefault("weights", {})
            source_weights[str(target_id)] = max(float(source_weights.get(str(target_id), 0.0)), float(weight))
            self._save_nodes(branch, source_nodes)
            self._save_nodes(target_branch, target_nodes)
        if branch != target_branch:
            path = DATA / "cross_links.json"
            data = _read(path, {"links": []})
            key = (source_id, target_id)
            existing = next((x for x in data["links"] if (x["from"], x["to"]) == key), None)
            if existing:
                existing["weight"] = max(float(existing.get("weight", 0)), float(weight))
            else:
                data["links"].append({
                    "from": source_id, "to": target_id,
                    "from_branch": branch, "to_branch": target_branch,
                    "weight": float(weight),
                })
            _atomic_json(path, data)

    def activate(self, seeds: Iterable[str], primary_branch: str,
                 max_nodes: int = 40, max_depth: int = 3) -> list[dict]:
        """Spread activation from seed words; cross-branch links are secondary paths."""
        queue = [(word.lower(), primary_branch, 1.0, 0) for word in seeds]
        visited: dict[int, dict] = {}
        branch_cache = {}
        changed_branches = set()
        cross = _read(DATA / "cross_links.json", {"links": []}).get("links", [])
        cross_by_id: dict[int, list] = {}
        for link in cross:
            cross_by_id.setdefault(int(link["from"]), []).append(link)
        while queue and len(visited) < max_nodes:
            word, branch, activation, depth = queue.pop(0)
            if branch not in branch_cache:
                branch_cache[branch] = self._load_nodes(branch)
            nodes = branch_cache[branch]
            node = nodes.get(word)
            if not node or depth > max_depth:
                continue
            node_id = int(node["id"])
            if node_id in visited and visited[node_id]["activation"] >= activation:
                continue
            visited[node_id] = {"id": node_id, "word": word, "branch": branch,
                                "activation": activation, "depth": depth}
            node["use_count"] = int(node.get("use_count", 0)) + 1
            node["last_used"] = __import__("time").time()
            for target_id, edge_weight in list(node.get("weights", {}).items()):
                node["weights"][target_id] = min(1.0, float(edge_weight) + 0.002)
            changed_branches.add(branch)
            if depth == max_depth:
                continue
            for other_id in node.get("outgoing", []):
                other = self._find_id(int(other_id))
                if other:
                    next_word, next_branch, _ = other
                    weight = float(node.get("weights", {}).get(str(other_id), 0.7))
                    queue.append((next_word, next_branch, activation * weight * 0.7, depth + 1))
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
        count = 0
        edges = 0
        branches = set()
        for file in VOCAB.rglob("nodes.json"):
            nodes = _read(file, {"nodes": {}}).get("nodes", {})
            count += len(nodes)
            edges += sum(len(n.get("outgoing", [])) for n in nodes.values())
            branches.add(str(file.parent.relative_to(VOCAB)))
        cross = _read(DATA / "cross_links.json", {"links": []}).get("links", [])
        return {"words": count, "directed_connections": edges,
                "cross_branch_connections": len(cross), "branches": sorted(branches)}


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if len(t) > 1]
