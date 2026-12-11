#!/usr/bin/env python3
"""Create and seed the 079-Tree data layout using shared branch databases."""
from __future__ import annotations
import json
import time
import os
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("079_DATA_DIR", str(ROOT / "data"))).expanduser()
VOCAB = DATA / "vocab"
_BOOTSTRAP_LOCK = threading.RLock()
_BOOTSTRAPPED = False

TOP_BRANCHES = {
    "arithmetic_logic": "Arithmetic and logic",
    "vocabulary_conversations": "Vocabulary and conversations",
    "code_execution": "Code and execution",
}

# Small, deliberately conservative starting knowledge. These are associations,
# not claims that the system has acquired human-like understanding.
SEED_GROUPS = {
    "vocabulary_conversations": {
        "language": ["language", "word", "sentence", "meaning", "question", "answer", "definition", "example", "fact", "idea", "information", "knowledge", "learn", "explain", "because", "therefore"],
        "science": ["science", "observation", "evidence", "experiment", "hypothesis", "theory", "measurement", "data", "matter", "energy", "force", "motion", "life", "organism", "cell", "biology", "chemistry", "physics", "astronomy", "planet", "star", "earth", "sun", "moon", "ocean", "water", "air", "temperature", "gravity", "mammal", "animal", "whale"],
        "time": ["time", "second", "minute", "hour", "day", "year", "past", "present", "future", "before", "after"],
    },
    "arithmetic_logic": {
        "numbers": ["number", "zero", "one", "two", "three", "integer", "fraction", "decimal", "positive", "negative", "sum", "difference", "product", "quotient"],
        "operations": ["addition", "subtraction", "multiplication", "division", "equal", "greater", "less", "compare", "calculate", "variable", "equation", "logic", "true", "false", "and", "or", "not"],
    },
    "code_execution": {
        "programming": ["code", "program", "python", "computer", "file", "folder", "data", "text", "string", "integer", "function", "variable", "loop", "condition", "command", "terminal", "input", "output", "error", "debug", "test", "module", "library", "import", "algorithm"],
    },
}

SEED_LINKS = [
    ("language", "word", 0.95), ("word", "sentence", 0.85), ("sentence", "meaning", 0.85),
    ("question", "answer", 0.95), ("question", "explain", 0.75), ("answer", "example", 0.75),
    ("fact", "evidence", 0.8), ("evidence", "observation", 0.85), ("experiment", "observation", 0.8),
    ("hypothesis", "experiment", 0.9), ("theory", "evidence", 0.85), ("science", "evidence", 0.9),
    ("science", "experiment", 0.9), ("science", "biology", 0.8), ("science", "physics", 0.8),
    ("science", "chemistry", 0.8), ("science", "astronomy", 0.8), ("biology", "life", 0.9),
    ("biology", "organism", 0.9), ("organism", "cell", 0.85), ("mammal", "animal", 0.95),
    ("whale", "mammal", 0.95), ("astronomy", "planet", 0.9), ("astronomy", "star", 0.9),
    ("earth", "planet", 0.95), ("sun", "star", 0.95), ("moon", "earth", 0.75),
    ("gravity", "force", 0.9), ("force", "motion", 0.9), ("energy", "motion", 0.75),
    ("matter", "chemistry", 0.8), ("water", "matter", 0.8), ("ocean", "water", 0.95),
    ("temperature", "measurement", 0.8), ("time", "second", 0.9), ("second", "minute", 0.8),
    ("minute", "hour", 0.8), ("hour", "day", 0.8), ("day", "year", 0.75),
    ("number", "integer", 0.9), ("integer", "positive", 0.75), ("integer", "negative", 0.75),
    ("fraction", "decimal", 0.85), ("addition", "sum", 0.95), ("subtraction", "difference", 0.95),
    ("multiplication", "product", 0.95), ("division", "quotient", 0.95), ("equation", "variable", 0.85),
    ("calculate", "number", 0.8), ("logic", "true", 0.9), ("logic", "false", 0.9),
    ("logic", "and", 0.8), ("logic", "or", 0.8), ("logic", "not", 0.8),
    ("code", "program", 0.95), ("program", "algorithm", 0.85), ("program", "python", 0.9),
    ("program", "function", 0.85), ("function", "input", 0.8), ("function", "output", 0.8),
    ("variable", "integer", 0.8), ("variable", "string", 0.8), ("loop", "condition", 0.8),
    ("command", "terminal", 0.9), ("error", "debug", 0.9), ("debug", "test", 0.8),
    ("module", "import", 0.9), ("library", "module", 0.8), ("file", "folder", 0.75),
    ("data", "information", 0.8), ("knowledge", "information", 0.85),
]


def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default


def _write(path: Path, value: object) -> None:
    """Atomically write JSON using a unique temporary file (safe across threads)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        # Recreate parent defensively immediately before replacement.
        path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp_name, str(path))
    finally:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass


def write_json(path: Path, value: object) -> None:
    if not path.exists():
        _write(path, value)


def _normalize_node(word: str, old: dict) -> dict:
    """Migrate the original incoming/outgoing/weights format in place."""
    entry = old.get("entry", {})
    exits = old.get("exit", {})
    if not isinstance(entry, dict):
        entry = {str(i): 0.7 for i in entry}
    if not isinstance(exits, dict):
        exits = {str(i): float(old.get("weights", {}).get(str(i), 0.7)) for i in exits}
    for source_id in old.get("incoming", []):
        entry.setdefault(str(source_id), 0.7)
    for target_id in old.get("outgoing", []):
        exits.setdefault(str(target_id), float(old.get("weights", {}).get(str(target_id), 0.7)))
    return {
        "id": int(old.get("id", 0)),
        "name": str(old.get("name", old.get("word", word))),
        "entry": {str(k): max(0.0, min(1.0, float(v))) for k, v in entry.items()},
        "exit": {str(k): max(0.0, min(1.0, float(v))) for k, v in exits.items()},
        "created_at": float(old.get("created_at", time.time())),
        "last_used": float(old.get("last_used", 0.0)),
        "use_count": int(old.get("use_count", 0)),
    }


def _seed_graph() -> None:
    # Load all current branch stores and migrate them before adding anything.
    stores = {}
    max_id = 0
    for file in VOCAB.rglob("nodes.json"):
        payload = _read(file, {"nodes": {}})
        nodes = payload.get("nodes", {})
        migrated = {word: _normalize_node(word, node) for word, node in nodes.items()}
        stores[str(file.parent.relative_to(VOCAB))] = migrated
        max_id = max([max_id] + [int(n["id"]) for n in migrated.values()])
        if migrated != nodes:
            _write(file, {"nodes": migrated})

    next_path = DATA / "next_id.json"
    next_state = _read(next_path, {"next_id": 1})
    next_id = max(int(next_state.get("next_id", 1)), max_id + 1)

    # Reconcile legacy one-sided weights so both ends of every known edge agree.
    id_locations = {}
    for branch, nodes in stores.items():
        for word, node in nodes.items():
            id_locations[int(node["id"])] = (branch, word, node)
    for branch, nodes in stores.items():
        for word, node in nodes.items():
            for target_id, weight in list(node.get("exit", {}).items()):
                target = id_locations.get(int(target_id))
                if target:
                    target_node = target[2]
                    target_node.setdefault("entry", {})[str(node["id"])] = max(
                        float(target_node.get("entry", {}).get(str(node["id"]), 0.0)),
                        float(weight))
            for source_id, weight in list(node.get("entry", {}).items()):
                source = id_locations.get(int(source_id))
                if source:
                    source_node = source[2]
                    source_node.setdefault("exit", {})[str(node["id"])] = max(
                        float(source_node.get("exit", {}).get(str(node["id"]), 0.0)),
                        float(weight))
    for branch, nodes in stores.items():
        _write(VOCAB / branch / "nodes.json", {"nodes": nodes})

    # Ensure every starter concept exists exactly once in its intended branch.
    for branch, groups in SEED_GROUPS.items():
        nodes = stores.setdefault(branch, {})
        for words in groups.values():
            for word in words:
                if word not in nodes:
                    nodes[word] = {
                        "id": next_id, "name": word, "entry": {}, "exit": {},
                        "created_at": time.time(), "last_used": 0.0, "use_count": 0,
                    }
                    next_id += 1
        _write(VOCAB / branch / "nodes.json", {"nodes": nodes})

    # Seed directed associations. Both endpoints store the same synapse weight:
    # source.exit[target_id] and target.entry[source_id].
    locations = {}
    for branch, nodes in stores.items():
        for word, node in nodes.items():
            locations.setdefault((branch, word), node)
    for branch, groups in SEED_GROUPS.items():
        nodes = stores[branch]
        for left, right, weight in SEED_LINKS:
            if left not in nodes or right not in nodes:
                continue
            a, b = nodes[left], nodes[right]
            a["exit"][str(b["id"])] = max(float(a["exit"].get(str(b["id"]), 0.0)), weight)
            b["entry"][str(a["id"])] = max(float(b["entry"].get(str(a["id"]), 0.0)), weight)
        _write(VOCAB / branch / "nodes.json", {"nodes": nodes})

    _write(next_path, {"next_id": next_id})


def _bootstrap_unlocked() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    VOCAB.mkdir(parents=True, exist_ok=True)
    write_json(VOCAB / "index.json", {
        "version": 4, "description": "Hierarchical directed associative graph; shared branch databases.",
        "branches": {k: {"label": v, "path": k} for k, v in TOP_BRANCHES.items()},
    })
    write_json(DATA / "next_id.json", {"next_id": 1})
    write_json(DATA / "cross_links.json", {"links": []})
    write_json(DATA / "config.json", {"auto": False, "self_talk_interval": 30, "self_talk_enabled": True})
    write_json(DATA / "votes.json", {})
    write_json(DATA / "command_templates.json", {})
    write_json(DATA / "goals.json", {"next_id": 1, "goals": []})
    write_json(DATA / "neural" / "branches.json", {"version": 1, "branches": {}, "examples": 0, "updates": []})
    for name, label in TOP_BRANCHES.items():
        folder = VOCAB / name
        write_json(folder / "index.json", {"label": label, "children": {}, "node_files": ["nodes.json"]})
        write_json(folder / "nodes.json", {"nodes": {}})
    for name in ("ingest_log.jsonl", "knowledge.jsonl", "training_pairs.jsonl", "experiments.jsonl", "pyvoc.jsonl"):
        path = DATA / name
        if not path.exists():
            path.touch()
    _seed_graph()
    return {"data": str(DATA), "branches": list(TOP_BRANCHES), "seeded": True}


def bootstrap() -> dict:
    """Run the expensive seed/migration pass once per process, under a lock."""
    global _BOOTSTRAPPED
    with _BOOTSTRAP_LOCK:
        if _BOOTSTRAPPED and (VOCAB / "index.json").exists():
            return {"data": str(DATA), "branches": list(TOP_BRANCHES), "seeded": True}
        result = _bootstrap_unlocked()
        _BOOTSTRAPPED = True
        return result


if __name__ == "__main__":
    print(json.dumps(bootstrap(), indent=2))
