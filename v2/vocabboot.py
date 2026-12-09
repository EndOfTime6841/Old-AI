#!/usr/bin/env python3
"""Create the complete v2 vocabulary directory tree and empty databases."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
VOCAB = DATA / "vocab"
TOP_BRANCHES = {
    "arithmetic_logic": "Arithmetic and logic",
    "vocabulary_conversations": "Vocabulary and conversations",
    "code_execution": "Code and execution",
}


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)


def bootstrap() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    VOCAB.mkdir(parents=True, exist_ok=True)
    write_json(DATA / "next_id.json", {"next_id": 1})
    write_json(VOCAB / "index.json", {
        "version": 2,
        "description": "Hierarchical associative vocabulary. All records are generated at first boot.",
        "branches": {key: {"label": label, "path": key} for key, label in TOP_BRANCHES.items()},
    })
    write_json(DATA / "cross_links.json", {"links": []})
    write_json(DATA / "ingest_log.jsonl", {})  # replaced with an append-only text log on first use
    for key, label in TOP_BRANCHES.items():
        folder = VOCAB / key
        write_json(folder / "index.json", {
            "label": label,
            "children": {},
            "node_files": ["nodes.json"],
        })
        write_json(folder / "nodes.json", {"nodes": {}})
    return {"data": str(DATA), "branches": list(TOP_BRANCHES)}


if __name__ == "__main__":
    print(json.dumps(bootstrap(), indent=2))
