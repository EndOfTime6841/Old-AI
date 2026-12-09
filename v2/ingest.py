#!/usr/bin/env python3
"""Plain-text ingestion for the v2 network."""
from __future__ import annotations

import argparse
from pathlib import Path

from .connections import discover
from .network import AssociativeNetwork, tokenize
from .vocabboot import DATA, bootstrap


def ingest(text: str, branch: str = "vocabulary_conversations") -> dict:
    bootstrap()
    tokens = tokenize(text)
    net = AssociativeNetwork()
    unique = list(dict.fromkeys(tokens))
    for word in unique:
        net.add_word(word, branch)
    connections = discover(text, branch)
    log = DATA / "ingest_log.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"branch={branch}\ttokens={len(tokens)}\tunique={len(unique)}\tconnections={connections}\n")
    return {"tokens": len(tokens), "unique_words": len(unique), "connections": connections,
            "branch": branch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", help="Plain-text file; omit to read stdin")
    parser.add_argument("--branch", default="vocabulary_conversations",
                        help="Top-level branch or nested path, e.g. vocabulary_conversations/science/biology")
    args = parser.parse_args()
    text = Path(args.file).read_text(encoding="utf-8") if args.file else __import__("sys").stdin.read()
    result = ingest(text, args.branch)
    print("Ingested:", result)


if __name__ == "__main__":
    main()
