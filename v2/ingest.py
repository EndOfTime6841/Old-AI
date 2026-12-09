#!/usr/bin/env python3
"""Plain-text ingestion for the v2 network."""
from __future__ import annotations

import argparse
from pathlib import Path

from .connections import discover
from .network import AssociativeNetwork, tokenize
from .routing import route_primary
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
    parser.add_argument("--intent", help="existing 079 classifier intent; maps to one of the three root branches")
    parser.add_argument("--paste", action="store_true",
                        help="paste text interactively; finish with END on its own line")
    args = parser.parse_args()
    if args.paste:
        import sys
        print("Paste text. Enter END on its own line to finish.")
        lines = []
        for line in sys.stdin:
            if line.strip() == "END":
                break
            lines.append(line)
        text = "".join(lines)
    else:
        text = Path(args.file).read_text(encoding="utf-8") if args.file else __import__("sys").stdin.read()
    branch = route_primary(args.intent) if args.intent else args.branch
    print("Ingested:", ingest(text, branch))


if __name__ == "__main__":
    main()
