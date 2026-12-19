#!/usr/bin/env python3
"""Discover word-to-word and cross-branch links from the stored text corpus."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .network import AssociativeNetwork, tokenize
from .vocabboot import DATA


def discover(text: str, branch: str, window: int = 4, min_count: int = 1) -> int:
    net = AssociativeNetwork()
    pairs = Counter()
    for sentence in text.replace("?", ".").replace("!", ".").split("."):
        words = list(dict.fromkeys(tokenize(sentence)))
        for i, word in enumerate(words):
            for other in words[i + 1:i + 1 + window]:
                if word != other:
                    pairs[(word, other)] += 1
    selected = [(left, right) for (left, right), count in pairs.items() if count >= min_count]
    if not selected:
        return 0
    strength = max(min(1.0, 0.35 + 0.15 * count) for (left, right), count in pairs.items() if count >= min_count)
    return net.connect_many(selected, branch, weight=strength)


def discover_cross_branch() -> int:
    """Link identical concepts found in different branches without merging their IDs."""
    net = AssociativeNetwork()
    locations: dict[str, list[str]] = {}
    for file in (DATA / "vocab").rglob("nodes.json"):
        data = json.loads(file.read_text(encoding="utf-8"))
        branch = str(file.parent.relative_to(DATA / "vocab"))
        for word in data.get("nodes", {}):
            locations.setdefault(word, []).append(branch)
    count = 0
    for word, branches in locations.items():
        unique = list(dict.fromkeys(branches))
        for i, left in enumerate(unique):
            for right in unique[i + 1:]:
                net.connect(word, word, left, right, weight=0.9)
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", default="vocabulary_conversations")
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--min-count", type=int, default=1)
    parser.add_argument("--cross-branch", action="store_true")
    parser.add_argument("--text", help="Text to analyze; omit to read stdin")
    args = parser.parse_args()
    if args.cross_branch:
        print(f"Cross-branch links discovered: {discover_cross_branch()}")
        return
    if args.window < 1 or args.window > 20 or args.min_count < 1:
        parser.error("window must be 1..20 and min-count must be positive")
    if args.text is None:
        import sys
        text = sys.stdin.read()
    else:
        text = args.text
    print(f"Connections discovered: {discover(text, args.branch, args.window, args.min_count)}")


if __name__ == "__main__":
    main()
