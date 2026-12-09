"""Persistent terminal loop for the v2 associative network.

This is an interactive network console, not a natural-language generator.
"""
from __future__ import annotations

from .connections import discover_cross_branch
from .ingest import ingest
from .network import AssociativeNetwork, tokenize
from .vocabboot import bootstrap

DEFAULT_BRANCH = "vocabulary_conversations"


def run() -> None:
    bootstrap()
    network = AssociativeNetwork()
    branch = DEFAULT_BRANCH

    print("SCP-079 ONLINE")
    print("Enter text to activate associated nodes.")
    print("Commands: /help /stats /branch PATH /ingest /connect /exit")

    while True:
        try:
            line = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSCP-079 OFFLINE")
            break

        if not line:
            continue

        if line == "/exit":
            print("SCP-079 OFFLINE")
            break
        if line == "/help":
            print("Type a phrase to activate matching words and their linked nodes.")
            print("/branch PATH  select a branch, e.g. vocabulary_conversations/science")
            print("/ingest       paste text; finish with END on its own line")
            print("/connect      discover identical concepts across branches")
            print("/stats        show stored network size")
            print("/exit         shut down")
            continue
        if line == "/stats":
            print(network.stats())
            continue
        if line.startswith("/branch "):
            requested = line[len("/branch "):].strip()
            if requested:
                branch = requested
                print(f"[079] Active branch: {branch}")
            else:
                print("[079] Usage: /branch PATH")
            continue
        if line == "/connect":
            print(f"[079] Cross-branch links discovered: {discover_cross_branch()}")
            continue
        if line == "/ingest":
            print("[079] Paste text. Enter END on its own line to finish.")
            collected = []
            while True:
                try:
                    item = input()
                except (EOFError, KeyboardInterrupt):
                    print("\n[079] Ingestion cancelled.")
                    collected = []
                    break
                if item.strip() == "END":
                    break
                collected.append(item)
            if collected:
                result = ingest("\n".join(collected), branch)
                network = AssociativeNetwork()
                print(f"[079] Ingestion complete: {result}")
            continue
        if line.startswith("/"):
            print("[079] Unknown command. Type /help.")
            continue

        activated = network.activate(tokenize(line), branch)
        if not activated:
            print("079: No matching nodes in this branch yet.")
            continue

        print("079: Activated associations (strongest first):")
        for item in activated[:15]:
            print(
                f"  {item['word']}  "
                f"[{item['branch']}; activation={item['activation']:.3f}]"
            )
        print("[079] These are stored associations, not a generated answer.")
