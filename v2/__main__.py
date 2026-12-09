#!/usr/bin/env python3
"""Command-line entry point for SCP-079 v2."""
from __future__ import annotations

import argparse
from .vocabboot import bootstrap
from .ingest import ingest
from .network import AssociativeNetwork, tokenize
from .connections import discover_cross_branch


def main():
    parser = argparse.ArgumentParser(prog="079-v2")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("boot", help="generate all empty database files")
    add = sub.add_parser("ingest", help="learn associations from plain text")
    add.add_argument("file", nargs="?")
    add.add_argument("--branch", default="vocabulary_conversations")\n    add.add_argument("--paste", action="store_true", help="paste text and finish with END")
    connect = sub.add_parser("connect", help="discover cross-branch connections")
    connect.add_argument("--cross-branch", action="store_true")
    activate = sub.add_parser("activate", help="activate a small part of the network")
    activate.add_argument("text")
    activate.add_argument("--branch", default="vocabulary_conversations")
    sub.add_parser("stats", help="show database statistics")
    args = parser.parse_args()

    if args.command == "boot":
        print(bootstrap())
    elif args.command == "ingest":
        import sys
        from pathlib import Path
        text = Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
        print(ingest(text, args.branch))
    elif args.command == "connect":
        print({"cross_branch_links": discover_cross_branch()})
    elif args.command == "activate":
        net = AssociativeNetwork()
        print(net.activate(tokenize(args.text), args.branch))
    elif args.command == "stats":
        print(AssociativeNetwork().stats())


if __name__ == "__main__":
    main()
