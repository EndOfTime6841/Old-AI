#!/usr/bin/env python3
"""Command-line entry point for SCP-079 Tree."""
from __future__ import annotations
import argparse
from .vocabboot import bootstrap
from .ingest import ingest
from .network import AssociativeNetwork,tokenize
from .connections import discover_cross_branch
from .routing import route_primary
from .runtime import run as run_interactive

def main():
 parser=argparse.ArgumentParser(prog="079-tree")
 sub=parser.add_subparsers(dest="command",required=True)
 sub.add_parser("boot")
 sub.add_parser("run")
 add=sub.add_parser("ingest"); add.add_argument("file",nargs="?"); add.add_argument("--branch",default="vocabulary_conversations"); add.add_argument("--intent"); add.add_argument("--paste",action="store_true")
 con=sub.add_parser("connect"); con.add_argument("--cross-branch",action="store_true")
 act=sub.add_parser("activate"); act.add_argument("text"); act.add_argument("--branch",default="vocabulary_conversations"); act.add_argument("--intent"); act.add_argument("--topic")
 sub.add_parser("stats")
 args=parser.parse_args()
 if args.command=="boot":\n  from .brain_boot import SynapseStore\n  print({"bootstrap":bootstrap(),"brain":SynapseStore().stats()})
 elif args.command=="run": run_interactive()
 elif args.command=="ingest":
  import sys
  from pathlib import Path
  if args.paste:
   print("Paste text. Enter END on its own line to finish."); lines=[]
   for line in sys.stdin:
    if line.strip()=="END": break
    lines.append(line)
   text="".join(lines)
  else: text=Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
  branch=route_primary(args.intent) if args.intent else args.branch
  print(ingest(text,branch))
 elif args.command=="connect": print({"cross_branch_links":discover_cross_branch()})
 elif args.command=="activate":
  branch=route_primary(args.intent,args.topic) if args.intent else args.branch
  print(AssociativeNetwork().activate(tokenize(args.text),branch))
 elif args.command=="stats": print(AssociativeNetwork().stats())
if __name__=="__main__": main()
