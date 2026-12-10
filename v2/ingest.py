#!/usr/bin/env python3
"""Ingest text into the legacy graph and the new directed JSON synapse network."""
from __future__ import annotations
import argparse, re
from pathlib import Path
from .connections import discover
from .network import AssociativeNetwork, tokenize
from .routing import route_primary
from .vocabboot import DATA, bootstrap
from .brain_boot import SynapseStore

def _topic(branch):
    value=str(branch or "").lower()
    if value.startswith("arithmetic"): return "arithmetic/operations/basic"
    if value.startswith("code"): return "computing/programming/python/core"
    suffix=value.split("/",1)[1] if "/" in value else ""
    if suffix in ("science","biology","physics","astronomy"): return "science/"+suffix+"/general/sector"
    return "language/general"

def ingest(text: str, branch: str = "vocabulary_conversations") -> dict:
    bootstrap()
    tokens = tokenize(text)
    net = AssociativeNetwork()
    unique = list(dict.fromkeys(tokens))
    for word in unique: net.add_word(word, branch)
    connections = discover(text, branch)
    synapses = SynapseStore().ingest_text(text,_topic(branch))
    log = DATA / "ingest_log.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        import json
        handle.write(json.dumps({"branch":branch,"tokens":len(tokens),"unique":len(unique),
                                 "connections":connections,"synapses":synapses})+"\n")
    return {"tokens":len(tokens),"unique_words":len(unique),"connections":connections,
            "branch":branch,"synapses":synapses}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",nargs="?")
    parser.add_argument("--branch",default="vocabulary_conversations")
    parser.add_argument("--intent")
    parser.add_argument("--paste",action="store_true")
    args=parser.parse_args()
    if args.paste:
        import sys
        print("Paste text. Enter END on its own line to finish.")
        lines=[]
        for line in sys.stdin:
            if line.strip()=="END": break
            lines.append(line)
        text="".join(lines)
    else:
        import sys
        text=Path(args.file).read_text(encoding="utf-8") if args.file else sys.stdin.read()
    branch=route_primary(args.intent) if args.intent else args.branch
    print("Ingested:",ingest(text,branch))

if __name__=="__main__": main()
