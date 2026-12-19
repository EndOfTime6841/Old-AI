#!/usr/bin/env python3
"""Ingest text into the legacy graph and the new directed JSON synapse network."""
from __future__ import annotations
import argparse, re
from pathlib import Path
from .connections import discover
from .network import tokenize
from .routing import route_primary
from .vocabboot import DATA, bootstrap
from .brain_boot import SynapseStore
import json

_SYNAPSE_STORE = None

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
    unique = list(dict.fromkeys(tokens))
    # Queue expensive associative rewiring and run it once per five ingestion
    # events. The queue is durable, so pending text survives an app restart.
    queue_path = DATA / "rewire_queue.jsonl"
    state_path = DATA / "rewire_state.json"
    with queue_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"branch":branch,"text":text},ensure_ascii=False)+"\n")
    state = {"ingestions": 0}
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        pass
    state["ingestions"] = int(state.get("ingestions", 0)) + 1
    connections = 0
    if state["ingestions"] % 5 == 0:
        queued = []
        try:
            queued = [json.loads(line) for line in queue_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError, TypeError):
            queued = []
        # Rewire all five accumulated passages together, grouped by branch.
        grouped = {}
        for item in queued:
            grouped.setdefault(item.get("branch", branch), []).append(item.get("text", ""))
        for queued_branch, passages in grouped.items():
            connections += discover("\n".join(passages), queued_branch)
        queue_path.write_text("", encoding="utf-8")
    state_path.write_text(json.dumps(state,ensure_ascii=False)+"\n",encoding="utf-8")

    global _SYNAPSE_STORE
    if _SYNAPSE_STORE is None:
        _SYNAPSE_STORE = SynapseStore()
    synapses = _SYNAPSE_STORE.ingest_text(text,_topic(branch))
    log = DATA / "ingest_log.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"branch":branch,"tokens":len(tokens),"unique":len(unique),
                                 "connections":connections,"synapses":synapses,
                                 "rewiring_due":state["ingestions"] % 5 == 0})+"\n")
    return {"tokens":len(tokens),"unique_words":len(unique),"connections":connections,
            "rewiring_due":state["ingestions"] % 5 == 0,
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
