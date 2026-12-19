"""Compatibility facade for the JSON synapse architecture.
The former classical token/pair neural model is no longer active.
"""
from __future__ import annotations
from .brain_boot import SynapseStore
import re
import time

_STATUS_CACHE = None
_STATUS_AT = 0.0

def train(text,branch=None,source="ingest"):
    # Ingestion owns learning. This compatibility hook must stay O(1):
    # scanning every synapse file here made even tiny teach commands expensive.
    return {"branch":branch or "synapses","updated":0,"source":source}

def activate(text,limit=8):
    store=SynapseStore()
    result=store.pick(re.findall(r"[\\w'-]+",str(text).lower()),max_nodes=max(8,int(limit)*4),max_depth=2)
    store.flush_activations()
    return {"synapses":[{"word":x["word"],"score":1} for x in result["nodes"][:limit]]}

def status(refresh=False):
    global _STATUS_CACHE, _STATUS_AT
    now = time.monotonic()
    if not refresh and _STATUS_CACHE is not None and now - _STATUS_AT < 60:
        return _STATUS_CACHE
    stats = SynapseStore().stats()
    _STATUS_CACHE = {
        "examples": stats["sentence_counter"],
        "branches": {"synapses": {"neurons": stats["nodes"],
                                   "weighted_links": stats["outgoing_synapses"]}},
        "synapse_network": stats, "recent_updates": [],
    }
    _STATUS_AT = now
    return _STATUS_CACHE
