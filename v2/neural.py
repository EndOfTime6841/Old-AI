"""Compatibility facade for the JSON synapse architecture.
The former classical token/pair neural model is no longer active.
"""
from __future__ import annotations
from .brain_boot import SynapseStore
import re

def train(text,branch=None,source="ingest"):
    # Ingestion itself creates and reinforces synapses; this compatibility hook
    # deliberately does not learn a second time.
    stats=SynapseStore().stats()
    return {"branch":branch or "synapses","updated":0,"synapses":stats["outgoing_synapses"],"source":source}

def activate(text,limit=8):
    store=SynapseStore()
    result=store.pick(re.findall(r"[\\w'-]+",str(text).lower()),max_nodes=max(8,int(limit)*4),max_depth=2)
    return {"synapses":[{"word":x["word"],"score":1} for x in result["nodes"][:limit]]}

def status():
    stats=SynapseStore().stats()
    return {"examples":stats["sentence_counter"],"branches":{"synapses":{"neurons":stats["nodes"],"weighted_links":stats["outgoing_synapses"]}},
            "synapse_network":stats,"recent_updates":[]}
