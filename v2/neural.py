"""Compatibility facade: the active associative model is now the JSON synapse network.
The former token/pair weight model is no longer trained or used for inference.
"""
from __future__ import annotations
from .brain_boot import SynapseStore

def train(text,branch=None,source="ingest"):
    store=SynapseStore()
    topic={"arithmetic":"arithmetic/operations/basic","arithmetic_logic":"arithmetic/operations/basic",
           "code":"computing/programming/python/core","code_execution":"computing/programming/python/core"}.get(branch,"science/biology/marine_mammals/whales")
    result=store.ingest_text(text,topic)
    return {"branch":topic,"updated":result["words"],"synapses":result["synapses"],"source":source}

def activate(text,limit=8):
    store=SynapseStore()
    result=store.pick(__import__("re").findall(r"[\w'-]+",str(text).lower()),max_nodes=max(8,int(limit)*4),max_depth=2)
    return {"synapses":[{"word":x["word"],"score":1} for x in result["nodes"][:limit]]}

def status():
    stats=SynapseStore().stats()
    return {"examples":stats["sentence_counter"],"branches":{"synapses":{"neurons":stats["nodes"],"weighted_links":stats["outgoing_synapses"]}},
            "synapse_network":stats,"recent_updates":[]}
