"""Central coordinator: all subsystem results return through thinking."""
from __future__ import annotations
import re

class ThinkingProcessor:
    PRIORITY=1
    def __init__(self,store): self.store=store; self.parts={}
    def attach(self,parts): self.parts=parts
    def think(self,text,received=None):
        received=received or self.parts["input"].receive(text)
        tokens=received["tokens"]
        # The general linguistic sector is always consulted alongside the subject picker.
        general=self.store.pick(tokens,topic="general",max_nodes=24,max_depth=1)
        domain=self.store.pick(tokens,topic="science",max_nodes=40,max_depth=3)
        traces=general["thoughts"]+domain["thoughts"]
        if received["intent"]=="calculation":
            result=self.parts["calculations"].calculate(text)
            return self.parts["speech"].respond(text,{"kind":"calculation","result":result,"thoughts":traces})
        return self.parts["speech"].respond(text,{"kind":"associations","nodes":domain["nodes"],
            "general_nodes":general["nodes"],"thoughts":traces})
    def log_thought(self,items):
        return "\n".join("[thought] "+str(item) for item in items)
