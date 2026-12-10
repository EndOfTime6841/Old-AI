"""Input subsystem and its synapse picker."""
from __future__ import annotations
import re
from .brain_boot import SynapseStore

class InputProcessor:
    def __init__(self,store:SynapseStore): self.store=store
    def receive(self,text):
        raw=str(text).strip()
        words=re.findall(r"[\w'-]+",raw.lower(),re.UNICODE)
        command=raw.startswith("/") or bool(re.match(r"^(help|stats|neural|learn|teach|correct|vocab|goal|auto|self|shell|make|train|maintain|evolve|forget|unteach|update)\b",raw,re.I))
        math_only=bool(re.fullmatch(r"[\d\s()+*/.%\-]+",raw))
        topic="arithmetic" if math_only else "general"
        picked=self.store.pick(words,topic=topic,max_nodes=24,max_depth=1)
        return {"text":raw,"tokens":words,"intent":"command" if command else ("calculation" if math_only else "question"),
                "picked":picked}
