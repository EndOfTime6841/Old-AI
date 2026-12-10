"""Input subsystem and its synapse picker."""
from __future__ import annotations
import re
from .brain_boot import SynapseStore

class InputProcessor:
    def __init__(self,store:SynapseStore): self.store=store
    def receive(self,text):
        raw=str(text).strip()
        words=re.findall(r"[\w'-]+",raw.lower(),re.UNICODE)
        command=raw.startswith("/") or bool(re.match(r"^(help|stats|neural|brain|learn|teach|correct|vocab|goal|auto|self|shell|make|train|maintain|evolve|forget|unteach|update|curiosity|compress|benchmark|pyvoc|lab|candidate|reward|vote|rate|source|knowledge|history|context|syntax|log|list|where|disk|read|open|edit|direct)\b",raw,re.I))
        math_only=bool(re.fullmatch(r"[\d\s()+*/.%\-]+",raw))
        count=max(1,len([x for x in re.split(r"(?<=[.!?])\s+|\n+",raw) if x.strip()]))
        sentence_no=self.store.current_sentence() if command else self.store.advance_sentence(count)
        picked=self.store.pick(words,topic="general",max_nodes=24,max_depth=1,sentence_no=sentence_no)
        return {"text":raw,"tokens":words,"intent":"command" if command else ("calculation" if math_only else "question"),
                "sentence":sentence_no,"picked":picked}
