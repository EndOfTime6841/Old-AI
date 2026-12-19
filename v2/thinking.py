"""Central coordinator: all subsystem results return through thinking."""
from __future__ import annotations
from .vocabboot import DATA

class ThinkingProcessor:
    PRIORITY=1
    def __init__(self,store):
        self.store=store
        self.parts={}
    def attach(self,parts):
        self.parts=parts
    def _log(self,items):
        if not items: return
        DATA.mkdir(parents=True,exist_ok=True)
        with (DATA/"thoughts.log").open("a",encoding="utf-8") as handle:
            for item in items:
                handle.write("[thought] "+str(item)+"\n")
    def route_command(self,text,received):
        # Thinking remains the entry coordinator even when the destination is execution.
        tokens=received["tokens"]
        sentence=received.get("sentence")
        thoughts=["Input classified as a system command."]
        self._log(thoughts)
        return {"intent":"command","thoughts":thoughts,"execution":execution}
    def think(self,text,received=None):
        received=received or self.parts["input"].receive(text)
        tokens=received["tokens"]
        sentence=received.get("sentence")
        context_graph=self.store.pick(tokens,topic="science",max_nodes=48,max_depth=3,sentence_no=sentence)
        traces=["Input routed to thinking."]+context_graph["thoughts"]
        if received["intent"]=="calculation":
            result=self.parts["calculations"].calculate(text,sentence_no=sentence)
            traces+=self.parts["calculations"].last_picker.get("thoughts",[])
            traces.append("Calculation subsystem returned: "+str(result.get("value") if result.get("ok") else result.get("error")))
            response=self.parts["speech"].respond(text,{"kind":"calculation","result":result,"thoughts":traces})
            self._log(traces+["Speech subsystem prepared response."])
            return response
        response=self.parts["speech"].respond(text,{"kind":"associations","nodes":context_graph["nodes"],
            "general_nodes":[],"thoughts":traces})
        self._log(traces+["Speech subsystem prepared response."])
        return response
    def log_thought(self,items):
        self._log(items)
        return "\n".join("[thought] "+str(item) for item in items)
