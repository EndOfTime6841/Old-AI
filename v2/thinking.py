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
        trace=self.store.pick(tokens,topic="general_words",max_nodes=16,max_depth=1,sentence_no=sentence)
        execution=self.parts["execution"].pick(text)
        input_trace=received.get("picked",{}).get("thoughts",[])
        thoughts=["Input classified as a system command."]+input_trace+trace["thoughts"]+execution["thoughts"]
        self._log(thoughts)
        return {"intent":"command","thoughts":thoughts,"execution":execution}
    def think(self,text,received=None):
        received=received or self.parts["input"].receive(text)
        tokens=received["tokens"]
        sentence=received.get("sentence")
        general=self.store.pick(tokens,topic="general_words",max_nodes=24,max_depth=1,sentence_no=sentence)
        domain=self.store.pick(tokens,topic="science",max_nodes=40,max_depth=3,sentence_no=sentence)
        traces=["Input routed to thinking."]+received.get("picked",{}).get("thoughts",[])+general["thoughts"]+domain["thoughts"]
        if received["intent"]=="calculation":
            result=self.parts["calculations"].calculate(text,sentence_no=sentence)
            traces+=self.parts["calculations"].last_picker.get("thoughts",[])
            traces.append("Calculation subsystem returned: "+str(result.get("value") if result.get("ok") else result.get("error")))
            response=self.parts["speech"].respond(text,{"kind":"calculation","result":result,"thoughts":traces})
            traces+=self.parts["speech"].last_picker.get("thoughts",[])
            self._log(traces+["Speech subsystem prepared response."])
            return response
        response=self.parts["speech"].respond(text,{"kind":"associations","nodes":domain["nodes"],
            "general_nodes":general["nodes"],"thoughts":traces})
        traces+=self.parts["speech"].last_picker.get("thoughts",[])
        self._log(traces+["Speech subsystem prepared response."])
        return response
    def log_thought(self,items):
        self._log(items)
        return "\n".join("[thought] "+str(item) for item in items)
