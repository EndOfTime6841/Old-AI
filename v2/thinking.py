"""Central coordinator: all subsystem results return through thinking."""
from __future__ import annotations
from .vocabboot import DATA
from .brain_boot import GENERAL_WORDS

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
        return {"intent":"command","thoughts":thoughts}
    @staticmethod
    def _topic_for(tokens):
        words=set(tokens)
        if words & {"calculate","equation","number","integer","fraction","sum","product","divide","multiply","addition","subtraction"}:
            return "arithmetic"
        if words & {"python","code","program","function","variable","loop","debug","computer","terminal","software"}:
            return "computing"
        if words & {"planet","star","space","rocket","whale","animal","biology","physics","chemistry","science","energy","gravity","force","cell","organism"}:
            return "science"
        return "general"

    def think(self,text,received=None):
        received=received or self.parts["input"].receive(text)
        tokens=received["tokens"]
        sentence=received.get("sentence")
        # Function words are structural language links, not useful factual
        # retrieval seeds. Keep negation and content words in the activation set.
        seeds=[word for word in tokens if word not in GENERAL_WORDS]
        if not seeds:
            seeds=tokens
        preferred_topic=self._topic_for(seeds)
        context_graph=self.store.pick(seeds,topic=preferred_topic,max_nodes=48,max_depth=3,sentence_no=sentence)
        traces=["Input routed to thinking ("+preferred_topic+")."]+context_graph["thoughts"]
        for relation in context_graph.get("relations",[]):
            traces.append("Association: "+relation["source"]+" -> "+relation["target"]+
                          " ("+str(relation.get("weight",1))+")")
        if received["intent"]=="calculation":
            result=self.parts["calculations"].calculate(text,sentence_no=sentence)
            traces+=self.parts["calculations"].last_picker.get("thoughts",[])
            traces.append("Calculation subsystem returned: "+str(result.get("value") if result.get("ok") else result.get("error")))
            response=self.parts["speech"].respond(text,{"kind":"calculation","result":result,"thoughts":traces})
            self._log(traces+["Speech subsystem prepared response."])
            return response
        response=self.parts["speech"].respond(text,{"kind":"associations","nodes":context_graph["nodes"],
            "relations":context_graph.get("relations",[]),"general_nodes":[],"thoughts":traces})
        self._log(traces+["Speech subsystem prepared response."])
        return response
    def log_thought(self,items):
        self._log(items)
        return "\n".join("[thought] "+str(item) for item in items)
