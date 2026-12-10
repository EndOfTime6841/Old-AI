"""Central coordinator: all subsystem results return through thinking."""
class ThinkingProcessor:
    PRIORITY=1
    def __init__(self,store): self.store=store; self.parts={}
    def attach(self,parts): self.parts=parts
    def route_command(self,text,received):
        # Thinking remains the entry coordinator even when the destination is execution.
        tokens=received["tokens"]; sentence=received.get("sentence")
        trace=self.store.pick(tokens,topic="general_words",max_nodes=16,max_depth=1,sentence_no=sentence)
        execution=self.parts["execution"].pick(text)
        return {"intent":"command","thoughts":trace["thoughts"],"execution":execution}
    def think(self,text,received=None):
        received=received or self.parts["input"].receive(text)
        tokens=received["tokens"]; sentence=received.get("sentence")
        general=self.store.pick(tokens,topic="general_words",max_nodes=24,max_depth=1,sentence_no=sentence)
        domain=self.store.pick(tokens,topic="science",max_nodes=40,max_depth=3,sentence_no=sentence)
        traces=general["thoughts"]+domain["thoughts"]
        if received["intent"]=="calculation":
            result=self.parts["calculations"].calculate(text,sentence_no=sentence)
            return self.parts["speech"].respond(text,{"kind":"calculation","result":result,"thoughts":traces})
        return self.parts["speech"].respond(text,{"kind":"associations","nodes":domain["nodes"],
            "general_nodes":general["nodes"],"thoughts":traces})
    def log_thought(self,items):
        return "\n".join("[thought] "+str(item) for item in items)
