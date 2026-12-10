"""Conversational output subsystem and its synapse picker."""
class SpeechProcessor:
    PRIORITY=3
    def __init__(self,store): self.store=store
    def pick(self,text):
        import re
        return self.store.pick(re.findall(r"[\w'-]+",str(text).lower()),topic="general_words",max_nodes=20,max_depth=2)
    def respond(self,prompt,context):
        self.last_picker=self.pick(prompt)
        if context.get("kind")=="calculation":
            result=context.get("result",{})
            if result.get("ok"): return str(result["value"])
            return "I couldn't safely evaluate that expression: "+str(result.get("error","invalid expression"))
        nodes=context.get("nodes",[])
        words=[x["word"] for x in nodes[:12]]
        if not words: return "No matching synapses found yet. Teach me or use learn wiki TOPIC."
        trace="\n".join("[thought] "+x for x in context.get("thoughts",[])[:24])
        return "Synapse associations found: "+", ".join(words)+"\n"+trace
