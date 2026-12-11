"""Boot and shared JSON synapse store for the modular 079 brain."""
from __future__ import annotations
import json, re, os, tempfile, threading
from pathlib import Path
from .vocabboot import DATA, bootstrap as base_bootstrap

_STORE_BOOT_LOCK = threading.RLock()
_STORE_BOOTSTRAPPED = False
SYNAPSES = DATA / "synapses"
COUNTER = SYNAPSES / "sentence_counter.json"
GENERAL_WORDS = {
    "the":"article","a":"article","an":"article","is":"linking_verb","are":"linking_verb",
    "was":"linking_verb","were":"linking_verb","be":"linking_verb","been":"linking_verb",
    "and":"conjunction","or":"conjunction","but":"conjunction","because":"causal_linker",
    "therefore":"causal_linker","so":"causal_linker","if":"conditional_linker",
    "then":"conditional_linker","when":"temporal_linker","while":"temporal_linker",
    "what":"question_word","who":"question_word","where":"question_word","when":"question_word",
    "why":"question_word","how":"question_word","which":"question_word","that":"linker",
    "this":"determiner","these":"determiner","those":"determiner","to":"preposition",
    "of":"preposition","in":"preposition","on":"preposition","for":"preposition",
    "with":"preposition","from":"preposition","by":"preposition","not":"negation",
    "no":"negation","yes":"response_word","i":"pronoun","you":"pronoun","we":"pronoun",
    "they":"pronoun","it":"pronoun","he":"pronoun","she":"pronoun","my":"pronoun",
    "your":"pronoun","their":"pronoun","can":"auxiliary","could":"auxiliary",
    "do":"auxiliary","does":"auxiliary","did":"auxiliary","have":"auxiliary",
    "has":"auxiliary","will":"auxiliary","would":"auxiliary"
}

def _read(path, default):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError): return default

def _write(path, data):
    """Atomic JSON write with a per-write temporary filename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name+".",suffix=".tmp",dir=str(path.parent))
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle:
            json.dump(data,handle,ensure_ascii=False,indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        path.parent.mkdir(parents=True,exist_ok=True)
        os.replace(tmp_name,str(path))
    finally:
        try: os.unlink(tmp_name)
        except FileNotFoundError: pass

def topic_file(topic):
    parts=[re.sub(r"[^a-z0-9_-]+","_",p.lower()).strip("_") for p in str(topic or "general").strip("/").split("/")]
    parts=[p for p in parts if p]
    if not parts: parts=["general"]
    return SYNAPSES.joinpath(*parts[:-1],parts[-1]+".json")

class SynapseStore:
    def __init__(self): self.boot()
    def boot(self):
        global _STORE_BOOTSTRAPPED
        with _STORE_BOOT_LOCK:
            if _STORE_BOOTSTRAPPED:
                general = _read(SYNAPSES / "general_words.json", {"nodes": {}})
                return {"synapse_root": str(SYNAPSES),
                        "general_words": len(general.get("nodes", {}))}
            base_bootstrap()
            SYNAPSES.mkdir(parents=True, exist_ok=True)
            general = SYNAPSES / "general_words.json"
            data = _read(general, {"version": 1, "sector": "general_words", "nodes": {}})
            nodes = data.setdefault("nodes", {})
            for word, relation in GENERAL_WORDS.items():
                nodes.setdefault(word, {"word": word, "relationship": relation,
                    "activations": 0, "last_used": 0, "exit": [], "topic": "general_words"})
            data.update({"version": 1, "sector": "general_words", "nodes": nodes})
            _write(general, data)
            if not COUNTER.exists():
                _write(COUNTER, {"sentences": 0})
            seeds = {
                "science/biology/marine_mammals/whales": ["whale", "dolphin", "mammal", "animal", "lungs", "respiration", "ocean"],
                "science/biology/cells/organisms": ["biology", "cell", "organism", "life"],
                "science/physics/fundamentals/laws": ["physics", "force", "motion", "energy", "gravity"],
                "science/astronomy/solar_system/bodies": ["astronomy", "planet", "star", "earth", "sun", "moon"],
                "arithmetic/numbers/integers": ["number", "integer", "fraction", "decimal", "positive", "negative"],
                "arithmetic/operations/basic": ["addition", "subtraction", "multiplication", "division", "sum", "difference", "product", "quotient", "equation"],
                "computing/programming/python/core": ["code", "program", "python", "computer", "function", "variable", "loop", "algorithm", "command", "terminal"]
            }
            for topic, words in seeds.items():
                for word in words:
                    self.add(word, topic, "concept")
            links_by_topic = {
                "science/biology/marine_mammals/whales": [
                    ("whale", "mammal", "is_a"), ("dolphin", "mammal", "is_a"),
                    ("mammal", "animal", "is_a"), ("whale", "ocean", "habitat"),
                    ("whale", "lungs", "has"), ("lungs", "respiration", "supports")],
                "science/astronomy/solar_system/bodies": [
                    ("earth", "planet", "is_a"), ("sun", "star", "is_a"), ("moon", "earth", "orbits")],
                "science/physics/fundamentals/laws": [
                    ("gravity", "force", "is_a"), ("force", "motion", "affects"), ("energy", "motion", "affects")],
                "arithmetic/operations/basic": [
                    ("addition", "sum", "produces"), ("subtraction", "difference", "produces"),
                    ("multiplication", "product", "produces"), ("division", "quotient", "produces")]
            }
            for topic, links in links_by_topic.items():
                for source, target, relation in links:
                    node = self.add(source, topic)
                    if not any(item.get("word") == target for item in node.get("exit", [])):
                        self.connect(source, target, topic, weight=10, relationship=relation)
            _STORE_BOOTSTRAPPED = True
            return {"synapse_root": str(SYNAPSES), "general_words": len(nodes)}
    def advance_sentence(self,count=1):
        state=_read(COUNTER,{"sentences":0})
        state["sentences"]=int(state.get("sentences",0))+max(1,int(count))
        _write(COUNTER,state); return state["sentences"]
    def current_sentence(self):
        return int(_read(COUNTER,{"sentences":0}).get("sentences",0))
    def ingest_text(self,text,topic="general"):
        words=re.findall(r"[\\w'-]+",str(text).lower(),re.UNICODE)
        sentences=[x for x in re.split(r"(?<=[.!?])\\s+|\\n+",str(text)) if x.strip()]
        number=self.advance_sentence(max(1,len(sentences)))
        for word in dict.fromkeys(words): self.add(word,topic,"learned_token")
        # Preserve word order: each source points to its next observed word.
        pairs=[]
        for left,right in zip(words,words[1:]):
            if left!=right:
                self.connect(left,right,topic,weight=1,relationship="sequence")
                pairs.append((left,right))
        return {"words":len(set(words)),"synapses":len(set(pairs)),"sentence":number}
    def _load(self,topic):
        path=topic_file(topic); data=_read(path,{"version":1,"sector":str(topic),"nodes":{}})
        data.setdefault("nodes",{}); return path,data
    def _locate(self,word):
        word=str(word).lower()
        general=SYNAPSES/"general_words.json"
        data=_read(general,{"nodes":{}})
        if word in data.get("nodes",{}): return general,"general_words",data
        for path in SYNAPSES.rglob("*.json"):
            if path in (general,COUNTER): continue
            data=_read(path,{"nodes":{}})
            if word in data.get("nodes",{}):
                topic=str(path.relative_to(SYNAPSES).with_suffix("")).replace("\\","/")
                return path,topic,data
        return None
    def add(self,word,topic="general",relationship=""):
        word=str(word).strip().lower()
        if not word: return None
        found=self._locate(word)
        if found: return found[2]["nodes"][word]
        path,data=self._load(topic)
        node={"word":word,"relationship":str(relationship),"activations":0,
              "last_used":0,"exit":[],"topic":str(topic)}
        data["nodes"][word]=node; _write(path,data); return node
    def connect(self,source,target,topic="general",weight=1,relationship=""):
        a=self.add(source,topic); self.add(target,topic)
        found=self._locate(a["word"]); path,sector,data=found
        node=data["nodes"][a["word"]]
        links=node.setdefault("exit",[])
        existing=next((x for x in links if x.get("word")==str(target).lower()),None)
        strength=max(1,min(100000,int(weight)))
        if existing: existing["weight"]=min(100000,int(existing.get("weight",1))+strength)
        else: links.append({"word":str(target).lower(),"weight":strength})
        if relationship: node["relationship"]=relationship
        _write(path,data)
    def pick(self,seeds,topic="general",max_nodes=32,max_depth=3,sentence_no=None):
        sentence_no=self.current_sentence() if sentence_no is None else int(sentence_no); queue=[(str(w).lower(),0) for w in seeds if str(w).strip()]
        seen={}; traces=[]
        while queue and len(seen)<max_nodes:
            word,depth=queue.pop(0)
            if word in seen or depth>max_depth: continue
            found=self._locate(word)
            if not found: continue
            path,sector,data=found; node=data["nodes"][word]
            node["activations"]=int(node.get("activations",0))+1
            node["last_used"]=sentence_no
            seen[word]={"word":word,"topic":node.get("topic",sector),"depth":depth}
            traces.append(f"{word}@{node.get('topic',sector)}")
            if depth<max_depth:
                links=sorted(node.get("exit",[]),key=lambda x:int(x.get("weight",1)),reverse=True)
                for link in links[:8]: queue.append((link.get("word",""),depth+1))
            _write(path,data)
        return {"sentence":sentence_no,"nodes":list(seen.values()),"thoughts":traces}
    def stats(self):
        total=links=0
        for path in SYNAPSES.rglob("*.json"):
            if path==COUNTER: continue
            data=_read(path,{"nodes":{}}); nodes=data.get("nodes",{})
            total+=len(nodes); links+=sum(len(n.get("exit",[])) for n in nodes.values())
        return {"nodes":total,"outgoing_synapses":links,"sentence_counter":_read(COUNTER,{"sentences":0}).get("sentences",0)}

def build_brain(command_handler=None):
    from .input import InputProcessor
    from .thinking import ThinkingProcessor
    from .speech import SpeechProcessor
    from .execution import ExecutionProcessor
    from .calculations import CalculationProcessor
    store=SynapseStore()
    parts={"input":InputProcessor(store),"thinking":ThinkingProcessor(store),
           "speech":SpeechProcessor(store),"execution":ExecutionProcessor(store,command_handler),
           "calculations":CalculationProcessor(store)}
    parts["thinking"].attach(parts)
    return parts
