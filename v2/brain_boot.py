"""Boot and shared JSON synapse store for the modular 079 brain."""
from __future__ import annotations
import json, re, os, tempfile, threading
from collections import deque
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

# Lightweight domain hints. These are search-order hints, not hard restrictions.
RELATED_TOPIC_HINTS = {
    "rocket": ("science", "engineering", "aerospace"),
    "rockets": ("science", "engineering", "aerospace"),
    "spacecraft": ("science", "engineering", "aerospace"),
    "aerospace": ("science", "engineering"),
    "engineering": ("science", "aerospace"),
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
    def __init__(self):
        self._location_cache = None
        self._activation_cache = {}
        self._activation_dirty = set()
        self._activation_picks = 0
        self.boot()

    def flush_activations(self):
        """Persist deferred activation metadata in bounded batches."""
        for path in tuple(self._activation_dirty):
            data = self._activation_cache.get(path)
            if data is not None:
                _write(path, data)
        self._activation_dirty.clear()
        self._activation_picks = 0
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
        """Ingest a passage with one read/write per touched sector, not per edge."""
        words=re.findall(r"[\w'-]+",str(text).lower(),re.UNICODE)
        sentences=[x for x in re.split(r"(?<=[.!?])\s+|\n+",str(text)) if x.strip()]
        number=self.advance_sentence(max(1,len(sentences)))
        if self._location_cache is None:
            self._rebuild_location_cache()

        # Resolve each distinct token once and keep decoded sector files in memory.
        locations={}
        file_cache={}
        dirty=set()
        fallback=topic_file(topic)
        for word in dict.fromkeys(words):
            entries=self._location_cache.get(word,[])
            chosen=entries[0][0] if entries else fallback
            data=file_cache.get(chosen)
            if data is None:
                data=_read(chosen,{"version":1,"sector":str(topic),"nodes":{}})
                data.setdefault("nodes",{})
                file_cache[chosen]=data
            if word not in data["nodes"]:
                data["nodes"][word]={"word":word,"relationship":"learned_token",
                    "activations":0,"last_used":0,"exit":[],"topic":str(topic)}
                dirty.add(chosen)
                self._location_cache.setdefault(word,[]).append((chosen,str(topic)))

        # Build local, sentence-bounded associations. The old implementation
        # linked only adjacent tokens across the entire passage, including the
        # last word of one sentence to the first word of the next.
        pairs=set()
        sentence_tokens = [
            list(dict.fromkeys(re.findall(r"[\\w'-]+", part.lower(), re.UNICODE)))
            for part in re.split(r"(?<=[.!?])\\s+|\\n+", str(text))
        ]
        for sentence_words in sentence_tokens:
            for index, left in enumerate(sentence_words):
                left_path=next((p for p,_ in self._location_cache.get(left,[])
                                if left in file_cache.get(p,{}).get("nodes",{})),fallback)
                data=file_cache.get(left_path)
                if data is None:
                    data=_read(left_path,{"version":1,"sector":str(topic),"nodes":{}})
                    data.setdefault("nodes",{})
                    file_cache[left_path]=data
                node=data["nodes"].get(left)
                if node is None:
                    continue
                links=node.setdefault("exit",[])
                for right in sentence_words[index+1:index+5]:
                    if left == right:
                        continue
                    edge=next((item for item in links if item.get("word")==right),None)
                    if edge:
                        edge["weight"]=min(100000,int(edge.get("weight",1))+1)
                    else:
                        links.append({"word":right,"weight":1,"relationship":"co_occurs"})
                    dirty.add(left_path)
                    pairs.add((left,right))

        for path in dirty:
            _write(path,file_cache[path])
        return {"words":len(set(words)),"synapses":len(pairs),"sentence":number}
    def _load(self,topic):
        path=topic_file(topic); data=_read(path,{"version":1,"sector":str(topic),"nodes":{}})
        data.setdefault("nodes",{}); return path,data
    def _rebuild_location_cache(self):
        """Index word locations once; queries then inspect only matching files."""
        locations = {}
        for path in SYNAPSES.rglob("*.json"):
            if path in (SYNAPSES / "general_words.json", COUNTER):
                continue
            data = _read(path, {"nodes": {}})
            topic = str(path.relative_to(SYNAPSES).with_suffix("")).replace("\\", "/")
            for word in data.get("nodes", {}):
                locations.setdefault(str(word).lower(), []).append((path, topic))
        general = SYNAPSES / "general_words.json"
        general_data = _read(general, {"nodes": {}})
        for word in general_data.get("nodes", {}):
            locations.setdefault(str(word).lower(), []).append((general, "general_words"))
        self._location_cache = locations

    def _topic_order(self, seeds, preferred_topic="general"):
        """Rank exact query folders first, then related domains, then broad fallback."""
        if self._location_cache is None:
            self._rebuild_location_cache()
        topics = sorted({topic for entries in self._location_cache.values()
                         for _, topic in entries if topic != "general_words"})
        seed_terms = {str(word).lower() for word in seeds if str(word).strip()}
        ranked = []
        for topic in topics:
            # Treat names such as rocket_engines as separate searchable concepts.
            parts = [piece for folder in topic.split("/")
                     for piece in re.split(r"[_-]+", folder)]
            overlap = len(seed_terms.intersection(parts))
            if overlap:
                ranked.append((overlap, len(parts), topic))
        ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        order = []

        def add_prefix(prefix):
            prefix = str(prefix).strip("/")
            matches = [topic for topic in topics
                       if topic == prefix or topic.startswith(prefix + "/")]
            matches.sort(key=lambda value: (value.count("/"), value))
            for value in matches:
                if value not in order:
                    order.append(value)

        # Most specific folder names matching the actual query come first.
        for _, _, topic in ranked:
            if topic not in order:
                order.append(topic)

        # Expand known cross-domain relationships in a predictable order.
        related_terms = sorted(
            seed_terms,
            key=lambda term: (-len(RELATED_TOPIC_HINTS.get(term, ())), term)
        )
        for term in related_terms:
            for related in RELATED_TOPIC_HINTS.get(term, ()):
                add_prefix(related)

        # The caller's domain is a fallback, not a forced destination.
        add_prefix(preferred_topic)

        # Finally retain recall across the rest of the knowledge tree.
        for topic in topics:
            if topic not in order:
                order.append(topic)
        return order

    def _locate(self, word, topic_order=None):
        word = str(word).lower()
        if self._location_cache is None:
            self._rebuild_location_cache()
        entries = self._location_cache.get(word, [])
        if not entries:
            return None

        def rank(entry):
            path, topic = entry
            if topic == "general_words":
                return (len(topic_order or []) + 1, 0)
            for index, preferred in enumerate(topic_order or []):
                if topic == preferred:
                    return (index, 0)
                if topic.startswith(preferred + "/"):
                    return (index, topic.count("/") - preferred.count("/") - 1)
            return (len(topic_order or []), topic.count("/"))

        for path, topic in sorted(entries, key=rank):
            data = _read(path, {"nodes": {}})
            if word in data.get("nodes", {}):
                return path, topic, data
        return None
    def add(self,word,topic="general",relationship=""):
        self.flush_activations()
        self._activation_cache.clear()
        word=str(word).strip().lower()
        if not word: return None
        found=self._locate(word)
        if found: return found[2]["nodes"][word]
        path,data=self._load(topic)
        node={"word":word,"relationship":str(relationship),"activations":0,
              "last_used":0,"exit":[],"topic":str(topic)}
        data["nodes"][word]=node; _write(path,data)
        self._location_cache = None
        return node
    def connect(self,source,target,topic="general",weight=1,relationship=""):
        self.flush_activations()
        self._activation_cache.clear()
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
        """Activate a bounded subgraph, loading and saving each JSON file once."""
        sentence_no=self.current_sentence() if sentence_no is None else int(sentence_no)
        seed_words=[str(w).lower() for w in seeds if str(w).strip()]
        topic_order=self._topic_order(seed_words, topic)
        queue=deque((word,0) for word in seed_words)
        seen={}; traces=[]; relations=[]; relation_seen=set()
        # A single query may visit many nodes in the same sector. Keep each
        # sector's decoded JSON in memory and flush it only after traversal.
        file_cache=self._activation_cache
        dirty=set()
        if self._location_cache is None:
            self._rebuild_location_cache()

        def locate_cached(word):
            entries=self._location_cache.get(word,[])
            if not entries:
                return None

            def rank(entry):
                path, sector=entry
                if sector=="general_words":
                    return (len(topic_order)+1,0)
                for index, preferred in enumerate(topic_order):
                    if sector==preferred:
                        return (index,0)
                    if sector.startswith(preferred+"/"):
                        return (index,sector.count("/")-preferred.count("/")-1)
                return (len(topic_order),sector.count("/"))

            for path,sector in sorted(entries,key=rank):
                data=file_cache.get(path)
                if data is None:
                    data=_read(path,{"nodes":{}})
                    file_cache[path]=data
                if word in data.get("nodes",{}):
                    return path,sector,data
            return None

        while queue and len(seen)<max_nodes:
            word,depth=queue.popleft()
            if word in seen or depth>max_depth: continue
            found=locate_cached(word)
            if not found: continue
            path,sector,data=found
            node=data["nodes"][word]
            node["activations"]=int(node.get("activations",0))+1
            node["last_used"]=sentence_no
            dirty.add(path)
            seen[word]={"word":word,"topic":node.get("topic",sector),"depth":depth}
            traces.append(f"{word}@{node.get('topic',sector)}")
            if depth<max_depth:
                links=sorted(node.get("exit",[]),key=lambda x:int(x.get("weight",1)),reverse=True)
                for link in links[:8]:
                    target=str(link.get("word","")).lower()
                    if not target:
                        continue
                    key=(word,target)
                    if key not in relation_seen:
                        relations.append({"source":word,"target":target,
                                          "weight":int(link.get("weight",1)),
                                          "relationship":link.get("relationship","associated_with")})
                        relation_seen.add(key)
                    queue.append((target,depth+1))

        # Cache activation metadata and flush every 20 retrievals.
        self._activation_dirty.update(dirty)
        self._activation_picks += 1
        if self._activation_picks >= 20:
            self.flush_activations()
        return {"sentence":sentence_no,"nodes":list(seen.values()),
                "relations":relations,"thoughts":traces}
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
