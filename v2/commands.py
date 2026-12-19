"""Command services for 079-Tree. All persistent state lives under v2/data."""
from __future__ import annotations
import ast, json, re, shutil, time
from pathlib import Path
from .vocabboot import DATA, bootstrap
from .brain_boot import build_brain
from .network import AssociativeNetwork, tokenize
from .ingest import ingest
from .neural import train as neural_train, activate as neural_activate, status as neural_status
from .learning import learn_url, learn_wikipedia, fetch_text
from .connections import discover_cross_branch
from .lifecycle import maintain, curiosity_status, evolve as evolve_model
from .legacy_commands import dispatch_legacy, _run_goal_cycle
from .agent import WorkspaceAgent
from .personality import PersonalityEngine
import threading

def _json(path, default):
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError,ValueError): return default

def _save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); tmp.replace(path)

class CommandEngine:
    def __init__(self, talk):
        bootstrap(); self.net=AssociativeNetwork(); self.talk=talk
        self.brain=build_brain()
        self.agent=WorkspaceAgent()
        self.personality=PersonalityEngine()
        self.last_question=""; self.history=[]; self.config=_json(DATA/"config.json",{"auto":False,"self_talk_interval":30,"self_talk_enabled":True})
        self.config.setdefault("self_talk_enabled", True)
        self.templates=_json(DATA/"command_templates.json",{})
        self.votes=_json(DATA/"votes.json",{})
        self.last_answer=""
        self._goal_stop=threading.Event()
        self._goal_thread=None
        if self.config.get("auto_goal"):
            self.start_auto_goals()
    def start_auto_goals(self):
        if self._goal_thread and self._goal_thread.is_alive():
            return
        self._goal_stop.clear()
        def worker():
            while not self._goal_stop.wait(max(10, int(self.config.get("goal_interval",20)))):
                try:
                    result=_run_goal_cycle(self)
                    print("[079 auto-goal]", result)
                except Exception as exc:
                    print("[079 auto-goal warning]", type(exc).__name__, exc)
        self._goal_thread=threading.Thread(target=worker,name="079-auto-goals",daemon=True)
        self._goal_thread.start()
    def stop_auto_goals(self):
        self._goal_stop.set()
        if self._goal_thread and self._goal_thread is not threading.current_thread():
            self._goal_thread.join(timeout=1)
    def restart_auto_goals(self):
        self.stop_auto_goals()
        if self.config.get("auto_goal"):
            self.start_auto_goals()
    def dispatch(self, raw):
        # Slash commands are control-plane operations, not language input.
        # Do not run three synapse traversals before commands such as /update,
        # /help or /stop can even be dispatched.
        if str(raw).lstrip().startswith("/"):
            result=self._dispatch(raw)
        else:
            received=self.brain["input"].receive(raw)
            self._last_input=received
            if received["intent"]=="command":
                self.brain["thinking"].route_command(raw,received)
            result=self._dispatch(raw)
        if isinstance(result,str) and result and not result.startswith("__"):
            self.last_answer=result
        return result
    def help(self):
        return ("079-Tree commands:\n"
        "make PROMPT | train | teach QUESTION | ANSWER | correct ANSWER | evolve [1..100]\n"
        "learn TOPIC | learn wiki TOPIC[, TOPIC2] | learn HTTPS_URL | web search QUERY | source\n"
        "vocab | vocab add TEXT | vocab paste | vocab fetch HTTPS_URL | vocab wiki TOPIC | vocab clear | edit vocab | /ingest\n"
        "knowledge | forget WORD | unteach WORD | neural | brain | stats | context | history | clear history | log | syntax\n"
        "self talk on/off/status/now | self talk interval 8..30 | /stop | /branch PATH\n"
        "goals | goal next | goal add TITLE | goal done ID | task DESCRIPTION | auto goal on/off/status/interval SECONDS\n"
        "agent status | agent run GOAL (bounded workspace actions)\n"
        "auto on/off | auto edit on/off (preference only) | direct on/off (restricted file operations)\n"
        "reward +/++/+++ or -/--/--- [DETAIL] | personality status | personality feedback TRAIT +/- | personality signals\n"
        "Reward guide: +++ verified task success; ++ correct and grammatical; + factual but rough grammar; -- generic assistant imitation.\n"
        "maintain | curiosity [status/run] | compress | benchmark\n"
        "lab on/off/files/inspect/results/read FILE/review/do TASK | candidate test | candidate upgrade confirm HASH\n"
        "pyvoc list/paste/fetch HTTPS_URL | shell pwd/ls/cat/mkdir/copy/move/delete\n"
        "self help/status/inspect/backup/test/edit/patch/restore/set | open seed text | open knowledge\n"
        "edit seed text | edit 079.py (blocked) | list files | where am I | disk space | read FILE | run SCRIPT.py (blocked)\n"
        "learn command NAME | TEMPLATE | DESCRIPTION | /update | /079-thought | /help | /exit\n"
        "Safety: candidate tests are syntax-only; upgrades archive a candidate for manual review. Shell is confined to v2/data; active runtime files are never self-modified.")
    def _dispatch(self, raw):
        msg=raw.strip()
        if not msg: return ""
        was_slash=msg.startswith("/")
        low=msg.lower()
        if low in ("/stop","stop"): return self.talk.stop()
        if low in ("/help","help"): return self.help()
        if low in ("/stats","stats"): return str(self.net.stats())
        if low in ("/neural","neural"): return json.dumps(neural_status(),indent=2)
        if low in ("/brain","brain"): return json.dumps(self.brain["thinking"].store.stats(),indent=2)
        if low in ("/exit","/quit"): return "__EXIT__"
        if low in ("update", "/update"):
            from .updater import update_all
            return update_all()
        if low.startswith("/branch "):
            self.branch=msg[8:].strip(); return "Active branch: "+self.branch
        if low.startswith("/self talk"):
            msg=msg[1:].strip(); low=msg.lower()
        elif low.startswith("/") and low not in ("/stop", "/help", "/stats", "/neural", "/exit", "/quit"):
            msg=msg[1:].strip(); low=msg.lower()
        if low=="self talk" or low.startswith("self talk "):
            arg=low[9:].strip()
            if arg=="on":
                self.config["self_talk_enabled"] = True
                _save(DATA/"config.json", self.config)
                self.talk.start()
                return "Self-talk enabled (saved)."
            if arg=="off":
                self.config["self_talk_enabled"] = False
                _save(DATA/"config.json", self.config)
                return self.talk.stop() + " Preference saved; it will stay OFF after restart."
            if arg=="status": return f"Self-talk {'ON' if self.talk.enabled else 'OFF'}; interval {self.talk.interval}s."
            if arg=="now": return f"Neural status: {neural_status()}"
            if arg.startswith("interval "):
                try:
                    self.config["self_talk_interval"] = self.talk.set_interval(arg[9:])
                    _save(DATA/"config.json", self.config)
                    return f"Self-talk interval set to {self.talk.interval} seconds (saved)."
                except (ValueError,TypeError) as e: return str(e)
            return "Use self talk on/off/status/now or self talk interval 8..30."
        if low == "agent" or low.startswith("agent "):
            arg = msg[5:].strip() if len(msg) > 5 else ""
            if arg.lower() == "status":
                return self.agent.status()
            if arg.lower().startswith("run "):
                return self.agent.run(arg[4:].strip())
            return "Use: agent status | agent run GOAL. Supported goals: list files, inspect workspace, read FILE, create note FILE saying TEXT, calculate EXPRESSION."
        if low.startswith("personality feedback "):
            parts=msg.split()
            if len(parts) != 4:
                return "Use: personality feedback TRAIT +|++|-|--"
            try:
                result=self.personality.feedback(parts[2],parts[3],detail=msg)
                return "Personality updated: "+str(result)
            except ValueError as exc:
                return str(exc)
        if low in ("personality", "personality status"):
            return json.dumps(self.personality.status(),ensure_ascii=False,indent=2)
        if low == "personality signals":
            return json.dumps(self.personality.recent_signals(),ensure_ascii=False,indent=2)
        if low.startswith("reward "):
            parts=msg.split(None,2)
            if len(parts) < 2:
                return "Use reward +, ++, +++, -, --, or --- [DETAIL]."
            try:
                result=self.personality.reward(parts[1],detail=parts[2] if len(parts) > 2 else "manual console rating")
                return "Reward signal: "+json.dumps(result,ensure_ascii=False)
            except ValueError as exc:
                return str(exc)
        legacy_result=dispatch_legacy(self,msg)
        if legacy_result is not None: return legacy_result
        if low.startswith("learn command "):
            payload=msg[14:].split("|")
            if len(payload)!=3 or not all(x.strip() for x in payload): return "Use: learn command NAME | TEMPLATE | DESCRIPTION"
            self.templates[payload[0].strip().lower()]={"template":payload[1].strip(),"description":payload[2].strip(),"executable":False}
            _save(DATA/"command_templates.json",self.templates); return "Command template stored. Templates do not become executable handlers."
        if low in ("learn wiki", "vocab wiki"):
            return "Usage: learn wiki TOPIC[, TOPIC2] (example: learn wiki Whale)"
        if low.startswith("learn wiki ") or low.startswith("vocab wiki "):
            topics=[x.strip() for x in msg.split(None,2)[2].split(",") if x.strip()][:10]
            if not topics: return "Provide at least one Wikipedia topic."
            results=[]
            for topic in topics:
                try:
                    result=learn_wikipedia(topic,to_vocab=low.startswith("vocab"))
                    neural_train(topic+" "+str(result),source="wikipedia")
                    results.append(f"Learned {result['title']}: {result['sentences_added']} new knowledge sentences.")
                except Exception as e:
                    results.append(f"{topic}: Wikipedia learning failed: {type(e).__name__}: {e}")
            return "\n".join(results)
        if low.startswith("learn "):
            topic=msg[6:].strip()
            if topic.startswith(("https://","http://")):
                try: result=learn_url(topic); neural_train(topic,source="web")
                except Exception as e: return f"Learning failed: {type(e).__name__}: {e}"
                return f"Learned {result['sentences_added']} sentences from {result['url']}."
            return "Use 'learn wiki TOPIC' or 'learn HTTPS_URL'. For web learning, use a public HTTPS page URL."
        if low=="vocab":
            p=DATA/"vocab_corpus.txt"; txt=p.read_text(encoding="utf-8") if p.exists() else ""
            return f"Vocabulary corpus: {len(tokenize(txt))} tokens. Use vocab add/paste/fetch/wiki."
        if low=="vocab clear":
            p=DATA/"vocab_corpus.txt"
            if p.exists(): shutil.copy2(p,p.with_suffix(".txt.bak"))
            p.write_text("",encoding="utf-8")
            return "Vocabulary corpus cleared; a backup was kept if a corpus existed."
        if low=="edit vocab":
            return "Vocabulary data file: v2/data/vocab_corpus.txt. Edit it externally, then run train."

        if low.startswith("vocab add "):
            text=msg[10:]; p=DATA/"vocab_corpus.txt"; p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("a",encoding="utf-8") as handle: handle.write(text+"\n")
            result=ingest(text); neural_train(text,source="vocab-add"); return f"Added vocabulary; graph: {result}; neural branch updated."
        if low=="vocab paste": return "__PASTE_VOCAB__"
        if low in ("/ingest","ingest"): return "__PASTE_INGEST__"
        if low.startswith("vocab fetch "):
            try:
                text,size,url=fetch_text(msg[12:].strip()); p=DATA/"vocab_corpus.txt"; p.parent.mkdir(parents=True,exist_ok=True)
                with p.open("a",encoding="utf-8") as f: f.write("\n"+text+"\n")
                result=ingest(text); neural_train(text,source="vocab-fetch")
                return f"Fetched {size:,} bytes from {url}; graph + neural model updated: {result}."
            except Exception as e: return f"Vocabulary fetch failed: {type(e).__name__}: {e}"
        if low.startswith("teach "):
            payload=msg[6:]
            if "|" not in payload: return "Use: teach QUESTION | ANSWER"
            q,a=payload.split("|",1)
            if not q.strip() or not a.strip(): return "Question and answer must both be non-empty."
            p=DATA/"training_pairs.jsonl"; p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("a",encoding="utf-8") as f: f.write(json.dumps({"q":q.strip(),"a":a.strip()},ensure_ascii=False)+"\n")
            ingest(q+" "+a); neural_train(q+" "+a,source="teach")
            self.last_question=q.strip(); return "Training pair saved; sequence synapses updated. Associative rewiring is queued for the next batch."
        if low.startswith("correct "):
            if not self.last_question: return "There is no previous question to correct."
            corrected=msg[8:].strip()
            if not corrected: return "Provide the corrected answer after the word correct."
            p=DATA/"training_pairs.jsonl"; p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("a",encoding="utf-8") as handle:
                handle.write(json.dumps({"q":self.last_question,"a":corrected},ensure_ascii=False)+"\n")
            ingest(self.last_question+" "+corrected)
            neural_train(self.last_question+" "+corrected,source="correction")
            self.last_answer=corrected
            return "Correction saved; sequence synapses updated. Associative rewiring is queued for the next batch."
        if low=="knowledge":
            p=DATA/"knowledge.jsonl"; return f"Stored knowledge records: {len(p.read_text(encoding='utf-8').splitlines()) if p.exists() else 0}"
        if low.startswith("forget "):
            word=low[7:].strip()
            p=DATA/"knowledge.jsonl"
            if not p.exists(): return "No knowledge file exists."
            rows=[]
            for line in p.read_text(encoding="utf-8").splitlines():
                try: item=json.loads(line)
                except ValueError: continue
                if word not in item.get("text","").lower(): rows.append(item)
            p.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows),encoding="utf-8")
            return f"Removed knowledge records containing {word!r}; graph/neural history is retained for audit."
        if low.startswith("unteach "):
            needle=low[8:].strip()
            p=DATA/"training_pairs.jsonl"
            if not p.exists(): return "No training pairs exist."
            kept=[]; removed=0
            for line in p.read_text(encoding="utf-8").splitlines():
                try: item=json.loads(line)
                except ValueError: continue
                if needle in (item.get("q","")+" "+item.get("a","")).lower(): removed+=1
                else: kept.append(item)
            p.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in kept),encoding="utf-8")
            return f"Removed {removed} matching training pair(s). Neural and graph weights are retained for audit."
        if low=="train":
            corpus=DATA/"vocab_corpus.txt"; text=corpus.read_text(encoding="utf-8") if corpus.exists() else ""
            if text: ingest(text); neural_train(text,source="manual-train")
            return f"Training pass complete. Neural: {neural_status()['examples']} examples."
        if low=="history": return "\n".join(f"{i+1}. {x}" for i,x in enumerate(self.history[-50:])) or "No recent history."
        if low=="clear history": self.history.clear(); return "In-memory conversation history cleared."
        if low=="context": return f"Current branch: {getattr(self,'branch','vocabulary_conversations')}\nNetwork: {self.net.stats()}\nNeural: {neural_status()}"
        if low=="syntax": return "Command syntax is defined in v2/commands.py; learned templates are stored separately and are never executable."
        if low=="source": return "Web learning accepts explicit public HTTPS URLs and Wikipedia topics. No implicit trusted-source list is configured yet."
        if low=="log": return "Recent self-talk and model updates are stored under v2/data."
        if low.startswith("goal add ") or low.startswith("task "):
            title=msg.split(" ",2)[-1].strip(); p=DATA/"goals.json"; data=_json(p,{"next_id":1,"goals":[]})
            item={"id":data["next_id"],"title":title,"done":False}; data["next_id"]+=1; data["goals"].append(item); _save(p,data)
            return f"Goal added with ID {item['id']}."
        if low=="goals":
            data=_json(DATA/"goals.json",{"goals":[]}); return "\n".join(f"{x['id']}. [{'x' if x['done'] else ' '}] {x['title']}" for x in data["goals"]) or "No goals."
        if low=="goal next":
            data=_json(DATA/"goals.json",{"goals":[]})
            item=next((x for x in data["goals"] if not x["done"]),None)
            return f"Next goal: {item['id']}. {item['title']}" if item else "No pending goals."
        if low.startswith("goal done "):
            try: ident=int(low[10:])
            except ValueError: return "Use goal done ID."
            p=DATA/"goals.json"; data=_json(p,{"goals":[]}); found=False
            for x in data["goals"]:
                if x["id"]==ident: x["done"]=True; found=True
            _save(p,data); return "Goal marked done." if found else "Goal ID not found."
        if low=="auto on" or low=="auto off":
            self.config["auto"]=low.endswith("on"); _save(DATA/"config.json",self.config)
            if self.config["auto"]:
                return "Auto learning ON. "+str(maintain(auto=True,max_research=1))
            return "Auto learning OFF; automatic Wikipedia research is disabled."
        if low in ("maintain","compress"):
            return "Maintenance: "+str(maintain(auto=self.config.get("auto",False),max_research=1))
        if low in ("curiosity","curiosity status"):
            return "Curiosity queue: "+str(curiosity_status())
        if low=="curiosity run":
            return "Curiosity research: "+str(maintain(auto=True,max_research=3))
        if low in ("benchmark","evolve"):
            return "Evolution report: "+json.dumps(evolve_model(1,auto=self.config.get('auto',False)),indent=2)
        if low.startswith("evolve "):
            try: count=int(low.split()[1])
            except (ValueError,IndexError): return "Use evolve [1..100]."
            if not 1<=count<=100: return "Use evolve [1..100]."
            return "Evolution report: "+json.dumps(evolve_model(count,auto=self.config.get('auto',False)),indent=2)
        if low.startswith("pyvoc"):
            p=DATA/"pyvoc.jsonl"
            if low=="pyvoc list":
                return p.read_text(encoding="utf-8")[-8000:] if p.exists() and p.stat().st_size else "Python corpus is empty."
            if low.startswith("pyvoc fetch "):
                try:
                    text,size,url=fetch_text(msg[12:].strip())
                    with p.open("a",encoding="utf-8") as f: f.write(json.dumps({"source":url,"text":text[:200000]},ensure_ascii=False)+"\n")
                    return f"Stored {size:,} bytes of Python reference text from {url}; content is not executed."
                except Exception as e: return f"Python corpus fetch failed: {type(e).__name__}: {e}"
            if low=="pyvoc paste": return "__PASTE_PYVOC__"
            return "Use pyvoc list | pyvoc paste | pyvoc fetch HTTPS_URL."
        if low.startswith("lab"):
            arg=low[3:].strip(); lab=DATA/"lab"; lab.mkdir(parents=True,exist_ok=True)
            if arg in ("","files","list"): return "\n".join(p.name for p in lab.iterdir()) or "Lab is empty."
            if arg=="results":
                p=DATA/"experiments.jsonl"; return p.read_text(encoding="utf-8")[-6000:] if p.exists() else "No lab results."
            if arg.startswith("read "):
                name=Path(arg[5:]).name; p=lab/name
                return p.read_text(encoding="utf-8")[:12000] if p.is_file() else "Lab file not found."
            if arg=="review": return "Lab review: inspect generated files manually; candidate promotion is not automatic."
            return "Lab supports files/results/read/review. Arbitrary shell execution is disabled."
        if low=="candidate test": return "Candidate tests require a candidate file in v2/data/lab; arbitrary candidate code is not executed."
        if low=="candidate upgrade": return "Automatic code promotion is disabled; review and merge changes manually."
        if low.startswith("web search "): return "Use 'learn HTTPS_URL' or 'learn wiki TOPIC'; search-provider integration is not configured."
        if low.startswith("make "):
            expr=msg[5:].strip()
            if not re.fullmatch(r"[0-9+*/(). %\-]+",expr): return "Only numeric arithmetic expressions are accepted by make."
            try:
                tree=ast.parse(expr,mode="eval")
                allowed=(ast.Expression,ast.Constant,ast.BinOp,ast.UnaryOp,ast.Add,ast.Sub,ast.Mult,ast.Div,ast.FloorDiv,ast.Mod,ast.Pow,ast.UAdd,ast.USub,ast.Load)
                if any(not isinstance(n,allowed) for n in ast.walk(tree)): raise ValueError()
                if any(isinstance(n,ast.Constant) and (not isinstance(n.value,(int,float)) or isinstance(n.value,bool)) for n in ast.walk(tree)): raise ValueError()
                value=eval(compile(tree,"<079-math>","eval"),{"__builtins__":{}},{})
                return str(value)
            except Exception: return "Expression rejected or invalid."
        if was_slash:
            name=raw.strip()[1:].split()[0] if raw.strip()[1:].split() else ""
            return "Unknown command: /" + name + ". Type /help."
        if not low.startswith(("what ","who ","why ","how ","where ","when ","explain ","define ")):
            pass
        self.last_question=msg
        self.history.append(msg); self.history=self.history[-100:]
        return self.brain["thinking"].think(msg,received=getattr(self,"_last_input",None))
