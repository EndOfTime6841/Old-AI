"""Interactive 079-Tree console."""
from __future__ import annotations
from .commands import CommandEngine
from .selftalk import SelfTalk
from .vocabboot import bootstrap
from .learning import seed_basic_knowledge, store_chat
from .personality import PersonalityEngine

def run() -> None:
    bootstrap()
    seed_basic_knowledge()
    talk=SelfTalk()
    engine=CommandEngine(talk)
    talk.set_interval(engine.config.get("self_talk_interval",30))
    if engine.config.get("self_talk_enabled", True):
        talk.start()
    maintenance_turns=0
    print("SCP-079 TREE ONLINE")
    print("Modular synapse network + five cognitive subsystems")
    print("Type /help for commands. /stop immediately stops self-talk.")
    while True:
        try: line=input("\nYou: ").strip()
        except (EOFError,KeyboardInterrupt):
            print("\nSCP-079 OFFLINE"); break
        talk.drain()
        if not line: continue
        try: result=engine.dispatch(line)
        except Exception as exc: result=f"[079] Command failed: {type(exc).__name__}: {exc}"
        try:
            engine.personality.observe_user_feedback(line)
            engine.personality.observe_interaction(line, result if isinstance(result, str) else "")
        except Exception as exc: print("079 [signal log warning]:", type(exc).__name__, exc)
        received=getattr(engine, "_last_input", None)
        if not line.startswith("/") and isinstance(received, dict) and received.get("intent") != "command":
            try: store_chat(line)
            except Exception as exc: print("079 [learning warning]:", type(exc).__name__, exc)
        if result in ("__PASTE_PYVOC__", "__PASTE_VOCAB__", "__PASTE_INGEST__"):
            print("Paste text. Enter END on its own line.")
            lines=[]
            while True:
                try: item=input()
                except (EOFError,KeyboardInterrupt): break
                if item.strip()=="END": break
                lines.append(item)
            from .vocabboot import DATA
            import json
            text="\n".join(lines)[:500000]
            if result=="__PASTE_PYVOC__":
                from .legacy_commands import _pyvoc_add
                print("079:", _pyvoc_add(text, source="manual-paste"))
            else:
                from .ingest import ingest
                path=DATA/"vocab_corpus.txt"
                with path.open("a",encoding="utf-8") as handle: handle.write(text+"\n")
                outcome=ingest(text)
                print("079: Text ingested into graph and neural branches:",outcome)
            continue
        if result=="__EXIT__":
            print("SCP-079 OFFLINE"); break
        maintenance_turns += 1
        if engine.config.get("auto") and maintenance_turns % 10 == 0:
            try:
                from .lifecycle import maintain
                maintenance=maintain(auto=True,max_research=1)
                if maintenance.get("researched"): print("079 [auto-learning]:",maintenance)
            except Exception as exc:
                print("079 [auto-learning warning]:",type(exc).__name__,exc)
        if result: print("079:",result)
    engine.stop_auto_goals()
    talk.close()
    try:
        engine.brain["thinking"].store.flush_activations()
    except Exception as exc:
        print("[079] Activation flush warning:", type(exc).__name__, exc)
