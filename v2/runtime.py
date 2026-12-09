"""Interactive 079-Tree console."""
from __future__ import annotations
from .commands import CommandEngine
from .selftalk import SelfTalk
from .vocabboot import bootstrap

def run() -> None:
    bootstrap()
    talk=SelfTalk()
    engine=CommandEngine(talk)
    talk.set_interval(engine.config.get("self_talk_interval",30))
    talk.start()
    print("SCP-079 TREE ONLINE")
    print("Associative graph + branching neural network")
    print("Type /help for commands. /stop immediately stops self-talk.")
    while True:
        try: line=input("\nYou: ").strip()
        except (EOFError,KeyboardInterrupt):
            print("\nSCP-079 OFFLINE"); break
        if not line: continue
        try: result=engine.dispatch(line)
        except Exception as exc: result=f"[079] Command failed: {type(exc).__name__}: {exc}"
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
                path=DATA/"pyvoc.jsonl"
                with path.open("a",encoding="utf-8") as handle:
                    handle.write(json.dumps({"source":"manual-paste","text":text},ensure_ascii=False)+"\n")
                print("079: Stored reference text; it is not executed.")
            else:
                from .ingest import ingest
                path=DATA/"vocab_corpus.txt"
                with path.open("a",encoding="utf-8") as handle: handle.write(text+"\n")
                outcome=ingest(text)
                print("079: Text ingested into graph and neural branches:",outcome)
            continue
        if result=="__EXIT__":
            print("SCP-079 OFFLINE"); break
        if engine.config.get("auto"):
            try:
                from .lifecycle import maintain
                maintenance=maintain(auto=True,max_research=1)
                if maintenance.get("researched"): print("079 [auto-learning]:",maintenance)
            except Exception as exc:
                print("079 [auto-learning warning]:",type(exc).__name__,exc)
        if result: print("079:",result)
    engine.stop_auto_goals()
    talk.close()
