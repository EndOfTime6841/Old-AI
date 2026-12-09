#!/usr/bin/env python3
"""Create the generated 079-Tree data layout without creating one file per node."""
from __future__ import annotations
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
VOCAB=DATA/"vocab"
TOP_BRANCHES={
 "arithmetic_logic":"Arithmetic and logic",
 "vocabulary_conversations":"Vocabulary and conversations",
 "code_execution":"Code and execution",
}
def write_json(path:Path,value:object)->None:
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  temp=path.with_suffix(path.suffix+".tmp")
  temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
  temp.replace(path)
def bootstrap()->dict:
 DATA.mkdir(parents=True,exist_ok=True); VOCAB.mkdir(parents=True,exist_ok=True)
 write_json(DATA/"next_id.json",{"next_id":1})
 write_json(VOCAB/"index.json",{"version":3,"description":"Hierarchical associative graph; shared branch databases.","branches":{k:{"label":v,"path":k} for k,v in TOP_BRANCHES.items()}})
 write_json(DATA/"cross_links.json",{"links":[]})
 write_json(DATA/"config.json",{"auto":False,"self_talk_interval":30})
 write_json(DATA/"votes.json",{})
 write_json(DATA/"command_templates.json",{})
 write_json(DATA/"goals.json",{"next_id":1,"goals":[]})
 write_json(DATA/"neural"/"branches.json",{"version":1,"branches":{},"examples":0,"updates":[]})
 for name,label in TOP_BRANCHES.items():
  folder=VOCAB/name
  write_json(folder/"index.json",{"label":label,"children":{},"node_files":["nodes.json"]})
  write_json(folder/"nodes.json",{"nodes":{}})
 for name in ("ingest_log.jsonl","knowledge.jsonl","training_pairs.jsonl","experiments.jsonl","pyvoc.jsonl"):
  path=DATA/name
  if not path.exists(): path.touch()
 return {"data":str(DATA),"branches":list(TOP_BRANCHES)}
if __name__=="__main__": print(json.dumps(bootstrap(),indent=2))
