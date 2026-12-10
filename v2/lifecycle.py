"""Node lifecycle, curiosity queue, pruning and measurable evolution."""
from __future__ import annotations
import json, time
from .vocabboot import DATA, VOCAB, bootstrap
from .network import _read, _atomic_json
from .learning import learn_wikipedia
from .network import AssociativeNetwork, tokenize
NEURAL_MODEL=DATA/"neural"/"branches.json"
ARCHIVE=DATA/"archive"/"nodes.jsonl"
QUEUE=DATA/"curiosity.json"
def _load_queue(): return _read(QUEUE,{"pending":[],"researched":[]})
def queue_topic(topic,reason,branch):
 q=_load_queue(); key=topic.casefold()
 if any(x["topic"].casefold()==key for x in q["pending"]+q["researched"]): return False
 q["pending"].append({"topic":topic,"reason":reason,"branch":branch,"queued_at":time.time()})
 _atomic_json(QUEUE,q); return True
def _files(): return list(VOCAB.rglob("nodes.json"))
def maintain(auto=False,max_research=1,decay=0.995,prune_after_days=30):
 bootstrap(); now=time.time(); stats={"decayed_edges":0,"archived_nodes":0,"queued":0,"researched":0,"errors":[]}; removed_ids=set()
 for path in _files():
  branch=str(path.parent.relative_to(VOCAB)); data=_read(path,{"nodes":{}}); nodes=data.get("nodes",{}); changed=False
  for word,node in list(nodes.items()):
   weights=node.setdefault("weights",{})
   last_used=float(node.get("last_used",0.0))
   eligible_decay=(int(node.get("use_count",0))==0 or now-last_used>prune_after_days*86400)
   if eligible_decay:
    for target,value in list(weights.items()):
     new=max(0.0,float(value)*decay)
     if new<0.01: del weights[target]; stats["decayed_edges"]+=1; changed=True
     elif round(new,6)!=round(float(value),6): weights[target]=round(new,6); stats["decayed_edges"]+=1; changed=True
   strength=max((float(x) for x in weights.values()),default=0.0)
   created=float(node.get("created_at",now)); unused=int(node.get("use_count",0))==0
   if unused and now-created>=prune_after_days*86400 and strength<0.03:
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
    with ARCHIVE.open("a",encoding="utf-8") as out: out.write(json.dumps({"branch":branch,"node":node,"archived_at":now},ensure_ascii=False)+"\n")
    removed_ids.add(int(node.get("id",-1)))
    del nodes[word]; stats["archived_nodes"]+=1; changed=True; continue
   if strength<0.12 and (unused or int(node.get("use_count",0))<3):
    if queue_topic(word,"weak or underused node",branch): stats["queued"]+=1
  if changed: _atomic_json(path,{"nodes":nodes})
 if removed_ids:
  for path in _files():
   data=_read(path,{"nodes":{}}); nodes=data.get("nodes",{}); changed=False
   for node in nodes.values():
    old_out=len(node.get("outgoing",[])); node["outgoing"]=[x for x in node.get("outgoing",[]) if int(x) not in removed_ids]
    old_in=len(node.get("incoming",[])); node["incoming"]=[x for x in node.get("incoming",[]) if int(x) not in removed_ids]
    weights=node.setdefault("weights",{})
    for ident in removed_ids: weights.pop(str(ident),None)
    if len(node["outgoing"])!=old_out or len(node["incoming"])!=old_in: changed=True
   if changed: _atomic_json(path,{"nodes":nodes})
  cross_path=DATA/"cross_links.json"; cross=_read(cross_path,{"links":[]})
  cross["links"]=[x for x in cross.get("links",[]) if int(x.get("from",-1)) not in removed_ids and int(x.get("to",-1)) not in removed_ids]
  _atomic_json(cross_path,cross)
 if auto and max_research>0:
  q=_load_queue()
  for item in list(q["pending"])[:max_research]:
   try:
    result=learn_wikipedia(item["topic"],branch=item["branch"]); q["pending"].remove(item)
    q["researched"].append({"topic":item["topic"],"title":result["title"],"at":now}); stats["researched"]+=1
   except Exception as exc:
    item["last_error"]=f"{type(exc).__name__}: {exc}"; item["attempts"]=int(item.get("attempts",0))+1
    stats["errors"].append(item["last_error"])
  q["researched"]=q["researched"][-500:]; _atomic_json(QUEUE,q)
 return stats
def curiosity_status():
 q=_load_queue(); return {"pending":len(q["pending"]),"researched":len(q["researched"]),"next":q["pending"][:10]}
def compact_neural(max_links=64):
 if not NEURAL_MODEL.exists(): return {"removed_links":0,"backup":None}
 model=_read(NEURAL_MODEL,{"branches":{}}); removed=0
 backup=NEURAL_MODEL.with_suffix(".json.evolve-backup")
 if not backup.exists():
  backup.write_text(NEURAL_MODEL.read_text(encoding="utf-8"),encoding="utf-8")
 for branch in model.get("branches",{}).values():
  pairs=branch.get("pairs",{})
  for word,links in list(pairs.items()):
   ranked=sorted(links.items(),key=lambda item:int(item[1]),reverse=True)
   keep=dict(ranked[:max_links]); removed+=max(0,len(links)-len(keep))
   pairs[word]=keep
 _atomic_json(NEURAL_MODEL,model)
 return {"removed_links":removed,"backup":str(backup)}
def _metrics():
 nodes=edges=used=0
 for path in _files():
  for node in _read(path,{"nodes":{}}).get("nodes",{}).values():
   nodes+=1; edges+=len(node.get("outgoing",[])); used+=int(node.get("use_count",0))
 neural=DATA/"neural"/"branches.json"; size=neural.stat().st_size if neural.exists() else 0
 graph_bytes=sum(p.stat().st_size for p in _files())
 return {"nodes":nodes,"edges":edges,"total_activations":used,"graph_bytes":graph_bytes,"neural_bytes":size,
         "knowledge_per_neural_kb":round(nodes/(size/1024),3) if size else 0}
def _activation_benchmark():
 seeds=[]
 for path in _files():
  data=_read(path,{"nodes":{}})
  seeds.extend(list(data.get("nodes",{}).keys())[:5])
  if len(seeds)>=20: break
 if not seeds: return None
 start=time.perf_counter()
 AssociativeNetwork().activate(seeds[:20],"vocabulary_conversations",max_nodes=40,max_depth=2)
 return round((time.perf_counter()-start)*1000,3)
def evolve(passes=1,auto=False):
 passes=max(1,min(100,int(passes))); before=_metrics(); before_ms=_activation_benchmark()
 compacted=compact_neural()
 results=[]
 for _ in range(passes): results.append(maintain(auto=auto,max_research=1 if auto else 0))
 after=_metrics(); after_ms=_activation_benchmark()
 return {"passes":passes,"before":before,"after":after,"activation_ms_before":before_ms,
         "activation_ms_after":after_ms,"neural_compaction":compacted,"maintenance":results,
         "note":"Evolution measures retrieval speed and knowledge density while compacting stale graph data. It does not rewrite executable code or blindly alter neural weights."}
