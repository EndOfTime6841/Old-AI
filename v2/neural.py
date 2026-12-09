"""Small, inspectable branching neural associative model (stdlib only)."""
from __future__ import annotations
import json, math, re
from pathlib import Path
from collections import Counter
from .vocabboot import DATA, bootstrap

NEURAL_DIR = DATA / "neural"
MODEL = NEURAL_DIR / "branches.json"
BRANCHES = ("language", "science", "arithmetic", "code", "conversation", "planning", "general")

def _read():
    bootstrap()
    try:
        return json.loads(MODEL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "branches": {b: {"tokens": {}, "pairs": {}} for b in BRANCHES},
                "examples": 0, "updates": []}

def _save(data):
    NEURAL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MODEL.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(MODEL)

def tokens(text):
    return [x.lower() for x in re.findall(r"[\w'-]+", text, re.UNICODE) if len(x) > 1]

def choose_branch(text, hint=None):
    if hint in BRANCHES:
        return hint
    low = text.lower()
    if re.search(r"\b(calculate|compute|solve|equation|plus|minus|multiply|divide)\b", low): return "arithmetic"
    if re.search(r"\b(python|code|script|function|program|terminal|shell)\b", low): return "code"
    if re.search(r"\b(why|how|what|define|explain|science|biology|physics|astronomy)\b", low): return "science"
    if re.search(r"\b(goal|plan|task|next|objective)\b", low): return "planning"
    if re.search(r"\b(hello|hi|thanks|you|i feel|i like)\b", low): return "conversation"
    return "language"

def train(text, branch=None, source="ingest"):
    words = list(dict.fromkeys(tokens(text)))[:250]
    if not words: return {"branch": branch or "general", "updated": 0}
    data = _read()
    chosen = branch if branch in BRANCHES else choose_branch(text, branch)
    item = data["branches"].setdefault(chosen, {"tokens": {}, "pairs": {}})
    for word in words:
        item["tokens"][word] = min(100000, int(item["tokens"].get(word, 0)) + 1)
        related = item["pairs"].setdefault(word, {})
        for other in words:
            if other != word:
                related[other] = min(100000, int(related.get(other, 0)) + 1)
    data["examples"] = int(data.get("examples", 0)) + 1
    data.setdefault("updates", []).append({"branch": chosen, "source": source, "tokens": len(words)})
    data["updates"] = data["updates"][-500:]
    _save(data)
    return {"branch": chosen, "updated": len(words)}

def activate(text, limit=8):
    data = _read()
    scores = {}
    for branch, model in data.get("branches", {}).items():
        score = Counter()
        for word in tokens(text):
            for other, weight in model.get("pairs", {}).get(word, {}).items():
                score[other] += int(weight)
        if score:
            scores[branch] = [{"word": w, "score": n} for w, n in score.most_common(limit)]
    return scores

def status():
    data = _read()
    branches = {}
    for name, item in data.get("branches", {}).items():
        branches[name] = {"neurons": len(item.get("tokens", {})),
                          "weighted_links": sum(len(x) for x in item.get("pairs", {}).values())}
    return {"examples": data.get("examples", 0), "branches": branches,
            "recent_updates": data.get("updates", [])[-5:]}
