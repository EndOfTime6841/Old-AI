"""Modular ports of the legacy 079 command services.

This module contains real, bounded handlers for the command families that do
not belong in the graph or neural implementation. It never evaluates shell
strings, never runs downloaded text, and confines file operations to v2/data.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from .vocabboot import DATA, ROOT, bootstrap
from .network import AssociativeNetwork, tokenize
from .ingest import ingest
from .learning import learn_url, learn_wikipedia, fetch_text
from .neural import train as neural_train, status as neural_status

LEGACY = DATA / "legacy"
LAB = DATA / "lab"
SOURCES = DATA / "source.txt"
SYNTAX = DATA / "syntax_vocab.txt"
PYVOC = DATA / "pyvoc.jsonl"
GOALS = DATA / "goals.json"
ACTIONS = DATA / "actions.log"
BACKUPS = DATA / "backups"
MAX_TEXT = 500_000

def _read(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return default

def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)

def _append(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(value.rstrip("\n") + "\n")

def _log(tag, detail):
    _append(ACTIONS, f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{tag}] {detail}")

def _safe_data_path(raw: str) -> Path:
    candidate = (DATA / raw).resolve()
    root = DATA.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("File operations are restricted to v2/data.")
    return candidate

def _trusted_sources():
    bootstrap()
    if not SOURCES.exists():
        SOURCES.write_text("# One trusted HTTPS base URL per line.\nhttps://en.wikipedia.org/\n", encoding="utf-8")
    result = []
    for line in SOURCES.read_text(encoding="utf-8", errors="replace").splitlines():
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        p = urllib.parse.urlparse(value)
        if p.scheme == "https" and p.hostname and not p.username and not p.password and not p.query and not p.fragment:
            result.append((p.hostname.lower(), p.path.rstrip("/") or "/"))
    return result

def _is_trusted(url):
    p = urllib.parse.urlparse(url)
    if p.scheme != "https" or not p.hostname:
        return False
    host = p.hostname.lower()
    for allowed_host, allowed_path in _trusted_sources():
        host_ok = host == allowed_host or host.endswith("." + allowed_host)
        path_ok = allowed_path == "/" or p.path == allowed_path or p.path.startswith(allowed_path + "/")
        if host_ok and path_ok:
            return True
    return False

class _SearchParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._href = None
        self._text = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            attrs = dict(attrs)
            href = attrs.get("href", "")
            if href:
                self._href = href
                self._text = []
    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data)
    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            href = self._href
            title = " ".join(" ".join(self._text).split())
            self._href = None
            if "uddg=" in href:
                try:
                    href = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [href])[0]
                except Exception:
                    pass
            if title and href.startswith("https://"):
                self.results.append((title[:180], href))

def _web_search(query):
    if not query.strip():
        return "Usage: web search QUERY"
    errors = []
    for endpoint in ("https://html.duckduckgo.com/html/?", "https://lite.duckduckgo.com/lite/?"):
        url = endpoint + urllib.parse.urlencode({"q": query})
        req = urllib.request.Request(url, headers={"User-Agent": "SCP-079-Tree/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                html = response.read(1_000_000).decode("utf-8", "replace")
            parser = _SearchParser()
            parser.feed(html)
            results = [(title, link) for title, link in parser.results if _is_trusted(link)]
            if results:
                return "\n".join(f"{i}. {title}\n   {link}" for i, (title, link) in enumerate(results[:8], 1))
            errors.append("No search results matched source.txt.")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    return "Search failed:\n" + "\n".join(errors)

def _learn_search(query):
    # Search is constrained by source.txt. Each selected page is then fetched
    # through learning.py's public-HTTPS and size checks.
    results = _web_search(query)
    links = re.findall(r"^\s+(https://\S+)$", results, re.M)
    if not links:
        return results + "\nNo trusted pages were imported."
    learned = 0
    notes = []
    for link in links[:3]:
        try:
            item = learn_url(link)
            learned += item["sentences_added"]
            notes.append(f"{item['url']}: {item['sentences_added']} sentences")
        except Exception as exc:
            notes.append(f"{link}: {type(exc).__name__}: {exc}")
    return "\n".join(notes) + f"\nLearned {learned} new sentences."

def _goals():
    return _read(GOALS, {"next_id": 1, "goals": []})

def _goal_command(arg):
    data = _goals()
    low = arg.strip().lower()
    if low in ("", "list", "show"):
        return "\n".join(f"{g['id']}. [{'x' if g.get('done') else ' '}] {g['title']}" for g in data["goals"]) or "No goals."
    if low == "next":
        item = next((g for g in data["goals"] if not g.get("done")), None)
        return f"Next goal: {item['id']}. {item['title']}" if item else "No pending goals."
    if low.startswith("add "):
        title = arg[4:].strip()
        if len(title) < 3:
            return "A goal needs at least three characters."
        item = {"id": int(data.get("next_id", 1)), "title": title[:300], "done": False, "created_at": time.time()}
        data["next_id"] = item["id"] + 1
        data["goals"].append(item)
        _write(GOALS, data)
        return f"Goal added with ID {item['id']}."
    if low.startswith("done "):
        try:
            ident = int(low.split()[1])
        except (ValueError, IndexError):
            return "Use: goal done ID"
        for item in data["goals"]:
            if int(item["id"]) == ident:
                item["done"] = True
                item["completed_at"] = time.time()
                _write(GOALS, data)
                return "Goal marked done."
        return "Goal ID not found."
    return "Use: goals | goal next | goal add TITLE | goal done ID"

def _auto_goal(engine, arg):
    config = engine.config
    low = arg.strip().lower()
    if low in ("", "status"):
        progress = _read(GOALS, {}).get("auto_training", {})
        level = int(progress.get("level", 1))
        done = len(progress.get("completed_signatures", []))
        return (f"Automatic goal training: {'ON' if config.get('auto_goal') else 'OFF'}; "
                f"interval {config.get('goal_interval', 20)}s; level {level}/7; "
                f"objectives {done}/10; score {progress.get('score', 0)}; "
                f"runs {progress.get('runs', 0)}.")
    if low == "on":
        config["auto_goal"] = True
        _write(DATA / "config.json", config)
        engine.start_auto_goals()
        return "Automatic goal training enabled."
    if low == "off":
        config["auto_goal"] = False
        _write(DATA / "config.json", config)
        engine.stop_auto_goals()
        return "Automatic goal training disabled."
    if low.startswith("interval "):
        try:
            seconds = int(low.split()[1])
        except (ValueError, IndexError):
            return "Use auto goal interval 20."
        if not 10 <= seconds <= 3600:
            return "Choose an interval from 10 to 3600 seconds."
        config["goal_interval"] = seconds
        _write(DATA / "config.json", config)
        engine.restart_auto_goals()
        return f"Automatic goal interval set to {seconds}s."
    return "Use auto goal on/off/status or auto goal interval SECONDS."

def _generate_python(message):
    """Generate only bounded, deterministic Python templates from task language."""
    text = message.strip()
    m = re.search(r"""print the text ["'](.+?)["'] once""", text, re.I)
    if m:
        return "print(" + repr(m.group(1)) + ")\n"
    m = re.search(r"""assign the text ["'](.+?)["'] to variable (\w+) and print \2""", text, re.I)
    if m:
        return f"{m.group(2)} = {m.group(1)!r}\nprint({m.group(2)})\n"
    m = re.search(r"""assign integer (-?\d+) to (\w+), add (-?\d+), and print the result""", text, re.I)
    if m:
        value, name, addend = int(m.group(1)), m.group(2), int(m.group(3))
        return f"{name} = {value}\n{name} += {addend}\nprint({name})\n"
    m = re.search(r"""create a boolean variable named (\w+) with value (True|False) and print it""", text, re.I)
    if m:
        return f"{m.group(1)} = {m.group(2).title()}\nprint({m.group(1)})\n"
    m = re.search(r"""if (-?\d+) is greater than (-?\d+), print ["'](.+?)["']; otherwise print ["'](.+?)["']""", text, re.I)
    if m:
        first, second = int(m.group(1)), int(m.group(2))
        return (f"first = {first}\nsecond = {second}\n"
                f"if first > second:\n    print({m.group(3)!r})\n"
                f"else:\n    print({m.group(4)!r})\n")
    m = re.search(r"""print integers from 0 through (\d+) minus 1 using a for loop""", text, re.I)
    if m:
        end = int(m.group(1))
        if not 1 <= end <= 1000: return None
        return f"for number in range({end}):\n    print(number)\n"
    m = re.search(r"""(?:print|display|output)s? (?:every )?(?:the )?(?:integer|number)s? from (-?\d+) to (-?\d+), inclusive, using (?:a )?(?:for )?loop""", text, re.I)
    if not m:
        m = re.search(r"""print every integer from (-?\d+) to (-?\d+) inclusive using range""", text, re.I)
    if m:
        first, last = int(m.group(1)), int(m.group(2))
        if abs(last-first) > 1000: return None
        step = 1 if last >= first else -1
        return f"for number in range({first}, {last + step}, {step}):\n    print(number)\n"
    m = re.search(r"""(?:print|display|output)s? (?:the )?(?:word|text)?\s*["'](.+?)["'] (?:exactly )?(\d+) times""", text, re.I)
    if m:
        phrase, count = m.group(1), int(m.group(2))
        if not 1 <= count <= 1000: return None
        return f"for _ in range({count}):\n    print({phrase!r})\n"
    m = re.search(r"""(?:calculate )?(?:the )?sum (?:of )?(?:all )?(?:integers|numbers) from (-?\d+) to (-?\d+)(?: using a loop)?""", text, re.I)
    if m:
        first, last = int(m.group(1)), int(m.group(2))
        if abs(last-first) > 1000: return None
        step = 1 if last >= first else -1
        return (f"total = 0\nfor number in range({first}, {last + step}, {step}):\n"
                "    total += number\nprint(total)\n")
    m = re.search(r"""(?:calculate )?(?:the )?sum (?:of )?even (?:integers|numbers) from (-?\d+) to (-?\d+)""", text, re.I)
    if m:
        first, last = int(m.group(1)), int(m.group(2))
        if abs(last-first) > 1000: return None
        step = 1 if last >= first else -1
        return (f"total = 0\nfor number in range({first}, {last + step}, {step}):\n"
                "    if number % 2 == 0:\n        total += number\nprint(total)\n")
    m = re.search(r"""count multiples of (\d+) from (-?\d+) to (-?\d+)""", text, re.I)
    if m:
        divisor, first, last = map(int, m.groups())
        if divisor == 0 or abs(last-first) > 1000: return None
        step = 1 if last >= first else -1
        return (f"count = 0\nfor number in range({first}, {last + step}, {step}):\n"
                f"    if number % {divisor} == 0:\n        count += 1\nprint(count)\n")
    m = re.search(r"""factorial of (\d+)""", text, re.I)
    if m:
        value = int(m.group(1))
        if value > 100: return None
        return ("result = 1\nfor factor in range(2, " + str(value + 1) +
                "):\n    result *= factor\nprint(result)\n")
    m = re.search(r"""calculate (?:the )?expression (.+)""", text, re.I)
    if m:
        expr = m.group(1).strip().rstrip("?.!")
        try:
            tree = ast.parse(expr, mode="eval")
            allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
                       ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub, ast.Load)
            for node in ast.walk(tree):
                if not isinstance(node, allowed): return None
                if isinstance(node, ast.Constant):
                    if isinstance(node.value, bool) or not isinstance(node.value, (int, float)): return None
                    if abs(node.value) > 1_000_000_000: return None
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                    if not isinstance(node.right, ast.Constant) or abs(node.right.value) > 12: return None
            return "answer = " + expr + "\nprint(answer)\n"
        except SyntaxError:
            return None
    return None
    return None

def _build_goal_curriculum():
    exercises = []
    words = ["memory", "orbit", "signal", "archive", "nebula", "sensor", "circuit", "sequence", "module", "pinniped"]
    for index in range(10):
        seed = 31 + index * 7
        if index == 0:
            prompt = f'Print the text "{words[index]}" once.'
            expected = words[index] + "\n"; required = ["Call"]; name = "print function"
        elif index == 1:
            prompt = f'Assign the text "{words[index]}" to variable message and print message.'
            expected = words[index] + "\n"; required = ["Assign", "Name", "Call"]; name = "string variable"
        elif index == 2:
            value, addend = 4 + seed % 8, 2 + index
            prompt = f"Assign integer {value} to number, add {addend}, and print the result."
            expected = str(value + addend) + "\n"; required = ["Assign", "AugAssign", "Name", "Call"]; name = "integer variable and update"
        elif index == 3:
            truth = "True" if index % 2 else "False"
            prompt = f"Create a boolean variable named ready with value {truth} and print it."
            expected = truth + "\n"; required = ["Assign", "Constant", "Call"]; name = "boolean value"
        elif index == 4:
            first, second = 12 + index, 4 + index
            prompt = f'If {first} is greater than {second}, print "yes"; otherwise print "no".'
            expected = "yes\n" if first > second else "no\n"; required = ["If", "Compare", "Assign", "Call"]; name = "if and else"
        elif index == 5:
            end = 3 + index
            prompt = f"Print integers from 0 through {end} minus 1 using a for loop."
            expected = "".join(str(n) + "\n" for n in range(end)); required = ["For", "Call", "Name"]; name = "for loop"
        elif index == 6:
            first, last = index - 2, index + 3
            prompt = f"Print every integer from {first} to {last} inclusive using range."
            expected = "".join(str(n) + "\n" for n in range(first, last + 1)); required = ["For", "Call"]; name = "range and boundaries"
        elif index == 7:
            count = 3 + index
            prompt = f'Print the word "{words[index]}" exactly {count} times using a loop.'
            expected = (words[index] + "\n") * count; required = ["For", "Call"]; name = "loop repetition"
        elif index == 8:
            first, last = 2 + index, 7 + index
            prompt = f"Sum all integers from {first} to {last} using a loop."
            expected = str(sum(range(first, last + 1))) + "\n"; required = ["For", "AugAssign", "Call"]; name = "accumulator"
        else:
            first, last = 2 + index, 12 + index
            prompt = f"Sum even integers from {first} to {last} using a loop and an if condition."
            expected = str(sum(n for n in range(first, last + 1) if n % 2 == 0)) + "\n"; required = ["For", "If", "AugAssign", "Call"]; name = "combined fundamentals"
        exercises.append({"level": 1, "name": name, "prompt": prompt, "expected": expected, "required_ast": required})
    for level in range(2, 8):
        for index in range(10):
            seed = level * 17 + index * 3
            first = index + level
            last = first + 3 + (seed % 5)
            if level == 2:
                prompt = f"Print every integer from {first} to {last}, inclusive, using a loop."
                expected = "".join(str(n) + "\n" for n in range(first, last + 1)); required, name = ["For"], "inclusive range"
            elif level == 3:
                prompt = f"Calculate the sum of all integers from {first} to {last} using a loop."
                expected = str(sum(range(first, last + 1))) + "\n"; required, name = ["For", "AugAssign"], "accumulation"
            elif level == 4:
                prompt = f"Calculate the sum of even integers from {first} to {last} using a loop and a condition."
                expected = str(sum(n for n in range(first, last + 1) if n % 2 == 0)) + "\n"; required, name = ["For", "If", "AugAssign"], "loop and condition"
            elif level == 5:
                divisor = 2 + (index % 4)
                prompt = f"Count multiples of {divisor} from {first} to {last} using a loop and a condition."
                expected = str(sum(1 for n in range(first, last + 1) if n % divisor == 0)) + "\n"; required, name = ["For", "If", "AugAssign"], "conditional counting"
            elif level == 6:
                value = 2 + (seed % 10)
                prompt = f"Calculate the factorial of {value} using a loop."
                result = 1
                for factor in range(2, value + 1): result *= factor
                expected = str(result) + "\n"; required, name = ["For", "AugAssign"], "iterative algorithm"
            else:
                expression = f"{first} * {last} + {index}"
                prompt = f"Calculate the expression {expression}."
                expected = str(first * last + index) + "\n"; required, name = ["Assign"], "combined calculation"
            exercises.append({"level": level, "name": name, "prompt": prompt, "expected": expected, "required_ast": required})
    for item in exercises:
        item["signature"] = hashlib.sha256((item["prompt"] + "|" + item["expected"]).encode("utf-8")).hexdigest()
    return exercises

GOAL_CURRICULUM = _build_goal_curriculum()

def _run_goal_cycle(engine):
    data = _read(GOALS, {"next_id": 1, "goals": []})
    progress = data.setdefault("auto_training", {"level": 1, "streak": 0, "score": 0, "runs": 0, "completed_signatures": []})
    level = max(1, min(7, int(progress.get("level", 1))))
    completed = set(progress.get("completed_signatures", []))
    choices = [x for x in GOAL_CURRICULUM if x["level"] == level and x["signature"] not in completed]
    if not choices:
        choices = [x for x in GOAL_CURRICULUM if x["level"] == level]
        completed = set()
    exercise = random.choice(choices)
    source = _generate_python(exercise["prompt"])
    passed = False
    reason = "No supported procedure was generated."
    output = ""
    if source:
        try:
            tree = ast.parse(source, filename="079_goal_candidate.py")
            node_names = {type(node).__name__ for node in ast.walk(tree)}
            missing = [name for name in exercise["required_ast"] if name not in node_names]
            if missing:
                reason = "Required procedure structure missing: " + ", ".join(missing)
            else:
                LAB.mkdir(parents=True, exist_ok=True)
                target = LAB / ("goal-" + exercise["signature"][:12] + ".py")
                target.write_text(source, encoding="utf-8")
                result = subprocess.run(
                    [sys.executable, str(target)], cwd=str(LAB), capture_output=True,
                    text=True, timeout=5, check=False,
                    env={"PATH": os.environ.get("PATH", ""), "HOME": str(LAB),
                         "TMPDIR": str(LAB), "PYTHONIOENCODING": "utf-8"},
                )
                output = result.stdout[:2000]
                passed = result.returncode == 0 and result.stdout == exercise["expected"]
                reason = "Output and AST structure verified." if passed else f"Exit={result.returncode}; expected output mismatch. {result.stderr[-500:]}"
                target.unlink(missing_ok=True)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
    progress["runs"] = int(progress.get("runs", 0)) + 1
    progress["score"] = int(progress.get("score", 0)) + (10 if passed else -5)
    progress["streak"] = int(progress.get("streak", 0)) + 1 if passed else 0
    if passed:
        completed.add(exercise["signature"])
    progress["completed_signatures"] = sorted(completed)
    passed_this_level = sum(1 for item in GOAL_CURRICULUM if item["level"] == level and item["signature"] in completed)
    if passed_this_level >= 10 and level < 7:
        progress["level"] = level + 1
        progress["completed_signatures"] = []
        progress["streak"] = 0
        reason += f" All 10 objectives passed; level {level + 1} unlocked."
    data["auto_training"] = progress
    _write(GOALS, data)
    record = {"at": time.time(), "level": level, "name": exercise["name"], "prompt": exercise["prompt"],
              "generated": source or "", "expected": exercise["expected"], "output": output,
              "passed": passed, "score": progress["score"], "reason": reason}
    _append(DATA / "goal_training.jsonl", json.dumps(record, ensure_ascii=False))
    _log("AUTO_GOAL", f"level={level} exercise={exercise['name']} passed={passed} score={progress['score']}")
    return f"Level {level}: {exercise['name']} — {'PASS' if passed else 'FAIL'}; score {progress['score']}. {reason}"


def _pyvoc_list():
    if not PYVOC.exists() or not PYVOC.stat().st_size:
        return "Python reference corpus is empty."
    return PYVOC.read_text(encoding="utf-8", errors="replace")[-10000:]

def _pyvoc_add(text, source="manual-paste", label=""):
    if not text.strip():
        return "No text supplied."
    # Python reference material is data only. Store syntax validity as metadata;
    # never execute fetched or pasted source.
    try:
        ast.parse(text)
        syntax = "valid"
    except SyntaxError:
        syntax = "not a complete Python module"
    _append(PYVOC, json.dumps({"source": source, "label": label, "syntax": syntax, "text": text[:MAX_TEXT]}, ensure_ascii=False))
    return f"Stored {min(len(text), MAX_TEXT):,} characters of Python reference text ({syntax}); it was not executed."

def _lab(arg):
    LAB.mkdir(parents=True, exist_ok=True)
    low = arg.strip().lower()
    if low in ("", "files", "list"):
        names = sorted(p.name for p in LAB.iterdir())
        return "\n".join(names) if names else "Lab is empty."
    if low == "results":
        p = DATA / "experiments.jsonl"
        return p.read_text(encoding="utf-8", errors="replace")[-8000:] if p.exists() else "No lab results."
    if low in ("inspect", "review"):
        rows = []
        for p in sorted(LAB.iterdir()):
            if p.is_file():
                rows.append(f"{p.name}: {p.stat().st_size} bytes")
        return "\n".join(rows) if rows else "Lab is empty."
    if low.startswith("read "):
        try:
            p = _safe_data_path("lab/" + arg[5:].strip())
            if not p.is_file():
                return "Lab file not found."
            return p.read_text(encoding="utf-8", errors="replace")[:16000]
        except (OSError, ValueError) as exc:
            return f"Cannot read lab file: {exc}"
    if low in ("on", "off"):
        config = _read(DATA / "config.json", {})
        config["lab_enabled"] = low == "on"
        _write(DATA / "config.json", config)
        return f"Lab experiments {'enabled' if low == 'on' else 'disabled'}."
    if low.startswith("add recipe ") or low.startswith("add instruction "):
        recipe = arg.split(None, 2)[2].strip()
        _append(DATA / "lab_recipes.txt", recipe)
        return "Recipe saved as inert lab text; it is not executable."
    if low.startswith("do "):
        task = arg[3:].strip()
        if not task:
            return "Describe a lab task."
        _append(DATA / "experiments.jsonl", json.dumps({"task": task[:500], "status": "queued-for-review", "at": time.time()}, ensure_ascii=False))
        return "Experiment recorded for review. No arbitrary command was executed."
    return "Lab commands: lab on/off | files | inspect | results | read FILE | review | do DESCRIPTION"

def _candidate_test():
    LAB.mkdir(parents=True, exist_ok=True)
    candidate = LAB / "079_candidate.py"
    if not candidate.is_file():
        return "No candidate found. Put a Python candidate at v2/data/lab/079_candidate.py."
    source = candidate.read_text(encoding="utf-8", errors="replace")
    try:
        compile(source, str(candidate), "exec")
    except SyntaxError as exc:
        result = {"passed": False, "error": f"line {exc.lineno}: {exc.msg}", "at": time.time()}
        _write(LAB / "candidate_test.json", result)
        return "Candidate test FAILED: " + result["error"]
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    result = {"passed": True, "syntax": "valid", "sha256": digest, "bytes": len(source.encode("utf-8")), "at": time.time(),
              "note": "Syntax-only test. Candidate code was not executed."}
    _write(LAB / "candidate_test.json", result)
    return f"Candidate syntax test PASSED. SHA-256: {digest}. Runtime behavior has not been tested."

def _candidate_upgrade(arg):
    result = _read(LAB / "candidate_test.json", {})
    if not result.get("passed"):
        return "Upgrade blocked: candidate must pass candidate test first."
    if arg.strip() != "confirm " + result.get("sha256", ""):
        return "Promotion requires a separate explicit confirmation: candidate upgrade confirm " + result.get("sha256", "")
    # Promotion is an archived release artifact, not an overwrite of active code.
    source = LAB / "079_candidate.py"
    if not source.is_file():
        return "Candidate file disappeared; promotion cancelled."
    release = DATA / "releases" / ("candidate-" + result["sha256"][:12] + ".py")
    release.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, release)
    _log("CANDIDATE", f"archived tested candidate to {release.relative_to(DATA)}")
    return f"Candidate archived as {release.relative_to(DATA)}. Active runtime was not overwritten; review and merge it manually."

def _votes(engine, arg):
    match = re.fullmatch(r"\s*([+-]?\d+)\s*", arg)
    if not match:
        return "Use reward +5 or reward -5 (scores from 1 to 10)."
    amount = int(match.group(1))
    if amount == 0 or abs(amount) > 10:
        return "Choose a feedback score from -10 to -1 or +1 to +10."
    if not engine.last_answer:
        return "There is no previous answer to rate."
    data = _read(DATA / "votes.json", {"answers": {}, "ratings": []})
    answers = data.setdefault("answers", {})
    answer = engine.last_answer[:1000]
    answers[answer] = int(answers.get(answer, 0)) + amount
    data.setdefault("ratings", []).append({"score": amount, "answer_hash": hashlib.sha256(answer.encode()).hexdigest(), "at": time.time()})
    data["ratings"] = data["ratings"][-1000:]
    _write(DATA / "votes.json", data)
    return f"Recorded feedback {amount:+d} for the previous answer."

def _create_backup():
    BACKUPS.mkdir(parents=True, exist_ok=True)
    target = BACKUPS / (time.strftime("data-%Y%m%d-%H%M%S") + f"-{time.time_ns()}.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in DATA.rglob("*"):
            if path.is_file() and BACKUPS not in path.parents:
                archive.write(path, path.relative_to(DATA))
    return target

def _self_command(engine, arg):
    low = arg.strip().lower()
    if low in ("", "help"):
        return ("self status | self inspect | self backup | self test | self log | "
                "self set KEY VALUE | self patch FILE | self restore\n"
                "Executable self-modification is not enabled; patches stay in the lab until reviewed.")
    if low == "status":
        return json.dumps({"graph": engine.net.stats(), "neural": neural_status(),
                           "auto": engine.config.get("auto", False),
                           "auto_goal": engine.config.get("auto_goal", False)}, indent=2)
    if low in ("inspect", "backup", "test", "log"):
        if low == "inspect":
            files = sorted(str(p.relative_to(DATA)) for p in DATA.rglob("*") if p.is_file())
            return "\n".join(files[:250]) or "No data files."
        if low == "log":
            return ACTIONS.read_text(encoding="utf-8", errors="replace")[-12000:] if ACTIONS.exists() else "Action log is empty."
        if low == "test":
            checks = []
            for name in ("network.py", "commands.py", "runtime.py", "learning.py", "lifecycle.py", "legacy_commands.py"):
                path = Path(__file__).resolve().parent / name
                try:
                    compile(path.read_text(encoding="utf-8"), str(path), "exec")
                    checks.append(f"{name}: syntax OK")
                except Exception as exc:
                    checks.append(f"{name}: FAILED ({type(exc).__name__}: {exc})")
            return "\n".join(checks)
        if low == "backup":
            target = _create_backup()
            return f"Data backup created: {target.relative_to(DATA)}"
    if low.startswith("set "):
        parts = arg.split(None, 2)
        if len(parts) != 3:
            return "Use: self set KEY VALUE"
        key, value = parts[1], parts[2]
        if key not in {"auto", "auto_goal", "lab_enabled"}:
            return "Allowed settings: auto, auto_goal, lab_enabled."
        engine.config[key] = value.lower() in {"on", "true", "1", "yes"}
        _write(DATA / "config.json", engine.config)
        return f"Setting {key} saved as {engine.config[key]}."
    if low.startswith("patch "):
        payload = arg[6:].split("|", 2)
        if len(payload) != 3 or not all(x.strip() for x in payload):
            return "Use: self patch FILE | OLD TEXT | NEW TEXT"
        try:
            target = _safe_data_path("lab/" + payload[0].strip())
            old_text, new_text = payload[1].strip(), payload[2].strip()
            if not target.is_file():
                return "Lab target not found."
            original = target.read_text(encoding="utf-8")
            if old_text not in original:
                return "Patch not applied: OLD TEXT was not found."
            updated = original.replace(old_text, new_text, 1)
            if target.suffix == ".py":
                compile(updated, str(target), "exec")
            shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_text(updated, encoding="utf-8")
            tmp.replace(target)
            _log("SELF_PATCH", f"patched lab-only file {target.name}")
            return f"Patch applied to lab/{target.name}; a .bak copy was saved. Active runtime files are untouched."
        except (OSError, SyntaxError, ValueError) as exc:
            return f"Patch rejected: {type(exc).__name__}: {exc}"
    if low == "restore" or low.startswith("restore "):
        parts = arg.split(None, 2)
        if len(parts) == 1:
            backups = sorted(p.name for p in BACKUPS.glob("*.zip"))
            return "Backups:\n" + ("\n".join(backups) if backups else "(none)") + "\nUse self restore confirm FILENAME."
        if len(parts) != 3 or parts[1].lower() != "confirm":
            return "Use: self restore confirm BACKUP.zip"
        name = Path(parts[2]).name
        backup = BACKUPS / name
        if not backup.is_file() or backup.suffix != ".zip":
            return "Backup not found."
        try:
            with zipfile.ZipFile(backup) as archive:
                members = archive.namelist()
                for member in members:
                    dest = (DATA / member).resolve()
                    if dest != DATA.resolve() and DATA.resolve() not in dest.parents:
                        raise ValueError("archive contains an unsafe path")
                _create_backup()
                archive.extractall(DATA)
            _log("SELF_RESTORE", f"restored data backup {name}")
            return f"Data restored from {name}. Active Python source files were not changed."
        except Exception as exc:
            return f"Restore failed: {type(exc).__name__}: {exc}"
    if low.startswith("edit "):
        LAB.mkdir(parents=True, exist_ok=True)
        candidate = LAB / "079_candidate.py"
        if not candidate.exists():
            candidate.write_text('"""079-Tree lab candidate. Edit and test; this is not active code."""\n', encoding="utf-8")
        return f"Lab candidate ready at {candidate}. Edit it externally, then run candidate test."
    return "Unknown self command. Use self help."

def _shell(arg):
    try:
        parts = shlex.split(arg)
    except ValueError as exc:
        return f"Invalid shell syntax: {exc}"
    if not parts:
        return "Use shell COMMAND. Supported: pwd, ls, cat FILE, mkdir DIR, copy SRC DST, move SRC DST, delete FILE."
    cmd, *rest = parts
    try:
        if cmd == "pwd" and not rest:
            return str(DATA.resolve())
        if cmd in ("ls", "list") and len(rest) <= 1:
            path = _safe_data_path(rest[0] if rest else ".")
            if not path.is_dir():
                return "Not a directory."
            return "\n".join(sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir())) or "(empty)"
        if cmd in ("cat", "read") and len(rest) == 1:
            path = _safe_data_path(rest[0])
            if not path.is_file():
                return "File not found."
            return path.read_text(encoding="utf-8", errors="replace")[:16000]
        if cmd == "mkdir" and len(rest) == 1:
            _safe_data_path(rest[0]).mkdir(parents=True, exist_ok=True)
            return "Directory created."
        if cmd in ("copy", "cp") and len(rest) == 2:
            src, dst = (_safe_data_path(x) for x in rest)
            if not src.is_file():
                return "Source file not found."
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return "File copied."
        if cmd in ("move", "mv") and len(rest) == 2:
            src, dst = (_safe_data_path(x) for x in rest)
            if not src.exists():
                return "Source not found."
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            return "File moved."
        if cmd in ("delete", "rm") and len(rest) == 1:
            path = _safe_data_path(rest[0])
            if not path.is_file():
                return "Only individual files can be deleted; directories are protected."
            path.unlink()
            return "File deleted."
        return "Unsupported shell operation. No operating-system shell is invoked."
    except (OSError, ValueError) as exc:
        return f"File operation failed: {type(exc).__name__}: {exc}"

def _make(arg):
    prompt = arg.strip()
    if not prompt:
        return ("Use make PROMPT. Supported: print text, variables, conditions, bounded loops, "
                "sums, multiple counting, factorial, and numeric expressions.")
    source = _generate_python(prompt)
    if source:
        try:
            compile(source, "079_make.py", "exec")
        except SyntaxError as exc:
            return f"MAKE FAILED: generated syntax error on line {exc.lineno}: {exc.msg}"
        LAB.mkdir(parents=True, exist_ok=True)
        target = LAB / "079_make.py"
        target.write_text(source, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(target)], cwd=str(LAB), capture_output=True,
                text=True, timeout=3, check=False,
                env={"PATH": os.environ.get("PATH", ""), "HOME": str(LAB),
                     "TMPDIR": str(LAB), "PYTHONIOENCODING": "utf-8"},
            )
        except subprocess.TimeoutExpired:
            return f"MAKE FAILED: generated procedure exceeded 3 seconds. Saved at {target}."
        except OSError as exc:
            return f"MAKE FAILED: {type(exc).__name__}: {exc}"
        output = result.stdout[:4000] or "(no standard output)"
        error = (result.stderr or "")[-1200:]
        _log("MAKE", f"exit={result.returncode} file={target.name}")
        return (f"MAKE {'COMPLETE' if result.returncode == 0 else 'FINISHED WITH ERRORS'}.\n"
                f"Saved: {target}\nExit code: {result.returncode}\nGenerated code:\n{source}\n"
                f"Output:\n{output}" + (f"\nErrors:\n{error}" if error else ""))
    # The fallback calculator accepts numeric ASTs only.
    try:
        tree = ast.parse(prompt, mode="eval")
        allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
                   ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub, ast.Load)
        if any(not isinstance(n, allowed) for n in ast.walk(tree)):
            raise ValueError("unsupported syntax")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
                raise ValueError("only numeric constants are accepted")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if not isinstance(node.right, ast.Constant) or abs(node.right.value) > 12:
                    raise ValueError("exponent is too large")
        value = eval(compile(tree, "<079-math>", "eval"), {"__builtins__": {}}, {})
        if isinstance(value, float) and not abs(value) < 1e100:
            return "Result rejected: numeric magnitude is too large."
        return str(value)
    except Exception as exc:
        return f"MAKE FAILED: no supported template or safe arithmetic expression ({type(exc).__name__}: {exc})."

def _plain_english(engine, message):
    low = message.strip().lower()
    if low in ("list files", "show files"):
        return _shell("ls")
    if low in ("where am i", "what directory am i in"):
        return _shell("pwd")
    if low in ("how much disk space", "disk space"):
        usage = shutil.disk_usage(DATA)
        return f"Data volume: {usage.free:,} bytes free of {usage.total:,} bytes."
    if low.startswith("read "):
        return _shell("cat " + shlex.quote(message.strip()[5:]))
    if low in ("open knowledge", "open seed text"):
        path = DATA / ("knowledge.jsonl" if "knowledge" in low else "vocab_corpus.txt")
        return path.read_text(encoding="utf-8", errors="replace")[-12000:] if path.exists() else "File does not exist yet."
    if low == "edit vocab":
        return "Vocabulary corpus: v2/data/vocab_corpus.txt. Add text with vocab add or edit it externally."
    if low == "edit seed text":
        return "Seed corpus: v2/data/vocab_corpus.txt. The active bootstrap and Python source are not editable through chat."
    if low == "edit 079.py":
        return "Active 079.py is immutable through the command interface. Use a lab candidate and candidate test."
    if low.startswith("run "):
        return "Arbitrary scripts are not run by the shell command. Place a candidate in the lab and use candidate test (syntax-only)."
    return None

def dispatch_legacy(engine, message: str):
    """Return a response for a legacy command, or None when not handled."""
    bootstrap()
    raw = message.strip()
    low = raw.lower()
    if not raw:
        return ""
    if low in ("ingest", "/ingest"):
        return "__PASTE_INGEST__"
    if low in ("help", "/help"):
        return None  # primary help is maintained by CommandEngine
    if low.startswith("make "):
        return _make(raw[5:])
    if low == "make":
        return _make("")
    if low == "train":
        p = DATA / "vocab_corpus.txt"
        text = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
        if not text.strip():
            return "Training skipped: vocabulary corpus is empty."
        result = ingest(text)
        neural = neural_train(text, source="manual-train")
        return f"Training complete. Graph: {result}; neural: {neural}."
    if low.startswith("auto goal"):
        return _auto_goal(engine, raw[9:].strip())
    if low == "goals":
        return _goal_command("list")
    if low == "goal" or low.startswith("goal "):
        return _goal_command(raw[4:].strip())
    if low.startswith("task "):
        return _goal_command("add " + raw[5:].strip())
    if low.startswith("web search "):
        return _web_search(raw[11:].strip())
    if low == "web" or low.startswith("web "):
        return "Use: web search QUERY"
    if low.startswith("learn "):
        query = raw[6:].strip()
        if query.lower().startswith("wiki "):
            topics = [x.strip() for x in query[5:].split(",") if x.strip()][:10]
            results = []
            for topic in topics:
                try:
                    result = learn_wikipedia(topic)
                    neural_train(topic + " " + result["title"], source="wikipedia")
                    results.append(f"{result['title']}: {result['sentences_added']} new sentences")
                except Exception as exc:
                    results.append(f"{topic}: {type(exc).__name__}: {exc}")
            return "\n".join(results) if results else "Use learn wiki TOPIC."
        if query.startswith("https://"):
            try:
                result = learn_url(query)
                neural_train(query, source="web")
                return f"Learned {result['sentences_added']} sentences from {result['url']}."
            except Exception as exc:
                return f"Learning failed: {type(exc).__name__}: {exc}"
        return _learn_search(query)
    if low == "source":
        _trusted_sources()
        return f"Trusted-source list: {SOURCES}. Add one HTTPS base URL per line; search results are filtered against it."
    if low == "syntax":
        if not SYNTAX.exists():
            SYNTAX.write_text("# Command patterns and syntax notes; one entry per line.\n", encoding="utf-8")
        return SYNTAX.read_text(encoding="utf-8", errors="replace")[-10000:] or "Syntax vocabulary is empty."
    if low == "edit syntax vocab":
        SYNTAX.parent.mkdir(parents=True, exist_ok=True)
        return f"Edit {SYNTAX} externally, then run syntax to inspect it."
    if low.startswith("learn command "):
        payload = raw[14:].split("|")
        if len(payload) != 3 or not all(x.strip() for x in payload):
            return "Use: learn command NAME | TEMPLATE | DESCRIPTION"
        data = _read(DATA / "command_templates.json", {})
        data[payload[0].strip().lower()] = {"template": payload[1].strip(), "description": payload[2].strip(), "executable": False}
        _write(DATA / "command_templates.json", data)
        return "Command template stored as non-executable data. It does not create a handler."
    if low.startswith(("reward ", "vote ", "rate ")):
        return _votes(engine, raw.split(None, 1)[1])
    if re.fullmatch(r"[+-]\d+", low):
        return _votes(engine, raw)
    if low.startswith("auto edit "):
        value = low.endswith("on")
        if low not in ("auto edit on", "auto edit off"):
            return "Use auto edit on/off."
        engine.config["auto_edit"] = value
        _write(DATA / "config.json", engine.config)
        return "Auto-edit preference saved. Active executable files still require a reviewed manual change."
    if low == "auto" or low.startswith("auto "):
        arg = low[5:].strip()
        if arg == "on":
            engine.config["auto"] = True
            _write(DATA / "config.json", engine.config)
            return "Auto learning ON. One queued curiosity topic will be researched after an eligible turn."
        if arg == "off":
            engine.config["auto"] = False
            _write(DATA / "config.json", engine.config)
            return "Auto learning OFF."
        return f"Auto learning: {'ON' if engine.config.get('auto') else 'OFF'}; auto edit: {'ON' if engine.config.get('auto_edit') else 'OFF'}."
    if low == "direct on" or low == "direct off":
        engine.config["direct"] = low.endswith("on")
        _write(DATA / "config.json", engine.config)
        return "Direct mode is recorded, but arbitrary shell commands remain disabled."
    if low == "log":
        return ACTIONS.read_text(encoding="utf-8", errors="replace")[-12000:] if ACTIONS.exists() else "Action log is empty."
    if low == "history":
        return "\n".join(f"{i+1}. {x}" for i, x in enumerate(engine.history[-50:])) or "No recent history."
    if low == "clear history":
        engine.history.clear()
        return "In-memory conversation history cleared."
    if low == "context":
        return f"Active branch: {getattr(engine, 'branch', 'vocabulary_conversations')}\nGraph: {engine.net.stats()}\nNeural: {neural_status()}"
    if low == "knowledge":
        p = DATA / "knowledge.jsonl"
        return f"Stored knowledge records: {len(p.read_text(encoding='utf-8').splitlines()) if p.exists() else 0}"
    if low.startswith("forget "):
        term = low[7:].strip()
        p = DATA / "knowledge.jsonl"
        if not term or not p.exists():
            return "No matching knowledge records."
        rows = []
        removed = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if term in item.get("text", "").lower():
                removed += 1
            else:
                rows.append(item)
        _write(p, rows) if p.suffix == ".json" else p.write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows), encoding="utf-8")
        return f"Removed {removed} knowledge record(s). Graph and neural associations are retained."
    if low.startswith("unteach "):
        term = low[8:].strip()
        p = DATA / "training_pairs.jsonl"
        if not p.exists():
            return "No training pairs exist."
        kept, removed = [], 0
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if term in (item.get("q", "") + " " + item.get("a", "")).lower():
                removed += 1
            else:
                kept.append(item)
        p.write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in kept), encoding="utf-8")
        return f"Removed {removed} matching training pair(s); graph and neural weights remain as historical associations."
    if low == "pyvoc" or low.startswith("pyvoc "):
        arg = raw[5:].strip()
        if arg.lower() == "list":
            return _pyvoc_list()
        if arg.lower() == "paste":
            return "__PASTE_PYVOC__"
        if arg.lower().startswith("fetch "):
            try:
                text, size, url = fetch_text(arg[6:].strip())
                return _pyvoc_add(text, source=url)
            except Exception as exc:
                return f"Python corpus fetch failed: {type(exc).__name__}: {exc}"
        if arg.lower().startswith("paste "):
            return "__PASTE_PYVOC__"
        return "Use pyvoc list | pyvoc paste | pyvoc fetch HTTPS_URL."
    if low == "lab" or low.startswith("lab "):
        return _lab(raw[3:].strip())
    if low == "candidate test":
        return _candidate_test()
    if low == "candidate upgrade":
        return _candidate_upgrade("")
    if low.startswith("candidate upgrade "):
        return _candidate_upgrade(raw[len("candidate upgrade "):])
    if low == "self" or low.startswith("self "):
        return _self_command(engine, raw[4:].strip())
    if low.startswith("shell "):
        return _shell(raw[6:])
    if low.startswith("open ") or low.startswith("edit ") or low in ("list files", "show files", "where am i", "how much disk space", "disk space") or low.startswith("read ") or low.startswith("run "):
        return _plain_english(engine, raw)
    if low == "/079-thought" or low == "079-thought":
        return f"Intent diagnostics: tokens={tokenize(raw)}; graph={engine.net.stats()}; neural_branches={list(neural_status().get('branches', {}))}"
    if low.startswith("/"):
        return "Unknown command. Type /help."
    return None
