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
        return f"Automatic goal training: {'ON' if config.get('auto_goal') else 'OFF'}; interval {config.get('goal_interval', 20)}s."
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

def _run_goal_cycle(engine):
    data = _goals()
    goal = next((g for g in data["goals"] if not g.get("done")), None)
    if not goal:
        return "No pending goals."
    title = goal["title"]
    # A bounded study cycle: learn a topic only when the goal explicitly asks
    # for a factual topic; otherwise create a small, inspectable practice record.
    if title.lower().startswith(("learn ", "research ")):
        topic = re.sub(r"^(learn|research)\s+", "", title, flags=re.I)
        result = learn_wikipedia(topic)
        neural_train(topic + " " + result["title"], source="auto-goal")
        note = f"researched {result['title']} ({result['sentences_added']} new sentences)"
    else:
        text = f"Objective: {title}. This is a planning example for the 079-Tree objective queue."
        ingest(text)
        neural_train(text, source="auto-goal")
        note = "recorded a planning example in graph and neural branches"
    _append(DATA / "goal_training.jsonl", json.dumps({"goal_id": goal["id"], "title": title, "result": note, "at": time.time()}, ensure_ascii=False))
    return f"Goal cycle: {note}. The goal remains pending until you mark it done."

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
    target = BACKUPS / time.strftime("data-%Y%m%d-%H%M%S.zip")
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
            for name in ("network.py", "commands.py", "runtime.py", "learning.py", "lifecycle.py"):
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
            if not target.is_file():
                return "Lab target not found."
            original = target.read_text(encoding="utf-8")
            if payload[1] not in original:
                return "Patch not applied: OLD TEXT was not found."
            updated = original.replace(payload[1], payload[2], 1)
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
        return "Use make PROMPT. Examples: print the text 'hello' once; print integers from 1 to 5."
    source = None
    m = re.search(r"""print (?:the text )?["'](.+?)["'](?: once)?$""", prompt, re.I)
    if m:
        source = "print(" + repr(m.group(1)) + ")\n"
    if source is None:
        m = re.search(r"""print (?:integers|numbers) from (-?\d+) to (-?\d+)(?: inclusive)?$""", prompt, re.I)
        if m:
            first, last = map(int, m.groups())
            if abs(last-first) > 999:
                return "MAKE FAILED: range is limited to 1,000 values."
            step = 1 if last >= first else -1
            source = f"for number in range({first}, {last + step}, {step}):\n    print(number)\n"
    if source is None:
        m = re.search(r"""print ["'](.+?)["'] (\d+) times$""", prompt, re.I)
        if m:
            count = int(m.group(2))
            if not 1 <= count <= 1000:
                return "MAKE FAILED: repeat count must be 1..1000."
            source = f"for _ in range({count}):\n    print({m.group(1)!r})\n"
    if source is None:
        m = re.search(r"""factorial of (\d+)$""", prompt, re.I)
        if m:
            value = int(m.group(1))
            if value > 100:
                return "MAKE FAILED: factorial input is limited to 100."
            source = f"result = 1\nfor factor in range(2, {value + 1}):\n    result *= factor\nprint(result)\n"
    if source is None:
        return "MAKE FAILED: no supported code template matched. Supported: print text, bounded integer ranges, repeats, and factorial."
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
        return f"MAKE FAILED: generated program exceeded 3 seconds. Saved at {target}."
    except OSError as exc:
        return f"MAKE FAILED: {type(exc).__name__}: {exc}"
    output = result.stdout[:4000] or "(no standard output)"
    error = (result.stderr or "")[-1200:]
    _log("MAKE", f"exit={result.returncode} file={target.name}")
    return (f"MAKE {'COMPLETE' if result.returncode == 0 else 'FINISHED WITH ERRORS'}.\n"
            f"Saved: {target}\nExit code: {result.returncode}\nGenerated code:\n{source}\n"
            f"Output:\n{output}" + (f"\nErrors:\n{error}" if error else ""))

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
    if low.startswith("pyvoc"):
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
    if low.startswith("lab"):
        return _lab(raw[3:].strip())
    if low == "candidate test":
        return _candidate_test()
    if low == "candidate upgrade":
        return _candidate_upgrade("")
    if low.startswith("candidate upgrade "):
        return _candidate_upgrade(raw[len("candidate upgrade "):])
    if low.startswith("self"):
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
