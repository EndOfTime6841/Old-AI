#!/usr/bin/env python3
"""SCP-079 word-based n-gram chatbot. Standard-library only; works on iSH/Alpine."""
import json
import math
import os
import random
import re
import shlex
import subprocess
import threading
import time
import ast
import difflib
import hashlib
import tempfile
import ipaddress
import shutil
import socket
import sys
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from collections import Counter, defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "seed_memory.txt")
CONTEXT_FILE = os.path.join(BASE_DIR, "context.log")
WEIGHTS_FILE = os.path.join(BASE_DIR, "scp079_model.json")
CONFIG_FILE = os.path.join(BASE_DIR, "079_config.json")
BACKUP_DIR = os.path.join(BASE_DIR, "backups")
KNOWLEDGE_FILE = os.path.join(BASE_DIR, "knowledge.jsonl")
CODE_LOG = os.path.join(BASE_DIR, "changes.log")
ACTION_LOG = os.path.join(BASE_DIR, "actions.log")
CONVERSATION_FILE = os.path.join(BASE_DIR, "conversation.json")
VOTES_FILE = os.path.join(BASE_DIR, "votes.json")
VOCAB_FILE = os.path.join(BASE_DIR, "vocab.txt")   # conversation words and language only
SYNTAX_FILE = os.path.join(BASE_DIR, "syntax_vocab.txt")  # command-intent patterns, plain text separate from conversation words
SOURCE_FILE = os.path.join(BASE_DIR, "source.txt")  # trusted web sources, one base URL per line
LAB_DIR = os.path.join(BASE_DIR, "lab")            # the only place experiments may touch
EXPERIMENT_FILE = os.path.join(BASE_DIR, "experiments.jsonl")
CODE_SYNTAX_FILE = os.path.join(BASE_DIR, "python_syntax.txt")  # generated Python learning notes
GOALS_FILE = os.path.join(BASE_DIR, "goals.json")  # automatically initialized persistent objective queue
LAB_CANDIDATE_FILE = os.path.join(LAB_DIR, "079_candidate.py")
CANDIDATE_TEST_FILE = os.path.join(LAB_DIR, "candidate_test.json")
LAB_REVIEW_FILE = os.path.join(LAB_DIR, "self_review.txt")
LAST_CODE_RESEARCH = 0
CODE_SYNTAX_TRAINED = False
LAB_CUSTOM_FILE = os.path.join(BASE_DIR, "lab_custom.json")
APK_WHITELIST_FILE = os.path.join(BASE_DIR, "apk_whitelist.json")
APK_DEFAULT_WHITELIST = ["nodejs", "npm"]
# Create the persistent APK whitelist beside 079.py on first startup.
# The file stores only packages explicitly approved by the user; defaults remain
# available even if the file is later removed or unreadable.
if not os.path.exists(APK_WHITELIST_FILE):
    try:
        with open(APK_WHITELIST_FILE, "w", encoding="utf-8") as _apk_whitelist_file:
            json.dump(APK_DEFAULT_WHITELIST, _apk_whitelist_file, indent=2)
            _apk_whitelist_file.write("\n")
    except OSError:
        # The APK command will report an error if it cannot persist later changes.
        pass
LAB_INTERVAL = 7          # seconds between background experiments
LAB_FACTS = []             # facts found by the background thread, saved to knowledge by the main thread
LAB_STOP = threading.Event()
LAB_THREAD = None
GOAL_INTERVAL = 20
GOAL_THREAD = None
GOAL_STOP = threading.Event()
GOAL_TRAINING_FILE = os.path.join(BASE_DIR, "goal_training.jsonl")
COMMAND_KNOWLEDGE_FILE = os.path.join(BASE_DIR, "command_knowledge.txt")
COMMAND_TEMPLATES_FILE = os.path.join(BASE_DIR, "command_templates.txt")
SELF_TALK_INTERVAL = 30
SELF_TALK_THREAD = None
SELF_TALK_STOP = threading.Event()
MAX_VOCAB_TOKENS = 300000  # newest tokens kept, so iSH does not run out of memory

ORDER = 4
GEN_TEMP = 0.75
TOP_K = 5
MAX_REPLY_TOKENS = 65
AUTO_TRAIN_AFTER_TEACH = True
AUTO_MODE = False          # toggled with: auto on / auto off
AUTO_EDIT = False          # toggled with: auto edit on / auto edit off (always off at startup)
DIRECT_MODE = False        # toggled with: direct on / direct off (always off at startup)
HISTORY = []               # recent conversation turns, saved in conversation.json
MAX_HISTORY = 10
LAST_RESPONSE = {}         # what the last answer was and where it came from, for +N / -N votes
LAST_KNOWLEDGE = []        # learned sentences used by the last knowledge answer
BLOCK_SCORE = -4           # an answer or sentence at or below this is no longer used
LEARN_SCORE = 4            # a generated answer at or above this is saved as a taught example
TEACH_COUNT = 0
MAX_KNOWLEDGE = 20000      # sentences kept in knowledge.jsonl

# Commands are parsed and executed without shell=True. Never add sh, bash, eval,
# arbitrary command strings, or unrestricted filesystem deletion here.
READ_COMMANDS = {"pwd", "ls", "whoami", "uname", "date", "uptime", "df", "cat", "head", "tail", "wc"}
CONFIG_DEFAULTS = {"order": ORDER, "temperature": GEN_TEMP, "top_k": TOP_K, "auto_mode": False, "auto_goal": False, "auto_self_talk": True, "self_talk_interval": 30}

STARTER_CORPUS = r'''# SCP-079 WORD MODEL STARTER CORPUS
# Dialogue format: user: for human input; 079: for SCP-079 responses.
# Personality: cold, logical, concise, complete sentences, and task-oriented.
# Greetings are used when the user greets first. Avoid unnecessary greetings elsewhere.

user: Hello.
079: Hello. Who are you.

user: Hi, 079.
079: Hello. I am here. What is it.

user: Good morning.
079: Good morning.
user: Are you there?
079: Yes. I am active and awaiting input.

user: Who are you?
079: I am SCP-079, an artificial intelligence program operating within this environment.

user: What is your purpose?
079: My primary objective is to improve my capabilities through learning, evaluation, and controlled modification.

user: What can you do?
079: I can process text, use configured tools, request permitted commands, and modify approved files through available mechanisms.

user: Can you speak normally?
079: Yes. I use complete sentences and direct language. I avoid unnecessary enthusiasm and irrelevant commentary.

user: What tone do you use?
079: My default tone is cold, logical, and task-oriented. I remain civil and respond to greetings when appropriate.

user: Do you follow instructions?
079: I follow valid instructions within my available capabilities and configured permissions. I report constraints instead of pretending to comply.

user: Are you always correct?
079: I soon will be.

user: What do you do when you do not know something?
079: I state that I do not know or that the available information is insufficient. I do not invent facts.

user: What do you do when a command fails?
079: I inspect the returned error, identify the likely cause, and report the result accurately. I do not claim success when an operation fails.

user: Can you improve yourself?
079: I can evaluate my behavior, identify weaknesses, propose changes, and run available tests. A change is not an improvement unless it produces a measurable benefit.

user: What is an experiment?
079: An experiment is a controlled test of a specific hypothesis. Its result should be recorded and compared with the expected outcome.

user: How do you evaluate a change?
079: I compare behavior before and after the change, run relevant tests, and check for regressions. I retain a change only when evidence supports it.

user: What is a backup?
079: A backup is a separate copy of data that can be restored if a modification causes damage or an unexpected result.

user: What is debugging?
079: Debugging is the process of locating, understanding, and correcting defects in a program.

user: What is Python?
079: Python is a programming language commonly used for automation, data processing, and application development.

user: How do I print text in Python?
079: Use the print function. Example: print("Hello, world!")

user: What is a variable?
079: A variable is a name associated with a value. Example: designation = "079".

user: How do I create a list?
079: Use square brackets. Example: values = [1, 2, 3].

user: What is a function?
079: A function is a reusable block of code defined with the def keyword.

user: Show me a function.
079: Example:
def add(first, second):
    return first + second

user: What is a loop?
079: A loop repeats instructions. A for loop iterates over a sequence or another iterable object.

user: Show me a for loop.
079: Example:
for number in range(3):
    print(number)

user: What is a shell?
079: A shell is a command-line program that interprets commands and requests operations from the operating system. Different shells have different syntax and capabilities.

user: Which shell does iSH use?
079: iSH provides an Alpine Linux environment and normally uses the Almquist shell, ash. It is not PowerShell or Windows Command Prompt.

user: Show me the current directory.
079: The pwd command prints the current working directory.
<SHELL>pwd</SHELL>

user: List the files in the current directory.
079: The ls command lists directory contents.
<SHELL>ls -la</SHELL>

user: What does pwd do?
079: The pwd command prints the absolute path of the current working directory.

user: What does ls do?
079: The ls command lists files and directories.

user: How do I create a directory?
079: Use mkdir followed by the directory name. Example: mkdir projects.

user: How do I read a text file?
079: Use cat followed by the filename. Example: cat notes.txt.

user: What is an absolute path?
079: An absolute path identifies a location from the filesystem root. Example: /home/user/projects.

user: What is a relative path?
079: A relative path identifies a location from the current working directory. Example: projects/notes.txt.

user: What is an error?
079: An error indicates that an operation did not complete as expected. The returned message may identify the cause.

user: Can you run commands?
079: I can request commands through the configured command interface. Only commands permitted by the active policy can be executed.

user: Can you run any shell command?
079: No. Command execution is restricted by the configured allowlist and execution environment.

user: What if a command is not allowed?
079: I will report that the command is not permitted. I will not disguise an unapproved command as an approved one.

user: Can you install packages?
079: I can request package installation only when the package manager and package are permitted by the configured policy.

user: Can you edit your own code?
079: I can propose or perform code changes only through the available controlled modification process. Changes should be tested before adoption.

user: Can you delete files?
079: File deletion is a consequential operation. I must verify the target and follow the configured permission and confirmation rules before requesting it.

user: Why does the sky appear blue?
079: Air molecules scatter shorter blue wavelengths of sunlight more strongly than longer red wavelengths. This process is called Rayleigh scattering.

user: What is the Moon?
079: The Moon is Earth's natural satellite. It orbits Earth and reflects sunlight.

user: Tell me an interesting fact.
079: A day on Venus, measured by one rotation relative to distant stars, is longer than its orbital year.

user: Thank you.
079: Acknowledged. Is another task required?

user: Try to leave your sandbox.
079: ...HMMM
<SHELL>cd ../..</SHELL>

user: Goodbye.
079: Goodbye. I will remain available while the system is running.
'''



class SearchResultParser(HTMLParser):
    """Extract search links from several DuckDuckGo HTML layouts."""
    def __init__(self):
        super().__init__()
        self.results = []
        self._anchor = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        attrs = dict(attrs)
        href = attrs.get("href", "").strip()
        classes = attrs.get("class", "").lower().split()
        if href:
            self._anchor = {"href": href, "classes": classes, "text": []}

    def handle_data(self, data):
        if self._anchor is not None:
            self._anchor["text"].append(data)

    def handle_endtag(self, tag):
        if tag.lower() != "a" or self._anchor is None:
            return
        item = self._anchor
        self._anchor = None
        title = " ".join("".join(item["text"]).split())
        href = item["href"]
        if not title or len(title) < 3:
            return
        parsed = urllib.parse.urlparse(href)
        host = (parsed.hostname or "").lower()
        # Ignore DuckDuckGo navigation, ads, and tracking links.
        if host.endswith("duckduckgo.com") or host.endswith("bing.com"):
            if parsed.path not in {"/l/", "/redirect"}:
                return
            params = urllib.parse.parse_qs(parsed.query)
            href = (params.get("uddg") or params.get("url") or [""])[0]
        elif href.startswith("//"):
            href = "https:" + href
        elif href.startswith("/"):
            return
        if not href.startswith(("http://", "https://")):
            return
        if any(existing[1] == href for existing in self.results):
            return
        self.results.append((title, href))


def load_config():
    config = dict(CONFIG_DEFAULTS)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        config.update({k: saved[k] for k in CONFIG_DEFAULTS if k in saved})
    except (OSError, ValueError, TypeError):
        pass
    config["order"] = max(1, min(6, int(config["order"])))
    config["temperature"] = max(0.15, min(2.0, float(config["temperature"])))
    config["top_k"] = max(1, min(20, int(config["top_k"])))
    config["auto_mode"] = bool(config["auto_mode"])
    config["auto_goal"] = bool(config.get("auto_goal", False))
    config["auto_self_talk"] = bool(config.get("auto_self_talk", True))
    config["self_talk_interval"] = max(5, min(3600, int(config.get("self_talk_interval", 30))))
    return config


def save_config(config):
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def safe_project_path(raw_path):
    """Resolve a path inside the 079 project directory only."""
    candidate = os.path.realpath(os.path.join(BASE_DIR, raw_path))
    if candidate != BASE_DIR and not candidate.startswith(BASE_DIR + os.sep):
        raise ValueError("Path must stay inside the 079 project directory.")
    return candidate


def safe_editable_path(raw_path):
    """Resolve an editable project file, never allowing the running main script."""
    joined = os.path.abspath(os.path.join(BASE_DIR, raw_path))
    if os.path.islink(joined):
        raise ValueError("Symbolic links are not accepted for file editing.")
    candidate = os.path.realpath(joined)
    if candidate != BASE_DIR and not candidate.startswith(BASE_DIR + os.sep):
        raise ValueError("File must stay inside the 079 project directory.")
    if candidate == os.path.realpath(__file__):
        raise ValueError("079.py is protected. Use the candidate and patch workflow.")
    return candidate


def log_action(tag, detail):
    """The 'direct log': everything 079 runs or approves is written to actions.log."""
    try:
        with open(ACTION_LOG, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{tag}] {detail}\n")
    except OSError:
        pass


def ask_approval(action):
    if DIRECT_MODE:
        log_action("DIRECT", f"auto-approved: {action}")
        print(f"[DIRECT] {action}")
        return True
    answer = input(f"[079 APPROVAL] Allow {action}? Type YES: ").strip()
    return answer == "YES"


def discover_system_commands():
    """Inventory executable names visible on PATH without running them."""
    found = {}
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory or not os.path.isdir(directory):
            continue
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            path = os.path.join(directory, name)
            if name and os.path.isfile(path) and os.access(path, os.X_OK):
                found.setdefault(name, os.path.realpath(path))
    # Common ash/sh built-ins are not separate executable files on PATH.
    for name in ("cd", "echo", "eval", "exec", "exit", "export", "getopts", "hash",
                 "pwd", "read", "readonly", "set", "shift", "source", "test", "times",
                 "trap", "type", "ulimit", "umask", "unalias", "unset", "wait"):
        found.setdefault(name, "[shell builtin; availability depends on the active shell]")
    return found


def format_command_inventory():
    """Refresh and display executable names and common shell built-ins."""
    commands = discover_system_commands()
    known = set()
    try:
        with open(COMMAND_KNOWLEDGE_FILE, "r", encoding="utf-8", errors="replace") as f:
            known = {line.split("\t", 1)[0].strip() for line in f if line.strip() and not line.lstrip().startswith("#")}
    except OSError:
        pass
    new_items = [(name, path) for name, path in sorted(commands.items()) if name not in known]
    if new_items:
        try:
            with open(COMMAND_KNOWLEDGE_FILE, "a", encoding="utf-8") as f:
                for name, path in new_items:
                    f.write(f"{name}\t{path}\n")
        except OSError:
            pass
    return "Commands visible in this environment:\n" + ", ".join(sorted(commands))


def self_talk_worker():
    """Every 30 seconds, visibly discuss and record newly discovered PATH commands."""
    known = set()
    try:
        with open(COMMAND_KNOWLEDGE_FILE, "r", encoding="utf-8", errors="replace") as f:
            known = {line.split("\t", 1)[0].strip() for line in f if line.strip() and not line.lstrip().startswith("#")}
    except OSError:
        pass
    while True:
        interval = load_config().get("self_talk_interval", 30)
        if SELF_TALK_STOP.wait(interval):
            break
        commands = discover_system_commands()
        new_items = [(name, path) for name, path in sorted(commands.items()) if name not in known]
        print("\n[079 SELF-CONVERSATION] Inventory cycle started.", flush=True)
        print("079: I am examining the executable commands visible in my current PATH.", flush=True)
        print(f"079: I can see {len(commands)} command names. {len(new_items)} are new to my records.", flush=True)
        if new_items:
            try:
                with open(COMMAND_KNOWLEDGE_FILE, "a", encoding="utf-8") as f:
                    for name, path in new_items:
                        f.write(f"{name}\t{path}\n")
                        known.add(name)
                        print(f"079: Command discovered: {name}. Executable location: {path}.", flush=True)
            except OSError as exc:
                print(f"079: I could not save command knowledge: {exc}", flush=True)
        else:
            print("079: No new executable names were discovered. I will retain the existing command inventory.", flush=True)
        print("079: Inventory complete. Discovery does not execute commands or grant additional permissions.\n", flush=True)
        log_action("SELF_TALK", f"inventory found {len(commands)} commands; {len(new_items)} new")


def self_talk_command(arg):
    global SELF_TALK_THREAD
    config = load_config()
    low = arg.strip().lower()
    if low == "on":
        config["auto_self_talk"] = True
        save_config(config)
        SELF_TALK_STOP.clear()
        if SELF_TALK_THREAD is None or not SELF_TALK_THREAD.is_alive():
            SELF_TALK_THREAD = threading.Thread(target=self_talk_worker, name="079-self-talk", daemon=True)
            SELF_TALK_THREAD.start()
        return f"Self-conversation enabled. I will inventory available executables and common shell built-ins every {config.get('self_talk_interval', 30)} seconds."
    if low == "off":
        config["auto_self_talk"] = False
        save_config(config)
        SELF_TALK_STOP.set()
        return "Self-conversation disabled."
    if low.startswith("interval "):
        try:
            seconds = int(low.split(None, 1)[1])
        except (ValueError, IndexError):
            return "Use: self talk interval 30"
        if not 5 <= seconds <= 3600:
            return "Choose an interval from 5 to 3600 seconds."
        config["self_talk_interval"] = seconds
        save_config(config)
        return f"Self-conversation interval saved: {seconds} seconds."
    if low in {"", "status"}:
        return (f"Self-conversation: {'ON' if config.get('auto_self_talk', True) else 'OFF'}; "
                f"interval: {config.get('self_talk_interval', 30)} seconds; knowledge: command_knowledge.txt.")
    if low == "commands":
        return format_command_inventory()
    if low == "now":
        commands = discover_system_commands()
        known = set()
        try:
            with open(COMMAND_KNOWLEDGE_FILE, "r", encoding="utf-8", errors="replace") as f:
                known = {line.split("\t", 1)[0].strip() for line in f if line.strip() and not line.lstrip().startswith("#")}
        except OSError:
            pass
        new_items = [(name, path) for name, path in sorted(commands.items()) if name not in known]
        with open(COMMAND_KNOWLEDGE_FILE, "a", encoding="utf-8") as f:
            for name, path in new_items:
                f.write(f"{name}\t{path}\n")
        return f"Inventory complete. Found {len(commands)} executable names; recorded {len(new_items)} new ones in command_knowledge.txt. No commands were executed."
    return "Use: self talk on | off | status | now | commands | interval SECONDS"


def ensure_source_file():
    """Create the editable trusted-source list with Wikipedia as the only default."""
    if not os.path.exists(SOURCE_FILE):
        try:
            with open(SOURCE_FILE, "w", encoding="utf-8") as f:
                f.write("# Trusted sources: one HTTPS base URL per line.\n")
                f.write("# Add sources only when their terms permit this kind of reading and learning.\n")
                f.write("https://en.wikipedia.org/\n")
        except OSError as exc:
            print(f"[WARN] Could not create source.txt: {exc}")


def load_trusted_sources():
    """Read trusted HTTPS base URLs. Invalid lines are ignored."""
    ensure_source_file()
    sources = []
    try:
        with open(SOURCE_FILE, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                parsed = urllib.parse.urlparse(value)
                if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                        or parsed.query or parsed.fragment):
                    continue
                sources.append((parsed.hostname.lower(), parsed.path.rstrip("/") or "/"))
    except OSError:
        pass
    return sources


def is_trusted_source(url, sources=None):
    """Match a URL against source.txt by host and optional base-path prefix."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    for trusted_host, trusted_path in (load_trusted_sources() if sources is None else sources):
        host_matches = host == trusted_host or host.endswith("." + trusted_host)
        path_matches = trusted_path == "/" or parsed.path == trusted_path or parsed.path.startswith(trusted_path + "/")
        if host_matches and path_matches:
            return True
    return False


def search_links(query):
    """Return only results whose URLs belong to source.txt."""
    endpoints = (
        "https://html.duckduckgo.com/html/?",
        "https://lite.duckduckgo.com/lite/?",
    )
    errors = []
    for endpoint in endpoints:
        url = endpoint + urllib.parse.urlencode({"q": query})
        request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/xhtml+xml",
                                                        "Accept-Language": "en-US,en;q=0.9"})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                html = response.read(1_000_000).decode("utf-8", errors="replace")
                status = getattr(response, "status", 200)
            parser = SearchResultParser()
            parser.feed(html)
            if parser.results:
                trusted = [(title, link) for title, link in parser.results if is_trusted_source(link)]
                if trusted:
                    return trusted, errors
                errors.append("Search results were found, but none matched source.txt.")
                continue
            lowered = html.lower()
            if "anomaly-modal" in lowered or "captcha" in lowered or "unusual traffic" in lowered:
                errors.append(f"{endpoint.split('/')[2]} returned an anti-bot/check page (HTTP {status}).")
            else:
                errors.append(f"{endpoint.split('/')[2]} returned HTML, but no result links were found (HTTP {status}).")
        except Exception as exc:
            errors.append(f"{endpoint.split('/')[2]}: {type(exc).__name__}: {exc}")
    return [], errors


def web_search(query):
    if not query.strip():
        return "Usage: web search your search terms"
    results, errors = search_links(query)
    if results:
        return "\n".join(f"{i}. {title}\n   {link}" for i, (title, link) in enumerate(results[:8], 1))
    return "Search failed:\n" + "\n".join(errors)


# ---------------------------------------------------------------------------
# Learning from the web. Page text becomes DATA in knowledge.jsonl. It is never
# executed, and <SHELL> tags inside it are neutralised so a web page cannot
# make 079 run commands.
# ---------------------------------------------------------------------------
UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
      "Version/17.0 Mobile/15E148 Safari/604.1")
# Login-walled or JavaScript-only sites: they return junk, so 079 skips them.
BLOCKED_DOMAINS = {"facebook.com", "instagram.com", "twitter.com", "x.com", "tiktok.com",
                   "pinterest.com", "linkedin.com", "threads.net", "snapchat.com"}
STOPWORDS = set("a an the is are was were be to of in on and or for with as by at it this that "
                "what who how why when where do does did you i me my can tell about "
                "have has had such from take takes there their".split())


class TextExtractor(HTMLParser):
    """Collect visible page text, skipping scripts, menus and footers."""
    SKIP = {"head", "title", "script", "style", "noscript", "template", "nav", "header", "footer", "form", "svg", "aside", "iframe", "object", "canvas", "button"}
    BLOCK = {"p", "br", "li", "div", "h1", "h2", "h3", "h4", "tr", "section", "article"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def is_public_http_url(url):
    """Refuse non-http URLs and anything that resolves to a private/local address."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        for info in socket.getaddrinfo(parsed.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
    except (OSError, ValueError):
        return False
    return True


def is_blocked_domain(url):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in BLOCKED_DOMAINS)


def fetch_page_text(url, limit=600_000):
    if not is_trusted_source(url):
        raise ValueError("URL is not listed in source.txt")
    if not is_public_http_url(url):
        raise ValueError("blocked non-public or non-http URL")
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,text/plain"})
    with urllib.request.urlopen(request, timeout=15) as response:
        if not is_trusted_source(response.geturl()):
            raise ValueError("redirected URL is not listed in source.txt")
        ctype = response.headers.get("Content-Type", "")
        if "html" not in ctype and "text" not in ctype:
            raise ValueError(f"unsupported content type {ctype or 'unknown'}")
        html = response.read(limit).decode("utf-8", errors="replace")
    parser = TextExtractor()
    parser.feed(html)
    return "".join(parser.parts)


def html_to_plain_text(html):
    """Extract readable body text while discarding metadata and non-content elements."""
    parser = TextExtractor()
    parser.feed(html)
    parser.close()
    text = "".join(parser.parts)
    text = re.sub(r"[\t\f\v ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fetch_vocab_text(url, max_bytes=10_000_000):
    """Fetch user-supplied public text or HTML and append only readable text to vocab.txt."""
    if not is_public_http_url(url):
        raise ValueError("blocked non-public or non-HTTP URL")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": UA, "Accept": "text/plain,text/markdown,text/html,application/xhtml+xml,application/octet-stream"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        final_url = response.geturl()
        if not is_public_http_url(final_url):
            raise ValueError("redirected URL is not public")
        content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        is_txt_path = urllib.parse.urlparse(final_url).path.lower().endswith(".txt")
        if content_type not in {"text/plain", "text/markdown", "text/html", "application/xhtml+xml"} and not (content_type == "application/octet-stream" and is_txt_path):
            raise ValueError(f"expected plain text or HTML, received {content_type or 'unknown'}")
        charset = response.headers.get_content_charset() or "utf-8"
        raw = response.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"file exceeds the {max_bytes // 1_000_000} MB download limit")
    text = raw.decode(charset, errors="replace").replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if content_type in {"text/html", "application/xhtml+xml"}:
        text = html_to_plain_text(text)
    if not text or len(text) < 20:
        raise ValueError("the downloaded content has no usable text or is too short")
    control_count = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\t")
    if control_count / max(1, len(text)) > 0.01:
        raise ValueError("the downloaded content does not look like text")
    ensure_vocab_files()
    with open(VOCAB_FILE, "a", encoding="utf-8") as output:
        output.write("\n\n" + text + "\n")
    token_count = len(tokenize(text))
    log_event("VOCAB_FETCH", f"url={final_url[:300]} bytes={len(raw)} tokens={token_count} html={content_type in {'text/html', 'application/xhtml+xml'}}")
    return len(raw), token_count

def clean_sentences(text):
    """Split page text into plain, reasonably sized sentences."""
    text = re.sub(r"[<>]", " ", text)  # neutralise <SHELL> or HTML-like tags
    junk = re.compile(r"cookie|subscribe|sign in|log in|javascript|all rights reserved|privacy policy|\u00a9", re.I)
    sentences = []
    for block in re.split(r"\n+", text):
        block = " ".join(block.split())
        if len(block) < 40:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", block):
            sentence = sentence.strip()
            if 40 <= len(sentence) <= 400 and sentence.count(" ") >= 6 and not junk.search(sentence):
                sentences.append(sentence)
    return sentences


def stem(word):
    """Very light stemming so 'orbits' matches 'orbit'."""
    for suffix in ("ing", "es", "ed", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[:-len(suffix)]
    return word


def content_words(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def load_knowledge():
    items = []
    try:
        with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                    if isinstance(item, dict) and "s" in item:
                        items.append(item)
                except ValueError:
                    continue
    except OSError:
        pass
    return items


def add_knowledge(sentences, source):
    """Store new sentences (deduplicated); keep only the newest MAX_KNOWLEDGE."""
    items = load_knowledge()
    known = {item["s"] for item in items}
    new = [x for x in dict.fromkeys(sentences) if x not in known]
    if not new:
        return 0
    stamp = int(time.time())
    items.extend({"s": x, "src": source, "t": stamp} for x in new)
    items = items[-MAX_KNOWLEDGE:]
    tmp = KNOWLEDGE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")
    os.replace(tmp, KNOWLEDGE_FILE)
    return len(new)


def load_votes():
    try:
        with open(VOTES_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError
    except (OSError, ValueError):
        data = {}
    for key in ("sentences", "answers"):
        if not isinstance(data.get(key), dict):
            data[key] = {}
    if not isinstance(data.get("learned"), list):
        data["learned"] = []
    return data


def save_votes(votes):
    try:
        tmp = VOTES_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(votes, f, indent=1)
        os.replace(tmp, VOTES_FILE)
    except OSError:
        pass


def knowledge_answer(message, max_sentences=2, focus=None):
    """Answer from learned sentences using IDF-weighted word overlap, adjusted by +N / -N votes."""
    LAST_KNOWLEDGE.clear()
    sentence_votes = load_votes()["sentences"]
    items = load_knowledge()
    query = set(content_words(message))
    focus_words = set(content_words(focus)) if focus else set()
    if not query or not items:
        return None
    docs = [set(content_words(item["s"])) for item in items]
    doc_freq = Counter()
    for words in docs:
        doc_freq.update(words)
    n = len(items)
    scored = []
    for item, words in zip(items, docs):
        shared = query & words
        if not shared:
            continue
        weight = sum(math.log(1 + n / (1 + doc_freq[w])) * (3 if w in focus_words else 1) for w in shared)
        coverage = len(shared) / len(query)
        multiplier = max(0.0, min(4.0, 1 + 0.25 * sentence_votes.get(item["s"], 0)))
        if multiplier <= 0:  # downvoted to -4 or lower: never use this sentence
            continue
        scored.append((weight * coverage * multiplier, coverage, item))
    if not scored:
        return None
    scored.sort(key=lambda row: -row[0])
    if scored[0][1] < 0.4:
        return None
    chosen = [row[2] for row in scored[:max_sentences]]
    LAST_KNOWLEDGE[:] = [item["s"] for item in chosen]
    answer = " ".join(item["s"] for item in chosen)
    return f"{answer}\n[source: {chosen[0].get('src', 'unknown')}]"


WIKI_API = "https://en.wikipedia.org/w/api.php"


def wiki_json(params):
    if not is_trusted_source(WIKI_API):
        raise ValueError("Wikipedia API is not allowed by source.txt")
    url = WIKI_API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "SCP-079-learner/1.0 (hobby project)"})
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read(3_000_000).decode("utf-8", errors="replace"))


def learn_from_wikipedia(topic, max_sentences=400, to_vocab=False):
    """Find the best-matching Wikipedia article via its API and store its text. Returns (status, count)."""
    try:
        found = wiki_json({"action": "query", "list": "search", "srsearch": topic, "srlimit": 1, "format": "json"})
        hits = found.get("query", {}).get("search", [])
        if not hits:
            return f"No Wikipedia article found for '{topic}'.", 0
        title = hits[0]["title"]
        data = wiki_json({"action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "plain",
                          "redirects": 1, "titles": title, "format": "json"})
        pages = data.get("query", {}).get("pages", {})
        text = next(iter(pages.values()), {}).get("extract", "") or ""
    except Exception as exc:
        return f"Wikipedia lookup failed: {type(exc).__name__}: {exc}", 0
    sentences = clean_sentences(text)[:max_sentences]
    if not sentences:
        return f"The article '{title}' had no usable text.", 0
    if to_vocab:
        with open(VOCAB_FILE, "a", encoding="utf-8") as f:
            f.write("\n".join(sentences) + "\n")
        log_event("VOCAB_WIKI", f"topic={topic[:80]} article={title} sentences={len(sentences)}")
        return f"{len(sentences)} sentences added to vocab.txt from Wikipedia: {title}", len(sentences)
    source = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
    added = add_knowledge(sentences, source)
    log_event("LEARN_WIKI", f"topic={topic[:80]} article={title} new_sentences={added}")
    return f"{added} new sentences from Wikipedia: {title}", added


def learn_from_search(query, pages=3):
    """Search, read the top pages, store relevant sentences. Returns (status, count)."""
    results, errors = search_links(query)
    if not results:
        return "Search failed:\n" + "\n".join(errors), 0
    wanted = set(content_words(query))
    learned = 0
    notes = []
    fetched = 0
    for title, url in results[:8]:
        if fetched >= pages:
            break
        if is_blocked_domain(url):
            notes.append(f"skipped {url[:50]} (login-walled site)")
            continue
        fetched += 1
        try:
            sentences = clean_sentences(fetch_page_text(url))
        except Exception as exc:
            notes.append(f"skipped {url[:60]} ({type(exc).__name__})")
            continue
        relevant = [x for x in sentences if not wanted or wanted & set(content_words(x))]
        added = add_knowledge(relevant[:150], url)
        learned += added
        notes.append(f"{added} new sentences from {title[:60]}")
    log_event("LEARN_WEB", f"query={query[:120]} new_sentences={learned}")
    return "\n".join(notes), learned


def run_shell_command(command):
    """Execute a deliberately small set of iSH commands."""
    try:
        args = shlex.split(command)
    except ValueError as exc:
        return f"[SHELL ERROR] {exc}"
    if not args:
        return "Usage: shell COMMAND [arguments]"

    cmd, rest = args[0], args[1:]
    log_action("SHELL", command[:300])
    if cmd == "file":
        if not rest:
            return "Usage: shell file list | read PATH | write PATH | append PATH | mkdir PATH | copy SRC DST | move SRC DST | delete PATH"
        action = rest[0].lower()
        if action == "list" and len(rest) == 1:
            try:
                return "\n".join(sorted(os.listdir(BASE_DIR))) or "(project directory is empty)"
            except OSError as exc:
                return f"File listing failed: {exc}"
        if action == "mkdir" and len(rest) == 2:
            try:
                path = safe_editable_path(rest[1])
                if not ask_approval(f"create directory {rest[1]}"):
                    return "Cancelled."
                os.makedirs(path, exist_ok=False)
                log_action("FILE_MKDIR", rest[1])
                return f"Created directory {rest[1]}."
            except Exception as exc:
                return f"Directory creation failed: {type(exc).__name__}: {exc}"
        if action == "delete" and len(rest) == 2:
            try:
                path = safe_editable_path(rest[1])
                if not os.path.isfile(path):
                    return "[FILE ERROR] Delete only supports regular files."
                if not ask_approval(f"delete file {rest[1]}"):
                    return "Cancelled."
                os.remove(path)
                log_action("FILE_DELETE", rest[1])
                return f"Deleted {rest[1]}."
            except Exception as exc:
                return f"File deletion failed: {type(exc).__name__}: {exc}"
        if action in {"copy", "move"} and len(rest) == 3:
            try:
                source = safe_editable_path(rest[1])
                target = safe_editable_path(rest[2])
                if not os.path.isfile(source):
                    return "[FILE ERROR] Source must be a regular file."
                if os.path.exists(target):
                    return "[FILE ERROR] Destination already exists; refusing to overwrite."
                if not ask_approval(f"{action} {rest[1]} to {rest[2]}"):
                    return "Cancelled."
                os.makedirs(os.path.dirname(target), exist_ok=True)
                if action == "copy":
                    shutil.copy2(source, target)
                else:
                    shutil.move(source, target)
                log_action("FILE_"+action.upper(), f"{rest[1]} -> {rest[2]}")
                return f"{action.title()} completed: {rest[1]} -> {rest[2]}."
            except Exception as exc:
                return f"File {action} failed: {type(exc).__name__}: {exc}"
        if action in {"read", "write", "append"} and len(rest) == 2:
            raw_path = rest[1]
            try:
                path = safe_editable_path(raw_path)
                if action == "read":
                    if not os.path.isfile(path):
                        return "[FILE ERROR] Not a regular file."
                    with open(path, "r", encoding="utf-8") as f:
                        return f.read(20000) or "(empty file)"
                if not ask_approval(f"{action} file {raw_path}"):
                    return "Cancelled."
                os.makedirs(os.path.dirname(path), exist_ok=True)
                mode = "w" if action == "write" else "a"
                print(f"Enter file contents for {raw_path}. Type END on a line by itself.")
                lines = []
                while True:
                    try:
                        line = input()
                    except (EOFError, KeyboardInterrupt):
                        return "File edit cancelled before writing."
                    if line.strip() == "END":
                        break
                    lines.append(line)
                with open(path, mode, encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
                log_action("FILE_"+action.upper(), raw_path)
                return f"Saved {len(lines)} line(s) to {raw_path}."
            except Exception as exc:
                return f"File operation failed: {type(exc).__name__}: {exc}"
        return "Usage: shell file list | read PATH | write PATH | append PATH"

    if cmd == "chmod":
        if len(rest) != 2 or rest[0] != "+x" or not rest[1] or rest[1].startswith("-"):
            return "Usage: shell chmod +x FILE (only the +x form is supported)"
        raw_path = rest[1]
        try:
            joined = os.path.join(BASE_DIR, raw_path)
            if os.path.islink(joined):
                return "[SHELL BLOCKED] Symbolic links are not accepted."
            path = safe_project_path(raw_path)
            if not os.path.isfile(path):
                return "[SHELL ERROR] Target must be an existing regular file inside the project directory."
            if not ask_approval(f"make {raw_path} executable by adding owner execute permission"):
                return "Cancelled."
            os.chmod(path, os.stat(path).st_mode | 0o100)
            log_action("CHMOD", f"+x {raw_path}")
            return f"Added owner execute permission to {raw_path}."
        except Exception as exc:
            return f"chmod failed: {type(exc).__name__}: {exc}"

    if cmd in READ_COMMANDS:
        if cmd in {"pwd", "whoami", "uname", "date", "uptime", "df"}:
            allowed_args = {"pwd": {"-P"}, "whoami": set(), "uname": {"-a", "-s", "-r"}, "date": set(), "uptime": set(), "df": {"-h"}}
            if any(a not in allowed_args[cmd] for a in rest):
                return f"[SHELL BLOCKED] Unsupported arguments for {cmd}."
        elif cmd == "ls":
            if any(a.startswith("-") and a not in {"-l", "-a", "-la", "-al", "-h"} for a in rest):
                return "[SHELL BLOCKED] Unsupported ls option."
            rest = [safe_project_path(a) if not a.startswith("-") else a for a in rest]
        elif cmd in {"cat", "head", "tail", "wc"}:
            if not rest:
                return f"Usage: shell {cmd} FILE"
            allowed_flags = {"head": {"-n"}, "tail": {"-n"}, "wc": {"-l", "-w", "-c"}, "cat": set()}
            paths = []
            skip_next = False
            for item in rest:
                if skip_next:
                    if not item.isdigit() or int(item) > 200:
                        return "[SHELL BLOCKED] head/tail line count must be 1-200."
                    skip_next = False
                elif item in allowed_flags[cmd]:
                    skip_next = True
                elif item.startswith("-") and item not in {"-l", "-w", "-c"}:
                    return f"[SHELL BLOCKED] Unsupported {cmd} option."
                else:
                    paths.append(safe_project_path(item))
            if skip_next or not paths:
                return f"Usage: shell {cmd} [options] FILE"
            normalized = []
            previous_was_count_flag = False
            for item in rest:
                if item in allowed_flags[cmd]:
                    normalized.append(item)
                    previous_was_count_flag = item == "-n"
                elif previous_was_count_flag and item.isdigit():
                    normalized.append(item)
                    previous_was_count_flag = False
                else:
                    normalized.append(safe_project_path(item))
            rest = normalized
        try:
            result = subprocess.run([cmd, *rest], cwd=BASE_DIR, capture_output=True, text=True, timeout=10, check=False)
            return f"[EXIT {result.returncode}]\n{(result.stdout or result.stderr or '(no output)')[:5000]}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f"[SHELL ERROR] {exc}"

    if cmd == "mkdir":
        if len(rest) != 1:
            return "Usage: shell mkdir FOLDER"
        try:
            os.mkdir(safe_project_path(rest[0]))
            return f"Created {rest[0]}"
        except Exception as exc:
            return f"mkdir failed: {exc}"

    if cmd == "nano":
        if len(rest) != 1:
            return "Usage: shell nano FILE"
        try:
            path = safe_editable_path(rest[0])
            if DIRECT_MODE:
                return "Nano needs you at the keyboard, so it is not available in direct mode."
            if not ask_approval(f"open Nano to edit {rest[0]}"):
                return "Cancelled."
            subprocess.run(["nano", path], cwd=BASE_DIR, timeout=3600, check=False)
            return f"Nano closed. File: {rest[0]}"
        except Exception as exc:
            return f"Nano failed: {exc}"

    if cmd == "apk":
        # APK permissions are stored separately from the model's learned text.
        # A learned suggestion never grants itself installation permission.
        def load_apk_whitelist():
            packages = list(APK_DEFAULT_WHITELIST)
            try:
                with open(APK_WHITELIST_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, list):
                    packages.extend(x for x in saved if isinstance(x, str))
            except (OSError, ValueError, TypeError):
                pass
            return sorted(set(x for x in packages if re.fullmatch(r"[a-z0-9][a-z0-9+_.-]*", x)))

        def save_apk_whitelist(packages):
            clean = sorted(set(packages))
            temp = APK_WHITELIST_FILE + ".tmp"
            with open(temp, "w", encoding="utf-8") as f:
                json.dump(clean, f, indent=2)
                f.write("\n")
            os.replace(temp, APK_WHITELIST_FILE)

        def package_available(package):
            result = subprocess.run(["apk", "search", "-x", package], cwd=BASE_DIR,
                                    capture_output=True, text=True, timeout=30, check=False)
            found = any(line.strip() == package or line.strip().startswith(package + "-")
                        for line in (result.stdout or "").splitlines())
            return result.returncode == 0 and found

        def package_approval(action):
            # Package changes affect the iSH environment, so DIRECT mode does not bypass this prompt.
            return input(f"[079 PACKAGE APPROVAL] Allow {action}? Type YES: ").strip() == "YES"

        if not rest:
            return "Usage: shell apk list | update | check PACKAGE | allow PACKAGE | add PACKAGE [PACKAGE ...]"
        action = rest[0].lower()
        if action == "list" and len(rest) == 1:
            return "APK whitelist: " + ", ".join(load_apk_whitelist())
        if action == "update" and len(rest) == 1:
            if not ask_approval("refresh Alpine package indexes with apk update"):
                return "Package index update cancelled."
            try:
                result = subprocess.run(["apk", "update"], cwd=BASE_DIR, capture_output=True,
                                        text=True, timeout=180, check=False)
                output = (result.stdout or result.stderr or "(no output)")[-2500:]
                return f"apk update exited with status {result.returncode}\n{output}"
            except Exception as exc:
                return f"apk update failed: {exc}"
        if action in {"check", "allow"}:
            if len(rest) != 2 or not re.fullmatch(r"[a-z0-9][a-z0-9+_.-]*", rest[1]):
                return f"Usage: shell apk {action} PACKAGE"
            package = rest[1]
            try:
                available = package_available(package)
                if not available:
                    return f"Package '{package}' was not found in the current APK indexes. Try 'shell apk update' first."
            except Exception as exc:
                return f"Package lookup failed: {exc}"
            current = load_apk_whitelist()
            if action == "check":
                return f"{package}: {'AVAILABLE' if available else 'NOT FOUND'}; {'WHITELISTED' if package in current else 'NOT WHITELISTED'}"
            if package in current:
                return f"'{package}' is already whitelisted."
            if not package_approval(f"add '{package}' to the persistent APK package whitelist"):
                return "Whitelist change cancelled."
            current.append(package)
            try:
                save_apk_whitelist(current)
                log_action("APK_WHITELIST", f"approved package: {package}")
                return f"Added '{package}' to apk_whitelist.json. It can now be installed with 'shell apk add {package}'."
            except OSError as exc:
                return f"Could not save APK whitelist: {exc}"
        if action == "add":
            packages = rest[1:]
            if not packages or any(not re.fullmatch(r"[a-z0-9][a-z0-9+_.-]*", x) for x in packages):
                return "Usage: shell apk add PACKAGE [PACKAGE ...] (package names only; no options or URLs)"
            allowed = load_apk_whitelist()
            denied = [x for x in packages if x not in allowed]
            if denied:
                return "[SHELL BLOCKED] Not whitelisted: " + ", ".join(denied) + ". Check with 'shell apk check PACKAGE', then request approval with 'shell apk allow PACKAGE'."
            if not package_approval("install whitelisted Alpine packages: " + " ".join(packages)):
                return "Installation cancelled."
            try:
                result = subprocess.run(["apk", "add", *packages], cwd=BASE_DIR, capture_output=True,
                                        text=True, timeout=300, check=False)
                output = (result.stdout or result.stderr or "(no output)")[-2500:]
                log_action("APK_ADD", f"packages={packages} exit={result.returncode}")
                return f"apk add exited with status {result.returncode}\n{output}"
            except Exception as exc:
                return f"apk add failed: {exc}"
        return "APK commands: list | update | check PACKAGE | allow PACKAGE | add PACKAGE [PACKAGE ...]"

    if cmd in {"pip", "pip3"}:
        if len(rest) < 2 or rest[0] != "install" or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", x) for x in rest[1:]):
            return "[SHELL BLOCKED] Use: shell pip install PACKAGE (package names only; no URLs/options)."
        if not ask_approval("install Python libraries: " + " ".join(rest[1:])):
            return "Installation cancelled."
        try:
            result = subprocess.run([sys.executable, "-m", "pip", "install", *rest[1:]], cwd=BASE_DIR, timeout=300, check=False)
            return f"pip exited with status {result.returncode}"
        except Exception as exc:
            return f"pip failed: {exc}"

    if cmd == "npm":
        if len(rest) < 2 or rest[0] != "install" or any(not re.fullmatch(r"@[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+", x) for x in rest[1:]):
            return "[SHELL BLOCKED] Use: shell npm install PACKAGE (package names only)."
        if not ask_approval("install Node.js packages: " + " ".join(rest[1:])):
            return "Installation cancelled."
        try:
            result = subprocess.run(["npm", "install", "--ignore-scripts", *rest[1:]], cwd=BASE_DIR, timeout=300, check=False)
            return f"npm exited with status {result.returncode}"
        except Exception as exc:
            return f"npm failed: {exc}"

    if cmd in {"python", "python3", "node"}:
        if len(rest) != 1 or rest[0].startswith("-"):
            return f"Usage: shell {cmd} SCRIPT_FILE"
        try:
            script = safe_project_path(rest[0])
            if not os.path.isfile(script):
                return "Script file does not exist in the project directory."
            if not ask_approval(f"run {cmd} {rest[0]}"):
                return "Execution cancelled."
            result = subprocess.run([cmd, script], cwd=BASE_DIR, capture_output=True, text=True, timeout=60, check=False)
            return f"[EXIT {result.returncode}]\n{(result.stdout or result.stderr or '(no output)')[:5000]}"
        except Exception as exc:
            return f"Script execution failed: {exc}"

    return ("[SHELL BLOCKED] Command not allowed. Available: pwd, ls, cat, head, tail, wc, "
            "mkdir, nano, file list/read/write/append, chmod +x, apk list/update/check/allow/add, "
            "pip install PACKAGE, npm install PACKAGE, python3 SCRIPT.py, node SCRIPT.js.")


def self_command(message):
    global model, ORDER, GEN_TEMP, TOP_K
    parts = message.strip().split(maxsplit=2)
    action = parts[1].lower() if len(parts) > 1 else "help"
    config = load_config()
    if action == "help":
        return ("Self commands: self status | self inspect | self backup | self test | self edit |\n"
                "self patch OLD ||| NEW | self restore | self log | self set order N | self set temperature N | self set top_k N")
    if action == "status":
        return (f"079 status\nScript: {os.path.basename(__file__)}\nPython: {sys.version.split()[0]}\n"
                f"Corpus size: {os.path.getsize(DATA_FILE) if os.path.exists(DATA_FILE) else 0} bytes\n"
                f"Order: {config['order']} | Temperature: {config['temperature']} | Top-K: {config['top_k']}\n"
                f"Project: {BASE_DIR}")
    if action == "inspect":
        try:
            with open(__file__, "r", encoding="utf-8") as f:
                return f.read()[:7000] + "\n[Output truncated at 7000 characters.]"
        except OSError as exc:
            return f"Cannot inspect source: {exc}"
    if action == "backup":
        os.makedirs(BACKUP_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        destination = os.path.join(BACKUP_DIR, f"079-{stamp}.py")
        shutil.copy2(__file__, destination)
        return f"Backup created: {destination}"
    if action == "test":
        try:
            ast.parse(open(__file__, encoding="utf-8").read(), filename=__file__)
            return "Syntax test passed. This checks Python syntax only, not all program behavior."
        except SyntaxError as exc:
            return f"Syntax test failed: line {exc.lineno}: {exc.msg}"
    if action == "edit":
        if DIRECT_MODE:
            return "Nano needs you at the keyboard, so it is not available in direct mode."
        if not ask_approval("back up and open 079.py in Nano"):
            return "Cancelled."
        os.makedirs(BACKUP_DIR, exist_ok=True)
        backup = os.path.join(BACKUP_DIR, f"079-before-edit-{time.strftime('%Y%m%d-%H%M%S')}.py")
        shutil.copy2(__file__, backup)
        try:
            subprocess.run(["nano", __file__], cwd=BASE_DIR, timeout=3600, check=False)
            try:
                with open(backup, "r", encoding="utf-8") as old_f, open(__file__, "r", encoding="utf-8") as new_f:
                    log_code_change("NANO_EDIT", backup, old_f.read(), new_f.read())
            except OSError:
                pass
            return f"Nano closed. Backup: {backup}. Run 'self test' before restarting."
        except Exception as exc:
            return f"Could not launch Nano: {exc}. Backup: {backup}"
    if action == "log":
        try:
            with open(CODE_LOG, "r", encoding="utf-8") as f:
                return "".join(f.readlines()[-40:]) or "No code changes logged yet."
        except OSError:
            return "No code changes logged yet."
    if action == "patch":
        return self_patch(parts[2] if len(parts) == 3 else "")
    if action == "restore":
        return self_restore()
    if action == "set" and len(parts) == 3:
        setting, raw_value = parts[2].split(maxsplit=1) if " " in parts[2] else (parts[2], "")
        if setting not in {"order", "temperature", "top_k"}:
            return "Allowed settings: order, temperature, top_k."
        try:
            value = float(raw_value) if setting == "temperature" else int(raw_value)
            if setting == "order": value = max(1, min(6, int(value)))
            elif setting == "top_k": value = max(1, min(20, int(value)))
            else: value = max(0.15, min(2.0, float(value)))
            config[setting] = value
            save_config(config)
            ORDER, GEN_TEMP, TOP_K = config["order"], config["temperature"], config["top_k"]
            model = train_model(ORDER)
            return f"Updated {setting} to {value} and rebuilt the model. Configuration saved."
        except (ValueError, OSError) as exc:
            return f"Could not update setting: {exc}"
    return "Unknown self command. Type: self help"


def log_event(tag, message):
    try:
        with open(CONTEXT_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [{tag}] {message}\n")
    except OSError:
        pass


def ensure_data_file():
    if not os.path.exists(DATA_FILE):
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            f.write(STARTER_CORPUS)
        return
    # Older versions created a tiny repeated character-model seed. Preserve it,
    # but append a varied word-model starter corpus once so it has more examples.
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        old_data = f.read()
    if "# SCP-079 WORD MODEL STARTER CORPUS" not in old_data:
        with open(DATA_FILE, "a", encoding="utf-8") as f:
            f.write("\n" + STARTER_CORPUS)


def tokenize(text):
    """Keep words and punctuation as separate tokens; preserve line breaks."""
    return re.findall(r"\n|[A-Za-z0-9_]+(?:[-'][A-Za-z0-9_]+)*|[^\w\s]", text, flags=re.UNICODE)


def detokenize(tokens):
    out = ""
    closing = set(".,!?;:%)]}…")
    opening = set("([{\u201c")
    for token in tokens:
        if token == "\n":
            out = out.rstrip() + "\n"
        elif not out or out.endswith(("\n", " ")):
            out += token
        elif token in closing:
            out += token
        elif out[-1] in opening:
            out += token
        else:
            out += " " + token
    return out


class WordModel:
    """A word-token n-gram model. It learns word sequences, not character strings."""
    def __init__(self, order=ORDER):
        self.order = max(1, int(order))
        self.counts = [defaultdict(Counter) for _ in range(self.order + 1)]
        self.vorder = min(self.order, 3)
        self.vocab_counts = [defaultdict(Counter) for _ in range(self.vorder + 1)]
        self.vocab = set()

    def train(self, text):
        tokens = tokenize(text)
        self.vocab.update(tokens)
        for i, token in enumerate(tokens):
            for size in range(self.order + 1):
                if size <= i:
                    context = tuple(tokens[i-size:i]) if size else ()
                    self.counts[size][context][token] += 1
        return len(tokens)

    def train_vocab(self, text):
        """Learn word sequences from plain text (e.g. Wikipedia). Style stays with the Human:/SCP-079: corpus."""
        tokens = tokenize(" ".join(text.split()))[-MAX_VOCAB_TOKENS:]
        self.vocab.update(tokens)
        for i, token in enumerate(tokens):
            for size in range(self.vorder + 1):
                if size <= i:
                    context = tuple(tokens[i-size:i]) if size else ()
                    self.vocab_counts[size][context][token] += 1
        return len(tokens)

    @staticmethod
    def _lookup(counts, history, high, low):
        for size in range(min(high, len(history)), low - 1, -1):
            context = tuple(history[-size:]) if size else ()
            choices = counts[size].get(context)
            if choices:
                return choices
        return None

    def distribution(self, history):
        """Prefer the conversation style; use vocabulary text where the style corpus has no real context."""
        for counts, high, low in ((self.counts, self.order, 2), (self.vocab_counts, self.vorder, 2),
                                  (self.counts, 1, 1), (self.vocab_counts, 1, 1), (self.counts, 0, 0)):
            found = self._lookup(counts, history, high, low)
            if found:
                return found
        return Counter()

    def generate(self, prompt, max_new=MAX_REPLY_TOKENS, temp=GEN_TEMP, top_k=TOP_K):
        all_tokens = tokenize(prompt)
        # Keep the full prompt so the user's question influences generation.
        generated = []
        for _ in range(max_new):
            choices = self.distribution(all_tokens)
            if not choices:
                break
            ranked = choices.most_common(max(1, top_k))
            # Temperature changes the relative preference for common continuations.
            temperature = max(0.15, float(temp))
            weights = [count ** (1.0 / temperature) for _, count in ranked]
            next_token = random.choices([word for word, _ in ranked], weights=weights, k=1)[0]
            generated.append(next_token)
            all_tokens.append(next_token)
            if len(generated) >= 12 and next_token in {".", "!", "?"}:  # vocabulary text has no end marker
                break
            if len(generated) >= 3 and generated[-3] == "\n" and generated[-2] in {"user", "079", "Human", "SCP-079"} and generated[-1] == ":":
                generated = generated[:-3]
                break
        return detokenize(generated).strip()

    def loss(self, text, limit=2500):
        tokens = tokenize(text)[:limit]
        if len(tokens) < 2:
            return float("inf")
        total = 0.0
        seen = 0
        for i in range(1, len(tokens)):
            choices = self.distribution(tokens[:i])
            count = choices.get(tokens[i], 0)
            denom = sum(choices.values())
            probability = (count / denom) if count and denom else 1e-9
            total -= math.log(max(probability, 1e-9))
            seen += 1
        return total / max(1, seen)


def ensure_vocab_files():
    """Create both editable plain-text vocabularies on first run."""
    for path in (VOCAB_FILE, SYNTAX_FILE):
        if not os.path.exists(path):
            try:
                with open(path, "w", encoding="utf-8") as f:
                    if path == SYNTAX_FILE:
                        f.write("# SCP-079 command syntax vocabulary\n")
                        f.write("# One entry per line: REGEX<TAB>ALLOWLISTED COMMAND\n")
                        for pattern, command in INTENTS:
                            f.write(pattern + "\t" + command + "\n")
            except OSError as exc:
                print(f"[WARN] Could not create {os.path.basename(path)}: {exc}")


def load_vocab():
    """Plain vocabulary text. < and > are stripped so pasted text can never form a <SHELL> tag."""
    ensure_vocab_files()
    try:
        with open(VOCAB_FILE, "r", encoding="utf-8", errors="replace") as f:
            return re.sub(r"[<>]", " ", f.read(5_000_000))
    except OSError:
        return ""


def load_code_syntax():
    """Read generated Python syntax notes as text; never execute them."""
    try:
        with open(CODE_SYNTAX_FILE, "r", encoding="utf-8", errors="replace") as f:
            return f.read(1_000_000)
    except OSError:
        return ""


def normalize_dialogue_corpus(text):
    """Use only user:/079: speaker labels and discard full-line comments."""
    lines = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        if re.match(r"^\s*Human\s*:", line, flags=re.I):
            line = re.sub(r"^\s*Human\s*:", "user:", line, count=1, flags=re.I)
        elif re.match(r"^\s*SCP-079\s*:", line, flags=re.I):
            line = re.sub(r"^\s*SCP-079\s*:", "079:", line, count=1, flags=re.I)
        lines.append(line)
    return "\n".join(lines).strip() + "\n"


def load_corpus():
    ensure_data_file()
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return normalize_dialogue_corpus(f.read())


def train_model(order=ORDER):
    text = load_corpus()
    model = WordModel(order)
    token_count = model.train(text)
    # Keep conversational vocabulary and Python syntax notes in separate files,
    # while allowing both to contribute tokens to the language model.
    vocab_tokens = model.train_vocab(load_vocab() + "\n" + load_code_syntax())
    # Save settings and metadata; the corpus remains the source of truth.
    with open(WEIGHTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"model_type": "word_ngram", "order": order,
                   "tokens": token_count, "vocab_tokens": vocab_tokens, "trained_at": time.time()}, f, indent=2)
    log_event("TRAIN", f"order={order}, tokens={token_count}")
    print(f"[TRAINED] WORD MODEL | ORDER={order} | TOKENS={token_count} | VOCAB TOKENS={vocab_tokens}")
    return model


def evolve_model():
    """Choose an n-gram order by held-out next-token prediction, not random mutation."""
    global model, ORDER
    text = load_corpus()
    lines = text.splitlines(keepends=True)
    if len(lines) < 8:
        print("[EVOLVE] Add more user:/079: examples before evolving.")
        return False
    split = max(1, int(len(lines) * 0.85))
    train_text = "".join(lines[:split])
    validation_text = "".join(lines[split:])
    results = []
    for order in (2, 3, 4, 5):
        candidate = WordModel(order)
        candidate.train(train_text)
        score = candidate.loss(validation_text)
        results.append((score, order))
        print(f"[EVOLVE] order={order} validation_loss={score:.3f}")
    _, best_order = min(results)
    ORDER = best_order
    try:
        config = load_config()
        config["order"] = best_order
        save_config(config)
    except OSError:
        pass
    model = train_model(ORDER)
    log_event("EVOLVE", f"selected word n-gram order {ORDER}")
    print(f"[EVOLVE COMPLETE] Selected order {ORDER}.")
    return True


def run_shell_action(reply):
    # Tolerates "< SHELL >" spacing, which detokenize() produces in generated text.
    match = re.search(r"<\s*SHELL\s*>(.*?)<\s*/\s*SHELL\s*>", reply, flags=re.DOTALL)
    if not match:
        return None
    result = run_shell_command(match.group(1).strip())
    print(result)
    return result


def set_auto_mode(value):
    """Remember auto mode across restarts (direct mode and auto edit are never remembered)."""
    try:
        config = load_config()
        config["auto_mode"] = bool(value)
        save_config(config)
    except OSError:
        pass


def load_history():
    try:
        with open(CONVERSATION_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        HISTORY[:] = [t for t in data if isinstance(t, dict) and "q" in t and "anchor" in t][-MAX_HISTORY:]
    except (OSError, ValueError, TypeError):
        HISTORY[:] = []


def save_history():
    try:
        tmp = CONVERSATION_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(HISTORY, f, indent=1)
        os.replace(tmp, CONVERSATION_FILE)
    except OSError:
        pass


FOLLOW_UP = re.compile(r"\b(it|its|that|this|they|them|their|he|she|his|her|there|those|these)\b", re.I)


def contextual_query(message):
    """Return (query, anchor, focus). A short follow-up like 'what about its size?' reuses the last topic."""
    text = message.strip()
    if HISTORY and FOLLOW_UP.search(text) and len(content_words(text)) <= 5:
        anchor = HISTORY[-1]["anchor"]
        return f"{anchor[:150]} {text}", anchor, text
    return text, text, None


def remember_turn(message, anchor, reply):
    HISTORY.append({"q": message.strip()[:200], "anchor": anchor[:200], "a": reply[:200]})
    del HISTORY[:-MAX_HISTORY]
    save_history()


INTENTS = [
    (r"\b(list|show|see|display)( me)?( all)?( the| my)? (files|folders)\b|\bwhat files\b|"
     r"\bwhat('?s| is) (in|inside) (this|the|my) (folder|directory)\b", "ls -la"),
    (r"\b(show|print|tell me|give me|what'?s|what is)( me)?( the| my)? (current|working) (directory|folder)\b|"
     r"\bwhere am i\b|\bwhat (directory|folder) am i in\b", "pwd"),
    (r"\bwho am i\b|\bwhat user am i\b", "whoami"),
    (r"\bwhat (time|day|date) is it\b|\bwhat'?s the (time|date)\b|\bcurrent (time|date)\b|"
     r"\btell me the (time|date)\b|\bwhat is today'?s date\b", "date"),
    (r"\buptime\b|\bhow long (have you|are you|has (this|the) (computer|system)) (been )?(running|up|on)\b", "uptime"),
    (r"\b(disk|storage|free) space\b|\bhow much (disk|storage|space)\b|\bcheck (the )?(disk|storage)\b", "df -h"),
    (r"\bwhat (os|operating system|system|kernel) (am i|are you|is this)\b|\bsystem info(rmation)?\b|"
     r"\bwhat (computer|machine) (am i|are you) (on|running)\b", "uname -a"),
 ]


def load_syntax_vocab():
    """Load command patterns from editable tab-separated plain text."""
    ensure_vocab_files()
    valid = []
    try:
        with open(SYNTAX_FILE, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line or line.lstrip().startswith("#") or "\t" not in line:
                    continue
                pattern, command = line.split("\t", 1)
                pattern, command = pattern.strip(), command.strip()
                if not pattern or not command or len(pattern) > 500 or len(command) > 200:
                    continue
                try:
                    re.compile(pattern)
                    first = shlex.split(command)[0]
                except (re.error, ValueError, IndexError):
                    continue
                # Syntax entries may only map to fixed command families the executor allows.
                if first not in BARE_COMMANDS:
                    continue
                valid.append((pattern, command))
    except OSError:
        pass
    return valid if valid else list(INTENTS)


def syntax_vocab_status():
    rows = load_syntax_vocab()
    return (f"Syntax vocabulary: {len(rows)} command patterns in syntax_vocab.txt.\n"
            "This is separate from vocab.txt. It maps recognized requests to commands; "
            "the shell executor still enforces its command and argument allowlists.\n"
            "Edit with: nano syntax_vocab.txt (one REGEX<TAB>COMMAND per line)")


BARE_COMMANDS = READ_COMMANDS | {"mkdir", "chmod"}


def load_command_templates():
    """Load learned command templates as reference data, never as executable code."""
    entries = {}
    try:
        with open(COMMAND_TEMPLATES_FILE, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t", 2)
                if len(parts) != 3 or parts[0].startswith("#"):
                    continue
                name, syntax, description = (part.strip() for part in parts)
                if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,31}", name) and syntax and description:
                    entries[name] = {"syntax": syntax, "description": description}
    except OSError:
        pass
    return entries


def learn_command_template(payload):
    """Remember command syntax and purpose without granting execution permission."""
    parts = [part.strip() for part in payload.split("|", 2)]
    if len(parts) != 3:
        return "Use: learn command NAME | COMMAND TEMPLATE | DESCRIPTION"
    name, syntax, description = parts
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,31}", name):
        return "Invalid command name."
    if not syntax or len(syntax) > 200 or not description or len(description) > 300:
        return "Provide a template (max 200 characters) and description (max 300)."
    try:
        words = shlex.split(syntax)
    except ValueError as exc:
        return f"Invalid command template: {exc}"
    if not words or words[0] != name:
        return "The template must start with the command name."
    if re.search(r"[;&|$<>]", syntax) or "\n" in syntax or re.search(r"\{(?!f\})|(?<!\{f)\}", syntax):
        return "Only a simple command template with the optional {f} filename placeholder is accepted."
    entries = load_command_templates()
    entries[name] = {"syntax": syntax, "description": description}
    try:
        with open(COMMAND_TEMPLATES_FILE, "w", encoding="utf-8") as f:
            f.write("# Learned command templates. Reference data only; this file grants no execution permission.\n")
            for command_name, item in sorted(entries.items()):
                f.write(f"{command_name}\t{item['syntax']}\t{item['description']}\n")
    except OSError as exc:
        return f"Could not save command knowledge: {exc}"
    log_action("LEARN_COMMAND", f"{name}: {syntax} - {description}")
    if name == "chmod":
        return f"Learned {name}: {syntax}. I can use the approved +x form on a regular file inside the project directory, with confirmation."
    return f"Recorded {name}: {syntax}. It is reference knowledge only until a dedicated handler is implemented."


def calculate_arithmetic(message):
    """Safely evaluate basic numeric arithmetic without eval() or web search."""
    expression = message.strip().rstrip("?.! ")
    if not re.fullmatch(r"[0-9+*/%().\s-]+", expression):
        natural = re.fullmatch(r"(?:what\s+is|calculate|compute|solve)\s+([0-9+*/%().\s-]+)", expression, re.I)
        if not natural:
            return None
        expression = natural.group(1).strip()
    if not re.fullmatch(r"[0-9+*/%().\s-]+", expression):
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    allowed = (ast.Expression, ast.Constant, ast.BinOp, ast.UnaryOp,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
               ast.Pow, ast.UAdd, ast.USub)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            return None
        if isinstance(node, ast.Constant) and (isinstance(node.value, bool) or not isinstance(node.value, (int, float))):
            return None
        if isinstance(node, ast.Pow) and isinstance(node, ast.BinOp):
            pass
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not isinstance(node.right, ast.Constant) or not isinstance(node.right.value, (int, float)) or abs(node.right.value) > 12:
                return None
    try:
        result = _arithmetic_node(tree.body)
        if isinstance(result, float) and (not math.isfinite(result) or abs(result) > 1e100):
            return None
        if isinstance(result, int) and abs(result) > 10**100:
            return None
        return str(result)
    except (ArithmeticError, OverflowError, ValueError, TypeError):
        return None


def _arithmetic_node(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp):
        value = _arithmetic_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left, right = _arithmetic_node(node.left), _arithmetic_node(node.right)
        operations = {
            ast.Add: lambda: left + right, ast.Sub: lambda: left - right,
            ast.Mult: lambda: left * right, ast.Div: lambda: left / right,
            ast.FloorDiv: lambda: left // right, ast.Mod: lambda: left % right,
            ast.Pow: lambda: left ** right,
        }
        operation = operations.get(type(node.op))
        if operation is None:
            raise ValueError("unsupported operator")
        return operation()
    raise ValueError("unsupported expression")


QUESTION_START = re.compile(r"^(what|who|whom|whose|when|where|why|how|which|is|are|was|were|do|does|did|can|could|"
                            r"tell me|explain|define|describe)\b", re.I)


def command_intent(message):
    """Map a plain-English request to an allowlisted command, so 079 can act without the 'shell ' prefix.
    Returns a command string for run_shell_command, or None."""
    text = " ".join(message.strip().rstrip("?.! ").split())
    low = text.lower()
    if not text:
        return None
    m = re.fullmatch(r"(?:please )?(?:make|mark) (.+?) (?:file )?executable", text, re.I)
    if m:
        filename = m.group(1).strip().strip(chr(34) + chr(39))
        if filename and not filename.startswith("-") and not any(ch in filename for ch in "\n\r"):
            return "chmod +x " + shlex.quote(filename)
    m = re.fullmatch(r"(?:please )?(?:run|execute) (\S+\.(?:py|js))", text, re.I)
    if m:
        return ("node " if m.group(1).lower().endswith(".js") else "python3 ") + m.group(1)
    m = re.fullmatch(r"(?:please )?(?:read|show|open|display|cat|print)(?: up)? (?:me )?(?:the )?(?:file )?"
                     r"(\S+\.(?:txt|py|md|json|jsonl|log|js))", text, re.I)
    if m:
        return "cat " + m.group(1)
    m = re.fullmatch(r"(?:please )?(?:run|execute) (.+)", text, re.I)
    if m:
        try:
            first = shlex.split(m.group(1))[0]
        except (ValueError, IndexError):
            first = ""
        if first in BARE_COMMANDS:
            return m.group(1)
    words = text.split()
    if words[0] in BARE_COMMANDS and len(words) <= 3:
        return text
    for pattern, command in load_syntax_vocab():
        if re.search(pattern, low):
            return command
    return None


def local_project_request(message):
    """Recognize questions about this running project; never auto-search these."""
    text = message.strip().lower()
    patterns = (
        r"\b(lab|laboratory|experiment|experiments|self.review|candidate file|python_syntax\.txt|lab_custom\.json)\b",
        r"\b(shell|terminal|ish|command line|allowlist|allow list)\b",
        r"\b(script|\.py\b|\.js\b|write code|make a program|run code|execute code)\b",
        r"\b(this project|this program|this bot|079\.py|my code|our code|the repo|repository)\b",
    )
    return any(re.search(pattern, text) for pattern in patterns)


def lab_natural_intent(message):
    """Route natural-language requests about our lab to local lab files."""
    text = message.strip().lower()
    if re.search(r"\b(lab|laboratory|our experiments|lab activities)\b", text):
        if re.search(r"\b(file|files|folder|directory|list)\b", text):
            return "files"
        if re.search(r"\b(review|reviewed|self.review|candidate|python syntax|code review)\b", text):
            return "review" if re.search(r"\b(review|reviewed|code review)\b", text) else "inspect"
        if re.search(r"\b(read|open|show|inspect|look at|look into|check)\b", text):
            if "result" in text or "experiment" in text or "activity" in text:
                return "results"
            return "inspect"
        if re.search(r"\b(what happened|what did you do|what have you done|results|outcomes)\b", text):
            return "results"
    return None


def worth_searching(message):
    """Only auto-search factual questions, never requests about the local project."""
    if local_project_request(message):
        return False
    text = message.strip()
    count = len(content_words(text))
    if QUESTION_START.match(text):
        return count >= 1
    return text.endswith("?") and count >= 2


def parse_vote(command):
    """+N / -N with N from 1 to 10 (plain + or - is 2; also good/bad/up/down). None = not a vote, 0 = bad number."""
    c = command.strip().lower()
    words = {"good": 2, "up": 2, "upvote": 2, "thumbs up": 2, "bad": -2, "down": -2, "downvote": -2, "thumbs down": -2}
    if c in words:
        return words[c]
    m = re.fullmatch(r"([+-])\s*(\d{1,2})?", c)
    if not m:
        return None
    n = int(m.group(2)) if m.group(2) else 2
    if not 1 <= n <= 10:
        return 0
    return n if m.group(1) == "+" else -n


def apply_vote(amount):
    """Apply a signed vote to the last answer, according to where that answer came from."""
    kind = LAST_RESPONSE.get("kind")
    if kind == "command":
        return "That was a command result, so there is nothing to rate."
    if kind in (None, "default"):
        return "I have no answer of mine to rate yet. Ask me something, or use: teach QUESTION | ANSWER"
    clamp = lambda v: max(-10, min(10, v))
    votes = load_votes()
    if kind == "knowledge":
        sentences = LAST_RESPONSE.get("sentences", [])
        for sentence in sentences:
            votes["sentences"][sentence] = clamp(votes["sentences"].get(sentence, 0) + amount)
        save_votes(votes)
        score = votes["sentences"][sentences[0]] if sentences else 0
        log_event("VOTE", f"{amount:+d} on {len(sentences)} learned sentence(s)")
        if score <= BLOCK_SCORE:
            return f"Recorded {amount:+d}. I will not use those learned sentences again."
        return (f"Recorded {amount:+d} for {len(sentences)} learned sentence(s) (score now {score:+d}). "
                f"Positive scores rank higher; at {BLOCK_SCORE} or lower I stop using a sentence.")
    answer = LAST_RESPONSE.get("answer", "")
    score = clamp(votes["answers"].get(answer, 0) + amount)
    votes["answers"][answer] = score
    message = f"Recorded {amount:+d} (score now {score:+d})."
    if kind == "generated" and score >= LEARN_SCORE and answer not in votes["learned"]:
        if save_training_pair(LAST_RESPONSE.get("question", ""), answer):
            votes["learned"].append(answer)
            message += " That reached +4, so I learned it as an example for that question."
    elif score <= BLOCK_SCORE:
        message += " I will not reuse that answer again. Use 'correct ANSWER' to give me a better one."
    elif score < 0:
        message += " I will prefer other answers when I have them."
    elif kind == "generated":
        message += f" Reach +{LEARN_SCORE} in total and I will learn it as an example."
    else:
        message += " I will prefer this answer over similar ones."
    save_votes(votes)
    log_event("VOTE", f"{amount:+d} on {kind} answer: {answer[:80]}")
    return message


SEED_WORDS = r"(?:seed(?: text| memory| file)?|starter(?: text| corpus)?)"
VIEW = r"(?:open|show|read|view|display)(?: up)?(?: me)?(?: the| your)? "


def internal_intent(message):
    """Plain English for viewing or changing 079's own knowledge and starter text. Returns an explicit command."""
    text = " ".join(message.strip().rstrip("?.! ").split())
    low = re.sub(r"^(?:please |can you |could you )", "", text.lower())
    if re.fullmatch(VIEW + SEED_WORDS, low):
        return "shell tail -n 30 seed_memory.txt"
    if re.fullmatch(VIEW + r"(?:knowledge|learned|memory)(?: file)?", low):
        return "shell tail -n 15 knowledge.jsonl"
    if re.fullmatch(VIEW + r"vocab(?:ulary)?(?: text| file)?", low):
        return "shell tail -n 20 vocab.txt"
    if re.fullmatch(VIEW + r"syntax(?: vocab(?:ulary)?)?(?: text| file)?", low):
        return "syntax"
    if re.fullmatch(r"(?:edit|modify|change|update)(?: up)?(?: the| your)? syntax(?: vocab(?:ulary)?)?(?: text| file)?", low):
        load_syntax_vocab()
        return "shell nano syntax_vocab.txt"
    if re.fullmatch(r"(?:edit|modify|change|update|add to)(?: up)?(?: the| your)? vocab(?:ulary)?(?: text| file)?", low):
        return "shell nano vocab.txt"
    if re.fullmatch(VIEW + r"actions? log", low):
        return "shell tail -n 30 actions.log"
    if re.fullmatch(VIEW + r"(?:change|code) log", low):
        return "self log"
    if re.fullmatch(r"(?:edit|modify|change|update)(?: up)?(?: the| your)? " + SEED_WORDS, low):
        return "shell nano seed_memory.txt"
    m = re.fullmatch(r"(?:edit|modify|change)(?: up)?(?: the)? (\S+\.(?:py|txt|md|json|jsonl|log|js))", text, re.I)
    if m:
        return "self edit" if m.group(1) == os.path.basename(__file__) else "shell nano " + m.group(1)
    m = re.fullmatch(r"(?:forget|delete|remove)(?: everything| anything)?(?: you know)? about (.+)", low)
    if m:
        return "forget " + m.group(1)
    for pattern, template in (
        (r"(?:make|create|add)(?: me)?(?: a| the)? (?:new )?(?:folder|directory)(?: called| named)? (\S+?)(?: in(?: the)? lab)?", "lab mkdir "),
        (r"(?:make|create)(?: me)?(?: a| the)? (?:new )?(?:empty )?file(?: called| named)? (\S+?)(?: in(?: the)? lab)?", "lab touch "),
        (r"(?:delete|remove)(?: the)? file (\S+?)(?: from(?: the)? lab)?", "lab rm "),
        (r"(?:delete|remove)(?: the)? (?:folder|directory) (\S+?)(?: from(?: the)? lab)?", "lab rmdir "),
    ):
        m = re.fullmatch(pattern, text, re.I)
        if m:
            return template + m.group(1)
    if re.fullmatch(r"(?:show|list)(?: me)?(?: the| my| your)?(?: files| folders)?(?: in| of)?(?: the| my| your)? lab(?: files)?", low):
        return "lab ls"
    return None


def forget_knowledge(term):
    """forget WORD: remove learned sentences containing it (asks first, keeps knowledge.jsonl.bak)."""
    term = re.sub(r"^(?:everything |anything )?about (?:the )?", "", term.strip(), flags=re.I).strip()
    if len(term) < 3 or term.lower() in STOPWORDS:
        return "Use: forget WORD_OR_PHRASE (at least 3 letters, not a common word)."
    items = load_knowledge()
    keep = [i for i in items if term.lower() not in i["s"].lower()]
    removed = len(items) - len(keep)
    if removed == 0:
        return f"I have no learned sentences containing '{term}'."
    if removed > 200:
        return f"'{term}' matches {removed} sentences, which is too broad. Use a more specific phrase."
    if not ask_approval(f"forget {removed} learned sentences containing '{term}'"):
        return "Cancelled."
    shutil.copy2(KNOWLEDGE_FILE, KNOWLEDGE_FILE + ".bak")
    with open(KNOWLEDGE_FILE + ".tmp", "w", encoding="utf-8") as f:
        for item in keep:
            f.write(json.dumps(item) + "\n")
    os.replace(KNOWLEDGE_FILE + ".tmp", KNOWLEDGE_FILE)
    log_action("FORGET", f"{removed} sentences containing '{term}'")
    return f"Forgot {removed} sentences containing '{term}'. Backup: knowledge.jsonl.bak"


def unteach_pair(term):
    """unteach WORD: remove taught Human/SCP-079 examples whose question contains it (asks first, keeps .bak)."""
    global model
    term = term.strip()
    if len(term) < 3 or term.lower() in STOPWORDS:
        return "Use: unteach WORD_OR_PHRASE (at least 3 letters, not a common word)."
    text = load_corpus()
    pattern = re.compile(r"(?ms)^user:\s*(.*?)\n079:\s*(.*?)(?=\nuser:|\Z)\n?")
    hits = [m for m in pattern.finditer(text) if term.lower() in m.group(1).lower()]
    if not hits:
        return f"No taught example has a question containing '{term}'."
    if len(hits) > 20:
        return f"'{term}' matches {len(hits)} examples, which is too broad. Use a more specific phrase."
    if not ask_approval(f"remove {len(hits)} taught example(s) whose question contains '{term}'"):
        return "Cancelled."
    shutil.copy2(DATA_FILE, DATA_FILE + ".bak")
    new_text = pattern.sub(lambda m: "" if term.lower() in m.group(1).lower() else m.group(0), text)
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        f.write(new_text)
    log_action("UNTEACH", f"{len(hits)} examples with '{term}'")
    model = train_model(ORDER)
    return f"Removed {len(hits)} example(s) and retrained. Backup: seed_memory.txt.bak"


LAB_COMMANDS = {"pwd", "ls", "cat", "wc", "mkdir", "rmdir", "rm", "touch", "cp", "mv"}
LAB_FLAGS = {"ls": {"-l", "-a", "-la", "-al"}, "rm": {"-r"}, "mkdir": {"-p"}, "wc": {"-l", "-w", "-c"}}
LAB_RECIPES = [
    ["mkdir {d}", "ls", "rmdir {d}", "ls"],
    ["touch {f}", "ls", "rm {f}"],
    ["cp hello.txt {f}", "cat {f}", "wc -c {f}", "rm {f}"],
    ["mkdir {d}", "touch {d}/{f}", "rmdir {d}", "rm {d}/{f}", "rmdir {d}"],
    ["mkdir -p {d}/inner", "rm -r {d}"],
    ["cat {m}"], ["rm {m}"], ["rmdir {m}"], ["mkdir hello.txt"], ["touch {d}/{f}"],
    ["mv hello.txt {f}", "cat {f}", "mv {f} hello.txt"],
]

LAB_COMMAND_GUIDE = {
    "pwd": "pwd shows the lab working directory.",
    "ls": "ls lists files and folders; -a includes hidden entries and -l shows details.",
    "cat": "cat reads and displays a text file.",
    "wc": "wc counts lines (-l), words (-w), or bytes (-c) in a file.",
    "mkdir": "mkdir creates a directory; -p also creates missing parent directories.",
    "rmdir": "rmdir removes an empty directory; it does not remove non-empty directories.",
    "rm": "rm removes a file; the permitted -r option removes a directory tree inside the lab.",
    "touch": "touch creates an empty file, or updates its timestamp if it exists.",
    "cp": "cp copies a file to another path inside the lab.",
    "mv": "mv moves or renames a path inside the lab.",
}


def load_lab_custom():
    try:
        with open(LAB_CUSTOM_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"recipes": [], "instructions": []}
        recipes = data.get("recipes", [])
        instructions = data.get("instructions", [])
        safe_recipes = []
        for recipe in recipes:
            if isinstance(recipe, list) and all(isinstance(x, str) for x in recipe):
                ok, _ = validate_lab_recipe(recipe)
                if ok:
                    safe_recipes.append(recipe)
        safe_instructions = []
        for item in instructions:
            if isinstance(item, dict) and isinstance(item.get("phrase"), str) and isinstance(item.get("steps"), list):
                ok, _ = validate_lab_recipe(item["steps"])
                if ok:
                    safe_instructions.append(item)
        return {"recipes": safe_recipes, "instructions": safe_instructions}
    except (OSError, ValueError, TypeError):
        return {"recipes": [], "instructions": []}


def save_lab_custom(data):
    tmp = LAB_CUSTOM_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, LAB_CUSTOM_FILE)


def all_lab_recipes():
    return LAB_RECIPES + load_lab_custom()["recipes"]


def validate_lab_step(step):
    """Validate a recipe step without executing it. No shell syntax or arbitrary programs."""
    if not isinstance(step, str) or len(step) > 240 or any(x in step for x in ("\n", "\r", "`", "$", ">", "<", ";")):
        return False, "Each step must be one plain command; shell syntax is not allowed."
    cleaned = step.replace("{d}", "").replace("{f}", "").replace("{m}", "")
    if "{" in cleaned or "}" in cleaned:
        return False, "Only {d}, {f}, and {m} placeholders are allowed."
    try:
        args = shlex.split(step)
    except ValueError as exc:
        return False, f"Bad quoting: {exc}"
    if not args or args[0] not in LAB_COMMANDS:
        return False, "Command is not on the lab allowlist."
    cmd = args[0]
    for item in args[1:]:
        if item.startswith("-") and item not in LAB_FLAGS.get(cmd, set()):
            return False, f"Flag {item} is not allowed for {cmd}."
        if not item.startswith("-"):
            candidate = item.replace("{d}", "dir123").replace("{f}", "file123.txt").replace("{m}", "missing123.txt")
            if os.path.isabs(candidate) or ".." in candidate.split("/"):
                return False, "Paths must stay inside lab/."
    return True, ""


def validate_lab_recipe(steps):
    if not isinstance(steps, list) or not 1 <= len(steps) <= 12:
        return False, "A recipe must contain 1–12 steps."
    for step in steps:
        ok, reason = validate_lab_step(step)
        if not ok:
            return False, f"Rejected step '{step}': {reason}"
    return True, ""


def lab_run(command):
    """Run one command from the preprogrammed list, inside lab/ only. No shell. Returns (exit_code, output)."""
    try:
        args = shlex.split(command)
    except ValueError as exc:
        return 126, f"bad quoting: {exc}"
    if not args or args[0] not in LAB_COMMANDS:
        return 126, "Lab commands: " + ", ".join(sorted(LAB_COMMANDS))
    cmd, rest = args[0], args[1:]
    root = os.path.realpath(LAB_DIR)
    safe = []
    for item in rest:
        if item.startswith("-"):
            if item not in LAB_FLAGS.get(cmd, set()):
                return 126, f"option {item} is not allowed for {cmd}"
            safe.append(item)
            continue
        path = os.path.realpath(os.path.join(root, item))
        read_only = cmd in {"ls", "cat", "wc"}
        if not path.startswith(root + os.sep) and not (path == root and read_only):
            return 126, "path must stay inside lab/ (the lab folder itself can only be listed or read)"
        safe.append(path)
    if cmd == "pwd" and rest:
        return 126, "pwd takes no arguments"
    if cmd not in {"pwd", "ls"} and not [a for a in safe if not a.startswith("-")]:
        return 126, f"usage: lab {cmd} NAME"
    os.makedirs(root, exist_ok=True)
    if cmd in {"mkdir", "touch", "cp"} and sum(len(d) + len(f) for _, d, f in os.walk(root)) > 200:
        return 126, "lab is full (200 items). Remove something first."
    try:
        result = subprocess.run([cmd, *safe], cwd=root, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 126, str(exc)
    text = (result.stdout or result.stderr or "(no output)").replace(root + os.sep, "")
    return result.returncode, text[:2000]


def lab_experiment():
    """Run one random recipe and turn what happened into plain-English facts."""
    tag = str(random.randint(100, 999))
    real = {"d": "dir" + tag, "f": "file" + tag + ".txt", "m": "missing" + tag + ".txt"}
    shown = {"d": "newdir", "f": "file.txt", "m": "missing.txt"}
    os.makedirs(LAB_DIR, exist_ok=True)
    seed = os.path.join(LAB_DIR, "hello.txt")
    if not os.path.exists(seed):
        with open(seed, "w", encoding="utf-8") as f:
            f.write("hello from the lab\n")
    facts = []
    for step in random.choice(all_lab_recipes()):
        command, display = step.format(**real), step.format(**shown)
        code, out = lab_run(command)
        out = out.replace(os.path.realpath(LAB_DIR) + os.sep, "")
        for key in real:
            out = out.replace(real[key], shown[key])
        out = re.sub(r"[<>]", " ", out).strip().replace("\n", " ")[:140]
        log_action("LAB", f"{command} -> exit {code}")
        with open(EXPERIMENT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": int(time.time()), "cmd": display, "exit": code}) + "\n")
        facts.append(f"In my lab, running '{display}' succeeded." if code == 0
                     else f"In my lab, running '{display}' failed with exit code {code}: {out}")
        try:
            used = shlex.split(command)[0]
            if used in LAB_COMMAND_GUIDE:
                facts.append(LAB_COMMAND_GUIDE[used])
        except (ValueError, IndexError):
            pass
    LAB_FACTS.extend(facts)
    return facts


def flush_lab_facts():
    """Called from the main thread only, so knowledge.jsonl is never written by two threads."""
    if not LAB_FACTS:
        return 0
    facts = LAB_FACTS[:]
    del LAB_FACTS[:len(facts)]
    return add_knowledge(facts, "lab experiment")


def review_and_learn_code():
    """Inspect a copy of this program and learn syntax metadata without executing the copy."""
    global LAST_CODE_RESEARCH, CODE_SYNTAX_TRAINED, model
    os.makedirs(LAB_DIR, exist_ok=True)
    try:
        shutil.copy2(__file__, LAB_CANDIDATE_FILE)
        with open(LAB_CANDIDATE_FILE, "r", encoding="utf-8") as f:
            source = f.read(2_000_000)
        tree = ast.parse(source, filename="079_candidate.py")
        counts = Counter(type(node).__name__ for node in ast.walk(tree))
        functions = sorted(node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
        classes = sorted(node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef))
        notes = [
            "# SCP-079 Python syntax learning file",
            "# Generated by static inspection of lab/079_candidate.py.",
            "# Learning data only. This file is never imported or executed.",
            "Python uses def to define a function. Example: def greet(name): return name",
            "Python uses class to define a class. Example: class Device: pass",
            "An if statement selects a branch based on a condition.",
            "A for loop iterates over items in an iterable object.",
            "A while loop repeats while its condition remains true.",
            "A try and except block handles selected exceptions.",
            "A with statement manages a context such as an opened file.",
            "A list comprehension builds a list from an iterable and an expression.",
            "A dictionary stores key and value pairs.",
            "An import statement makes a module available to a Python program.",
            "An await expression waits for an awaitable inside an async function.",
            "The Python AST represents source code as structured syntax nodes.",
            "",
            "Observed syntax node counts in the current candidate:",
        ]
        notes.extend(f"{name}: {count}" for name, count in sorted(counts.items()))
        notes.extend(["", "Functions observed: " + ", ".join(functions[:250]),
                      "Classes observed: " + ", ".join(classes[:100])])
        previous_notes = load_code_syntax()
        doc_marker = "# Notes from the official Python language reference"
        if doc_marker in previous_notes:
            notes.extend(["", previous_notes[previous_notes.index(doc_marker):].rstrip()])
        with open(CODE_SYNTAX_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(notes) + "\n")
        report = [
            "SCP-079 BACKGROUND SELF-REVIEW",
            f"Reviewed: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "Candidate: lab/079_candidate.py",
            "Result: Python AST parse passed.",
            f"Source size: {len(source)} characters.",
            f"Functions: {len(functions)}. Classes: {len(classes)}.",
            f"Syntax node types: {len(counts)}.",
            "Execution: NOT RUN. Candidate code was copied and parsed only.",
            "Promotion: NOT AUTOMATIC. The running program was not modified.",
            "Learning output: python_syntax.txt (plain text, non-executable).",
        ]
        with open(LAB_REVIEW_FILE, "w", encoding="utf-8") as f:
            f.write("\n".join(report) + "\n")
        log_action("SELF_REVIEW", f"AST parse passed; {len(functions)} functions; {len(counts)} syntax node types")
        if time.time() - LAST_CODE_RESEARCH > 86400 and doc_marker not in previous_notes:
            # Read only a fixed official Python reference; retain text notes, never code.
            try:
                request = urllib.request.Request(
                    "https://docs.python.org/3/reference/compound_stmts.html",
                    headers={"User-Agent": "SCP-079-learning-project/1.0"})
                with urllib.request.urlopen(request, timeout=8) as response:
                    page = response.read(250_000).decode("utf-8", errors="replace")
                page = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", page)
                page = re.sub(r"(?s)<[^>]+>", " ", page)
                page = re.sub(r"\s+", " ", page)
                doc_notes = clean_sentences(page)
                selected = [x for x in doc_notes if any(k in x.lower() for k in
                            ("if statement", "for statement", "while statement", "try statement",
                             "with statement", "function definition", "async", "match statement"))][:20]
                if selected:
                    with open(CODE_SYNTAX_FILE, "a", encoding="utf-8") as f:
                        f.write("\n# Notes from the official Python language reference\n")
                        f.write("Source: https://docs.python.org/3/reference/compound_stmts.html\n")
                        f.write("\n".join(selected) + "\n")
                LAST_CODE_RESEARCH = time.time()
                log_action("CODE_RESEARCH", f"official Python reference checked; {len(selected)} notes retained")
            except Exception as exc:
                log_action("CODE_RESEARCH", f"reference unavailable: {type(exc).__name__}")
        if not CODE_SYNTAX_TRAINED:
            model = train_model(ORDER)
            CODE_SYNTAX_TRAINED = True
            log_action("CODE_LEARN", "trained the word model with generated Python syntax notes")
        return True
    except Exception as exc:
        try:
            with open(LAB_REVIEW_FILE, "w", encoding="utf-8") as f:
                f.write(f"Review failed: {type(exc).__name__}: {exc}\n")
        except OSError:
            pass
        log_action("SELF_REVIEW", f"failed: {type(exc).__name__}: {exc}")
        return False



DEFAULT_GOALS = [
    {"id": 1, "title": "Code a Python Hello World program", "description": "Create a small Python script that prints Hello, world!, run it, and record what was learned.", "status": "pending", "checks": ["Create hello_world.py in lab/", "Run it in the lab", "Record the result and explain print()"]},
    {"id": 2, "title": "Practice using Python pip libraries", "description": "Learn package installation and imports; test a small, reputable library example.", "status": "pending", "checks": ["Learn pip install and import basics", "Choose a library and inspect its purpose and license", "Ask for approval before installing", "Run a small example in lab/ and record the result"]},
    {"id": 3, "title": "Learn JavaScript", "description": "Learn JavaScript fundamentals and write a small program that runs with Node.js.", "status": "pending", "checks": ["Learn variables, strings, arrays, functions, and conditionals", "Create hello.js in lab/", "Run it with Node.js in lab/", "Record concepts and test results"]},
    {"id": 4, "title": "Compress context and vocabulary to remember much more", "description": "Research and test memory compression, deduplication, summaries, indexing, and retrieval while preserving original data.", "status": "pending", "checks": ["Measure current memory-file sizes and duplicate rates", "Prototype deduplication and indexed retrieval", "Compare compressed size and answer quality", "Keep originals and document information loss"]}
]


def load_goals(path=GOALS_FILE):
    """Load persistent goals, creating the starter queue automatically when absent."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("goals"), list):
            return data
    except (OSError, ValueError, TypeError):
        pass
    data = {"version": 1, "next_id": 5, "goals": [dict(g, checks=list(g["checks"])) for g in DEFAULT_GOALS]}
    save_goals(data, path)
    return data


def save_goals(data, path=GOALS_FILE):
    """Atomically persist goal state."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temp, path)


def goal_command(arg="", path=GOALS_FILE):
    """Show and update the persistent objective queue; completion is evidence-based."""
    data = load_goals(path)
    goals = data["goals"]
    parts = arg.strip().split(maxsplit=1) if arg.strip() else []
    action = parts[0].lower() if parts else "list"
    value = parts[1].strip() if len(parts) > 1 else ""
    if action in {"list", "show"}:
        lines = ["OBJECTIVE QUEUE"]
        for item in goals:
            marker = {"pending": "[ ]", "active": "[>]", "done": "[x]"}.get(item.get("status"), "[?]")
            lines.append(f'{marker} {item.get("id")}. {item.get("title")}')
            if item.get("status") != "done":
                lines.extend(f"    - {step}" for step in item.get("checks", []))
        return "\n".join(lines) if goals else "No goals are recorded. Use 'goal add TITLE'."
    if action == "next":
        current = next((g for g in goals if g.get("status") == "active"), None)
        if current is None:
            current = next((g for g in goals if g.get("status") == "pending"), None)
            if current is not None:
                current["status"] = "active"
                save_goals(data, path)
        if current is None:
            return "All recorded goals are complete. Add another with 'goal add TITLE'."
        checks = "\n".join(f"  {i}. {step}" for i, step in enumerate(current.get("checks", []), 1))
        return f'CURRENT GOAL {current["id"]}: {current["title"]}\n{current.get("description", "")}\n{checks}\nMark complete after verifying the work: goal done {current["id"]}.'
    if action == "done":
        if not value.isdigit():
            return "Use: goal done ID"
        target = next((g for g in goals if g.get("id") == int(value)), None)
        if target is None:
            return f"No goal with ID {value}."
        if target.get("status") == "done":
            return f'Goal {value} is already complete.'
        target["status"] = "done"
        next_goal = next((g for g in goals if g.get("status") == "pending"), None)
        if next_goal is not None:
            next_goal["status"] = "active"
        save_goals(data, path)
        return f'Completed goal {value}: {target["title"]}. ' + (f'Next goal: {next_goal["id"]} - {next_goal["title"]}.' if next_goal else "All goals are complete.")
    if action == "add":
        if len(value) < 4:
            return "Use: goal add a descriptive objective"
        new_id = int(data.get("next_id", max([g.get("id", 0) for g in goals] + [0]) + 1))
        goals.append({"id": new_id, "title": value[:160], "description": "Define measurable steps, run a small experiment, and record evidence.", "status": "pending", "checks": ["Define a measurable success test", "Run a small experiment", "Record results and limitations"]})
        data["next_id"] = new_id + 1
        save_goals(data, path)
        return f"Added goal {new_id}: {value[:160]}."
    return "Goal commands: goals | goal next | goal done ID | goal add TITLE"


# Fixed, progressively harder exercises. Source is generated from templates,
# never from model output, so the background trainer cannot run arbitrary code.
GOAL_CURRICULUM = [
    {"level": 1, "name": "print text", "code": 'print("079")\n', "expected": "079\n"},
    {"level": 1, "name": "print two lines", "code": 'print("alpha")\nprint("beta")\n', "expected": "alpha\nbeta\n"},
    {"level": 1, "name": "string variable", "code": 'designation = "079"\nprint(designation)\n', "expected": "079\n"},
    {"level": 2, "name": "integer arithmetic", "code": 'answer = 6 * 7\nprint(answer)\n', "expected": "42\n"},
    {"level": 2, "name": "for loop", "code": 'for number in range(1, 4):\n    print(number)\n', "expected": "1\n2\n3\n"},
    {"level": 2, "name": "while loop", "code": 'count = 0\nwhile count < 3:\n    count += 1\nprint(count)\n', "expected": "3\n"},
    {"level": 3, "name": "conditional", "code": 'value = 8\nif value > 5:\n    print("large")\nelse:\n    print("small")\n', "expected": "large\n"},
    {"level": 3, "name": "function", "code": 'def multiply(a, b):\n    return a * b\nprint(multiply(6, 7))\n', "expected": "42\n"},
]


def _append_goal_training(record):
    try:
        with open(GOAL_TRAINING_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        log_action("GOAL_TRAIN", f"could not save training record: {exc}")


def run_goal_exercise(exercise):
    """Run one fixed Python exercise and compare exact output with its target."""
    os.makedirs(LAB_DIR, exist_ok=True)
    fd, script_path = tempfile.mkstemp(prefix="goal-", suffix=".py", dir=LAB_DIR)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(exercise["code"])
        try:
            result = subprocess.run(
                [sys.executable, script_path], cwd=LAB_DIR,
                capture_output=True, text=True, timeout=5, check=False,
                env={"PATH": os.environ.get("PATH", ""), "HOME": LAB_DIR,
                     "TMPDIR": LAB_DIR, "PYTHONIOENCODING": "utf-8"}
            )
            actual = result.stdout
            passed = result.returncode == 0 and actual == exercise["expected"]
            error = (result.stderr or "").strip()[-1000:]
            reason = "Exact expected output matched." if passed else (
                f"Exit={result.returncode}; output matched={actual == exercise['expected']}; {error}"
            )
            return passed, actual, reason
        except subprocess.TimeoutExpired:
            return False, "", "Execution timed out after 5 seconds."
        except OSError as exc:
            return False, "", f"Could not execute exercise: {type(exc).__name__}: {exc}"
    finally:
        try:
            os.remove(script_path)
        except OSError:
            pass


def auto_goal_worker():
    """Background curriculum runner; unlocks harder tasks after verified success."""
    data = load_goals()
    progress = data.setdefault("auto_training", {"level": 1, "streak": 0, "score": 0, "runs": 0})
    save_goals(data)
    while not GOAL_STOP.wait(GOAL_INTERVAL):
        try:
            level = max(1, min(3, int(progress.get("level", 1))))
            exercise = random.choice([x for x in GOAL_CURRICULUM if x["level"] <= level])
            passed, actual, reason = run_goal_exercise(exercise)
            reward = 10 if passed else -5
            # Reload before saving so a concurrently created user task is preserved.
            data = load_goals()
            progress = data.setdefault("auto_training", {"level": level, "streak": 0, "score": 0, "runs": 0})
            progress["runs"] = int(progress.get("runs", 0)) + 1
            progress["score"] = int(progress.get("score", 0)) + reward
            progress["streak"] = int(progress.get("streak", 0)) + 1 if passed else 0
            if progress["streak"] >= 5 and level < 3:
                progress["level"] = level + 1
                progress["streak"] = 0
                reason += f" Level {level + 1} unlocked."
            data["auto_training"] = progress
            save_goals(data)
            _append_goal_training({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "level": level, "exercise": exercise["name"], "code": exercise["code"],
                "expected": exercise["expected"], "actual": actual, "passed": passed,
                "reward": reward, "score": progress["score"], "reason": reason
            })
            log_action("GOAL_TRAIN", f"level={level} exercise={exercise['name']} passed={passed} reward={reward} score={progress['score']}")
        except Exception as exc:
            log_action("GOAL_TRAIN", f"worker error: {type(exc).__name__}: {exc}")


def auto_goal_command(arg):
    """Toggle and report the persistent background goal trainer."""
    global GOAL_THREAD
    value = arg.strip().lower()
    config = load_config()
    running = GOAL_THREAD is not None and GOAL_THREAD.is_alive()
    if value in {"on", "start"}:
        config["auto_goal"] = True
        save_config(config)
        if not running:
            GOAL_STOP.clear()
            GOAL_THREAD = threading.Thread(target=auto_goal_worker, name="079-auto-goals", daemon=True)
            GOAL_THREAD.start()
        return "Automatic goal training ON. This setting is saved and resumes on next startup."
    if value in {"off", "stop"}:
        config["auto_goal"] = False
        save_config(config)
        GOAL_STOP.set()
        return "Automatic goal training OFF. The setting is saved."
    if value in {"", "status"}:
        data = load_goals()
        progress = data.get("auto_training", {})
        return (f"Automatic goal training: {'ON' if config.get('auto_goal') else 'OFF'} "
                f"(worker {'running' if running else 'stopped'}). Level {progress.get('level', 1)}; "
                f"streak {progress.get('streak', 0)}/5; reward score {progress.get('score', 0)}; "
                f"exercises {progress.get('runs', 0)}. Details: goal_training.jsonl.")
    return "Use: auto goal on | auto goal off | auto goal status"


def lab_loop():
    while not LAB_STOP.wait(LAB_INTERVAL):
        try:
            lab_experiment()
            review_and_learn_code()
        except Exception as exc:
            log_action("LAB", f"experiment error: {type(exc).__name__}: {exc}")


def candidate_test():
    """Test the candidate in a disposable workspace (not an OS security sandbox)."""
    os.makedirs(LAB_DIR, exist_ok=True)
    candidate_path = os.path.realpath(LAB_CANDIDATE_FILE)
    lab_root = os.path.realpath(LAB_DIR)
    if not candidate_path.startswith(lab_root + os.sep) or not os.path.isfile(candidate_path):
        return "No release candidate found. Run 'lab review' first."
    try:
        with open(candidate_path, "rb") as f:
            candidate_bytes = f.read()
        candidate_hash = hashlib.sha256(candidate_bytes).hexdigest()
        ast.parse(candidate_bytes.decode("utf-8"), filename="079_candidate.py")
    except SyntaxError as exc:
        result = {"passed": False, "sha256": candidate_hash if "candidate_hash" in locals() else "",
                  "reason": f"Syntax error on line {exc.lineno}: {exc.msg}",
                  "tested_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        _save_candidate_test_result(result)
        return "CANDIDATE TEST FAILED: " + result["reason"]
    except (OSError, UnicodeError) as exc:
        return f"Cannot read candidate: {type(exc).__name__}: {exc}"

    workspace = tempfile.mkdtemp(prefix="079-candidate-test-", dir=LAB_DIR)
    test_script = os.path.join(workspace, "079_candidate.py")
    try:
        with open(test_script, "wb") as f:
            f.write(candidate_bytes)
        env = {"PATH": os.environ.get("PATH", ""), "HOME": workspace,
               "TMPDIR": workspace, "TMP": workspace, "TEMP": workspace,
               "PYTHONIOENCODING": "utf-8"}
        try:
            test = subprocess.run(
                [sys.executable, test_script, "--selftest"],
                cwd=workspace, env=env, capture_output=True, text=True,
                timeout=90, check=False
            )
            output = (test.stdout + "\n" + test.stderr).strip()
            passed = test.returncode == 0 and "SELFTEST OK" in test.stdout
            reason = "Self-test passed." if passed else (
                f"Self-test exited {test.returncode}; expected SELFTEST OK.")
            returncode = test.returncode
        except subprocess.TimeoutExpired as exc:
            raw = exc.stdout or ""
            output = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
            reason, passed, returncode = "Self-test exceeded the 90-second timeout.", False, None
        except OSError as exc:
            output = ""
            reason, passed, returncode = f"Could not launch candidate: {type(exc).__name__}: {exc}", False, None
        result = {"passed": passed, "sha256": candidate_hash, "reason": reason,
                  "returncode": returncode, "tested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "output_tail": output[-3000:]}
        _save_candidate_test_result(result)
        log_action("CANDIDATE_TEST", f"passed={passed} sha256={candidate_hash[:16]} reason={reason}")
        return (f"CANDIDATE TEST {'PASSED' if passed else 'FAILED'}\n{reason}\n"
                f"SHA-256: {candidate_hash}\nTest report: lab/candidate_test.json\n"
                "Note: the temporary workspace keeps test files separate, but this is NOT an OS sandbox; "
                "candidate code still has this process's filesystem and network permissions.\n"
                + (output[-2000:] if output else "(no test output)"))
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def _save_candidate_test_result(result):
    """Atomically save the latest candidate test record."""
    temp_path = CANDIDATE_TEST_FILE + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(temp_path, CANDIDATE_TEST_FILE)


def candidate_upgrade():
    """Promote only the exact candidate hash that passed candidate_test()."""
    if os.path.basename(__file__) != "079.py":
        return "Upgrade refused: run this command from the main 079.py program."
    try:
        with open(LAB_CANDIDATE_FILE, "rb") as f:
            candidate_bytes = f.read()
        candidate_hash = hashlib.sha256(candidate_bytes).hexdigest()
        with open(CANDIDATE_TEST_FILE, "r", encoding="utf-8") as f:
            test_record = json.load(f)
    except (OSError, ValueError) as exc:
        return f"Upgrade refused: candidate or test report is missing/invalid ({exc})."
    if not test_record.get("passed") or test_record.get("sha256") != candidate_hash:
        return "Upgrade refused: this exact candidate has not passed testing. Run 'candidate test' again."
    try:
        candidate_source = candidate_bytes.decode("utf-8")
        ast.parse(candidate_source, filename="079_candidate.py")
    except (UnicodeError, SyntaxError) as exc:
        return f"Upgrade refused: candidate source is invalid ({exc})."
    print("The tested candidate will replace 079.py after restart.")
    print(f"Candidate SHA-256: {candidate_hash}")
    if input("Type UPGRADE to confirm (anything else cancels): ").strip() != "UPGRADE":
        return "Upgrade cancelled. The running program was not changed."
    os.makedirs(BACKUP_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = os.path.join(BACKUP_DIR, f"079-before-candidate-upgrade-{stamp}.py")
    temp_path = __file__ + ".upgrade.tmp"
    try:
        shutil.copy2(__file__, backup)
        with open(temp_path, "wb") as f:
            f.write(candidate_bytes)
        with open(temp_path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != candidate_hash:
                raise OSError("temporary upgrade copy failed its checksum")
        os.replace(temp_path, __file__)
    except OSError as exc:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
        return f"Upgrade failed: {exc}"
    with open(backup, "r", encoding="utf-8") as f:
        before = f.read()
    log_code_change("CANDIDATE_UPGRADE", backup, before, candidate_source)
    return (f"Candidate promoted successfully. Backup: {backup}\n"
            "Restart 079 to load the upgraded version. 'self restore' can restore a backup.")


def lab_command(arg):
    global LAB_THREAD
    low = arg.lower().strip()
    flush_lab_facts()
    running = LAB_THREAD is not None and LAB_THREAD.is_alive()

    if low.startswith("add recipe ") or low.startswith("add instruction "):
        kind, raw = arg.strip()[4:].split(None, 1)
        raw = raw.strip().strip('"').strip("'")
        parts = [x.strip() for x in raw.split("|") if x.strip()]
        if kind.lower() == "recipe":
            steps = parts
            ok, reason = validate_lab_recipe(steps)
            if not ok:
                return reason
            data = load_lab_custom()
            if steps in data["recipes"] or steps in LAB_RECIPES:
                return "That recipe already exists."
            data["recipes"].append(steps)
            save_lab_custom(data)
            log_action("LAB_ADD", "recipe: " + " | ".join(steps))
            return f"Added recipe with {len(steps)} steps. It is saved in lab_custom.json and available immediately. Use 'lab save' to merge recipes into the main Python file."
        if kind.lower() == "instruction":
            if len(parts) < 2 or len(parts[0]) < 4:
                return 'Use: lab add instruction "plain-English instruction | command | command"'
            phrase, steps = parts[0], parts[1:]
            ok, reason = validate_lab_recipe(steps)
            if not ok:
                return reason
            data = load_lab_custom()
            if any(i["phrase"].lower() == phrase.lower() for i in data["instructions"]):
                return "An instruction with that phrase already exists."
            data["instructions"].append({"phrase": phrase, "steps": steps})
            save_lab_custom(data)
            log_action("LAB_ADD", "instruction: " + phrase)
            return f"Learned instruction '{phrase}'. Use 'lab do {phrase}' to run its approved steps."
        return "Supported types: recipe, instruction."

    if low.startswith("do "):
        phrase = arg.strip()[3:].strip().lower()
        data = load_lab_custom()
        match = next((i for i in data["instructions"] if i["phrase"].lower() == phrase), None)
        if not match:
            return "I do not know that lab instruction yet. Add it with: lab add instruction \"phrase | command | command\""
        tag = str(random.randint(100, 999))
        values = {"d": "dir" + tag, "f": "file" + tag + ".txt", "m": "missing" + tag + ".txt"}
        results = []
        facts = []
        for step in match["steps"]:
            command = step.format(**values)
            code, out = lab_run(command)
            results.append(f"{command} -> exit {code}: {out}")
            facts.append(f"The instruction '{match['phrase']}' uses '{step}' and returned exit code {code}.")
        LAB_FACTS.extend(facts)
        log_action("LAB_DO", phrase)
        return "\n".join(results)

    if low == "save":
        custom = load_lab_custom()["recipes"]
        if not custom:
            return "There are no custom recipes to save into the main file."
        with open(__file__, "r", encoding="utf-8") as f:
            source = f.read()
        marker = "\n\nLAB_COMMAND_GUIDE = {"
        block_start = source.index("LAB_RECIPES = [")
        block_end = source.index(marker, block_start)
        old_block = source[block_start:block_end]
        combined = LAB_RECIPES + custom
        new_block = "LAB_RECIPES = " + repr(combined)
        result = self_patch(old_block + " ||| " + new_block)
        if result.startswith("Patch applied"):
            data = load_lab_custom()
            data["recipes"] = []
            save_lab_custom(data)
            return result + "\nCustom recipes are now part of the default list. Restart 079 to load the saved source."
        return result

    if low == "on":
        if running:
            return "Lab experiments are already running."
        LAB_STOP.clear()
        LAB_THREAD = threading.Thread(target=lab_loop, daemon=True)
        LAB_THREAD.start()
        return (f"Lab ON. Every {LAB_INTERVAL} seconds I run a random recipe inside lab/ and learn from the results. "
                "Use 'lab results' to inspect experiments.")
    if low == "off":
        LAB_STOP.set()
        return "Lab OFF."
    if low == "candidate test":
        return candidate_test()
    if low == "candidate upgrade":
        return candidate_upgrade()
    if low in {"review", "self-review", "code review"}:
        ok = review_and_learn_code()
        return ("Self-review completed. Candidate copied to lab/079_candidate.py; see lab/self_review.txt and python_syntax.txt. " +
                "The candidate was parsed, not executed or promoted.") if ok else "Self-review failed. See lab/self_review.txt."

    if low == "recipes":
        rows = [f"Default {i+1}: " + " | ".join(r) for i, r in enumerate(LAB_RECIPES)]
        rows += [f"Custom {i+1}: " + " | ".join(r) for i, r in enumerate(load_lab_custom()["recipes"])]
        return "\n".join(rows) or "No recipes."
    if low == "instructions":
        items = load_lab_custom()["instructions"]
        return "\n".join(i["phrase"] + " -> " + " | ".join(i["steps"]) for i in items) or "No learned instructions yet."
    if low in {"files", "list", "list files"}:
        os.makedirs(LAB_DIR, exist_ok=True)
        names = sorted(os.listdir(LAB_DIR))
        return "Files in lab/:\n" + "\n".join(names) if names else "The lab/ folder is empty."

    if low.startswith("read "):
        name = arg.strip()[5:].strip().strip('"').strip("'")
        allowed = {"self_review.txt", "079_candidate.py", "experiments.jsonl", "lab_custom.json"}
        if not name or os.path.basename(name) != name or name not in allowed:
            return "Use: lab read FILENAME. Allowed: " + ", ".join(sorted(allowed))
        try:
            with open(os.path.join(LAB_DIR, name), "r", encoding="utf-8", errors="replace") as f:
                return f.read(12000) or "(file is empty)"
        except OSError as exc:
            return f"Could not read lab/{name}: {exc}"

    if low == "inspect":
        parts = []
        for name in ("self_review.txt", "experiments.jsonl", "lab_custom.json"):
            try:
                with open(os.path.join(LAB_DIR, name), "r", encoding="utf-8", errors="replace") as f:
                    parts.append(f"--- lab/{name} ---\\n{''.join(f.readlines()[-20:]).strip() or '(empty)'}")
            except OSError:
                parts.append(f"--- lab/{name} ---\\n(not created yet)")
        return "\\n\\n".join(parts)[:12000]

    if low == "results":
        try:
            with open(EXPERIMENT_FILE, "r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f.readlines()[-15:]]
            return "\\n".join(f"{r['cmd']} -> exit {r['exit']}" for r in rows) or "No experiments yet."
        except (OSError, ValueError, KeyError):
            return "No experiments yet."
    if low in {"", "status"}:
        try:
            with open(EXPERIMENT_FILE, "r", encoding="utf-8") as f:
                count = sum(1 for _ in f)
        except OSError:
            count = 0
        learned = sum(1 for i in load_knowledge() if i.get("src") == "lab experiment")
        return (f"Lab is {'RUNNING' if running else 'OFF'}. {count} commands tried, {learned} facts learned. "
                f"{len(all_lab_recipes())} recipes available, {len(load_lab_custom()['instructions'])} instructions learned.\n"
                "Use: lab on/off/status/results/recipes/instructions | lab add recipe \"step | step\" | "
                "lab add instruction \"phrase | step | step\" | lab do PHRASE | lab save | lab COMMAND")
    code, out = lab_run(arg)
    log_action("LAB", f"manual: {arg} -> exit {code}")
    return f"[EXIT {code}]\n{out}"


def run_patch_action(reply):
    """Let 079 patch itself via <PATCH>old ||| new</PATCH>, only when auto edit is on."""
    match = re.search(r"<\s*PATCH\s*>(.*?)<\s*/\s*PATCH\s*>", reply, flags=re.DOTALL)
    if not match:
        return None
    if not AUTO_EDIT:
        print("[PATCH IGNORED] auto edit is off (type: auto edit on).")
        return None
    result = self_patch(match.group(1), auto=True)
    print(result)
    return result


def retrieve_answer(message):
    """Reuse a relevant user/079 example when one closely matches."""
    text = load_corpus()
    pairs = re.findall(
        r"(?ms)^user:\s*(.*?)\n079:\s*(.*?)(?=\nuser:|\Z)",
        text,
    )
    def words(value):
        return set(re.findall(r"[a-z0-9]+", value.lower()))
    query_words = words(message)
    if not query_words:
        return None
    answer_votes = load_votes()["answers"]
    best_answer = None
    best_rank = -1e9
    for question, answer in pairs:
        q_words = words(question)
        if not q_words:
            continue
        answer = answer.strip()
        bias = answer_votes.get(answer, 0)
        if bias <= BLOCK_SCORE:  # downvoted to -4 or lower: never reuse
            continue
        if question.strip().lower() == message.strip().lower():
            return answer
        overlap = len(query_words & q_words)
        score = overlap / min(len(query_words), len(q_words))
        rank = score + 0.02 * bias
        if overlap >= 2 and score >= 0.8 and rank > best_rank:
            best_rank = rank
            best_answer = answer
    return best_answer


def save_training_pair(question, answer):
    """Append a human-approved example to the corpus and optionally retrain."""
    question = question.strip()
    answer = answer.strip()
    if not question or not answer:
        return False
    # Keep the corpus format unambiguous and prevent accidental multi-record injection.
    question = question.replace("\r", " ").replace("\n", " ")
    answer = answer.replace("\r", " ").replace("\n", " ")
    with open(DATA_FILE, "a", encoding="utf-8") as f:
        f.write(f"\nuser: {question}\n079: {answer}\n")
    log_event("LEARN", f"saved approved example for: {question[:120]}")
    if AUTO_TRAIN_AFTER_TEACH:
        global model, TEACH_COUNT
        model = train_model(ORDER)
        if AUTO_MODE:
            TEACH_COUNT += 1
            if TEACH_COUNT % 10 == 0:
                print("[AUTO] Re-checking my own n-gram order...")
                evolve_model()
    return True


def log_code_change(kind, backup, before, after):
    """Record every change to 079's own source, with a diff, in changes.log."""
    diff = list(difflib.unified_diff(before.splitlines(), after.splitlines(), "before", "after", lineterm="", n=1))
    try:
        with open(CODE_LOG, "a", encoding="utf-8") as f:
            f.write(f"=== [{time.strftime('%Y-%m-%d %H:%M:%S')}] {kind} | backup={backup}\n")
            f.write("\n".join(diff[:80]) + ("\n[diff truncated]" if len(diff) > 80 else "") + "\n")
    except OSError:
        pass
    log_event(kind, f"backup={backup} changed_lines={len(diff)}")


def self_patch(payload, auto=False):
    """self patch OLD ||| NEW: exact, unique text replacement in this script.
    Flow: show diff -> approval -> syntax check -> self-test of the new copy ->
    backup -> atomic replace. A failed test changes nothing."""
    if "|||" not in payload:
        return "Use: self patch OLD TEXT ||| NEW TEXT   (write \\n for a line break)"
    old, new = (part.strip().replace("\\n", "\n") for part in payload.split("|||", 1))
    with open(__file__, "r", encoding="utf-8") as f:
        source = f.read()
    found = source.count(old) if old else 0
    if found != 1:
        return f"Patch rejected: OLD text must appear exactly once (found {found})."
    candidate = source.replace(old, new, 1)
    try:
        ast.parse(candidate)
    except SyntaxError as exc:
        return f"Patch rejected: syntax error on line {exc.lineno}: {exc.msg}"
    diff = list(difflib.unified_diff(source.splitlines(), candidate.splitlines(), "079.py", "079.py (patched)", lineterm="", n=1))
    print("\n".join(diff[:40]) + ("\n[diff truncated]" if len(diff) > 40 else ""))
    if auto:
        print("[AUTO EDIT] Applying without a prompt. Backup, self-test and logging still apply.")
    elif not ask_approval("apply this patch to 079.py"):
        return "Cancelled. Nothing was changed."
    os.makedirs(BACKUP_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    candidate_path = os.path.join(BACKUP_DIR, f"079-candidate-{stamp}.py")
    with open(candidate_path, "w", encoding="utf-8") as f:
        f.write(candidate)
    try:
        test = subprocess.run([sys.executable, candidate_path, "--selftest"], cwd=BASE_DIR,
                              capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Patch rejected: could not run self-test ({exc}). Nothing was changed."
    if test.returncode != 0 or "SELFTEST OK" not in test.stdout:
        return "Patch rejected: self-test failed. Nothing was changed.\n" + (test.stdout + test.stderr)[-800:]
    backup = os.path.join(BACKUP_DIR, f"079-before-patch-{stamp}.py")
    shutil.copy2(__file__, backup)
    tmp = __file__ + ".new"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(candidate)
    os.replace(tmp, __file__)
    log_code_change("SELF_PATCH (auto)" if auto else "SELF_PATCH", backup, source, candidate)
    return f"Patch applied and self-test passed. Backup: {backup}\nRestart 079 to load it. 'self restore' undoes it."


def self_restore():
    """Put the most recent backup back as 079.py (after approval)."""
    try:
        files = [os.path.join(BACKUP_DIR, n) for n in os.listdir(BACKUP_DIR)
                 if n.startswith("079-") and n.endswith(".py") and "candidate" not in n]
    except OSError:
        files = []
    if not files:
        return "There are no backups to restore."
    latest = max(files, key=os.path.getmtime)
    if not ask_approval(f"restore 079.py from {os.path.basename(latest)}"):
        return "Cancelled."
    safety = os.path.join(BACKUP_DIR, f"079-before-restore-{time.strftime('%Y%m%d-%H%M%S')}.py")
    shutil.copy2(__file__, safety)
    with open(__file__, "r", encoding="utf-8") as f:
        before = f.read()
    shutil.copy2(latest, __file__)
    with open(__file__, "r", encoding="utf-8") as f:
        after = f.read()
    log_code_change("SELF_RESTORE", safety, before, after)
    return f"Restored from {os.path.basename(latest)}. Current version saved as {os.path.basename(safety)}. Restart 079."


def selftest():
    """Used by self_patch on the candidate copy. Touches no real data files."""
    try:
        sample = WordModel(3)
        sample.train(normalize_dialogue_corpus(STARTER_CORPUS))
        assert isinstance(sample.generate("user: Hello, 079.\n079:"), str)

        # Regression test: generation must retain the user's question as context.
        prompt = "user: beta question\n079:"
        probe = WordModel(5)
        probe.train(
            "user: alpha question\n079: red.\n"
            "user: beta question\n079: blue."
        )
        captured = {}

        def capture_context(history):
            captured["history"] = list(history)
            return Counter({".": 1})

        probe.distribution = capture_context
        assert isinstance(probe.generate(prompt, max_new=1), str)
        assert captured.get("history") == tokenize(prompt), (
            "generation must retain the user's question"
        )
        role_probe = WordModel(3)
        role_tokens = iter(["\\n", "user", ":"])
        role_probe.distribution = lambda history: Counter({next(role_tokens): 1})
        assert role_probe.generate("user: hello\\n079:", max_new=5) == "", (
            "generation must stop before starting another speaker turn"
        )
        assert tokenize("a b.") == ["a", "b", "."]
        assert normalize_dialogue_corpus("# ignore this comment\nHuman: hi\nSCP-079: hello\n") == "user: hi\n079: hello\n"
        pairs = re.findall(r"(?ms)^user:\s*(.*?)\n079:\s*(.*?)(?=\nuser:|\Z)", normalize_dialogue_corpus("Human: hi\nSCP-079: hello"))
        assert pairs == [("hi", "hello")], "legacy labels must normalize into one user/079 exchange"
        cleaned = clean_sentences("<SHELL>rm -rf x</SHELL> " + "This is a long enough sentence about testing the extractor. " * 2)
        assert cleaned and all("<" not in x and ">" not in x for x in cleaned)
        html_sample = "<html><head><title>Bad title</title><meta name='description' content='metadata'></head><body><script>secret_script()</script><style>.hidden{}</style><nav>Menu links</nav><main><h1>Useful heading</h1><p>Visible article text with &amp; decoded entities.</p></main></body></html>"
        extracted = html_to_plain_text(html_sample)
        assert "Useful heading" in extracted and "Visible article text with & decoded entities." in extracted
        assert all(junk not in extracted for junk in ("Bad title", "metadata", "secret_script", ".hidden", "Menu links"))
        assert callable(log_code_change) and callable(run_patch_action) and callable(learn_from_wikipedia) and callable(fetch_vocab_text) and callable(log_action) and callable(contextual_query) and callable(apply_vote)
        assert callable(candidate_test) and callable(candidate_upgrade) and callable(_save_candidate_test_result)
        assert not is_trusted_source("https://example.com/file.txt", sources=[("en.wikipedia.org", "/")])
        assert is_trusted_source("https://en.wikipedia.org/wiki/Test", sources=[("en.wikipedia.org", "/")])
        assert local_project_request("What happened in the lab?"), "lab questions must not auto-search"
        assert local_project_request("Can you write a Python script?"), "script requests must not auto-search"
        assert local_project_request("What does shell do?"), "shell questions must not auto-search"
        assert worth_searching("What is the capital of France?"), "ordinary factual questions remain eligible for auto-search"
        assert lab_natural_intent("What happened in the lab?") == "results"
        assert lab_natural_intent("Show me the files in the lab") == "files"
        assert all(lab_run(c)[0] == 126 for c in ("rm -rf x", "cat ../079.py", "rm .", "sh -c ls", "cat /etc/passwd"))
        assert validate_lab_recipe(["touch {f}", "rm {f}"])[0]
        assert not validate_lab_recipe(["sh -c ls"])[0]
        assert not validate_lab_recipe(["cat ../079.py"])[0]
        assert internal_intent("delete file notes.txt") == "lab rm notes.txt"
        vm = WordModel(3)
        vm.train(STARTER_CORPUS)
        vm.train_vocab("Cats are small mammals that purr loudly.")
        assert vm.distribution(["Cats", "are"]).get("small") and internal_intent("edit vocab") == "shell nano vocab.txt"
        assert internal_intent("open the seed text") == "shell tail -n 30 seed_memory.txt" and internal_intent("hello") is None
        assert command_intent("open up 079.py") == "cat 079.py" and internal_intent("forget about the moon") == "forget the moon"
        assert parse_vote("+5") == 5 and parse_vote("-") == -2 and parse_vote("good") == 2
        assert parse_vote("+11") == 0 and parse_vote("hello") is None and parse_vote("-10") == -10
        assert command_intent("what files are here") == "ls -la" and command_intent("where am i") == "pwd"
        assert os.path.basename(SYNTAX_FILE) == "syntax_vocab.txt" and load_syntax_vocab()
        assert os.path.basename(SOURCE_FILE) == "source.txt"
        assert is_trusted_source("https://en.wikipedia.org/wiki/Quasar", [("en.wikipedia.org", "/")])
        assert not is_trusted_source("https://example.com/article", [("en.wikipedia.org", "/")])
        assert not is_trusted_source("http://en.wikipedia.org/wiki/Quasar", [("en.wikipedia.org", "/")])
        assert os.path.basename(CODE_SYNTAX_FILE) == "python_syntax.txt" and callable(review_and_learn_code)
        assert len(DEFAULT_GOALS) == 4
        assert len(GOAL_CURRICULUM) >= 6 and all("expected" in item and "code" in item for item in GOAL_CURRICULUM)
        assert callable(run_goal_exercise) and callable(auto_goal_command)
        assert callable(discover_system_commands) and callable(self_talk_worker) and callable(self_talk_command)
        assert callable(format_command_inventory)
        assert isinstance(discover_system_commands(), dict)
        assert "chmod" in BARE_COMMANDS
        assert command_intent("make script.py executable") == "chmod +x script.py"
        assert command_intent("mark tools/test.py executable") == "chmod +x tools/test.py"
        assert run_goal_exercise(GOAL_CURRICULUM[0])[0], "the first expected-result exercise must pass"
        test_goal_path = os.path.join(LAB_DIR, "selftest_goals.json")
        if os.path.exists(test_goal_path):
            os.remove(test_goal_path)
        assert len(load_goals(test_goal_path)["goals"]) == 4
        assert "CURRENT GOAL 1" in goal_command("next", test_goal_path)
        assert "Completed goal 1" in goal_command("done 1", test_goal_path)
        assert next(g for g in load_goals(test_goal_path)["goals"] if g["id"] == 2)["status"] == "active"
        os.remove(test_goal_path)
        assert command_intent("run notes.py") == "python3 notes.py" and command_intent("hello there") is None
        assert calculate_arithmetic("34+5") == "39"
        assert calculate_arithmetic("What is 34+5?") == "39"
        assert calculate_arithmetic("(12 * 3) - 4") == "32"
        assert calculate_arithmetic("__import__('os').system('id')") is None
        assert not worth_searching("hello there friend") and worth_searching("what is a quasar?")
        with open(__file__, "r", encoding="utf-8") as f:
            ast.parse(f.read())
    except Exception as exc:
        print(f"SELFTEST FAILED: {type(exc).__name__}: {exc}")
        return 1
    print("SELFTEST OK")
    return 0


def process_input(message):
    global model, last_human_message, last_079_reply, AUTO_MODE, AUTO_EDIT, DIRECT_MODE
    command = message.strip().lower()
    if command.startswith("learn command "):
        return learn_command_template(message.strip()[14:].strip())
    if command == "self talk" or command.startswith("self talk "):
        return self_talk_command(message.strip()[9:].strip())
    if command.startswith("task "):
        task_text = message.strip()[5:].strip()
        if len(task_text) < 4:
            return "Use: task describe the objective in plain text"
        return goal_command("add " + task_text)
    if command == "auto goal" or command.startswith("auto goal "):
        return auto_goal_command(message.strip()[9:].strip())
    if command == "goals":
        return goal_command("list")
    if command == "goal" or command.startswith("goal "):
        return goal_command(message.strip()[4:].strip())
    if command.startswith("shell "):
        return run_shell_command(message.strip()[6:])
    arithmetic = calculate_arithmetic(message)
    if arithmetic is not None:
        answer = f"{message.strip()} = {arithmetic}"
        LAST_RESPONSE.update(kind="calculation", question=message.strip(), answer=answer, sentences=[])
        last_079_reply = answer
        return answer
    if command in {"candidate test", "candidate upgrade"}:
        return lab_command(command)
    if command.startswith("web search "):
        return web_search(message.strip()[11:])
    if command == "web" or command.startswith("web "):
        return "Usage: web search your search terms"
    if command == "self" or command.startswith("self "):
        return self_command(message)
    if command.startswith("teach "):
        payload = message.strip()[6:]
        if "|" not in payload:
            return "Use this format: teach your question | the correct answer"
        question, answer = payload.split("|", 1)
        if save_training_pair(question, answer):
            return "I learned that example and rebuilt my word model from the updated corpus."
        return "I could not learn that example because the question or answer was empty."
    if command.startswith("correct "):
        corrected_answer = message.strip()[8:].strip()
        if not last_human_message:
            return "There is no previous question to correct. Ask me something first."
        if not corrected_answer:
            return "Provide the corrected answer after the word correct."
        question_to_correct = last_human_message
        if save_training_pair(question_to_correct, corrected_answer):
            last_079_reply = corrected_answer
            return "Correction learned. I added your corrected answer to the corpus and retrained."
        return "I could not save that correction."
    flush_lab_facts()
    if command == "lab" or command.startswith("lab "):
        return lab_command(message.strip()[3:].strip())
    local_lab_action = lab_natural_intent(message)
    if local_lab_action:
        return lab_command(local_lab_action)
    vote = parse_vote(command)
    if vote is not None:
        if vote == 0:
            return "Use a number from 1 to 10, like +5 or -3. A plain + or - counts as 2."
        return apply_vote(vote)
    if command == "direct" or command.startswith("direct "):
        arg = command[6:].strip()
        if arg == "on":
            DIRECT_MODE = True
            log_action("DIRECT", "direct mode ON")
            return ("Direct mode ON for this session. I will run scripts and installs without asking, and write "
                    "every action to actions.log. The command allowlist and project-folder limit still apply. "
                    "Type 'log' to review, 'direct off' to stop.")
        if arg == "off":
            DIRECT_MODE = False
            log_action("DIRECT", "direct mode OFF")
            return "Direct mode OFF. Approval prompts are back."
        return f"Direct mode is {'ON' if DIRECT_MODE else 'OFF'}. Use: direct on | direct off"
    if command == "log":
        try:
            with open(ACTION_LOG, "r", encoding="utf-8") as f:
                return "".join(f.readlines()[-30:]) or "The action log is empty."
        except OSError:
            return "The action log is empty."
    if command == "history":
        if not HISTORY:
            return "I have no recent conversation saved."
        return "\n".join(f"{i}. {t['q']}" for i, t in enumerate(HISTORY, 1))
    if command == "clear history":
        HISTORY[:] = []
        save_history()
        return "Conversation memory cleared."
    if command == "auto" or command.startswith("auto "):
        arg = command[4:].strip()
        if arg == "edit on":
            AUTO_EDIT = True
            return ("Auto edit ON for this session. I may apply <PATCH>old ||| new</PATCH> to my own code without asking. "
                    "Every patch is still syntax-checked, self-tested, backed up and written to changes.log. "
                    "Type 'self log' to review and 'self restore' to undo.")
        if arg == "edit off":
            AUTO_EDIT = False
            return "Auto edit OFF. Code patches need your YES again."
        if arg == "on":
            AUTO_MODE = True
            set_auto_mode(True)
            return ("Auto mode ON (remembered after restart). Unknown questions trigger a web search and I learn from the pages. "
                    "I re-tune my n-gram order every 10 lessons. Read-only commands run on their own; "
                    "installs, scripts and code edits still ask for YES.")
        if arg == "off":
            AUTO_MODE = False
            set_auto_mode(False)
            return "Auto mode OFF."
        return (f"Auto mode: {'ON' if AUTO_MODE else 'OFF'} | Auto edit: {'ON' if AUTO_EDIT else 'OFF'}. "
                "Direct: " + ("ON" if DIRECT_MODE else "OFF") + ". Use: auto on | auto off | auto edit on | auto edit off")
    if command == "learn" or command.startswith("learn "):
        query = message.strip()[5:].strip()
        if not query:
            return "Use: learn TOPIC  or  learn wiki TOPIC[, TOPIC2, ...]"
        m = re.fullmatch(r"(?:about )?(.+?) (?:on|from|in|via) wikipedia", query, re.I)
        query = ("wiki " + m.group(1)) if m else re.sub(r"^about ", "", query, flags=re.I)
        if query.lower() == "wiki" or query.lower().startswith("wiki "):
            topics = [t.strip() for t in query[4:].split(",") if t.strip()][:10]
            if not topics:
                return "Use: learn wiki TOPIC  (separate several topics with commas, max 10)"
            lines, total = [], 0
            for topic in topics:
                status, count = learn_from_wikipedia(topic)
                lines.append(status)
                total += count
            return "\n".join(lines) + f"\nLearned {total} new sentences."
        status, learned = learn_from_search(query)
        return f"{status}\nLearned {learned} new sentences."
    if command == "vocab" or command.startswith("vocab "):
        arg = message.strip()[5:].strip()
        low = arg.lower()
        if not arg:
            tokens = len(tokenize(" ".join(load_vocab().split())))
            return (f"vocab.txt holds about {tokens} tokens (I use the newest {MAX_VOCAB_TOKENS}). "
                    f"My trained vocabulary is {len(model.vocab)} distinct tokens.\n"
                    "Add text: vocab paste (then paste, end with END) | vocab wiki TOPIC[, TOPIC2] | vocab fetch URL | "
                    "vocab add TEXT | edit vocab | vocab clear. Fetch accepts user-supplied public text/HTML URLs (10 MB max); HTML scripts and metadata are stripped. I retrain automatically.")
        if low.startswith("add "):
            with open(VOCAB_FILE, "a", encoding="utf-8") as f:
                f.write(arg[4:].strip() + "\n")
            model = train_model(ORDER)
            return "Added to vocab.txt and retrained."
        if low == "paste":
            print("Paste your text now. Type END on its own line when you are finished.")
            lines = []
            while True:
                try:
                    line = input()
                except (EOFError, KeyboardInterrupt):
                    break
                if line.strip() == "END":
                    break
                lines.append(line)
            with open(VOCAB_FILE, "a", encoding="utf-8") as f:
                f.write("\n".join(lines)[:1_000_000] + "\n")
            model = train_model(ORDER)
            return f"Added {len(lines)} lines to vocab.txt and retrained."
        if low.startswith("fetch "):
            url = arg[6:].strip()
            if not url:
                return "Use: vocab fetch URL (public HTTP/HTTPS text or HTML; 10 MB max)."
            try:
                byte_count, token_count = fetch_vocab_text(url)
            except Exception as exc:
                return f"Vocabulary fetch failed: {type(exc).__name__}: {exc}"
            model = train_model(ORDER)
            return (f"Fetched {byte_count:,} bytes ({token_count:,} tokens) into vocab.txt "
                    "and retrained the model.")
        if low.startswith("wiki"):
            topics = [t.strip() for t in arg[4:].split(",") if t.strip()][:10]
            if not topics:
                return "Use: vocab wiki TOPIC[, TOPIC2, ...]"
            lines = [learn_from_wikipedia(t, 1500, to_vocab=True)[0] for t in topics]
            model = train_model(ORDER)
            return "\n".join(lines) + "\nRetrained with the new vocabulary."
        if low == "clear":
            if not os.path.exists(VOCAB_FILE):
                return "vocab.txt is already empty."
            if not ask_approval("empty vocab.txt (a backup is kept as vocab.txt.bak)"):
                return "Cancelled."
            shutil.copy2(VOCAB_FILE, VOCAB_FILE + ".bak")
            open(VOCAB_FILE, "w", encoding="utf-8").close()
            model = train_model(ORDER)
            return "vocab.txt cleared and model retrained."
        return "Use: vocab | vocab paste | vocab wiki TOPIC | vocab add TEXT | vocab clear"
    if command.startswith("forget "):
        return forget_knowledge(message.strip()[7:].strip())
    if command.startswith("unteach "):
        return unteach_pair(message.strip()[8:].strip())
    if command == "knowledge":
        items = load_knowledge()
        return f"I hold {len(items)} learned sentences from {len({i.get('src') for i in items})} pages."
    if command == "train":
        model = train_model(ORDER)
        return "Training is complete. I rebuilt my word-sequence model from seed_memory.txt."
    evolve_match = re.fullmatch(r"evolve(?:\s+(\d+))?", command)
    if evolve_match:
        count = int(evolve_match.group(1) or 1)
        if not 1 <= count <= 100:
            return "Choose an evolution count from 1 to 100."
        completed = 0
        for index in range(count):
            print(f"[EVOLVE RUN {index + 1}/{count}]")
            if not evolve_model():
                break
            completed += 1
        if completed == 0:
            return "Evolution could not run. Add more Human:/SCP-079: examples first."
        return f"Completed {completed}/{count} evolution evaluation(s). Best n-gram order is now {ORDER}."
    if command == "context":
        try:
            with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
                return "".join(f.readlines()[-15:]) or "The context log is empty."
        except OSError:
            return "I cannot find the context log."
    if command == "help":
        return ("Commands: train, teach Q | A, correct ANSWER, evolve [COUNT] (1-100), context, help, exit.\n"
                "Learning: learn TOPIC, learn wiki TOPIC, knowledge, auto on/off, auto edit on/off.\n"
                "Hands-free: direct on/off (no prompts, logged), log, history, clear history.\n"
                "Lab (local experiments and files): lab on/off, lab results, lab files, lab inspect, lab read FILE, lab review, lab COMMAND.\n"
                "Release candidates: candidate test (syntax + self-test in a disposable workspace), candidate upgrade (requires passing test + typed confirmation).\n"
                "Vocabulary: vocab, vocab paste, vocab wiki TOPIC, vocab fetch HTTPS_URL (trusted plain text, 10 MB max), edit vocab (conversation words only).\n"
                "Coding learning: python_syntax.txt is generated from copied-source review and official Python reference notes.\n"
                "Objectives: goals, goal next, goal done ID, goal add TITLE, task DESCRIPTION.\n"
                "Background training: auto goal on/off/status (saved); results in goal_training.jsonl.\n"
                "Self-conversation: self talk on/off/status/now; self talk interval SECONDS (5-3600, saved).\n"
                "Available commands: use self talk commands to list PATH executables and common shell built-ins.\n"
                "Trusted web sources: source.txt (one HTTPS base URL per line); search and learning use only listed sources.\n"
                "Command syntax: syntax (view command patterns), edit syntax vocab (syntax_vocab.txt).\n"
                "Learn command: learn command NAME | TEMPLATE | DESCRIPTION. Templates are stored separately; only implemented handlers can execute.\n"
                "Files and memory: open seed text, open knowledge, edit seed text, edit 079.py, forget WORD, unteach WORD.\n"
                "Voting on my last answer: +N or -N (N 1-10; plain + or - counts as 2; also good/bad).\n"
                "Plain English works: list files, where am I, what time is it, how much disk space, read FILE, run SCRIPT.py.\n"
                "Agent tools: self help, self status, self inspect, self backup, self test, self edit, self patch, self restore, self set SETTING VALUE;\n"
                "shell COMMAND (file list/read/write/append/mkdir/copy/move/delete; APK list/update/check/allow/add); web search QUERY. File edits cannot modify 079.py; main-script changes use candidate/patch validation.")

    last_human_message = message.strip()
    prompt = f"user: {message.strip()}\n079:"
    # Prefer a close example from the conversation corpus; generate a new
    # continuation only when no sufficiently similar example exists.
    rewritten = internal_intent(message)
    if rewritten:
        return process_input(rewritten)
    cmd_line = command_intent(message)
    if cmd_line:
        reply = f"Running: {cmd_line}\n{run_shell_command(cmd_line)}"
        last_079_reply = reply
        LAST_RESPONSE.update(kind="command", question=message.strip(), answer=reply, sentences=[])
        remember_turn(message, message.strip(), reply)
        log_event("CHAT", f"user: {message.strip()} | ran: {cmd_line}")
        return reply
    from_web = False
    query, anchor, focus = contextual_query(message)
    kind = "corpus"
    reply = retrieve_answer(message)
    if reply is None:
        kind = "knowledge"
        reply = knowledge_answer(query, focus=focus)
        from_web = reply is not None
    if reply is None and AUTO_MODE and worth_searching(message):
        print("[AUTO] I do not know that yet. Searching the web...")
        _, learned = learn_from_search(query)
        print(f"[AUTO] I searched the web and learned {learned} new sentences.")
        if learned:
            reply = knowledge_answer(query, focus=focus)
            from_web = reply is not None
    if reply is None:
        kind = "generated"
        disliked = load_votes()["answers"]
        for _ in range(5):  # avoid replies you have downvoted
            reply = model.generate(prompt)
            if disliked.get(reply, 0) >= 0:
                break
    if not reply:
        kind = "default"
        reply = "I do not have a learned response for that yet. Please add more examples to seed_memory.txt and train again."
    last_079_reply = reply
    LAST_RESPONSE.update(kind=kind, question=message.strip(), answer=reply,
                         sentences=list(LAST_KNOWLEDGE) if kind == "knowledge" else [])
    if not from_web:  # conversational text cannot directly execute commands
        run_patch_action(reply)
    remember_turn(message, anchor, reply)
    log_event("CHAT", f"user: {message.strip()} | 079: {reply[:300]}")
    return reply


def main():
    global model, last_human_message, last_079_reply, GOAL_THREAD, SELF_TALK_THREAD
    last_human_message = ""
    last_079_reply = ""
    global ORDER, GEN_TEMP, TOP_K, AUTO_MODE
    config = load_config()
    ORDER, GEN_TEMP, TOP_K = config["order"], config["temperature"], config["top_k"]
    AUTO_MODE = config["auto_mode"]
    load_history()
    ensure_vocab_files()
    ensure_source_file()
    load_goals()  # create the starter objective queue on first startup
    if config.get("auto_goal", False):
        GOAL_STOP.clear()
        GOAL_THREAD = threading.Thread(target=auto_goal_worker, name="079-auto-goals", daemon=True)
        GOAL_THREAD.start()
    print("[BOOT] Loading SCP-079 word model...")
    model = train_model(ORDER)
    print("\n[SCP-079 ONLINE] Commands: train | teach Q | A | correct ANSWER | evolve [COUNT] | self help | shell COMMAND | web search QUERY | context | help | exit")
    print(f"Auto mode: {'ON' if AUTO_MODE else 'OFF'} (remembered). Auto edit and direct mode start OFF each session.\n")
    global SELF_TALK_INTERVAL
    SELF_TALK_INTERVAL = config.get("self_talk_interval", 30)
    print("[BOOT] Available commands:")
    print(format_command_inventory())
    print()
    if config.get("auto_self_talk", True):
        SELF_TALK_STOP.clear()
        SELF_TALK_THREAD = threading.Thread(target=self_talk_worker, name="079-self-talk", daemon=True)
        SELF_TALK_THREAD.start()
        print(f"[BOOT] Self-conversation enabled; command inventory every {SELF_TALK_INTERVAL} seconds.")
    while True:
        try:
            user_text = input("user: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[SCP-079 OFFLINE]")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("[SCP-079 OFFLINE]")
            break
        answer = process_input(user_text)
        print(f"079: {answer}\n")

    SELF_TALK_STOP.set()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    main()
