"""Bounded public-text learning for vocab and knowledge."""
from __future__ import annotations
import html, ipaddress, json, re, socket, ssl, urllib.parse, urllib.request, urllib.error
from html.parser import HTMLParser
from .vocabboot import DATA, bootstrap
from .ingest import ingest

MAX_BYTES = 10 * 1024 * 1024


class _Text(HTMLParser):
    def __init__(self):
        super().__init__(); self.parts=[]; self.skip=0
    def handle_starttag(self, tag, attrs):
        if tag.lower() in ("script","style","noscript","svg"): self.skip += 1
    def handle_endtag(self, tag):
        if tag.lower() in ("script","style","noscript","svg") and self.skip: self.skip -= 1
    def handle_data(self, data):
        if not self.skip and data.strip(): self.parts.append(data.strip())


def _public_https(url):
    p=urllib.parse.urlparse(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password:
        raise ValueError("Only public HTTPS URLs are accepted.")
    host=p.hostname.lower()
    if host in ("localhost",) or host.endswith(".local"):
        raise ValueError("Local hosts are blocked.")
    for info in socket.getaddrinfo(host, None):
        ip=ipaddress.ip_address(info[4][0])
        if not ip.is_global: raise ValueError("Private or non-public network destinations are blocked.")
    return url


def _open_https(request, timeout=15):
    """Use the platform trust store; never disable certificate verification."""
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (ssl.SSLCertVerificationError, ssl.SSLError)):
            paths = ssl.get_default_verify_paths()
            raise RuntimeError(
                "HTTPS certificate verification failed. 079 is keeping TLS verification enabled. "
                "Install/update the OS CA bundle (on iSH/Alpine: apk update && apk add ca-certificates "
                "&& update-ca-certificates), then check SSL_CERT_FILE/SSL_CERT_DIR and "
                f"Python's CA paths (cafile={paths.cafile!r}, capath={paths.capath!r}). "
                "If the CA bundle is present, the network may be intercepting HTTPS."
            ) from exc
        raise


def fetch_text(url):
    url=_public_https(url)
    req=urllib.request.Request(url, headers={"User-Agent":"SCP-079-Tree/1.0"})
    with _open_https(req, timeout=15) as response:
        final=_public_https(response.geturl())
        data=response.read(MAX_BYTES+1)
    if len(data)>MAX_BYTES: raise ValueError("Page exceeds the 10 MB limit.")
    raw=data.decode("utf-8", errors="replace")
    if "<html" in raw[:2000].lower() or "<body" in raw[:2000].lower():
        parser=_Text(); parser.feed(raw); raw="\n".join(parser.parts)
    return raw[:2_000_000], len(data), final


def _save_knowledge(text, source, branch="vocabulary_conversations"):
    bootstrap()
    sentences=[x.strip() for x in re.split(r"(?<=[.!?])\s+|\n+", text) if len(x.strip())>=25]
    path=DATA/"knowledge.jsonl"; known=set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try: known.add(json.loads(line).get("text","").casefold())
            except ValueError: pass
    added=0
    with path.open("a",encoding="utf-8") as f:
        for sentence in sentences[:5000]:
            key=sentence.casefold()
            if key not in known:
                f.write(json.dumps({"text":sentence[:2000],"source":source},ensure_ascii=False)+"\n")
                known.add(key); added+=1
    graph=ingest(text[:500000], branch)
    return added, graph


def learn_url(url, branch="vocabulary_conversations"):
    text, size, final=fetch_text(url)
    added, graph=_save_knowledge(text, final, branch)
    return {"url":final,"bytes":size,"sentences_added":added,"graph":graph}


def learn_wikipedia(topic, branch="vocabulary_conversations", to_vocab=False):
    query=urllib.parse.urlencode({"action":"query","format":"json","prop":"extracts","explaintext":1,
                                 "redirects":1,"titles":topic})
    url="https://en.wikipedia.org/w/api.php?"+query
    req=urllib.request.Request(url,headers={"User-Agent":"SCP-079-Tree/1.0 (educational project)"})
    with _open_https(req,timeout=15) as response:
        payload=json.loads(response.read(MAX_BYTES).decode("utf-8"))
    pages=payload.get("query",{}).get("pages",{})
    page=next(iter(pages.values()),{})
    extract=page.get("extract","")
    if not extract: raise ValueError("Wikipedia returned no article extract for that topic.")
    added, graph=_save_knowledge(extract, "Wikipedia: "+page.get("title",topic), branch)
    if to_vocab:
        vocab=DATA/"vocab_corpus.txt"; vocab.parent.mkdir(parents=True,exist_ok=True)
        with vocab.open("a",encoding="utf-8") as f: f.write("\n"+extract[:500000]+"\n")
    return {"title":page.get("title",topic),"sentences_added":added,"graph":graph}


BASIC_STARTER = """\
Language is a system of symbols and rules used to communicate meaning.
A word is a unit of language that can carry meaning.
A sentence is a group of words that expresses a complete thought.
A question asks for information, and an answer responds to a question.
A definition explains what a word or concept means.
A fact is a claim that can be checked against evidence.
Evidence is information that supports or challenges a claim.
An observation is information gathered by noticing or measuring something.
An experiment is a test designed to investigate a question.
A hypothesis is a testable proposed explanation.
A scientific theory is a broad explanation supported by extensive evidence.
Matter is anything that has mass and occupies space.
Energy is a property of physical systems that can be transferred or transformed.
An atom is a basic unit of a chemical element.
A molecule consists of two or more atoms chemically bonded together.
A cell is the basic structural and functional unit of life.
An organism is an individual living thing.
Plants use photosynthesis to convert light energy into chemical energy.
Most animals obtain energy by consuming other organisms or organic material.
A mammal is a vertebrate animal whose females produce milk for their young.
Whales are mammals that live in water and breathe air using lungs.
Earth is a planet that orbits the Sun.
The Sun is a star at the center of the Solar System.
The Moon is Earth's natural satellite.
Gravity is an interaction that attracts objects with mass toward one another.
A force can change an object's motion.
Speed is the distance travelled per unit of time.
Water is a chemical compound made from hydrogen and oxygen.
At standard atmospheric pressure, pure water freezes near zero degrees Celsius.
The atmosphere is the layer of gases surrounding a planet.
A habitat is the natural environment where an organism lives.
A number represents a quantity or position.
Addition combines quantities, while subtraction finds a difference.
Multiplication is repeated addition for whole-number quantities.
Division separates a quantity into equal parts or groups.
An integer is a whole number that may be positive, negative, or zero.
A fraction represents part of a whole or a ratio of two quantities.
A computer is a machine that processes information according to instructions.
A program is a set of instructions a computer can execute.
An algorithm is a finite sequence of steps for solving a problem.
A variable is a named place used to store a value in a program.
A function is a reusable block of code that performs a task.
A loop repeats a set of instructions.
A bug is an error or flaw in a program.
Debugging is the process of finding and correcting program errors.
The internet is a global network of interconnected computer networks.
A file stores information under a name in a storage system.
A measurement is a comparison with a defined unit.
A model is a simplified representation of a system.
A map represents locations or spatial relationships.
A conclusion should follow from the available evidence and reasoning.
"""

def seed_basic_knowledge():
    """Load the offline starter corpus once, without reseeding on every launch."""
    bootstrap()
    marker = DATA / "basic_knowledge_seeded.json"
    if marker.exists():
        return {"seeded": False, "reason": "already_seeded"}
    vocab = DATA / "vocab_corpus.txt"
    vocab.parent.mkdir(parents=True, exist_ok=True)
    with vocab.open("a", encoding="utf-8") as handle:
        handle.write("\n" + BASIC_STARTER + "\n")
    added, graph = _save_knowledge(BASIC_STARTER, "built-in basic knowledge")
    marker.write_text(json.dumps({"version": 1, "sentences": added}, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"seeded": True, "sentences": added, "graph": graph}


def store_chat(text):
    """Persist every ordinary user message immediately; batch graph writes."""
    value = str(text).strip()
    if not value:
        return {"stored": False}
    bootstrap()
    record = {"text": value[:4000], "source": "conversation"}
    with (DATA / "knowledge.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (DATA / "vocab_corpus.txt").open("a", encoding="utf-8") as handle:
        handle.write(value + "\n")

    # Keep chat ingestion durable but batch graph writes to avoid a full
    # synapse-cache rebuild on every single message.
    queue = DATA / "chat_ingest_queue.jsonl"
    state_path = DATA / "chat_ingest_state.json"
    with queue.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"text": value[:4000]}, ensure_ascii=False) + "\n")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        state = {"messages": 0}
    state["messages"] = int(state.get("messages", 0)) + 1
    if state["messages"] % 5 == 0:
        try:
            pending = [json.loads(line).get("text", "") for line in queue.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, ValueError, TypeError):
            pending = []
        graph = ingest("\n".join(pending), "vocabulary_conversations") if pending else None
        queue.write_text("", encoding="utf-8")
        state_path.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
        return {"stored": True, "graph_updated": True, "graph": graph}
    state_path.write_text(json.dumps(state, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"stored": True, "graph_updated": False, "queued": state["messages"] % 5}
