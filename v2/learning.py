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
