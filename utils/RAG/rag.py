"""
Personal multimodal RAG, v2: shallow (live) + deep (archive/reference) search.

pip install requests beautifulsoup4 trafilatura sentence-transformers chromadb ddgs

Run:   python rag.py "latest news on AI regulation"
Optional: export SEARXNG_URL=http://localhost:8080   (self-hosted SearXNG; otherwise DuckDuckGo is used)
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.robotparser
from urllib.parse import quote, urljoin, urlparse

import chromadb
import requests
import trafilatura
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

UA = "PersonalRAGBot/0.1 (contact: you@example.com)"   # <- put your own email here
SEARXNG_URL = os.environ.get("SEARXNG_URL")

text_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
db = chromadb.PersistentClient(path="./rag_store")
texts = db.get_or_create_collection("texts")
images = db.get_or_create_collection("images")


# ====================== FETCH (polite, with archive fallback) ======================
_robots = {}

def allowed(url):
    host = urlparse(url).netloc
    if host not in _robots:
        rp = urllib.robotparser.RobotFileParser(f"https://{host}/robots.txt")
        try:
            rp.read()
        except Exception:
            pass
        _robots[host] = rp
    try:
        return _robots[host].can_fetch(UA, url)
    except Exception:
        return True


def wayback_snapshot(url):
    """Closest Internet Archive copy of a page (covers dead/removed pages)."""
    try:
        r = requests.get("https://archive.org/wayback/available",
                         params={"url": url}, timeout=30)
        snap = r.json().get("archived_snapshots", {}).get("closest")
        return snap["url"] if snap else None
    except Exception:
        return None


def fetch(url, delay=1.0, use_archive=True):
    """Fetch a URL; if it's dead/blocked/errored, fall back to the Wayback copy."""
    if allowed(url):
        time.sleep(delay)
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
            if r.ok:
                return r
        except Exception:
            pass
    if use_archive:
        snap = wayback_snapshot(url)
        if snap:
            try:
                r = requests.get(snap, headers={"User-Agent": UA}, timeout=45)
                if r.ok:
                    return r
            except Exception:
                pass
    return None


# ====================== EXTRACT + INDEX ======================
def chunk(text, size=300, overlap=50):
    words, out, i = text.split(), [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        i += size - overlap
    return out


def already_indexed(url):
    try:
        return bool(texts.get(where={"url": url}, limit=1)["ids"])
    except Exception:
        return False


def index_page(url, layer="live"):
    """Fetch + chunk + embed a page. Returns True if it added content."""
    if already_indexed(url):
        return False
    r = fetch(url)
    if not r:
        return False
    html = r.text
    body = trafilatura.extract(html) or ""
    chunks = chunk(body)
    if not chunks:
        return False
    embs = text_model.encode(chunks).tolist()
    ids = [hashlib.sha1(f"{url}{i}".encode()).hexdigest() for i in range(len(chunks))]
    texts.upsert(ids=ids, documents=chunks, embeddings=embs,
                 metadatas=[{"url": url, "layer": layer, "ts": int(time.time())}] * len(chunks))

    # images: index alt text now; swap in CLIP later for true image embeddings
    soup = BeautifulSoup(html, "html.parser")
    for img in soup.find_all("img", src=True)[:20]:
        src, alt = urljoin(url, img["src"]), img.get("alt", "").strip()
        if alt:
            images.upsert(ids=[hashlib.sha1(src.encode()).hexdigest()],
                          documents=[alt],
                          embeddings=text_model.encode([alt]).tolist(),
                          metadatas=[{"url": url, "src": src}])
    return True


# ====================== LAYER 1: SHALLOW / LIVE ======================
def search_live(query, n=6):
    """Fresh results: SearXNG if configured, else DuckDuckGo (web + news)."""
    urls = []
    if SEARXNG_URL:
        try:
            r = requests.get(f"{SEARXNG_URL}/search",
                             params={"q": query, "format": "json"}, timeout=30)
            urls += [x["url"] for x in r.json().get("results", [])[:n]]
        except Exception as e:
            print(f"  [searxng failed: {e}]")
    if not urls:
        try:
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS
            with DDGS() as d:
                urls += [x["href"] for x in d.text(query, max_results=n)]
                try:
                    urls += [x["url"] for x in d.news(query, max_results=n)]
                except Exception:
                    pass
        except Exception as e:
            print(f"  [live search failed: {e}]")
    return list(dict.fromkeys(urls))   # dedupe, keep order


# ====================== LAYER 2: DEEP / REFERENCE ======================
def deep_wikipedia(query, n=3):
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php", headers={"User-Agent": UA},
                         params={"action": "query", "list": "search", "srsearch": query,
                                 "srlimit": n, "format": "json"}, timeout=30)
        return ["https://en.wikipedia.org/wiki/" + quote(x["title"].replace(" ", "_"))
                for x in r.json()["query"]["search"]]
    except Exception:
        return []


def deep_arxiv(query, n=3):
    try:
        r = requests.get("http://export.arxiv.org/api/query", headers={"User-Agent": UA},
                         params={"search_query": f"all:{query}", "max_results": n}, timeout=30)
        return ["https://arxiv.org/abs/" + i for i in
                re.findall(r"<id>http://arxiv.org/abs/([^<]+)</id>", r.text)]
    except Exception:
        return []


def common_crawl_index(domain, crawl="CC-MAIN-2024-33", limit=50):
    """Look up captures of a domain in Common Crawl (for bulk/WARC pipelines)."""
    r = requests.get(f"https://index.commoncrawl.org/{crawl}-index",
                     params={"url": f"{domain}/*", "output": "json", "limit": limit}, timeout=60)
    return [json.loads(line) for line in r.text.splitlines()]


# ====================== UNIFIED SEARCH ======================
def retrieve(query, k=8):
    q = text_model.encode([query]).tolist()
    t = texts.query(query_embeddings=q, n_results=k)
    i = images.query(query_embeddings=q, n_results=3)
    return t, i


def search(query, k=8, live=True, deep=True):
    """Gather from both layers, index new pages, then rank everything locally."""
    new = 0
    if live:
        print("→ live layer")
        for u in search_live(query):
            ok = index_page(u, "live")
            print(f"   {'+' if ok else '·'} {u}")
            new += ok
    if deep:
        print("→ deep layer")
        for u in deep_wikipedia(query) + deep_arxiv(query):
            ok = index_page(u, "deep")
            print(f"   {'+' if ok else '·'} {u}")
            new += ok
    print(f"→ {new} new pages indexed; index holds {texts.count()} chunks")
    return retrieve(query, k)


def build_prompt(query, **kw):
    t, imgs = search(query, **kw)
    ctx = "\n\n".join(f"[{m['layer']}] {m['url']}\n{d}"
                      for d, m in zip(t["documents"][0], t["metadatas"][0]))
    img_lines = "\n".join(f"- {m['src']} ({d})"
                          for d, m in zip(imgs["documents"][0], imgs["metadatas"][0]))
    return (f"Answer using the context below. Cite URLs. Prefer [live] sources for "
            f"current events and [deep] sources for background.\n\n{ctx}\n\n"
            f"Related images:\n{img_lines}\n\nQuestion: {query}")


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "latest news on AI regulation"
    print("\n" + build_prompt(query))
