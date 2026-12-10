"""Multi-language corpus fetcher for Sapiens (AI, pre humanized).

Downloads public-domain texts across the human language evolution chain:
- Sanskrit / Indic (`ancestral/sanskrit_core.txt`, `ancestral/indic_other.txt`)
- Classical Greek & Latin (`ancestral/classical_west.txt`)
- Modern English literature & philosophy (`english_extra/gutenberg_en.txt`)

Usage:
    PYTHONPATH=. python3 -m ie_dlen.get_data
"""

import concurrent.futures
import json
import os
import re
import time
import urllib.request

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "data", "corpora")
ANCESTRAL_DIR = os.path.join(CORPUS_DIR, "ancestral")
ENGLISH_DIR = os.path.join(CORPUS_DIR, "english_extra")

SOURCES = {
    os.path.join(ANCESTRAL_DIR, "sanskrit_core.txt"): [],
    os.path.join(ANCESTRAL_DIR, "indic_other.txt"): [
        # Dhammapada
        "https://www.gutenberg.org/cache/epub/2017/pg2017.txt",
        # Upanishads (Max Muller)
        "https://www.gutenberg.org/cache/epub/3283/pg3283.txt",
    ],
    os.path.join(ANCESTRAL_DIR, "classical_west.txt"): [
        # Homer's Iliad (Greek/English)
        "https://www.gutenberg.org/cache/epub/6130/pg6130.txt",
        # Homer's Odyssey
        "https://www.gutenberg.org/cache/epub/1727/pg1727.txt",
        # Virgil's Aeneid
        "https://www.gutenberg.org/cache/epub/228/pg228.txt",
        # Marcus Aurelius - Meditations
        "https://www.gutenberg.org/cache/epub/2680/pg2680.txt",
        # Plato's Republic
        "https://www.gutenberg.org/cache/epub/1497/pg1497.txt",
    ],
    os.path.join(ENGLISH_DIR, "gutenberg_en.txt"): [
        # Complete Works of William Shakespeare
        "https://www.gutenberg.org/cache/epub/100/pg100.txt",
        # Pride and Prejudice
        "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        # Moby Dick
        "https://www.gutenberg.org/cache/epub/2701/pg2701.txt",
        # War and Peace
        "https://www.gutenberg.org/cache/epub/2600/pg2600.txt",
        # Crime and Punishment
        "https://www.gutenberg.org/cache/epub/2554/pg2554.txt",
        # The Brothers Karamazov
        "https://www.gutenberg.org/cache/epub/28054/pg28054.txt",
        # Origin of Species
        "https://www.gutenberg.org/cache/epub/1228/pg1228.txt",
        # Don Quixote
        "https://www.gutenberg.org/cache/epub/996/pg996.txt",
        # Middlemarch
        "https://www.gutenberg.org/cache/epub/145/pg145.txt",
        # Tale of Two Cities
        "https://www.gutenberg.org/cache/epub/98/pg98.txt",
    ],
}

_GUTENBERG_START = re.compile(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
_GUTENBERG_END = re.compile(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", re.I | re.S)


def _fetch_one(url, timeout=30):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SapiensCorpusFetcher/1.0 (+https://educhange.app)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    m_start = _GUTENBERG_START.search(raw)
    if m_start:
        raw = raw[m_start.end():]
    m_end = _GUTENBERG_END.search(raw)
    if m_end:
        raw = raw[:m_end.start()]
    return raw.strip()


def fetch_sanskrit_wiki(out_path, target_bytes=2 * 1024 * 1024):
    """Fetch original Devanagari Sanskrit articles from sa.wikipedia.org."""
    collected = []
    total = 0
    seen = set()
    url = (
        "https://sa.wikipedia.org/w/api.php?action=query&generator=random"
        "&grnnamespace=0&grnlimit=50&prop=extracts&explaintext=1&format=json"
    )
    for _ in range(40):
        if total >= target_bytes:
            break
        time.sleep(0.6)
        req = urllib.request.Request(
            url, headers={"User-Agent": "SapiensCorpusFetcher/1.0"}
        )
        try:
            data = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
        except Exception as exc:
            print(f"  ERR sa.wikipedia: {exc}", flush=True)
            break
        pages = data.get("query", {}).get("pages", {})
        for pid, p in pages.items():
            if pid in seen:
                continue
            seen.add(pid)
            txt = p.get("extract", "").strip()
            if len(txt) > 40:
                collected.append(txt)
                total += len(txt.encode("utf-8"))
    if collected:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(collected) + "\n")
        print(f"Wrote {out_path} ({os.path.getsize(out_path)/(1024*1024):.2f} MB) [sa.wikipedia]", flush=True)


def fetch_all(max_workers=8):
    os.makedirs(ANCESTRAL_DIR, exist_ok=True)
    os.makedirs(ENGLISH_DIR, exist_ok=True)
    fetch_sanskrit_wiki(os.path.join(ANCESTRAL_DIR, "sanskrit_core.txt"))

    tasks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for out_path, urls in SOURCES.items():
            for url in urls:
                tasks.append((out_path, url, pool.submit(_fetch_one, url)))

        buffers = {p: [] for p in SOURCES}
        for out_path, url, fut in tasks:
            try:
                text = fut.result()
                if text:
                    buffers[out_path].append(text)
                    print(f"  OK  {len(text)/1e6:.2f} MB  <- {url}", flush=True)
            except Exception as exc:
                print(f"  ERR {url}: {exc}", flush=True)

    for out_path, chunks in buffers.items():
        if not chunks:
            continue
        combined = "\n\n".join(chunks) + "\n"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(combined)
        mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"Wrote {out_path} ({mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    fetch_all()
