"""Build a Sanskrit-first raw text corpus from the downloaded sources.

The trainer reads one flat byte stream, so this walks the raw trees and
extracts readable text from TEI/XML, CoNLL-U, TSV/CSV, JSON, and plain
text.  It writes separate group files plus `all.txt` and a byte-count
manifest, and keeps a heavily Sanskrit-weighted core file for ancestral
replay.

No f-strings (repository rule), standard library only.
"""

import argparse
import csv
import hashlib
import html
import io
import json
import os
import re
import sys
import unicodedata

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"[ \t\r\f\v]+")
_NL = re.compile(r"\n{3,}")
_SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.I | re.S)
_HEADER = re.compile(r"<teiHeader\b.*?</teiHeader>", re.I | re.S)

# Perseus stores Greek as Unicode; fold it to a readable ASCII
# transliteration instead of dropping the language at encode time.
_GREEK = str.maketrans({
    "\u03b1": "a", "\u03b2": "b", "\u03b3": "g", "\u03b4": "d",
    "\u03b5": "e", "\u03b6": "z", "\u03b7": "e", "\u03b8": "th",
    "\u03b9": "i", "\u03ba": "k", "\u03bb": "l", "\u03bc": "m",
    "\u03bd": "n", "\u03be": "x", "\u03bf": "o", "\u03c0": "p",
    "\u03c1": "r", "\u03c3": "s", "\u03c2": "s", "\u03c4": "t",
    "\u03c5": "u", "\u03c6": "ph", "\u03c7": "ch", "\u03c8": "ps",
    "\u03c9": "o", "\u03d5": "ph", "\u03d1": "th", "\u03d6": "p",
    "\u0391": "A", "\u0392": "B", "\u0393": "G", "\u0394": "D",
    "\u0395": "E", "\u0396": "Z", "\u0397": "E", "\u0398": "Th",
    "\u0399": "I", "\u039a": "K", "\u039b": "L", "\u039c": "M",
    "\u039d": "N", "\u039e": "X", "\u039f": "O", "\u03a0": "P",
    "\u03a1": "R", "\u03a3": "S", "\u03a4": "T", "\u03a5": "U",
    "\u03a6": "Ph", "\u03a7": "Ch", "\u03a8": "Ps", "\u03a9": "O",
})

# IAST -> SLP1, the ASCII scheme already used by the Heritage corpus.
# This keeps s/s, n/n, t/t, d/d and the vocalic liquids distinct, which
# plain diacritic folding destroys.
_IAST_TO_SLP1 = str.maketrans({
    "\u0101": "A", "\u0100": "A", "\u012b": "I", "\u012a": "I",
    "\u016b": "U", "\u016a": "U", "\u1e5b": "f", "\u1e5a": "f",
    "\u1e5d": "F", "\u1e5c": "F", "\u1e37": "x", "\u1e36": "x",
    "\u1e39": "X", "\u1e38": "X", "\u1e43": "M", "\u1e41": "M",
    "\u1e25": "H", "\u015b": "S", "\u015a": "S", "\u1e63": "z",
    "\u1e62": "z", "\u1e6d": "w", "\u1e6c": "w", "\u1e0d": "q",
    "\u1e0c": "q", "\u1e47": "R", "\u1e46": "R", "\u00f1": "Y",
    "\u00d1": "Y", "\u1e45": "N", "\u1e44": "N", "\u0113": "e",
    "\u014d": "o",
})

_SKIP_NAMES = {"build.xml", "expath-pkg.xml", "repo.xml",
               "collection.xconf", ".gitignore", "LICENSE", "COPYING",
               "metadata.json", ".zenodo.json", "__cts__.xml"}

_SANSKRIT_DIRS = ("gretil/1_sanskr", "dcs", "lexicon", "unimorph/san")
_INDIC_DIRS = ("gretil/2_pali", "gretil/2_prakrt")
_WEST_DIRS = ("perseus", "ud/UD_Latin", "ud/UD_Ancient_Greek",
              "ud/UD_Gothic", "ud/UD_Old_Church_Slavonic",
              "unimorph/lat", "unimorph/grc")
_STRUCT_DIRS = ("wals", "glottolog", "lexibank", "concepticon")

_TEXT_EXT = {".txt", ".text", ".rst"}
_XML_EXT = {".xml", ".tei", ".xhtml", ".html", ".htm"}
_TAB_EXT = {".tsv", ".csv", ".conllu", ".conll"}
_JSON_EXT = {".json", ".jsonl"}


def to_ascii(text, sanskrit=False):
    """Fold romanised Indic text to SLP1 or Latin/Greek to plain ASCII.

    GRETIL and the classical treebanks are romanised.  Sanskrit and the
    other Indic sources go through SLP1 so the existing Heritage chain
    sees the same phoneme distinctions; Latin and Greek only lose accents.
    """
    if sanskrit:
        text = (text.replace("\u1e6dh", "W").replace("\u1e0dh", "Q")
                    .replace("\u1e6ch", "W").replace("\u1e0ch", "Q"))
        text = text.translate(_IAST_TO_SLP1)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = (text.replace("\u2019", "'").replace("\u2018", "'")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2013", "-").replace("\u2014", "-"))
    text = text.translate(_GREEK)
    return text.encode("ascii", "ignore").decode("ascii")


def clean(text, sanskrit=False):
    text = html.unescape(text)
    text = _SCRIPT.sub(" ", text)
    text = _HEADER.sub(" ", text)
    text = _TAG.sub(" ", text)
    text = text.replace("\x00", " ")
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.splitlines())
    text = _NL.sub("\n\n", text)
    return to_ascii(text, sanskrit).strip()


def read_text(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    for enc in ("utf-8", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "ignore")


def xml_text(path, sanskrit=False):
    raw = read_text(path)
    if path.lower().endswith((".html", ".htm")):
        match = re.search(r"<body\b[^>]*>(.*?)</body>", raw,
                          re.I | re.S)
        if match:
            raw = match.group(1)
    return clean(raw, sanskrit)


def conllu_text(path, sanskrit=False):
    out = []
    sentence = []
    for line in read_text(path).splitlines():
        if line.startswith("# text = "):
            sentence.append(line[len("# text = "):].strip())
        elif not line or line.startswith("#"):
            if sentence:
                out.append(" ".join(sentence))
                sentence = []
        else:
            cols = line.split("\t")
            if len(cols) >= 6:
                form, lemma, feats = cols[1], cols[2], cols[5]
                if form and form != "_":
                    tag = lemma if lemma and lemma != "_" else form
                    if feats and feats != "_":
                        out.append("{} [{}] {}".format(form, tag, feats))
                    else:
                        out.append("{} [{}]".format(form, tag))
    if sentence:
        out.append(" ".join(sentence))
    return clean("\n".join(out), sanskrit)


def table_text(path, sanskrit=False):
    raw = read_text(path)
    delim = "\t" if path.endswith((".tsv", ".conll", ".conllu")) else ","
    out = []
    try:
        rows = csv.reader(io.StringIO(raw), delimiter=delim)
        for row in rows:
            cells = [c.strip() for c in row if c and c.strip()]
            if cells:
                out.append(" | ".join(cells))
    except csv.Error:
        return clean(raw, sanskrit)
    return clean("\n".join(out), sanskrit)


def json_text(path, sanskrit=False):
    raw = read_text(path)
    vals = []

    def walk(obj):
        if isinstance(obj, str):
            if obj.strip():
                vals.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    if path.endswith(".jsonl"):
        for line in raw.splitlines():
            try:
                walk(json.loads(line))
            except ValueError:
                pass
    else:
        try:
            walk(json.loads(raw))
        except ValueError:
            return clean(raw, sanskrit)
    return clean("\n".join(vals), sanskrit)


def extract(path, sanskrit=False):
    ext = os.path.splitext(path)[1].lower()
    if ext in _XML_EXT:
        return xml_text(path, sanskrit)
    if ext in _TAB_EXT:
        return (conllu_text(path, sanskrit) if ext == ".conllu"
                else table_text(path, sanskrit))
    if ext in _JSON_EXT:
        return json_text(path, sanskrit)
    if ext in _TEXT_EXT:
        return clean(read_text(path), sanskrit)
    return ""


def group_for(rel):
    for prefix in _SANSKRIT_DIRS:
        if rel.startswith(prefix):
            return "sanskrit_core"
    for prefix in _INDIC_DIRS:
        if rel.startswith(prefix):
            return "indic_other"
    for prefix in _WEST_DIRS:
        if rel.startswith(prefix):
            return "classical_west"
    for prefix in _STRUCT_DIRS:
        if rel.startswith(prefix):
            return "structure"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    groups = {"sanskrit_core": [], "indic_other": [],
              "classical_west": [], "structure": []}
    seen = set()
    files = 0
    skipped = 0
    empty = 0

    for root, dirs, names in os.walk(args.raw):
        dirs[:] = [d for d in dirs if d != ".git" and not d.startswith(".")]
        for name in sorted(names):
            if (name in _SKIP_NAMES or name.lower().endswith(".md")
                    or name.endswith(".tracking.json")
                    or ".perseus-eng" in name):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, args.raw).replace(os.sep, "/")
            group = group_for(rel)
            if group is None:
                continue
            files += 1
            try:
                text = extract(path, group in ("sanskrit_core",
                                                "indic_other"))
            except Exception as exc:
                print("skip {}: {!r}".format(rel, exc), flush=True)
                skipped += 1
                continue
            if len(text) < 40:
                empty += 1
                continue
            digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
            if digest in seen:
                skipped += 1
                continue
            seen.add(digest)
            groups[group].append((rel, text))
            if files % 500 == 0:
                print("scanned {} files...".format(files), flush=True)

    os.makedirs(args.out, exist_ok=True)
    manifest = {"raw": args.raw, "files": files, "skipped": skipped,
                "empty": empty, "groups": {}}
    all_parts = []
    for group, items in groups.items():
        body = "\n\n".join(
            "### {}\n{}".format(rel, text) for rel, text in items)
        blob = body.encode("utf-8")
        path = os.path.join(args.out, group + ".txt")
        with open(path, "wb") as fh:
            fh.write(blob)
        manifest["groups"][group] = {
            "files": len(items), "bytes": len(blob),
            "sources": [rel for rel, _ in items][:40],
        }
        all_parts.append(blob)
        print("{}: {} files, {} bytes".format(
            group, len(items), len(blob)), flush=True)

    all_blob = b"\n\n".join(all_parts)
    with open(os.path.join(args.out, "all.txt"), "wb") as fh:
        fh.write(all_blob)
    manifest["all_bytes"] = len(all_blob)
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print("ALL: {} bytes -> {}".format(
        len(all_blob), os.path.join(args.out, "all.txt")), flush=True)


if __name__ == "__main__":
    sys.exit(main())
