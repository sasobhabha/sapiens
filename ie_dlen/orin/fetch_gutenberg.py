"""Fetch a public-domain English corpus from Project Gutenberg.

The compact model was limited by its 37 MB corpus, not by step count: it
overfit at 15.1k steps. GPT-2-class training needs an order of magnitude
more human English, so this pulls the most-downloaded English books from
Gutendex (data only, no model weights) into one raw byte file for
train_big700 --extra.

Run: python3 ie_dlen/orin/fetch_gutenberg.py /path/books.txt --mb 180
"""

import argparse
import json
import time
import urllib.request

_API = "https://gutendex.com/books?languages=en&sort=popular&page={}"
_UA = {"User-Agent": "ie-dlen-corpus/1.0"}
_MAX_PER_BOOK = 2_000_000


def page_books(page):
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(_API.format(page), headers=_UA)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except Exception as exc:
            last = exc
            time.sleep(4 * (attempt + 1))
    raise last


def text_url(book):
    for key, url in book.get("formats", {}).items():
        if key.startswith("text/plain") and url.endswith(".txt"):
            return url
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mb", type=float, default=180.0)
    ap.add_argument("--start-page", type=int, default=1,
                    help="resume after a page that timed out")
    args = ap.parse_args()
    limit = int(args.mb * 1e6)
    total = 0
    got = 0
    with open(args.out, "wb") as fh:
        page = args.start_page
        while total < limit and page <= 25:
            try:
                data = page_books(page)
            except Exception as exc:
                print("page {} failed: {!r}".format(page, exc), flush=True)
                time.sleep(5)
                page += 1
                continue
            for book in data.get("results", []):
                if total >= limit:
                    break
                url = text_url(book)
                if not url:
                    continue
                raw = None
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(url, headers=_UA)
                        with urllib.request.urlopen(
                                req, timeout=120) as resp:
                            raw = resp.read(_MAX_PER_BOOK)
                        break
                    except Exception as exc:
                        print("book {} attempt {} failed: {!r}".format(
                            book.get("id"), attempt, exc), flush=True)
                        time.sleep(3 * (attempt + 1))
                if raw is None:
                    continue
                fh.write(raw)
                fh.write(b"\n\n")
                total += len(raw)
                got += 1
                if got % 25 == 0:
                    print("{} books, {:.1f} MB".format(
                        got, total / 1e6), flush=True)
            page += 1
    print("GUTENBERG_DONE {} books, {:.1f} MB -> {}".format(
        got, total / 1e6, args.out), flush=True)


if __name__ == "__main__":
    main()
