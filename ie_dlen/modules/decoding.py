"""decoding.py - byte-level generation that reads as English, not slop.

Why this exists: preview() drew from top_k 12 of 256 byte values at
temperature 0.6 and kept one candidate. That is close to the worst
sampler for text: 4.7 percent of the alphabet, one wrong byte survives
with no way to back off, and the output reads as almost-words in
almost-sentences. Token-level repetition penalties do not transfer to a
byte model (the alphabet is 256, so e, t and space recur in nearly evry
word and a multiplicative penalty would wreck English), so the controls
here are the ones that do hold at byte level:

  * nucleus (top_p) truncation instead of a hard top_k, so every byte
    that is plausibly next stays reachable and only the tail is cut;
  * best-of-N selection by length-normalised log-likelihood with a
    duplicate-n-gram penalty - the real quality lever, since the most
    probable draw out of N is far more coherent than one sample, and
    the n-gram term stops "the most probable" from being a loop;
  * sentence-boundary trimming, so nothing ever ends mid-word.

No pretrained weights, no external scorer: the likelihood used for
selection is the model's own, so this stays a from-scratch model.
"""

import math

import torch
import torch.nn.functional as F


def _probs(logits, temperature, top_p, top_k=None):
    """Proposal distribution over the 256 byte values.

    top_k (when given) caps the support first, then top_p keeps the
    shortest sorted prefix whose probability mass reaches top_p.
    """
    probs = F.softmax(logits / max(float(temperature), 1e-6), dim=-1)
    if top_k:
        k = min(int(top_k), probs.numel())
        if k < probs.numel():
            v, i = probs.topk(k)
            probs = torch.zeros_like(probs).scatter(-1, i, v)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        v, i = torch.sort(probs, descending=True)
        csum = v.cumsum(-1)
        cut = int((csum < float(top_p)).sum().item()) + 1
        cut = max(1, min(cut, probs.numel()))
        probs = torch.zeros_like(probs).scatter(-1, i[:cut], v[:cut])
    return probs / probs.sum()


def generate(model, prefix, max_new=200, temperature=0.92, top_p=0.92,
             top_k=None, seed=0, dev=None):
    """(new bytes as a list, mean per-byte log-likelihood), one draw.

    Uses the model's KV-cached decode path, so a 200-byte sample costs
    200 forward passes of one byte, not 200 full 512-byte passes.
    """
    dev = dev or next(model.parameters()).device
    model.eval()
    gen = torch.Generator().manual_seed(int(seed))
    pre = torch.tensor(list(prefix), dtype=torch.long).view(1, -1).to(dev)
    out = []
    lp = []
    with torch.no_grad():
        logits, cache, gpos = model.decode_logits(pre, None, 0)
        cur = logits[0, -1]
        for _ in range(int(max_new)):
            probs = _probs(cur, temperature, top_p, top_k)
            pick = int(torch.multinomial(probs.detach().cpu(), 1,
                                         generator=gen).item())
            lp.append(math.log(max(float(probs[pick].item()), 1e-9)))
            out.append(pick)
            tok = torch.tensor([[pick]], dtype=torch.long, device=dev)
            logits, cache, gpos = model.decode_logits(tok, cache, gpos)
            cur = logits[0, -1]
    return out, (sum(lp) / max(len(lp), 1))


def dup_ngram(seq, n=8):
    """Fraction of n-grams that repeat an earlier n-gram (loop detector)."""
    if len(seq) < n + 1:
        return 0.0
    seen = set()
    dup = 0
    total = 0
    for i in range(len(seq) - n + 1):
        gram = tuple(seq[i:i + n])
        total += 1
        if gram in seen:
            dup += 1
        else:
            seen.add(gram)
    return dup / float(total)


def best_of_draw(model, prefix, n=12, max_new=200, temperature=0.92,
                 top_p=0.92, top_k=None, dup_weight=1.2, dev=None):
    """Best of n draws: score = mean log-likelihood - dup_weight * dup8.

    Draws whose bytes are not printable ASCII are dropped; if every draw
    is dropped the first candidate is returned rather than nothing.
    """
    best = None
    for k in range(int(n)):
        seq, lp = generate(model, prefix, max_new=max_new,
                           temperature=temperature, top_p=top_p,
                           top_k=top_k, seed=1000 + k, dev=dev)
        if not seq:
            continue
        text = bytes(seq)
        score = lp - float(dup_weight) * dup_ngram(seq, 8)
        if best is None:
            best = (score, text.strip(), seq)
        elif not _readable(text):
            continue
        elif score > best[0]:
            best = (score, text.strip(), seq)
    if best is None:
        return [], -1e9
    return best[2], best[0]


def _readable(raw):
    """A draw is usable when most of it is printable ASCII."""
    if not raw:
        return False
    ok = sum(1 for b in raw if 32 <= b < 127 or b in (9, 10))
    return ok / float(len(raw)) >= 0.98 and sum(
        1 for b in raw if 65 <= b < 91 or 97 <= b < 123) >= 0.5 * len(raw)


def trim_sentence(raw):
    """Cut a draw back to its last sentence end, so it never stops
    mid-word. Returns text; draws without a usable boundary are kept."""
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("ascii", "replace")
    elif isinstance(raw, (list, tuple)):
        text = bytes(raw).decode("ascii", "replace")
    else:
        text = raw
    best = -1
    for i in range(len(text) - 1, 0, -1):
        if text[i] in ".!?":
            nxt = text[i + 1] if i + 1 < len(text) else " "
            if nxt in " \n\"')":
                best = i
                break
    if best < 40:
        return text.strip()
    return text[:best + 1].strip()


_WORDS = None


def dict_words(path="/usr/share/dict/words"):
    """Module-level cache of the system dictionary (web2, symlinked)."""
    global _WORDS
    if _WORDS is None:
        try:
            with open(path, "r", errors="ignore") as fh:
                _WORDS = set(w.strip().lower() for w in fh)
        except OSError:
            _WORDS = set()
    return _WORDS


def metrics(text):
    """Three cheap, honest readability numbers to quote next to a sample.

    words     whitespace words
    dictword  fraction of those that are real dictionary words (a lower
              bound on wordhood: inflections are missed)
    distinct2 fraction of distinct adjacent byte pairs (higher is less
              repetitive)
    dup8      fraction of repeated 8-byte n-grams (lower is less looping)
    """
    words = [w.strip(".,;:!?\"'()[]").lower() for w in text.split()]
    words = [w for w in words if w]
    bank = dict_words()
    dw = (sum(1 for w in words if w in bank) / float(len(words))
          if words else 0.0)
    raw = text.encode("ascii", "ignore")
    grams = [raw[i:i + 2] for i in range(max(0, len(raw) - 1))]
    d2 = len(set(grams)) / float(max(1, len(grams)))
    return {"words": len(words), "dictword": dw, "distinct2": d2,
            "dup8": dup_ngram(list(raw), 8)}
