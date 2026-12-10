"""eval_heldout.py - one checkpoint, two disjoint held-out streams.

The in-training eval is HC3 chat only, and its `best` spans a change in
stream composition (8.8 percent English -> 70 percent PG19 prose), so a
rise there cannot be read as a regression. This script scores a
checkpoint on both held-out sets separately:

  chat   the last 25 percent of the HC3 human answers, exactly the rows
         the trainer evaluates on, so the numbers match the log
  prose  the tail of data/corpora/english past the 700 MB cap that the
         trainer appends to the modern pool, so no run trained on it

CE and bits-per-byte are printed for both, plus the parameter count, so
a byte-level model can be compared with a BPE model at matched params.

Usage:
  python -m ie_dlen.eval_heldout --ckpt ie_dlen/checkpoints/7-control.pt
"""

import argparse
import math
import os

import torch
import torch.nn.functional as F

from ie_dlen.detect_chatgpt_compare import load_hc3_streams
from ie_dlen.modules.lm_v2 import ByteLLMV2

_HERE = os.path.dirname(os.path.abspath(__file__))
_CAP = 700 * 10 ** 6


def _to_long(raw):
    """bytes -> uint8 tensor -> long, one byte per token."""
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()


def chat_rows(n_rows, seq_len=320, train_frac=0.75):
    """The trainer's held-out rows: last 25 percent of HC3 human text."""
    raw, _ = load_hc3_streams(need_human=10 ** 12, need_chatgpt=0)
    cut = int(len(raw) * train_frac)
    tail = raw[cut:]
    rows = []
    for i in range(0, len(tail) - seq_len + 1, seq_len):
        rows.append(_to_long(tail[i:i + seq_len]))
        if len(rows) >= n_rows:
            break
    print("chat held-out: {} rows from {} bytes of tail".format(
        len(rows), len(tail)), flush=True)
    return torch.stack(rows).long()


def prose_heldout(dir_path, cap_bytes=_CAP):
    """Bytes past the 700 MB cap the trainer stops reading at.

    _english_extra() walks the same sorted listing and reads exactly
    cap_bytes in total, so anything past that offset is never in the
    modern pool and never sampled into a training stream.
    """
    total = 0
    for name in sorted(os.listdir(dir_path)):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(dir_path, name)
        size = os.path.getsize(path)
        take = max(0, cap_bytes - total)
        if size > take:
            with open(path, "rb") as fh:
                fh.seek(take)
                return fh.read()
        total += size
    return b""


def prose_rows(raw, n_rows, seq_len=512):
    rows = []
    for i in range(0, len(raw) - seq_len + 1, seq_len):
        rows.append(_to_long(raw[i:i + seq_len]))
        if len(rows) >= n_rows:
            break
    print("prose held-out: {} rows from {} bytes".format(
        len(rows), len(raw)), flush=True)
    return torch.stack(rows).long()


def stream_ce(model, rows, dev, batch=8):
    """Mean CE over rows, chunked so a 40-row eval stays small."""
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, rows.shape[0], batch):
            chunk = rows[i:i + batch].to(dev)
            logits = model.forward_logits(chunk[:, :-1])
            ce = F.cross_entropy(logits.reshape(-1, model.vocab),
                                 chunk[:, 1:].reshape(-1)).item()
            tot += ce * chunk.shape[0]
            n += chunk.shape[0]
    return tot / max(n, 1)


def sample_text(model, dev, prefix, max_new=120, temp=0.7, top_k=20):
    """Greedy-ish top-k sample; one token is one byte."""
    model.eval()
    pb = list(prefix.encode("ascii", errors="ignore"))
    seq = torch.tensor(pb, dtype=torch.long).view(1, -1).to(dev)
    with torch.no_grad():
        for _ in range(max_new):
            logits = model.forward_logits(seq[:, -model.ctx:])[:, -1, :]
            probs = F.softmax(logits / max(temp, 1e-6), dim=-1)
            topv, topi = probs.topk(top_k, dim=-1)
            keep = torch.zeros_like(probs).scatter_(1, topi, topv)
            probs = keep / keep.sum(-1, keepdim=True)
            nxt = torch.multinomial(probs, 1)
            seq = torch.cat([seq, nxt], dim=1)
    return bytes(seq[0, len(pb):].tolist()).decode("ascii", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, nargs="+")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--rows", type=int, default=40)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--english-dir", default=os.path.join(
        _HERE, "data", "corpora", "english"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--gen", action="store_true",
                    help="also emit one chat and one prose sample")
    args = ap.parse_args()

    if args.device:
        dev = torch.device(args.device)
    else:
        dev = torch.device("mps" if torch.backends.mps.is_available()
                           else "cpu")
    chat = chat_rows(args.rows)
    raw = prose_heldout(args.english_dir)
    prose = prose_rows(raw, args.rows, args.seq)
    del raw
    import gc

    for path in args.ckpt:
        model = ByteLLMV2(d_model=args.d, n_layer=args.layers,
                          n_head=args.heads, n_kv=args.kv, ctx=args.ctx)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        state = blob["model"] if "model" in blob else blob
        model.load_state_dict(state)
        model.to(dev)
        nparams = sum(p.numel() for p in model.parameters())
        ce_chat = stream_ce(model, chat, dev)
        ce_prose = stream_ce(model, prose, dev)
        print("RESULT {}  step {}  params {:.1f}M  chat CE {:.4f} (bpb "
              "{:.4f})  prose CE {:.4f} (bpb {:.4f})".format(
                  os.path.basename(path), blob.get("step"),
                  nparams / 1e6, ce_chat, ce_chat / math.log(2),
                  ce_prose, ce_prose / math.log(2)), flush=True)
        if args.gen:
            torch.manual_seed(0)
            print("GEN-chat {}: {}".format(
                os.path.basename(path), sample_text(
                    model, dev, "human: how do i stop my cat from ")),
                flush=True)
            torch.manual_seed(0)
            print("GEN-prose {}: {}".format(
                os.path.basename(path), sample_text(
                    model, dev, "the house stood at the end of ")),
                flush=True)
        del blob, state, model
        gc.collect()
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
    del chat, prose
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
