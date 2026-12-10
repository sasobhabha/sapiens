"""chat_sft.py - supervised chat fine-tune of the compact byte model.

The base 6-compact.pt was trained on a flat stream of HC3 human answers
with no question/answer pairing, so it continues text instead of
answering. This script rebuilds the pairing from data/corpora/hc3_all.jsonl
and fine-tunes with assistant-only loss:

    User: <question> Assistant: <human answer> User:

Loss is computed only on the answer bytes plus the trailing " User:"
terminator; prompt bytes are ignored. The terminator is a learned stop
marker that chat decoding cuts on. ~35 percent of samples are two-turn
transcripts so the model also learns to use the previous exchange.

The chain checkpoints 0-..4- and the base 6-compact.pt are never touched;
the result is a new file, 6-compact-chat.pt.

Run:
    PYTHONPATH=. .venv-serve/bin/python -m ie_dlen.chat_sft --steps 30 --bench
    PYTHONPATH=. .venv-serve/bin/python -m ie_dlen.chat_sft --steps 3000

No f-strings anywhere.
"""

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from ie_dlen.modules.lm_v2 import ByteLLMV2

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA = os.path.join(_HERE, "data", "corpora", "hc3_all.jsonl")
_BASE = os.path.join(_HERE, "checkpoints", "6-compact.pt")
_OUT = os.path.join(_HERE, "checkpoints", "6-compact-chat.pt")
_LAST = os.path.join(_HERE, "checkpoints", "6-compact-chat-last.pt")

PROMPT, ANSWER = 0, 1


def _norm(text):
    return " ".join(str(text).split())


def _bytes(text):
    return _norm(text).encode("ascii", "ignore")


def _first_answer(row, key, max_len=1200):
    for raw in row.get(key) or []:
        answer = _bytes(raw)[:max_len]
        if len(answer) >= 40:
            return answer
    return None


def load_pairs(max_rows, answers="chatgpt", human_frac=0.25):
    """Question/answer pairs from HC3, shuffled and split.

    answers: chatgpt (the direct assistant answers), human (long forum
    answers), or mix. Mix keeps every chatgpt pair and samples
    human_frac of the human pairs, so the chat model answers directly
    without losing the human texture.
    """
    chat, human = [], []
    seen = 0
    with open(_DATA, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except Exception:
                continue
            seen += 1
            q = _bytes(row.get("question", ""))[:140]
            if len(q) >= 8:
                c = _first_answer(row, "chatgpt_answers")
                h = _first_answer(row, "human_answers")
                if c:
                    chat.append((q, c))
                if h:
                    human.append((q, h))
            if seen >= max_rows:
                break
    if answers == "chatgpt":
        pairs = chat
    elif answers == "human":
        pairs = human
    else:
        random.Random(99).shuffle(human)
        pairs = chat + human[:int(len(chat) * human_frac)]
    random.Random(1234).shuffle(pairs)
    cut = int(len(pairs) * 0.97)
    print("hc3 pairs ({}): {} train / {} val".format(
        answers, cut, len(pairs) - cut), flush=True)
    return pairs[:cut], pairs[cut:]


def build_sample(qa, qb, max_len, two_turn):
    """Token ids + labels (-100 on prompt bytes) for one transcript.

    Single: User: q Assistant: a User:
    Double: User: q1 Assistant: a1 User: q2 Assistant: a2 User:
    The shared " User: " between turns is both a1's stop marker and
    q2's speaker tag, exactly as chat decoding will emit it.
    """
    q, a = qa
    head = b"User: " + q + b" Assistant: "
    tail = b" User:"
    if not two_turn:
        room = max_len - len(head) - len(tail)
        if room < 48:
            return None
        a = a[:room]
        return (list(head) + list(a) + list(tail),
                [-100] * len(head) + list(a) + list(tail))

    q2, a2 = qb
    sep = b" User: "
    mid = q2 + b" Assistant: "
    avail = max_len - len(head) - len(sep) - len(mid) - len(tail)
    if avail < 96:
        return None
    room1 = min(len(a), max(48, avail // 2))
    room2_cap = avail - room1
    if room2_cap < 48:
        return None
    room2 = min(len(a2), room2_cap)
    toks = (list(head) + list(a[:room1]) + list(sep) + list(mid)
            + list(a2[:room2]) + list(tail))
    labs = ([-100] * len(head) + list(a[:room1]) + list(sep)
            + [-100] * len(mid) + list(a2[:room2]) + list(tail))
    return toks, labs


def make_batch(rows, bs, max_len, two_frac, rng):
    toks, labs = [], []
    for _ in range(bs):
        i = rng.randrange(len(rows))
        pair = (rows[i], rows[(i + 1) % len(rows)])
        sample = None
        if rng.random() < two_frac:
            sample = build_sample(pair[0], pair[1], max_len, True)
        if sample is None:
            sample = build_sample(pair[0], pair[1], max_len, False)
        toks.append(torch.tensor(sample[0], dtype=torch.long))
        labs.append(torch.tensor(sample[1], dtype=torch.long))
    length = max(t.numel() for t in toks)
    x = torch.zeros(bs, length, dtype=torch.long)
    y = torch.full((bs, length), -100, dtype=torch.long)
    for j, (t, l) in enumerate(zip(toks, labs)):
        x[j, :t.numel()] = t
        y[j, :l.numel()] = l
    return x, y


def batch_loss(model, x, y):
    logits = model.forward_logits(x[:, :-1])
    target = y[:, 1:]
    return F.cross_entropy(logits.reshape(-1, model.vocab),
                           target.reshape(-1), ignore_index=-100)


def probe_rows(with_sanskrit=False):
    """Held-out rows identical to the pretrainer's gates.

    The chat objective (answer CE) says whether the model answers; it
    says nothing about whether the English base survived the Sanskrit
    stage. These rows are the same 40 x 320 HC3 tail rows and the same
    sanskrit_core tail rows the big700 gates score, so the probe numbers
    are directly comparable to that run's log.
    """
    from ie_dlen.train_big700 import load_streams, load_sanskrit_streams
    _train, modern = load_streams(modern_only=True)
    sans = None
    if with_sanskrit:
        _s, _m, sans = load_sanskrit_streams(steps=1, batch=1, ctx=512,
                                             budget_mb=2)
    return modern, sans


def probe_ce(model, rows, device):
    from ie_dlen.train_big700 import corpus_ce
    if rows is None:
        return None
    ce = corpus_ce(model, rows.to(device))
    model.to(device).train()
    return ce


def evaluate(model, rows, max_len, device, rng, n_batches=8, bs=8):
    model.eval()
    total, seen = 0.0, 0
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = make_batch(rows, bs, max_len, 0.0, rng)
            loss = batch_loss(model.to(device), x.to(device), y.to(device))
            total += float(loss.item())
            seen += 1
    model.train()
    return total / max(seen, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--two-frac", type=float, default=0.35)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--max-rows", type=int, default=40000)
    ap.add_argument("--answers", choices=("chatgpt", "human", "mix"),
                    default="chatgpt")
    ap.add_argument("--human-frac", type=float, default=0.25)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--probe", action="store_true",
                    help="report modern held-out CE (the pretrainer's "
                         "gate rows) alongside answer CE")
    ap.add_argument("--probe-sanskrit", action="store_true",
                    help="also report Sanskrit held-out CE, to see what "
                         "the English repair costs")
    ap.add_argument("--init-step", type=int, default=0,
                    help="cosine horizon offset when resuming weights "
                         "that already used part of the schedule")
    ap.add_argument("--device", default=None)
    ap.add_argument("--base", default=_BASE)
    ap.add_argument("--out", default=_OUT)
    ap.add_argument("--last", default=_LAST)
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device or
                          ("mps" if torch.backends.mps.is_available()
                           else "cpu"))
    print("device {}".format(device), flush=True)
    base_path = args.base
    out_path = args.out
    last_path = args.last

    train_rows, val_rows = load_pairs(args.max_rows, args.answers,
                                      args.human_frac)
    if not train_rows or not val_rows:
        raise SystemExit("no HC3 pairs")

    payload = torch.load(base_path, map_location="cpu")
    state = payload["model"] if isinstance(payload, dict) and \
        "model" in payload else payload
    d_model = state["tok.weight"].shape[1]
    n_layer = sum(1 for k in state if k.startswith("blocks.") and k.endswith(".n1.scale"))
    head_dim = state["blocks.0.attn.q_norm.scale"].shape[0]
    n_head = d_model // head_dim
    n_kv = state["blocks.0.attn.k_proj.weight"].shape[0] // head_dim
    ctx = 320 if d_model == 320 else 512
    model = ByteLLMV2(d_model=d_model, n_layer=n_layer, n_head=n_head, n_kv=n_kv, ctx=ctx)
    model.load_state_dict(state)
    model.to(device).train()
    n_params = sum(p.numel() for p in model.parameters())
    print("base {}  params {:,}".format(base_path, n_params), flush=True)

    modern_rows = sans_rows = None
    if args.probe or args.probe_sanskrit:
        modern_rows, sans_rows = probe_rows(args.probe_sanskrit)
        print("probe rows: modern {}x{}  sanskrit {}".format(
            modern_rows.shape[0], modern_rows.shape[1],
            "none" if sans_rows is None else "{}x{}".format(
                sans_rows.shape[0], sans_rows.shape[1])), flush=True)
        print("probe BEFORE: modern CE {:.4f}{}".format(
            probe_ce(model, modern_rows, device),
            "" if sans_rows is None else
            "  sanskrit CE {:.4f}".format(
                probe_ce(model, sans_rows, device))), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.steps, 1), eta_min=args.lr * 0.1)
    rng = random.Random(7)
    best = None
    t0 = time.time()
    for step in range(args.steps):
        x, y = make_batch(train_rows, args.batch, args.max_len,
                          args.two_frac, rng)
        x, y = x.to(device), y.to(device)
        model.train()
        loss = batch_loss(model, x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 10 == 0 or step == args.steps - 1:
            print("step {:4d}  ce {:.4f}  lr {:.2e}  {:.2f}s".format(
                step, float(loss.item()), opt.param_groups[0]["lr"],
                time.time() - t0), flush=True)
        if step and step % args.eval_every == 0 or step == args.steps - 1:
            val = evaluate(model, val_rows, args.max_len, device,
                           random.Random(11))
            print("eval step {}: val answer CE {:.4f} (best {})".format(
                step, val, "none" if best is None else "{:.4f}".format(best)),
                flush=True)
            if modern_rows is not None:
                pm = probe_ce(model, modern_rows, device)
                ps = probe_ce(model, sans_rows, device)
                print("  probe: modern CE {:.4f}{}".format(
                    pm, "" if ps is None else
                    "  sanskrit CE {:.4f}".format(ps)), flush=True)
            if best is None or val < best:
                best = val
                torch.save({"model": model.state_dict(), "step": step,
                            "best_ce": best, "base": base_path}, out_path)
                print("saved {}".format(out_path), flush=True)
        if step and step % 500 == 0:
            torch.save({"model": model.state_dict(), "step": step,
                        "best_ce": best, "base": base_path}, last_path)
    torch.save({"model": model.state_dict(), "step": args.steps,
                "best_ce": best, "base": base_path}, last_path)
    if modern_rows is not None:
        pm = probe_ce(model, modern_rows, device)
        ps = probe_ce(model, sans_rows, device)
        print("probe AFTER: modern CE {:.4f}{}".format(
            pm, "" if ps is None else "  sanskrit CE {:.4f}".format(ps)),
            flush=True)
    print("done: best val CE {} in {:.1f}s".format(
        "none" if best is None else "{:.4f}".format(best),
        time.time() - t0), flush=True)
    print("BIG700_DONE", flush=True)


if __name__ == "__main__":
    main()
