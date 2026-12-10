"""present_samples.py - the dev-con artifact: presentable held-out samples.

Loads one checkpoint and prints, for prompts taken from the held-out
prose tail (bytes past the 700 MB cap that the trainer never reads), the
best of N continuations under modules/decoding.py, with three measured
readability numbers beside each sample.

--legacy reproduces the old preview sampler exactly (top_k 12 at
temperature 0.6, one draw, no sentence trim), so one command shows the
before/after on identical prompts instead of asking anyone to take it on
faith.

Usage:
  PYTHONPATH=. python3 -m ie_dlen.present_samples \\
      --ckpt ie_dlen/checkpoints/14-mac-proper-last.pt --n 12
  PYTHONPATH=. python3 -m ie_dlen.present_samples \\
      --ckpt ie_dlen/checkpoints/14-mac-proper-last.pt --legacy
"""

import argparse
import os
import time

import torch

from ie_dlen.eval_heldout import prose_heldout
from ie_dlen.modules.decoding import (
    best_of_draw,
    generate,
    metrics,
    trim_sentence,
)
from ie_dlen.modules.lm_v2 import ByteLLMV2

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPAN = 6000


def heldout_prompts(dir_path, n=4, min_chars=110):
    """Short natural prompts from the held-out tail, cut at a sentence
    end so the prompt itself is never mid-word."""
    raw = prose_heldout(dir_path)
    if not raw:
        return []
    out = []
    for i in range(int(n)):
        chunk = raw[i * _SPAN:(i + 1) * _SPAN].decode("ascii", "replace")
        text = " ".join(chunk.split())
        acc = ""
        for piece in text.split(". "):
            acc = (acc + " " + piece if acc else piece) + "."
            if len(acc) >= int(min_chars):
                break
        out.append(acc)
    return [p for p in out if len(p) >= 40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--n", type=int, default=12,
                    help="candidates per prompt (best-of-N)")
    ap.add_argument("--len", type=int, default=220,
                    help="bytes to generate before trimming")
    ap.add_argument("--temp", type=float, default=0.92)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--legacy", action="store_true",
                    help="old sampler: top_k 12, temperature 0.6, one draw")
    ap.add_argument("--english-dir", default=os.path.join(
        _HERE, "data", "corpora", "english"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.device:
        dev = torch.device(args.device)
    else:
        dev = torch.device("mps" if torch.backends.mps.is_available()
                           else "cpu")
    model = ByteLLMV2(d_model=args.d, n_layer=args.layers,
                      n_head=args.heads, n_kv=args.kv, ctx=args.ctx)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["model"])
    model.to(dev)

    prompts = heldout_prompts(args.english_dir, n=args.prompts)
    if not prompts:
        print("no held-out prose available at {}".format(args.english_dir),
              flush=True)
        return 1

    lines = []
    mode = "LEGACY top_k=12 T=0.6 one draw" if args.legacy else \
        "BEST-OF-{} T={} top_p={} trim".format(args.n, args.temp,
                                                args.top_p)
    lines.append("# {} - {}".format(os.path.basename(args.ckpt), mode))
    theds = []
    for i, prompt in enumerate(prompts):
        pre = prompt.encode("ascii", "ignore")
        t0 = time.time()
        if args.legacy:
            seq, _lp = generate(model, pre, max_new=args.len,
                                temperature=0.6, top_p=1.0, top_k=12,
                                seed=0, dev=dev)
            text = bytes(seq).decode("ascii", "replace").strip()
            score = float("nan")
        else:
            raw, score = best_of_draw(model, pre, n=args.n,
                                      max_new=args.len,
                                      temperature=args.temp,
                                      top_p=args.top_p, dev=dev)
            text = trim_sentence(raw)
        m = metrics(text)
        theds.append(m["dictword"])
        lines.append("")
        lines.append("PROMPT {}".format(prompt))
        lines.append("SAMPLE {}".format(text))
        lines.append("  words {}  dictword {:.3f}  distinct2 {:.3f}  "
                     "dup8 {:.3f}  score {:.3f}  {:.0f}s".format(
                         m["words"], m["dictword"], m["distinct2"],
                         m["dup8"], score, time.time() - t0))
        print(lines[-3], flush=True)
        print(lines[-2], flush=True)
        print(lines[-1], flush=True)
    mean_dw = sum(theds) / max(len(theds), 1)
    lines.append("")
    lines.append("SUMMARY {} prompts  mean dictword {:.3f}".format(
        len(theds), mean_dw))
    print(lines[-1], flush=True)
    if args.out:
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="ascii", errors="ignore") as fh:
            fh.write("\n".join(lines) + "\n")
        os.replace(tmp, args.out)
        print("wrote {}".format(args.out), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
