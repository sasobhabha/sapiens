"""anneal_english.py - settle the English top layer of the hierarchy.

The linguistic hierarchy is the founding constraint and it does not
change: sanskrit_core 0.60 / indic_other 0.10 / classical_west 0.10 /
structure 0.05 / chain_mix 0.15 is the ancestral base, and modern
English is the layer that emerges on top of it. Pretraining put that
base in front of 70 to 85 percent of every window, so the base is
learned and the top layer never settled: held-out chat CE 1.0614
against 1.0018 for the matched modern-only control, while the same
run's prose CE fell from 2.4182 to 1.1390.

This script is the decay stage of that same hierarchy, not a different
recipe. Every window still carries all five ancestral groups at a 30
percent share with their fixed relative weights, modern English takes
the other 70 percent, and the learning rate continues downward from a
small value instead of restarting the schedule. Nothing is a new
architecture, no pretrained weights are used, and the chain
checkpoints 0- to 4- are never opened or written.

Gates, so this cannot quietly burn compute:
  * held-out chat and prose CE every --eval-every steps, scored on
    disjoint bytes (chat: last 25 percent of HC3, prose: past the
    700 MB cap the trainer stops at);
  * the best-chat-CE checkpoint is only written when chat CE improves;
  * --gate-step 4000: if chat CE has not beaten the 1.0614 baseline by
    --gate-delta, the run stops itself with GATE_FAIL and exit 0 (so a
    supervisor does not keep restarting it).

Usage:
  PYTHONPATH=. python3 -m ie_dlen.anneal_english --max-hours 7
  launchctl print gui/$(id -u)/com.ancestral.anneal
"""

import argparse
import os
import signal
import time

import torch

from ie_dlen.eval_heldout import chat_rows, prose_heldout, prose_rows, stream_ce
from ie_dlen.modules.decoding import best_of_draw, trim_sentence
from ie_dlen.modules.lm_v2 import ByteLLMV2
from ie_dlen.train_big700 import device_big, load_sanskrit_streams, train_one_step

_HERE = os.path.dirname(os.path.abspath(__file__))
_CKPT_DIR = os.path.join(_HERE, "checkpoints")
_BASELINE_CHAT = 1.0614
_STOP = {"flag": False}


def _on_stop(signum, _frame):
    """SIGTERM/SIGINT: finish the step, save, exit 75."""
    _STOP["flag"] = True
    print("signal {}: stopping after this step".format(signum), flush=True)


def _save(path, model, opt, sched, step, best_chat):
    """Atomic write: a kill mid-save leaves the previous file intact."""
    blob = {"step": step, "best_chat_ce": best_chat,
            "model": {k: v.detach().cpu() for k, v in
                      model.state_dict().items()},
            "opt_state": opt.state_dict(),
            "sched_state": sched.state_dict()}
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)


def _prompt_bytes(raw, want=200):
    """A held-out prose prefix cut back to a sentence end."""
    text = " ".join(raw[:4000].decode("ascii", "replace").split())
    acc = ""
    for piece in text.split(". "):
        acc = (acc + " " + piece if acc else piece) + "."
        if len(acc) >= int(want * 0.6):
            break
    return acc.encode("ascii", "ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=os.path.join(
        _CKPT_DIR, "14-mac-proper-last.pt"))
    ap.add_argument("--out", default=os.path.join(_CKPT_DIR,
                                                 "15-anneal-last.pt"))
    ap.add_argument("--best", default=os.path.join(_CKPT_DIR,
                                                  "15-anneal.pt"))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--eta-ratio", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--modern-frac", type=float, default=0.70)
    ap.add_argument("--stream-mb", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-rows", type=int, default=40,
                    help="must stay 40: the 1.0614 baseline was "
                         "measured on 40 chat rows of 320, and a "
                         "smaller subset scores differently")
    ap.add_argument("--sample-len", type=int, default=200)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--baseline", type=float, default=_BASELINE_CHAT)
    ap.add_argument("--gate-step", type=int, default=2000)
    ap.add_argument("--gate-delta", type=float, default=0.005)
    ap.add_argument("--max-hours", type=float, default=7.0)
    ap.add_argument("--english-dir", default=os.path.join(
        _HERE, "data", "corpora", "english"))
    ap.add_argument("--ancestral-dir", default=os.path.join(
        _HERE, "data", "corpora", "ancestral"))
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)

    dev = device_big()
    print("device {}  out {}  steps {}  lr {:.1e}  batch {}".format(
        dev, args.out, args.steps, args.lr, args.batch), flush=True)

    stream, _modern_test, _sk = load_sanskrit_streams(
        anc_dir=args.ancestral_dir, steps=args.steps, batch=args.batch,
        ctx=args.ctx, modern_frac=args.modern_frac,
        budget_mb=args.stream_mb)
    flat = stream.cpu()
    del stream

    chat = chat_rows(args.eval_rows)
    raw = prose_heldout(args.english_dir)
    prose = prose_rows(raw, args.eval_rows) if len(raw) >= 512 else None
    prompt = _prompt_bytes(raw) if raw else b"The rain had stopped by rain"

    model = ByteLLMV2(d_model=args.d, n_layer=args.layers,
                      n_head=args.heads, n_kv=args.kv, ctx=args.ctx)
    model.to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print("params {:.1f}M".format(nparams / 1e6), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.1, betas=(0.9, 0.95),
                            foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(args.steps, 1), eta_min=args.lr * args.eta_ratio)

    start = 0
    best_chat = None
    if os.path.exists(args.out):
        blob = torch.load(args.out, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        if blob.get("opt_state"):
            opt.load_state_dict(blob["opt_state"])
        if blob.get("sched_state"):
            sched.load_state_dict(blob["sched_state"])
        start = int(blob.get("step") or 0)
        best_chat = blob.get("best_chat_ce")
        print("resumed {} at step {} (best chat CE {})".format(
            args.out, start, best_chat), flush=True)
        del blob
    else:
        blob = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"] if "model" in blob else blob)
        print("warm start {} (source step {}, source best CE {})".format(
            args.init, blob.get("step"), blob.get("best_ce")), flush=True)
        del blob
    import gc
    gc.collect()

    gate_done = start >= args.gate_step
    deadline = time.time() + float(args.max_hours) * 3600.0
    print("segment budget {:.2f}h".format(args.max_hours), flush=True)

    model.train()
    for step in range(start, args.steps):
        if _STOP["flag"]:
            _save(args.out, model, opt, sched, step, best_chat)
            print("INTERRUPTED at step {}".format(step), flush=True)
            return 75
        t0 = time.time()
        loss = train_one_step(model, opt, flat, args.batch, dev, False,
                              ctx=args.ctx)
        sched.step()
        if step % 25 == 0:
            print("anneal step {:5d}  ce {:.4f}  lr {:.2e}  {:.2f}s".format(
                step, loss.item(), opt.param_groups[0]["lr"],
                time.time() - t0), flush=True)
        if time.time() >= deadline:
            _save(args.out, model, opt, sched, step + 1, best_chat)
            print("SEGMENT_DONE at step {} ({:.2f}h)".format(
                step, args.max_hours), flush=True)
            return 75
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            ce_chat = stream_ce(model, chat, dev)
            ce_prose = (stream_ce(model, prose, dev)
                        if prose is not None else float("nan"))
            pad = best_chat if best_chat is not None else args.baseline
            improved = ce_chat < pad - 1e-4
            print("EVAL step {}  chat {:.4f} (bpb {:.4f})  prose {:.4f} "
                  "(bpb {:.4f})  best {:.4f}  vs baseline {:.4f}".format(
                      step, ce_chat, ce_chat / 0.6931, ce_prose,
                      ce_prose / 0.6931, pad, args.baseline), flush=True)
            raw_s, score = best_of_draw(
                model, prompt, n=args.samples, max_new=args.sample_len,
                dev=dev)
            print("SAMPLE[{}]: {}".format(step, trim_sentence(raw_s)),
                  flush=True)
            _save(args.out, model, opt, sched, step + 1, best_chat)
            if improved:
                best_chat = ce_chat
                _save(args.best, model, opt, sched, step + 1, best_chat)
                print("saved best {} chat {:.4f}".format(
                    os.path.basename(args.best), best_chat), flush=True)
            model.train()
        if args.gate_step and not gate_done and step + 1 >= args.gate_step:
            gate_done = True
            if best_chat is None or best_chat > args.baseline - args.gate_delta:
                print("GATE_FAIL at step {}: chat CE {} did not beat {:.4f} "
                      "by {:.3f}; stopping".format(
                          step, best_chat, args.baseline, args.gate_delta),
                      flush=True)
                _save(args.out, model, opt, sched, step + 1, best_chat)
                return 0
    print("ANNEAL_DONE at step {}".format(args.steps), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
