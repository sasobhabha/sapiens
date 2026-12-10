"""train_big700.py — build and train the real ~700M-parameter ByteLLMV2.

Why this exists: the full-chain checkpoints are 8.5M params on a ~659 KB
total corpus window. The 700M smoke test (logs/smoke700_mps.log) proved
the memory/step-cost envelope on MPS (729.6M params, batch 4 ctx 320,
~11.9 GB driver alloc). This script turns that smoke configuration into a
real from-scratch training run on the full local human data:

  * Modern stream: ALL human answers in data/corpora/hc3_all.jsonl
    (~35 MB ascii), not the 130 KB loader cap or the 720 KB deep-polish
    slice.
  * Ancestral replay: full cleaned King James Bible + Lithuanian +
    Romanian UD forms, capped at 1/3 of modern bytes (same 25% ancient
    share convention as the deep legibility pass in polish_v2.py).
  * Single ByteLLMV2 at d_model 2080 / 16 layers / 32 heads / 8 KV (~729.6M
    params), ctx 320, trained with the train_byte_llm_v2 recipe (AdamW
    wd 0.1, betas 0.9/0.95, grad clip 1.0, warmup + cosine).
  * Optional bf16 autocast on MPS (bench with --bench once before the
    long run); resumable; checkpoint every save_every steps to
    5-ModernEnglish_big700.pt (chain checkpoints are never touched), with
    held-out modern CE and a warm-prefix preview each save.

Usage (PYTHONPATH=. and /opt/homebrew/bin/python3.12 on this Mac):
    python3 -m ie_dlen.train_big700 --bench
    python3 -m ie_dlen.train_big700            # foreground dry check
    PYTHONPATH=. nohup python3 -m ie_dlen.train_big700 --steps 3000 \
        > logs/big700_mps.log 2>&1 &

No pretrained weights anywhere; raw torch only; no f-strings.
"""

import argparse
import os
import random
import signal
import sys
import time
import traceback

import torch
import torch.nn.functional as F

import ie_dlen.config as C
from ie_dlen.detect_chatgpt_compare import load_hc3_streams
from ie_dlen.train_full_chain import (
    _CORPORA,
    _LT_PATH,
    _RO_PATH,
    _KJV_PATH,
    _conllu_forms,
    _kjv_text,
    _heritage_tokens,
)
from ie_dlen.modules.lm_v2 import ByteLLMV2, get_data

# Nearest RoPE-legal configuration clearing the 700M bar (the smoke
# test's d=2080/32-head shape has an odd head dim of 65, which apply_rope
# cannot split into even halves). Counted here: 703.1M params.
BIG_D = 2048
BIG_LAYERS = 16
BIG_HEADS = 32
BIG_KV = 8
BIG_CTX = 320

_CKPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "checkpoints",
    "5-ModernEnglish_big700.pt")
_LOG_EVERY = 1
_SAVE_EVERY = 100

# Multi-day runs: checkpoint AdamW moments + cosine position so a
# restarted segment continues the schedule instead of jumping the LR
# back to its maximum. Off by default because for the 703M shape it is
# ~5.6 GB of optimizer state per file; the 34.4M Mac model needs it.
_SAVE_OPT = False

_STOP = {"flag": False}


def _on_stop(signum, _frame):
    """SIGTERM/SIGINT: finish the current step, save, exit 75."""
    _STOP["flag"] = True
    print("signal {}: will stop after this step".format(signum),
          flush=True)

_TEST_ROWS = 40
_TEST_LEN = 320

# Sanskrit-base stage: the 1.58 GB SLP1 corpus built by
# orin/build_ancestral_corpus.py. Sanskrit is the base of the stream;
# the other groups keep their fixed relative weights and modern English
# gets an explicit guard share so the model does not forget how to talk.
_ANC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data", "corpora", "ancestral")
_ANC_GROUPS = (
    ("sanskrit_core", 0.60),
    ("indic_other", 0.10),
    ("classical_west", 0.10),
    ("structure", 0.05),
    ("chain_mix", 0.15),
)
_MODERN_BASE = 0.15


def _chain_mix_file(path):
    """King James English + Lithuanian + Romanian as one ASCII file.

    The two UD treebanks and the KJV shipped with the early chain runs
    but never entered the Sanskrit-base stream, so the model saw no
    European language at all. Writing them once lets _sample_bytes stride
    over them instead of re-parsing 19 MB of conllu at every segment
    start. NFKD strips the diacritics so the bytes stay printable ASCII,
    which is what the chat decoder allows.
    """
    if os.path.exists(path):
        return path
    text = _kjv_text(10 ** 9)
    for tree in (_LT_PATH, _RO_PATH):
        text = text + " " + _conllu_forms(tree, 10 ** 12)
    import unicodedata
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="ascii", errors="ignore") as fh:
        fh.write(text)
    os.replace(tmp, path)
    print("chain mix written: {} bytes".format(os.path.getsize(path)),
          flush=True)
    return path



def device_big(force_cpu=False, cuda_frac=None):
    """Device pick that also works off this Mac: CUDA first (Jetson AGX
    Orin), then MPS (M-series Mac); pure-CPU via --cpu for Intel Macs.
    
    Jetson note: the whole resident fp32 state (params + grads + AdamW
    moments) is ~11.2 GB on Orin's UNIFIED memory, the same DRAM your
    services live in. Run the trainer inside a memory-bounded container
    (see ie_dlen/orin/README.md) so an OOM kills only the trainer's
    cgroup, and pass cuda_frac (e.g. 0.38) to cap the torch allocator
    hard before it ever grows past the budget your services need.
    """
    # fp32 matmuls at "highest" default precision are ~3x slower here;
    # the tiny-model recipe (train_byte_llm_v2) uses "high".
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    if force_cpu:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        if cuda_frac is not None:
            torch.cuda.set_per_process_memory_fraction(
                float(min(max(cuda_frac, 0.01), 1.0)))
        return torch.device("cuda")
    return torch.device("cpu")


def _bytes_to_long(raw):
    """Fast bytes -> uint8 tensor. One byte per token keeps a 280 MB
    corpus at 280 MB of host RAM (an int64 stream would need 2.2 GB);
    batches are cast to long right before the embedding."""
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()


def load_streams(modern_only=False, extra=None):
    """(train_stream, modern_test) as byte tensors, full-scale.

    modern_only drops the ancestral replay so a same-size control can be
    trained on the identical modern bytes; extra appends an external raw
    text file (e.g. a public-domain book corpus) to the modern stream.
    """
    print("loading HC3 human stream (full file)...", flush=True)
    human_raw, _chatgpt = load_hc3_streams(
        need_human=10 ** 12, need_chatgpt=0)
    print("human raw bytes: {}".format(len(human_raw)), flush=True)

    cut = int(len(human_raw) * 0.75)
    modern_train = _bytes_to_long(human_raw[:cut])
    test_raw = human_raw[cut:]
    test_rows = []
    for i in range(0, len(test_raw) - _TEST_LEN + 1, _TEST_LEN):
        test_rows.append(_bytes_to_long(test_raw[i:i + _TEST_LEN]))
        if len(test_rows) >= _TEST_ROWS:
            break
    modern_test = torch.stack(test_rows)
    print("modern train bytes: {}  test rows: {}x{}".format(
        modern_train.numel(), modern_test.shape[0],
        modern_test.shape[1]), flush=True)

    if extra:
        with open(extra, "rb") as fh:
            extra_raw = fh.read()
        extra_t = _bytes_to_long(extra_raw)
        modern_train = torch.cat([modern_train, extra_t])
        print("extra corpus {}: {} bytes (modern train now {})".format(
            extra, extra_t.numel(), modern_train.numel()), flush=True)
    if modern_only:
        print("train stream: {} bytes total (modern only, no ancestral "
              "replay)".format(modern_train.numel()), flush=True)
        return modern_train, modern_test

    print("loading ancestral replay pool...", flush=True)
    anc_chunks = []
    print("  reading kjv...", flush=True)
    kjv = _kjv_text(len(human_raw)).encode("utf-8", errors="ignore")
    print("  reading conllu lt...", flush=True)
    lt = " ".join(_conllu_forms(_LT_PATH, 10 ** 12)).encode(
        "utf-8", errors="ignore")
    print("  reading conllu ro...", flush=True)
    ro = " ".join(_conllu_forms(_RO_PATH, 10 ** 12)).encode(
        "utf-8", errors="ignore")
    print("  reading sanskrit...", flush=True)
    sanskrit = " ".join(_heritage_tokens()).encode("ascii", errors="ignore")
    for name, blob in (("kjv", kjv), ("lt", lt), ("ro", ro),
                       ("sanskrit", sanskrit)):
        print("  {}: {} bytes".format(name, len(blob)), flush=True)
        anc_chunks.append(_bytes_to_long(blob))
    anc_pool = torch.cat(anc_chunks)
    n_anc = min(modern_train.numel() // 3, anc_pool.numel())
    anc_slice = anc_pool[:n_anc]
    stream = torch.cat([anc_slice, modern_train])
    share = int(round(100.0 * n_anc / stream.numel()))
    print("train stream: {} bytes total ({}% ancient replay)".format(
        stream.numel(), share), flush=True)
    return stream, modern_test


def _english_extra(dir_path, cap_bytes=700 * 10 ** 6):
    """Public-domain Gutenberg text appended to the modern pool.

    HC3's human answers are only ~30 MB, so --modern-frac 0.70 could
    never be filled: the stream silently carried 8.8 percent English
    while the flag claimed 70. Any .txt dropped in data/corpora/english
    (PG19 / Gutenberg, public domain) is concatenated here so the guard
    share can actually be met, and the caller warns when it still is not.
    """
    if not os.path.isdir(dir_path):
        return b""
    chunks = []
    total = 0
    for name in sorted(os.listdir(dir_path)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(dir_path, name), "rb") as fh:
            blob = fh.read(max(0, cap_bytes - total))
        if not blob:
            break
        chunks.append(blob)
        total += len(blob)
        if total >= cap_bytes:
            break
    return b"".join(chunks)


def _sample_bytes(path, want, span=(0.0, 0.90), chunk=1 << 16, seed=0):
    """Even-stride sample of about `want` bytes from a span of a file.

    One 64 KB chunk per stride step, so a 1.2 GB corpus costs only the
    requested bytes in RAM. Chunks are cut back to the last newline so no
    SLP1 token is spliced in half; span lets the caller reserve the tail
    of a file for held-out evaluation.
    """
    size = os.path.getsize(path)
    lo = int(size * span[0])
    hi = int(size * span[1])
    usable = hi - lo
    if usable <= 0:
        return b""
    want = int(min(want, usable))
    n = max(1, want // chunk)
    stride = usable / float(n)
    rng = random.Random(seed)
    parts = []
    with open(path, "rb") as fh:
        for i in range(n):
            base = lo + int(i * stride)
            jitter = 0
            if int(stride) > chunk:
                jitter = rng.randrange(0, int(stride) - chunk)
            fh.seek(min(base + jitter, max(lo, hi - 1)))
            blob = fh.read(chunk)
            cut = blob.rfind(b"\n")
            if cut > 0:
                blob = blob[:cut + 1]
            parts.append(blob)
    return b"".join(parts)


def _stride_from_raw(raw, want, chunk=1 << 16, seed=0):
    """Same even-stride sampling applied to an in-memory blob."""
    if want >= len(raw):
        return raw
    n = max(1, int(want) // chunk)
    stride = len(raw) / float(n)
    rng = random.Random(seed)
    out = []
    for i in range(n):
        jitter = 0
        if int(stride) > chunk:
            jitter = rng.randrange(0, int(stride) - chunk)
        base = min(int(i * stride) + jitter, max(0, len(raw) - chunk))
        out.append(raw[base:base + chunk])
    return b"".join(out)


def load_sanskrit_streams(anc_dir=None, steps=6000, batch=8, ctx=512,
                          modern_frac=_MODERN_BASE, budget_mb=None,
                          test_rows=_TEST_ROWS, test_len=512):
    """(stream, modern_test, sanskrit_test) with Sanskrit as the base.

    Unlike --extra, which appends foreign bytes behind 44 MB of modern
    English and leaves Sanskrit at ~0.1 percent of the stream, this
    builds the stream in the requested proportions: sanskrit_core
    dominant, indic/classical/structure as context, modern English as a
    forgetting guard. Sanskrit train bytes come from the first 90 percent
    of sanskrit_core.txt and the held-out CE rows from the last 10
    percent, so the gate never scores trained-on bytes.
    """
    anc_dir = anc_dir or _ANC_DIR
    _chain_mix_file(os.path.join(anc_dir, "chain_mix.txt"))
    if budget_mb:
        budget = int(float(budget_mb) * 1e6)
    else:
        budget = int(steps * batch * (ctx - 1) * 1.10)
    modern_w = min(max(float(modern_frac), 0.0), 0.9)
    anc_budget = int(budget * (1.0 - modern_w))
    modern_budget = budget - anc_budget
    wsum = sum(w for _name, w in _ANC_GROUPS)

    parts = []
    report = []
    for name, w in _ANC_GROUPS:
        path = os.path.join(anc_dir, name + ".txt")
        if not os.path.exists(path):
            print("  MISSING group {} at {}".format(name, path), flush=True)
            continue
        want = int(anc_budget * w / wsum)
        print("  sampling {}: {} bytes".format(name, want), flush=True)
        blob = _sample_bytes(path, want, span=(0.0, 0.90),
                             seed=1000 + sum(ord(c) for c in name))
        tensor = _bytes_to_long(blob)
        parts.append(tensor)
        report.append((name, tensor.numel()))

    print("loading HC3 human stream for the modern guard share...",
          flush=True)
    human_raw, _chatgpt = load_hc3_streams(
        need_human=10 ** 12, need_chatgpt=0)
    cut = int(len(human_raw) * 0.75)
    modern_train_raw = human_raw[:cut]
    test_raw = human_raw[cut:]
    test_rows_l = []
    for i in range(0, len(test_raw) - _TEST_LEN + 1, _TEST_LEN):
        test_rows_l.append(_bytes_to_long(test_raw[i:i + _TEST_LEN]))
        if len(test_rows_l) >= _TEST_ROWS:
            break
    modern_test = torch.stack(test_rows_l)
    extra = _english_extra(os.path.join(anc_dir, "..", "english"))
    if extra:
        modern_train_raw = modern_train_raw + extra
        print("modern pool: {} bytes ({} HC3 + {} gutenberg)".format(
            len(modern_train_raw), len(modern_train_raw) - len(extra),
            len(extra)), flush=True)
    modern_blob = _stride_from_raw(modern_train_raw, modern_budget,
                                   seed=77)
    modern_t = _bytes_to_long(modern_blob)
    final = sum(p.numel() for p in parts) + modern_t.numel()
    share = 100.0 * modern_t.numel() / max(1, final)
    if share < 100.0 * modern_w - 2.0:
        print("WARNING: modern share is {:.1f}% of the stream but "
              "--modern-frac asked {:.0f}%; the pool held {:,d} B, so "
              "{:,d} B of the request could not be filled".format(
                  share, 100.0 * modern_w, len(modern_train_raw),
                  max(0, modern_budget - modern_t.numel())), flush=True)
    parts.append(modern_t)
    report.append(("modern", modern_t.numel()))

    spath = os.path.join(anc_dir, "sanskrit_core.txt")
    held = _sample_bytes(spath, test_rows * test_len,
                         span=(0.90, 1.0), chunk=test_len, seed=4242)
    rows = []
    for i in range(0, max(0, len(held) - test_len + 1), test_len):
        rows.append(_bytes_to_long(held[i:i + test_len]))
        if len(rows) >= test_rows:
            break
    sanskrit_test = torch.stack(rows)

    stream = torch.cat(parts)
    total = float(stream.numel()) or 1.0
    print("sanskrit-base stream: {} bytes".format(stream.numel()), flush=True)
    for name, n in report:
        print("  {:<14s} {:>12,d} B  {:5.1f}%".format(
            name, n, 100.0 * n / total), flush=True)
    print("  sanskrit held-out: {}x{} rows".format(
        sanskrit_test.shape[0], sanskrit_test.shape[1]), flush=True)
    return stream, modern_test, sanskrit_test


def _footprint():
    """Host RSS (MB) + MPS allocator usage (MB) for OOM forensics."""
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        rss = -1.0
    try:
        mps = torch.mps.current_allocated_memory() / (1024.0 * 1024)
    except Exception:
        mps = -1.0
    return ("rss {:.0f}MB mps {:.0f}MB".format(rss, mps))


def train_one_step(model, opt, flat, batch, dev, autocast_on, ctx=None):
    ctx = int(ctx or model.ctx)
    y = get_data(flat, batch, ctx, dev)
    ctx_sd = torch.autocast(dev.type, dtype=torch.bfloat16,
                            enabled=autocast_on)
    with ctx_sd:
        logits = model.forward_logits(y[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab),
                               y[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return loss


def corpus_ce(model, rows):
    rows = rows.long()
    if rows.dim() == 1:
        rows = rows.view(1, -1)
    model.eval()
    with torch.no_grad():
        logits = model.forward_logits(rows[:, :-1])
        return F.cross_entropy(
            logits.reshape(-1, model.vocab),
            rows[:, 1:].reshape(-1)).item()


def preview(model, dev, prefix, max_new=90, temperature=0.92, top_p=0.92,
            top_k=None, best_of=6):
    """Held-out prefix -> presentable continuation, written to the log.

    The old sampler kept 12 of 256 byte values at temperature 0.6 and
    drew one candidate: 4.7 percent of the alphabet, no way to back off
    from a wrong byte, so the log showed almost-words. The prefix also
    came from a truncated held-out row, so the sample began mid-word.
    Both are fixed here: the prefix is cut back to its last sentence
    end, and the draw is the best of best_of candidates by likelihood
    with a duplicate-n-gram penalty (see modules/decoding.py).
    """
    from ie_dlen.modules.decoding import best_of_draw, trim_sentence
    cut = max(prefix.rfind(". "), prefix.rfind(".\n"), prefix.rfind("! "))
    text = prefix[:cut + 1] if cut > 40 else prefix
    raw, _score = best_of_draw(
        model, text.encode("ascii", "ignore"), n=best_of,
        max_new=max_new, temperature=temperature, top_p=top_p,
        top_k=top_k, dev=dev)
    return trim_sentence(raw)


def warm_eval_rows(modern_test, n=4, W=160):
    """Warm prefixes: first W bytes of held-out rows."""
    return [modern_test[i, :W] for i in range(n)]


def _bench_one(dev, stream, d, layers, heads, kv, ctx, batch, autocast_on,
               steps=3):
    """Steady-state s/step and bytes/s for one geometry."""
    torch.manual_seed(C.SEED)
    model = ByteLLMV2(d_model=d, n_layer=layers, n_head=heads, n_kv=kv,
                      ctx=ctx)
    model.to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1,
                            betas=(0.9, 0.95), foreach=False)
    flat = stream.cpu()
    times = []
    for s in range(steps):
        t0 = time.time()
        train_one_step(model, opt, flat, batch, dev, autocast_on, ctx=ctx)
        times.append(time.time() - t0)
        print("  geom d{} L{} ctx{} b{} {} step {} {:.2f}s".format(
            d, layers, ctx, batch,
            "bf16" if autocast_on else "fp32", s, times[-1]), flush=True)
    best = min(times[1:]) if len(times) > 1 else times[-1]
    bytes_step = batch * (ctx - 1)
    bps = bytes_step / best
    print("BENCH d{} L{} h{} kv{} ctx{} b{} {}: {:.2f}M params  "
          "{:.2f}s/step  {:.0f} bytes/s  {:.1f} MB/h  "
          "({:.1f} MB stream/epoch = {:.1f}h)".format(
              d, layers, heads, kv, ctx, batch,
              "bf16" if autocast_on else "fp32", nparams / 1e6, best, bps,
              bps * 3600 / 1e6, stream.numel() / 1e6, stream.numel() / bps / 3600),
          flush=True)
    del model, opt
    return nparams, best, bps


def sweep(force_cpu=False, cuda_frac=None, steps=3):
    """Throughput sweep: which geometry maximises bytes/s on this box.

    bytes/s is the only number that matters for reaching a given CE: a
    large model starves on data, so the winner is usually mid-size. Each
    row reports params, s/step, bytes/s and hours per epoch of the 37 MB
    stream, so the run config can be chosen from measurements.
    """
    dev = device_big(force_cpu=force_cpu, cuda_frac=cuda_frac)
    stream, _test = load_streams()
    cfgs = [
        (BIG_D, BIG_LAYERS, BIG_HEADS, BIG_KV, BIG_CTX, 4, False),
        (1024, 16, 16, 8, 512, 8, True),
        (1024, 12, 16, 8, 512, 16, True),
        (768, 12, 12, 4, 512, 16, True),
        (512, 12, 8, 4, 512, 32, True),
    ]
    rows = []
    for d, L, H, KV, ctx, batch, ac in cfgs:
        try:
            rows.append((d, L, ctx, batch) +
                        _bench_one(dev, stream, d, L, H, KV, ctx, batch, ac,
                                   steps=steps))
        except Exception:
            traceback.print_exc()
            print("  SKIP d{} L{} ctx{} b{} (failed)".format(d, L, ctx, batch),
                  flush=True)
    if rows:
        win = max(rows, key=lambda r: r[6])
        print("SWEEP WINNER: d{} L{} ctx{} b{} -> {:.0f} bytes/s".format(
            win[0], win[1], win[2], win[3], win[6]), flush=True)


def bench(steps=3, force_cpu=False):
    """3-step cost table: fp32 vs bf16 autocast, batch 4 and 6."""
    dev = device_big(force_cpu=force_cpu)
    stream, modern_test = load_streams()
    for autocast_on, batch in ((False, 4), (True, 4), (True, 6)):
        torch.manual_seed(C.SEED)
        model = ByteLLMV2(d_model=BIG_D, n_layer=BIG_LAYERS,
                          n_head=BIG_HEADS, n_kv=BIG_KV, ctx=BIG_CTX)
        model.to(dev)
        nparams = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4,
                                weight_decay=0.1, betas=(0.9, 0.95),
                                foreach=False)
        flat = stream.cpu()
        times = []
        for s in range(steps):
            t0 = time.time()
            train_one_step(model, opt, flat, batch, dev, autocast_on,
                           ctx=BIG_CTX)
            t1 = time.time()
            times.append(t1 - t0)
            print("bench autocast={} batch={} step {} {:.1f}s".format(
                autocast_on, batch, s, times[-1]), flush=True)
            if s == 0:
                _ = sum(p.numel() for p in model.parameters())
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass
        del model, opt
        try:
            torch.mps.empty_cache()
        except Exception:
            pass
        best = min(times[1:]) if len(times) > 1 else times[-1]
        print("BENCH autocast={} batch={} params {:.1f}M steady-step "
              "{:.1f}s -> 1000 steps {:.1f}h".format(
                  autocast_on, batch, nparams / 1e6, best, best / 3.6),
              flush=True)


def _state_blob(model, opt, sched, step, best_ce):
    """Checkpoint payload; optimizer and LR-schedule state are included
    only with --save-opt, since for the 703M shape they are ~5.6 GB."""
    blob = {"step": step, "best_ce": best_ce,
            "model": {k: v.detach().cpu() for k, v in
                      model.state_dict().items()}}
    if _SAVE_OPT:
        blob["opt_state"] = opt.state_dict()
        blob["sched_state"] = sched.state_dict()
    return blob


def save_ckpt(model, opt, sched, step, best_ce):
    tmp = _CKPT + ".tmp"
    torch.save(_state_blob(model, opt, sched, step, best_ce), tmp)
    os.replace(tmp, _CKPT)
    print("saved {}".format(_CKPT), flush=True)


def save_last(model, opt, sched, step, best_ce):
    """Always-current copy, so an interrupted segment keeps its latest
    weights (and with --save-opt its AdamW moments and cosine position)
    even when held-out CE did not improve on that eval."""
    path = _CKPT.replace(".pt", "-last.pt")
    if path == _CKPT:
        return
    tmp = path + ".tmp"
    torch.save(_state_blob(model, opt, sched, step, best_ce), tmp)
    os.replace(tmp, path)


def load_ckpt(model):
    """Resume from the always-current -last copy when it exists, so a
    segment boundary only costs the interrupted step; fall back to the
    best-CE file for runs predating save_last."""
    last = _CKPT.replace(".pt", "-last.pt")
    for path in (last, _CKPT):
        if not os.path.exists(path):
            continue
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        if path == last:
            print("resuming from latest weights {}".format(path),
                  flush=True)
        return blob
    return None


def main(steps=3000, lr=3e-4, batch=4,    autocast_on=True, warmup=200,
         log_every=_LOG_EVERY, save_every=_SAVE_EVERY, tag=None,
         force_cpu=False, cuda_frac=None, d=BIG_D, layers=BIG_LAYERS,
         heads=BIG_HEADS, kv=BIG_KV, ctx=BIG_CTX, modern_only=False,
         extra=None, sanskrit=False, ancestral_dir=None,
         modern_frac=_MODERN_BASE, stream_mb=None, init=None,
         eval_every=0, patience=4, min_delta=0.002, gate="sanskrit",
         max_hours=None):
    dev = device_big(force_cpu=force_cpu, cuda_frac=cuda_frac)
    sanskrit_test = None
    if sanskrit:
        stream, modern_test, sanskrit_test = load_sanskrit_streams(
            anc_dir=ancestral_dir, steps=steps, batch=batch, ctx=ctx,
            modern_frac=modern_frac, budget_mb=stream_mb)
    else:
        stream, modern_test = load_streams(modern_only=modern_only,
                                           extra=extra)
    torch.manual_seed(C.SEED)
    model = ByteLLMV2(d_model=d, n_layer=layers, n_head=heads,
                      n_kv=kv, ctx=ctx)
    model.to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    print("params {:.1f}M device {} autocast={}{}".format(
        nparams / 1e6, dev, autocast_on,
        " tag={}".format(tag) if tag else ""), flush=True)

    start_step = 0
    best_ce = None
    blob = load_ckpt(model)
    if blob and blob.get("step"):
        start_step = blob["step"]
        best_ce = blob.get("best_ce")
        print("resumed from step {}".format(start_step), flush=True)
    elif init:
        src = torch.load(init, map_location="cpu", weights_only=False)
        state = src["model"] if "model" in src else src
        model.load_state_dict(state)
        print("init weights from {} (step counter reset, source step "
              "{})".format(init, src.get("step")), flush=True)
        del src, state
    # Free the CPU-side state dict now: the loaded tensors are useless
    # after this, yet holding the reference keeps ~2.8 GB pinned in host
    # RAM for the whole run. On the 32 GB Orin that was exactly the
    # overshoot past the 17G cgroup cap (OOM during step 1, anon-rss
    # 17 GiB at kill). Otherwise the copy is held for the run's life.
    resume_opt = blob.get("opt_state") if blob else None
    resume_sched = blob.get("sched_state") if blob else None
    del blob
    import gc
    gc.collect()

    # foreach=False: on CUDA PyTorch's foreach AdamW materializes transient
    # full-model-size intermediates (~+5.6 GB for the 703M model) during
    # step(), pushing the peak well past the 11.2 GB resident floor -
    # enough to blow any reasonable memory cap (measured on the Orin:
    # OOM-killed at 15 GiB and 17 GiB caps with foreach on). The math is
    # identical without foreach; only the op fusion changes.
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=0.1, betas=(0.9, 0.95),
                            foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    if resume_opt is not None:
        opt.load_state_dict(resume_opt)
        print("restored optimizer moments", flush=True)
    if resume_sched is not None:
        sched.load_state_dict(resume_sched)
        print("restored cosine schedule (lr {:.2e}, step {}/{})"
              .format(opt.param_groups[0]["lr"], start_step, steps),
              flush=True)
    elif start_step > warmup:
        print("WARNING: no optimizer/schedule state in checkpoint; "
              "LR restarts at {:.2e} instead of the cosine value"
              .format(lr), flush=True)
    del resume_opt, resume_sched
    warm_rows = warm_eval_rows(modern_test)
    flat = stream.cpu()
    eval_every = int(eval_every or save_every or 1)
    sanskrit_preview = None
    if sanskrit_test is not None:
        sanskrit_preview = "".join(
            chr(b) for b in sanskrit_test[0, :160].tolist())
    n_prev = 2 if sanskrit_test is not None else 4
    last_gain_step = start_step

    signal.signal(signal.SIGTERM, _on_stop)
    signal.signal(signal.SIGINT, _on_stop)
    deadline = None
    if max_hours:
        deadline = time.time() + float(max_hours) * 3600.0
        print("segment budget {:.2f}h: clean exit at its next step"
              .format(float(max_hours)), flush=True)

    model.train()
    for step in range(start_step, steps):
        t0 = time.time()
        if step < warmup:
            warm = (step + 1) / warmup
            for g in opt.param_groups:
                g["lr"] = lr * warm
        try:
            loss = train_one_step(model, opt, flat, batch, dev,
                                  autocast_on, ctx=ctx)
        except Exception:
            traceback.print_exc()
            print("CRASH at step {} {}".format(step, _footprint()),
                  flush=True)
            raise
        sched.step()
        dt = time.time() - t0
        if _STOP["flag"]:
            save_last(model, opt, sched, step + 1, best_ce)
            print("INTERRUPTED at step {} {}".format(
                step, _footprint()), flush=True)
            return 75
        if deadline is not None and time.time() >= deadline:
            save_last(model, opt, sched, step + 1, best_ce)
            print("SEGMENT_DONE at step {} ({:.2f}h segment)".format(
                step, float(max_hours)), flush=True)
            return 75
        if step % log_every == 0 or step == steps - 1:
            print("big700 step {:5d}  ce {:.4f}  lr {:.2e}  {:.1f}s  {}"
                  .format(step, loss.item(), opt.param_groups[0]["lr"],
                          dt, _footprint()), flush=True)
        if (step + 1) % eval_every == 0 or step == steps - 1:
            ce_modern = corpus_ce(model, modern_test.to(dev))
            msg = "eval step {}: modern held-out CE {:.4f}".format(
                step, ce_modern)
            ce = ce_modern
            if sanskrit_test is not None:
                ce_sanskrit = corpus_ce(model, sanskrit_test.to(dev))
                msg += "  sanskrit held-out CE {:.4f}".format(ce_sanskrit)
                if gate != "modern":
                    ce = ce_sanskrit
            best = (best_ce is None) or (ce < best_ce - min_delta)
            if best:
                best_ce = ce
                last_gain_step = step
            print("{} (best {:.4f})".format(msg, best_ce), flush=True)
            torch.manual_seed(C.SEED + step)
            for i, wr in enumerate(warm_rows[:n_prev]):
                text = preview(model, dev,
                               "".join(chr(b) for b in wr.tolist()))
                print("preview[{}/{}] AFTER: {}".format(step, i,
                                                        text), flush=True)
            if sanskrit_preview is not None:
                print("preview-sanskrit[{}] AFTER: {}".format(
                    step, preview(model, dev, sanskrit_preview)),
                    flush=True)
            save_last(model, opt, sched, step + 1, best_ce)
            if best:
                save_ckpt(model, opt, sched, step + 1, best_ce)
            else:
                print("(no save: CE not improved)", flush=True)
            if (patience and
                    step - last_gain_step >= patience * eval_every):
                print("PLATEAU: no CE gain above {} in {} evals "
                      "({} steps); stopping at step {}".format(
                          min_delta, patience,
                          patience * eval_every, step), flush=True)
                break
            model.train()
    print("BIG700_DONE", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--tag", type=str, default=None,
                    help="optional log tag for crash forensics")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--bf16", action="store_true",
                    help="enable MPS autocast bf16 (bench showed it is "
                         "3-200x SLOWER than fp32 on this Mac; off by "
                         "default)")
    ap.add_argument("--cpu", action="store_true",
                    help="force fp32 CPU training (Intel/Monterey Macs: "
                         "last torch with x86_64 macOS wheels is 2.2.2, "
                         "its MPS backend cannot hold the 11.2 GB "
                         "optimizer state)")
    ap.add_argument("--cuda-frac", type=float, default=None,
                    help="CUDA: cap this process at a fixed fraction of "
                         "GPU/unified memory (e.g. 0.38) so a 700M run "
                         "cannot starve co-resident services on an Orin")
    ap.add_argument("--sweep", action="store_true",
                    help="benchmark a table of geometries and report the "
                         "bytes/s winner (pick the run config from data)")
    ap.add_argument("--d", type=int, default=BIG_D)
    ap.add_argument("--layers", type=int, default=BIG_LAYERS)
    ap.add_argument("--heads", type=int, default=BIG_HEADS)
    ap.add_argument("--kv", type=int, default=BIG_KV)
    ap.add_argument("--ctx", type=int, default=BIG_CTX)
    ap.add_argument("--ckpt", type=str, default=None,
                    help="checkpoint path to resume from / save to "
                         "(default: the 5-ModernEnglish_big700.pt path)")
    ap.add_argument("--modern-only", action="store_true",
                    help="drop the ancestral replay (same-size control run)")
    ap.add_argument("--extra", type=str, default=None,
                    help="extra raw text file appended to the modern "
                         "stream (e.g. a public-domain book corpus)")
    ap.add_argument("--sanskrit", action="store_true",
                    help="Sanskrit-base stream: sanskrit_core dominant, "
                         "indic/classical/structure as context, modern "
                         "English as the forgetting guard")
    ap.add_argument("--ancestral-dir", type=str, default=_ANC_DIR,
                    help="directory holding sanskrit_core.txt etc.")
    ap.add_argument("--modern-frac", type=float, default=_MODERN_BASE,
                    help="share of the sanskrit stream that is modern "
                         "English (default 0.15)")
    ap.add_argument("--stream-mb", type=float, default=None,
                    help="megabytes sampled for the stream (default: "
                         "steps x batch x ctx, plus 10 percent)")
    ap.add_argument("--init", type=str, default=None,
                    help="weights to start from when --ckpt does not "
                         "exist yet (step counter starts at 0)")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="eval/save interval (default: --save-every)")
    ap.add_argument("--patience", type=int, default=4,
                    help="stop after this many evals with no CE gain")
    ap.add_argument("--min-delta", type=float, default=0.002,
                    help="CE improvement that counts as a gain")
    ap.add_argument("--gate", choices=("sanskrit", "modern"),
                    default="sanskrit",
                    help="which held-out CE drives save and early stop; "
                         "use modern for an English repair pass")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="exit cleanly (code 75, after saving -last) once "
                         "this many hours have passed; a supervisor then "
                         "restarts the next segment from the exact step")
    ap.add_argument("--save-opt", action="store_true",
                    help="also store AdamW moments and the cosine schedule "
                         "position, so a restarted segment continues the "
                         "LR curve instead of resetting it (multi-day runs)")
    args = ap.parse_args()
    if args.ckpt:
        _CKPT = args.ckpt
    if args.bench:
        bench(force_cpu=args.cpu)
    elif args.sweep:
        sweep(force_cpu=args.cpu, cuda_frac=args.cuda_frac)
    else:
        _SAVE_OPT = bool(args.save_opt)
        raise SystemExit(main(
             steps=args.steps, lr=args.lr, batch=args.batch,
             autocast_on=args.bf16, tag=args.tag, force_cpu=args.cpu,
             cuda_frac=args.cuda_frac, d=args.d, layers=args.layers,
             heads=args.heads, kv=args.kv, ctx=args.ctx,
             modern_only=args.modern_only, extra=args.extra,
             sanskrit=args.sanskrit, ancestral_dir=args.ancestral_dir,
             modern_frac=args.modern_frac, stream_mb=args.stream_mb,
             init=args.init, eval_every=args.eval_every,
             patience=args.patience, min_delta=args.min_delta,
             gate=args.gate, max_hours=args.max_hours))
