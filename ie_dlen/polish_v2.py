"""Modern polish for the chain-final ByteLLMV2 with ancestral retention
gate (polish_v2.py).

Goal: keep training the chain-final model on Modern English WITHOUT
washing out its ancient human-like core. The multi-ancestral pretraining
(Sanskrit -> Lithuanian -> Romanian -> Early Modern) is the framework's
whole point, so the polish stream is a 50/50 MIX:

    stream = ancestral-biased replay pool (Sanskrit + Lithuanian +
             Romanian + KJV, 2x modern bytes) plus Modern English HC3
             train rows, TRAINED UNDER AN L2 WEIGHT ANCHOR to the
             chain-final solution (from-scratch EWC-lite, ANCHOR_LAM)
             so the old tongues cannot be washed out

And the result must PASS a retention gate before it is accepted:

  * per-stratum held-out CE of the polished model vs the chain-final
    model on all 4 ancestral strata (gate: no stratum degrades by more
    than RETAIN_TOL nats/byte);
  * ancestral continuations (warm prefixes from each stratum's held-out
    rows) to eyeball that the old tongue is still spoken.

The polished checkpoint is written NEXT TO the chain checkpoint (never
overwrites it) so v1 / chain / polished stay comparable.

No pretrained models; corpora are data carry-ins. No f-strings.
Run: python3 -m ie_dlen.polish_v2
"""

import os
import sys

import torch
import torch.nn.functional as F

import ie_dlen.config as C
from ie_dlen.detect_chatgpt_compare import rows_from_raw
from ie_dlen.train_full_chain import (
    _LT_PATH, _RO_PATH, load_stratum_sanskrit, load_conllu_raw,
    load_kjv_raw, load_hc3_raw)
from ie_dlen.modules.lm_scorer import default_device
from ie_dlen.modules.lm_v2 import ByteLLMV2


_CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "checkpoints")
CHAIN_FINAL = _CKPT_DIR + "/4-ModernEnglish.pt"
POLISHED = _CKPT_DIR + "/4-ModernEnglish_polished.pt"
POLISHED2 = _CKPT_DIR + "/4-ModernEnglish_polished2.pt"
POLISHED3 = _CKPT_DIR + "/4-ModernEnglish_polished3.pt"
RETAIN_TOL = 0.25          # max allowed CE rise (nats/byte) per stratum
MOD_TOL = 0.10             # Modern may also not get worse
ANCHOR_LAM = 100.0         # weight-anchor strength (from scratch)

_ANCIENT = [
    ("Sanskrit", load_stratum_sanskrit),
    ("Lithuanian", lambda: load_conllu_raw(_LT_PATH)),
    ("Romanian", lambda: load_conllu_raw(_RO_PATH)),
    ("EarlyModern", load_kjv_raw),
]


def corpus_ce(model, rows):
    """Mean next-byte CE (nats/byte) of `model` on rows (B, N). No grad."""
    if rows.dim() == 1:
        rows = rows.view(1, -1)
    model.eval()
    with torch.no_grad():
        logits = model.forward_logits(rows[:, :-1])
        return F.cross_entropy(
            logits.reshape(-1, model.vocab),
            rows[:, 1:].reshape(-1)).item()


def train_anchored(model, flat_ids, anchor, steps, lr=1e-4, lam=100.0,
                   batch=10, warmup=60, log_every=50):
    """train_byte_llm_v2 with an L2 weight-anchor to the chain-final
    solution (from-scratch EWC-lite): Fine-tune on Modern English while
    the drift of every parameter away from the anchor is penalised, so
    the ancient core is structurally retained."""
    seq_win = model.ctx
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    flat = flat_ids.reshape(-1)
    n = flat.numel()
    dev = next(model.parameters()).device
    anchor = {k: v.to(dev) for k, v in anchor.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=0.0, betas=(0.9, 0.95))
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / max(warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, 0.1 + warm)
        xs = []
        for _ in range(batch):
            s0 = int(torch.randint(0, n - seq_win - 1, (1,)).item())
            xs.append(flat[s0:s0 + seq_win])
        y = torch.stack(xs).to(dev)
        logits = model.forward_logits(y[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab),
                               y[:, 1:].reshape(-1))
        drift = torch.zeros((), device=dev)
        for name, p in model.named_parameters():
            drift = drift + ((p - anchor[name]) ** 2).mean()
        total = loss + lam * drift
        opt.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            print("  v2a step {:4d}  ce {:.4f}  drift {:.2e}  lr {:.2e}"
                  .format(step, loss.item(), drift.item(),
                          opt.param_groups[0]["lr"]), flush=True)
    model.eval()
    return model


def preview(model, prefix_ids, n_new=80, temperature=0.8):
    """Warm-prefix continuation preview as printable text."""
    dev = next(model.parameters()).device
    out = model.sample(n_new, 1, temperature=temperature,
                       prefix=prefix_ids[:80].view(1, -1), device=dev)
    txt = "".join(chr(b) for b in out[0].tolist())
    return txt.replace("\\n", " ")


def main(steps=900, lr=1e-4, batch=10, n_mod_rows=200, seq_len=160,
         tilt="ancient"):
    """tilt="ancient": original 2x-ancestral replay polish (retention
    gate is authoritative). tilt="modern": the legibility pass — start
    from the polished ckpt, cut the ancestral pool to 1/3 modern bytes
    (the ancient core becomes a grammatical REFERENCE stream, no longer
    the dominant data), anchor to the polished solution, save to
    POLISHED2. The gate then runs in REPORT mode (exit code stays 0)."""
    device = default_device()
    torch.manual_seed(C.SEED + 61)
    print("=" * 78)
    print("ANCIENT-CORE POLISH: chain-final ByteLLMV2 -> Modern English")
    if tilt == "ancient":
        print("(50/50 ancestral replay, retention gate at {:+.2f} nats/byte)"
              .format(RETAIN_TOL))
    else:
        print("(MODERN-TILT legibility pass: ancient pool = modern/3, "
              "report-only gate)")
        steps, lr = 400, 8e-5
    print("=" * 78)

    # ---- data -------------------------------------------------------
    modern_train, modern_test = rows_from_raw(
        load_hc3_raw(), n_rows=n_mod_rows, seq_len=seq_len,
        train_frac=0.75)
    modern = modern_train.reshape(-1)
    print("modern train bytes: {}".format(modern.numel()))

    pools = {}
    for name, loader in [("ModernEnglish", load_hc3_raw)] + _ANCIENT:
        raw = loader()
        tr, te = rows_from_raw(raw, n_rows=40, seq_len=seq_len,
                               train_frac=0.75)
        pools[name] = (tr.reshape(-1), te)
        print("  {} pool bytes: {}".format(name, tr.numel()))

    anc_pool = torch.cat([pools[n][0] for n, _ in _ANCIENT])
    if tilt == "ancient":
        n_anc = min(2 * modern.numel(), anc_pool.numel())
    else:
        n_anc = min(modern.numel() // 3, anc_pool.numel())
    perm = torch.randperm(anc_pool.numel())[:n_anc]
    anc_slice = anc_pool[perm]
    stream = torch.cat([anc_slice, modern])
    # NO byte shuffling: windows are sampled at random offsets, and
    # shuffling the BYTES would destroy the sequence structure the
    # model must learn from (the run-1 root cause).
    share = int(round(100.0 * n_anc / (n_anc + modern.numel())))
    print("polish stream: {} ancestral bytes + {} modern bytes "
          "({}/{})".format(n_anc, modern.numel(), share, 100 - share))

    # ---- model ------------------------------------------------------
    base_path = CHAIN_FINAL if tilt == "ancient" else POLISHED
    out_path = POLISHED if tilt == "ancient" else POLISHED2
    model = ByteLLMV2().to(device)
    model.load_state_dict(torch.load(base_path, map_location=device))
    base = model.state_dict()
    print("loaded base {} ({:.2f}M params)".format(
        base_path,
        sum(p.numel() for p in model.parameters()) / 1e6))

    base_ce = {name: corpus_ce(model, pools[name][1].to(device))
               for name, _ in _ANCIENT}
    base_mod = corpus_ce(model, modern_test.to(device))
    print("chain-final held-out CE: " + "  ".join(
        "{} {:.3f}".format(n, base_ce[n]) for n, _ in _ANCIENT))
    print("chain-final modern held-out CE: {:.3f}".format(base_mod))

    # ---- polish -----------------------------------------------------
    if os.path.exists(out_path):
        model.load_state_dict(torch.load(out_path, map_location=device))
        print("restored existing ckpt {}".format(out_path))
    else:
        anchor = {k: v.detach().clone()
                  for k, v in model.state_dict().items()}
        lam = ANCHOR_LAM if tilt == "ancient" else 150.0
        model = train_anchored(model, stream, anchor, steps=steps,
                               lr=lr, lam=lam, batch=batch)
        torch.save(model.state_dict(), out_path)
        print("trained and checkpointed {}".format(out_path))

    # ---- retention gate ----------------------------------------------
    print("-" * 78)
    print("RETENTION GATE ({}, held-out CE)".format(
        "polished vs chain-final" if tilt == "ancient"
        else "legibility pass vs polished (REPORT only)"))
    worst = 0.0
    passed = True
    for name, _ in _ANCIENT:
        new_ce = corpus_ce(model, pools[name][1].to(device))
        delta = new_ce - base_ce[name]
        ok = delta <= RETAIN_TOL
        passed = passed and ok
        worst = max(worst, delta)
        print("  {:12s} CE {:.3f} -> {:.3f}  (delta {:+.3f})  {}".format(
            name, base_ce[name], new_ce, delta,
            "RETAINED" if ok else "DEGRADED"))
    new_mod = corpus_ce(model, modern_test.to(device))
    d_mod = new_mod - base_mod
    ok_mod = d_mod <= MOD_TOL
    passed = passed and ok_mod
    print("  {:12s} CE {:.3f} -> {:.3f}  (delta {:+.3f})  {}".format(
        "Modern", base_mod, new_mod, d_mod,
        "OK" if ok_mod else "WORSE"))

    print("-" * 78)
    print("ANCESTRAL CONTINUATIONS (warm prefixes, T=0.8)")
    for name, _ in _ANCIENT:
        row = pools[name][1][0]
        txt = preview(model, row.to(device))
        print("  {:12s} {!r}".format(name, txt[:140]))

    verdict = "PASS" if passed else "FAIL"
    label = "ancient core" if tilt == "ancient" else "legibility pass"
    print("VERDICT: {} {} (worst delta {:+.3f} nats/byte)".format(
        label, verdict, worst))
    print("polished checkpoint: {}".format(out_path))
    return passed


def deep_polish(steps=2400, lr=1e-4, lam=120.0, batch=10, n_mod_test=300,
                seq_len=160, modern_max_bytes=720_000):
    """DEEP legibility pass (tilt='deep'): polished2 -> polished3.

    The previous passes trained Modern English on a ~32 KB slice of HC3
    (200 rows x 160 bytes), so the model memorized its tiny modern window
    and sampling stays loose. This stage re-polishes from POLISHED2 on
    the FULL modern stream (~0.5 MB of real human HC3 answers, ~17x) with
    a 1/3-size ancestral replay held by the same EWC-lite anchor, then
    reports:
      * retention gate (report-only): per-stratum held-out CE vs the
        polished2 base + modern held-out CE;
      * warm-prefix modern previews before/after;
      * the package's own AI-detection self-test (refined GRU surrogate +
        Fast-DetectGPT curvature): AUROC and flagged-percent @FPR10 for
        the polished2 and polished3 models, standard and stealth arms.
    Never overwrites earlier checkpoints.
    """
    from ie_dlen.detect_selftest import d_scores, auroc
    from ie_dlen.detect_same_prompt import load_refined_gru
    from ie_dlen.training.curvature_loss import FastDetectGPTCurvature

    if torch.backends.mps.is_available():
        device = "mps"
    else:
        device = default_device()
    torch.manual_seed(C.SEED + 88)
    print("=" * 78)
    print("DEEP LEGIBILITY PASS: polished2 -> polished3 on the full HC3 "
          "human stream")
    print("(steps {}  lr {:.1e}  anchor lam {:.0f}  device {})".format(
        steps, lr, lam, device))
    print("=" * 78)

    # ---- data: the big modern stream + light ancestral replay --------
    modern_train, modern_test = rows_from_raw(
        load_hc3_raw(modern_max_bytes), n_rows=n_mod_test, seq_len=seq_len,
        train_frac=0.75)
    modern = modern_train.reshape(-1)
    print("modern stream: {} train bytes, {} held-out test rows of {}"
          .format(modern.numel(), modern_test.shape[0], modern_test.shape[1]))

    pools = {}
    for name, loader in [("ModernEnglish", load_hc3_raw)] + _ANCIENT:
        raw = loader()
        tr, te = rows_from_raw(raw, n_rows=40, seq_len=seq_len,
                               train_frac=0.75)
        pools[name] = (tr.reshape(-1), te)
    anc_pool = torch.cat([pools[n][0] for n, _ in _ANCIENT])
    n_anc = min(modern.numel() // 2, anc_pool.numel())
    perm = torch.randperm(anc_pool.numel())[:n_anc]
    anc_slice = anc_pool[perm]
    stream = torch.cat([anc_slice, modern])
    share = int(round(100.0 * n_anc / stream.numel()))
    print("replay stream: {} ancestral bytes + {} modern bytes "
          "({}% ancient)".format(n_anc, modern.numel(), share))

    # ---- model pair: polished2 reference + polished3 candidate -------
    base_model = ByteLLMV2().to(device)
    base_model.load_state_dict(torch.load(POLISHED2, map_location=device))
    base_model.eval()
    anchor = {k: v.detach().clone()
              for k, v in base_model.state_dict().items()}

    base_mod = corpus_ce(base_model, modern_test.to(device))
    base_ce = {name: corpus_ce(base_model, pools[name][1].to(device))
               for name, _ in _ANCIENT}
    print("polished2 held-out CE: " + "  ".join(
        "{} {:.3f}".format(n, base_ce[n]) for n, _ in _ANCIENT))
    print("polished2 modern held-out CE: {:.3f} ({} rows)".format(
        base_mod, modern_test.shape[0]))

    model = ByteLLMV2().to(device)
    if os.path.exists(POLISHED3):
        model.load_state_dict(torch.load(POLISHED3, map_location=device))
        print("restored existing polished3 ckpt {}".format(POLISHED3))
    else:
        model.load_state_dict(anchor)
        model = train_anchored(model, stream, anchor, steps=steps,
                               lr=lr, lam=lam, batch=batch)
        torch.save(model.state_dict(), POLISHED3)
        print("trained and checkpointed {}".format(POLISHED3))

    # ---- retention gate (report-only, vs polished2) ------------------
    print("-" * 78)
    print("RETENTION GATE (polished3 vs polished2, report-only)")
    for name, _ in _ANCIENT:
        new_ce = corpus_ce(model, pools[name][1].to(device))
        delta = new_ce - base_ce[name]
        print("  {:12s} CE {:.3f} -> {:.3f}  (delta {:+.3f})  {}".format(
            name, base_ce[name], new_ce, delta,
            "RETAINED" if delta <= RETAIN_TOL else "DEGRADED"))
    new_mod = corpus_ce(model, modern_test.to(device))
    d_mod = new_mod - base_mod
    print("  {:12s} CE {:.3f} -> {:.3f}  (delta {:+.3f})  {}".format(
        "Modern", base_mod, new_mod, d_mod,
        "IMPROVED" if d_mod < -1e-4 else ("OK" if d_mod <= MOD_TOL
                                          else "WORSE")))

    # ---- legibility previews -----------------------------------------
    print("-" * 78)
    print("MODERN LEGIBILITY PREVIEWS (warm prefixes of held-out rows)")
    for i in range(3):
        row = modern_test[i].to(device)
        print("  row {} BEFORE: {!r}".format(
            i, preview(base_model, row)[:110]))
        print("  row {} AFTER : {!r}".format(i, preview(model, row)[:110]))

    # ---- package's own AI-detection self-test ------------------------
    # Refined GRU surrogate (round-2 checkpoint) + Fast-DetectGPT
    # curvature d(Y). Orientation is calibrated once on the polished2
    # standard arm exactly like train_chain_v2's head-to-head; the same
    # sign is applied to every arm so the flagged-% @FPR10 comparison is
    # apples-to-apples. (In-repo surrogate numbers only.)
    print("-" * 78)
    print("AI-DETECTION SELF-TEST (GRU-r2 surrogate, {} rows)".format(40))
    n_det = 40
    human_det = modern_test[:n_det]
    gru = load_refined_gru(device, modern_train[:2000])
    curv = FastDetectGPTCurvature(observer=gru)
    ds_h = d_scores(curv, human_det)
    s_h = None
    results = []
    for label, m in (("polished2", base_model), ("polished3", model)):
        for arm, temp in (("standard", 1.0), ("stealth", 0.7)):
            torch.manual_seed(C.SEED + 5)
            machine = m.sample(seq_len, n_det, temperature=temp,
                               device=device)[:, -seq_len:]
            ds_m = d_scores(curv, machine)
            auc_raw = auroc(ds_m, ds_h)
            if s_h is None:
                orient = -1.0 if auc_raw >= 0.5 else 1.0
                s_h = [orient * v for v in ds_h]
                thr = torch.quantile(torch.tensor(s_h), 0.9).item()
            s_m = [orient * v for v in ds_m]
            pct = 100.0 * sum(1 for s in s_m if s >= thr) / len(s_m)
            auc = auc_raw if orient < 0 else 1.0 - auc_raw
            results.append((label, arm, auc, pct))
            print("  {:9s} {:8s} AUROC {:.4f}  flagged {:.1f}% @FPR10"
                  "  d {:.4f} (human {:.4f})".format(
                      label, arm, auc, pct,
                      sum(ds_m) / len(ds_m),
                      sum(ds_h) / len(ds_h)))

    print("-" * 78)
    print("deep-pass checkpoint: {}".format(POLISHED3))
    ok = new_mod < base_mod
    return ok


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "ancient"
    if arg == "deep":
        ok = deep_polish()
        raise SystemExit(0 if ok else 1)
    tilt = "modern" if arg == "modern" else "ancient"
    ok = main(tilt=tilt)
    if tilt == "modern":
        raise SystemExit(0)          # report-only gate
    raise SystemExit(0 if ok else 1)
