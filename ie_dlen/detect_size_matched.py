"""detect_size_matched.py — same-size control for the AI-detection test.

The served compact model (d512 / 12 layers, 34.4M params) trained on HC3
human English plus a 19% ancestral replay is compared here with a control
of identical geometry and identical modern-byte budget but NO ancestral
replay. Both are scored on the same held-out rows and the same prompts,
so any difference is the linguistic recipe, not model size.

Metrics:
  * held-out modern CE (nats/byte) on the same 40 x 320 HC3 tail rows,
  * Fast-DetectGPT curvature and DetectGPT perturbation detection rates
    against a human calibration pool, scored by the refined from-scratch
    GRU surrogate (checkpoints/gru_r2.pt).

No f-strings. Run:
    PYTHONPATH=. python3 -m ie_dlen.detect_size_matched \
        --control ie_dlen/checkpoints/7-control.pt
"""

import argparse
import os

import torch

import ie_dlen.config as C
from ie_dlen.detect_chatgpt_compare import load_hc3_streams, rows_from_raw
from ie_dlen.detect_local_vs_cloud import _PROMPTS
from ie_dlen.detect_same_prompt import ascii_bytes, load_refined_gru
from ie_dlen.detect_selftest import (
    auroc, byte_marginal, d_scores, perturbation_delta)
from ie_dlen.modules.lm_v2 import ByteLLMV2
from ie_dlen.modules.lm_scorer import default_device
from ie_dlen.train_big700 import corpus_ce, load_streams
from ie_dlen.training.curvature_loss import FastDetectGPTCurvature

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_ANCESTRAL = os.path.join(_HERE, "checkpoints", "6-compact.pt")


def load_v2(path, geom, device):
    """Load a ByteLLMV2 checkpoint into the given geometry."""
    model = ByteLLMV2(d_model=geom["d"], n_layer=geom["layers"],
                      n_head=geom["heads"], n_kv=geom["kv"],
                      ctx=geom["ctx"])
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob \
        else blob
    model.load_state_dict(state)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    step = blob.get("step") if isinstance(blob, dict) else None
    best = blob.get("best_ce") if isinstance(blob, dict) else None
    return model, step, best


def gen_rows(model, prompts, seq_len, device, temperature, top_k):
    """Same-prompt continuations with the production decoder.

    top_k matters here: at raw T=1.0 the byte model drifts out of English
    into the ancestral languages, which would make the AI-detection
    comparison meaningless.
    """
    # One prompt at a time: padding short prompts with spaces reads as a
    # document boundary, and the model then starts a fresh passage in
    # whatever ancestral language it last saw (observed: Romanian).
    outs = []
    for pr in prompts:
        pb = ascii_bytes(pr) or b" "
        prefix = torch.tensor(list(pb[-(seq_len - 1):]), dtype=torch.long)
        with torch.no_grad():
            out = model.sample(seq_len, 1, temperature=temperature,
                               top_k=top_k, prefix=prefix.view(1, -1),
                               device=device)
        outs.append(out[0, -seq_len:])
    return torch.stack(outs)


def main(ancestral=_DEFAULT_ANCESTRAL, control=None, n_rows=24, seq_len=160,
         d=512, layers=12, heads=8, kv=4, ctx=512):
    device = default_device()
    geom = {"d": d, "layers": layers, "heads": heads, "kv": kv,
            "ctx": ctx}
    torch.manual_seed(C.SEED + 101)
    print("=" * 78)
    print("SAME-SIZE COMPARISON: ancestral replay vs modern-only control")
    print("=" * 78)
    print("geometry: d{} L{} h{} kv{} ctx{} on {}".format(
        d, layers, heads, kv, ctx, device))

    anc, anc_step, anc_best = load_v2(ancestral, geom, device)
    print("ancestral: {} (step {}, best_ce {})".format(
        ancestral, anc_step, anc_best))
    if not control:
        raise SystemExit("--control <checkpoint> is required")
    ctl, ctl_step, ctl_best = load_v2(control, geom, device)
    print("control:   {} (step {}, best_ce {})".format(
        control, ctl_step, ctl_best))

    # --- held-out CE on the same rows the trainer used ---------------------
    _train, test_rows = load_streams(modern_only=True)
    test_rows = test_rows.to(device)
    anc_ce = corpus_ce(anc, test_rows)
    ctl_ce = corpus_ce(ctl, test_rows)
    print("-" * 78)
    print("held-out modern CE: ancestral {:.4f} nats/B | control {:.4f} "
          "nats/B | ancestral {:+.1f} percent".format(
              anc_ce, ctl_ce, 100.0 * (anc_ce - ctl_ce) / ctl_ce))

    # --- identical prompts, both models -----------------------------------
    human_stream, _ = load_hc3_streams(need_human=400_000, need_chatgpt=0)
    human_train, human_test = rows_from_raw(
        human_stream, n_rows=40, seq_len=seq_len, train_frac=0.75)
    prompts = [p.split(": ", 1)[-1] for p in _PROMPTS[:n_rows]]

    arms = {}
    for name, model, temp in (
            ("ancestral T=1.0", anc, 1.0),
            ("ancestral T=0.7", anc, 0.7),
            ("control T=1.0", ctl, 1.0),
            ("control T=0.7", ctl, 0.7)):
        torch.manual_seed(C.SEED + 7)
        arms[name] = gen_rows(model, prompts, seq_len, device, temp,
                              top_k=12)

    # --- detector: refined GRU surrogate, human FPR10 calibration ---------
    gru = load_refined_gru(device, human_train)
    curv = FastDetectGPTCurvature(observer=gru)
    marg = byte_marginal(human_train)
    ds_h = d_scores(curv, human_test)
    delta_h = perturbation_delta(curv, human_test, marg)
    ds_ref = d_scores(curv, arms["control T=1.0"])
    orient = -1.0 if auroc(ds_ref, ds_h) >= 0.5 else 1.0
    s_h = [orient * v for v in ds_h]
    thr = torch.quantile(torch.tensor(s_h), 0.9).item()

    print("-" * 78)
    print("detector orientation: machine text scores d * {:g}".format(orient))
    for arm, machine in arms.items():
        ds_m = d_scores(curv, machine)
        s_m = [orient * v for v in ds_m]
        pct_fpr = 100.0 * sum(1 for s in s_m if s >= thr) / len(s_m)
        pool = sorted(s_h + s_m)
        med = pool[len(pool) // 2]
        pct_med = 100.0 * sum(1 for s in s_m if s >= med) / len(s_m)
        auc = auroc(ds_m, ds_h) if orient < 0 else 1.0 - auroc(ds_m, ds_h)
        delta_m = perturbation_delta(curv, machine, marg)
        auc_p = auroc(delta_m, delta_h) if orient < 0 else \
            1.0 - auroc(delta_m, delta_h)
        preview = "".join(chr(b) for b in machine[0, :70].tolist())
        print("  arm={:16s} mean d {:+8.4f}  AUROC {:.4f} | "
              "AI DETECTED: {:4.1f} percent @FPR10, {:4.1f} percent at "
              "median | perturb {:.4f}".format(
                  arm, sum(ds_m) / len(ds_m), auc, pct_fpr, pct_med, auc_p))
        print("     preview: {!r}".format(preview.replace("\n", " ")))

    print("-" * 78)
    print("Read: lower CE is better; lower AI-detected percent means the "
          "text is harder to classify as machine-written.")
    return {"ancestral_ce": anc_ce, "control_ce": ctl_ce}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ancestral", type=str, default=_DEFAULT_ANCESTRAL)
    ap.add_argument("--control", type=str, required=True)
    ap.add_argument("--n-rows", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=512)
    args = ap.parse_args()
    main(ancestral=args.ancestral, control=args.control,
         n_rows=args.n_rows, seq_len=args.seq_len, d=args.d,
         layers=args.layers, heads=args.heads, kv=args.kv, ctx=args.ctx)
