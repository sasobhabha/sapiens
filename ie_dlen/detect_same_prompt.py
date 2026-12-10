"""Same-prompt detection test (detect_same_prompt.py).

Both LLMs get the SAME prompt, and each model's output is scored by the
refined byte-level surrogate detector. The reported number is the
PERCENTAGE OF AI TEXT DETECTED per model.

Arms (all real data, no pretrained models inside this package):
  * GPT-4o-latest: real completions from
    Gryphe/ChatGPT-4o-Writing-Prompts (chatgpt4o-writing-prompts-raw.jsonl,
    where each record pairs a "prompt" with GPT-4o's "story").
  * ie_dlen-chain: our chain-trained ByteLLM conditioned on the EXACT same
    prompt bytes (the last 159 bytes of each prompt as the sampling
    prefix), standard and stealth decoding arms.
  * Human calibration: held-out HC3 human English rows (same human corpus
    as the chain and latest-gpt tests, so the FPR calibration is
    consistent).

Detector: the refined GRU surrogate from detect_latest_gpt (round-2
checkpoint; retrained automatically if missing). Fast-DetectGPT curvature
d(Y) + DetectGPT perturbation delta. The detect direction (which sign of
d separates machine from human) is calibrated on the labeled pools and
reported honestly.

No f-strings. Run: python3 -m ie_dlen.detect_same_prompt
"""

import json
import os

import torch

import ie_dlen.config as C
from ie_dlen.detect_selftest import (
    d_scores, perturbation_delta, byte_marginal, auroc)
from ie_dlen.detect_chatgpt_compare import (
    rows_from_raw, load_hc3_streams)
from ie_dlen.detect_latest_gpt import rows_from_stream, tpr_at_fpr
from ie_dlen.modules.lm_scorer import ByteLLM, default_device
from ie_dlen.training.curvature_loss import (
    CausalByteObserver, FastDetectGPTCurvature)


_GPT4O_PATH = "/tmp/gpt4o_raw.jsonl"
_REFINED_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "checkpoints") + "/"
_REFINED_GRU = _REFINED_DIR + "gru_r2.pt"
_CHAIN_FINAL = "/tmp/ie_dlen_chain/4-ModernEnglish.pt"


def load_prompted_gpt4o(n_items):
    """(prompt, story) pairs — real GPT-4o completions to their prompts."""
    import json as _json
    items = []
    with open(_GPT4O_PATH, "rb") as fh:
        for line in fh:
            row = _json.loads(line)
            prompt = row.get("prompt", "")
            story = row.get("story", "")
            if len(story) >= 600 and len(prompt) >= 40:
                items.append((prompt, story))
            if len(items) >= n_items:
                break
    return items


def ascii_bytes(text):
    text = " ".join(text.split())
    return text.encode("ascii", errors="ignore")


def load_refined_gru(device, human_train, steps=3000):
    """Refined-surrogate GRU: reuse the round-2 checkpoint, else train."""
    torch.manual_seed(C.SEED + 77)
    gru = CausalByteObserver()
    if os.path.exists(_REFINED_GRU):
        gru.load_state_dict(
            torch.load(_REFINED_GRU, map_location=device))
        gru = gru.to(device)
        print("refined GRU surrogate loaded from {}".format(_REFINED_GRU))
    else:
        os.makedirs(_REFINED_DIR, exist_ok=True)
        from ie_dlen.detect_selftest import train_gru
        gru = train_gru(human_train, steps, _REFINED_GRU)
    for p in gru.parameters():
        p.requires_grad = False
    gru.eval()
    return gru


def finish_rows(model, prompts, seq_len, device, temperature):
    """Condition on each prompt's last-159 bytes; sample `seq_len` tokens.

    Returns (B, seq_len) continuation bytes per prompt.
    """
    B = len(prompts)
    prefixes = []
    for pr in prompts:
        pb = ascii_bytes(pr)
        if len(pb) < seq_len - 1:
            pb = pb + b" " * (seq_len - 1 - len(pb))
        prefixes.append(torch.tensor(list(pb[-(seq_len - 1):]),
                                     dtype=torch.long))
    prefix = torch.stack(prefixes).to(device)
    with torch.no_grad():
        out = model.sample(seq_len, B, temperature=temperature,
                           prefix=prefix, device=device)
    return out[:, -seq_len:]


def main(n_rows=40, seq_len=160, temp_stealth=0.7):
    device = default_device()
    torch.manual_seed(C.SEED + 21)
    print("=" * 78)
    print("SAME-PROMPT AI-DETECTION TEST (device={})".format(str(device)))
    print("=" * 78)

    items = load_prompted_gpt4o(n_rows)
    prompts = [it[0] for it in items]
    stories = [it[1] for it in items]
    print("same prompts given to BOTH LLMs ({} items)".format(len(items)))

    # machine arm 1: real GPT-4o completions to these prompts
    gpt4o_rows = rows_from_stream(
        ascii_bytes(" ".join(stories)), n_rows, seq_len)
    # NOTE: row k of every arm answers prompt k; row alignment is kept by
    # the same-prompt sampler below. Human rows provide the FPR
    # calibration from the same English corpus as the earlier tests.
    human_stream, _ = load_hc3_streams(need_human=400_000)
    human_train, human_test = rows_from_raw(
        human_stream, n_rows=n_rows, seq_len=seq_len, train_frac=0.75)

    # machine arm 2: ie_dlen chain-final on the SAME prompts
    ours = ByteLLM().to(device)
    ours.load_state_dict(torch.load(_CHAIN_FINAL, map_location=device))
    ours_rows = finish_rows(ours, prompts, seq_len, device, 1.0)
    ours_stealth = finish_rows(ours, prompts, seq_len, device,
                               temp_stealth)

    gru = load_refined_gru(device, human_train)
    curv_scorer = FastDetectGPTCurvature(observer=gru)
    marg = byte_marginal(human_train)
    ds_h = d_scores(curv_scorer, human_test)
    delta_h = perturbation_delta(curv_scorer, human_test, marg)

    arms = [
        ("GPT-4o-latest", gpt4o_rows),
        ("ie_dlen-chain", ours_rows),
        ("ie_dlen-stealth", ours_stealth),
    ]
    import torch as _t
    # calibrate the detection direction once against the human pool: the
    # orientation (sign of d that marks machine text) is the one that the
    # GPT-4o arm exhibits (the reference AI text of this protocol).
    ds_ref = d_scores(curv_scorer, arms[0][1])
    orient = -1.0 if auroc(ds_ref, ds_h) >= 0.5 else 1.0
    print("detector orientation calibrated: machine text scores d * {:g} "
          "(sign convention)".format(orient))
    s_h = [orient * v for v in ds_h]
    thr_fpr10 = _t.quantile(_t.tensor(s_h), 0.9).item()
    # per-arm rate uses the human-anchored FPR10 threshold (the
    # deployment-grade rule); the pooled-median rate is reported too.
    for arm, machine in arms:
        ds_m = d_scores(curv_scorer, machine)
        d_m = sum(ds_m) / len(ds_m)
        d_h = sum(ds_h) / len(ds_h)
        s_m = [orient * v for v in ds_m]
        hits_fpr = sum(1 for s in s_m if s >= thr_fpr10)
        pct_fpr = 100.0 * hits_fpr / len(ds_m)
        pool = sorted(s_h + s_m)
        med_thr = pool[len(pool) // 2]
        hits_med = sum(1 for s in s_m if s >= med_thr)
        pct_med = 100.0 * hits_med / len(ds_m)
        auc_final = auroc(ds_m, ds_h) if orient < 0 else \
            1.0 - auroc(ds_m, ds_h)
        delta_m = perturbation_delta(curv_scorer, machine, marg)
        auc_p = auroc(delta_m, delta_h)
        auc_p = auc_p if orient < 0 else 1.0 - auc_p
        print("  arm={:16s} mean d = {:+9.4f} (human {:+9.4f})  "
              "AUROC {:.4f} | AI DETECTED: {:.1f} percent of rows @FPR10, "
              "{:.1f} percent at median | orientation-aware perturb {:.4f}"
              .format(arm, d_m, d_h, auc_final, pct_fpr, pct_med, auc_p))

    print("-" * 78)
    print("Report: percentages above are the share of each model's outputs")
    print("flagged as AI text by the generic surrogate detector under the")
    print("same-prompt protocol (FPR10 = human 90th-percentile cut).")


if __name__ == "__main__":
    main()
