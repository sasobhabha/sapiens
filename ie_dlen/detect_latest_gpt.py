"""Latest-GPT detection comparison (detect_latest_gpt.py).

Question answered: how much AI text is detected when the machine arm is
text from the LATEST major GPT models (GPT-4o writing benchmark text),
compared with ChatGPT-3.5-era text (HC3) and ie_dlen's own chain-final
LLM — using REFINED from-scratch surrogates (GPU-long-trained).

Data (all real, carry-in only, no model weights):
  * Human English: HC3 human answers (held-out tail, same as the chain run
    so results are directly comparable with detect_chatgpt_compare).
  * ChatGPT-3.5 arm: HC3 chatgpt answer rows.
  * Latest-GPT arm: GPT-4o story rows from
    Gryphe/ChatGPT-4o-Writing-Prompts (chatgpt4o-writing-prompts-raw.jsonl,
    field "story" — genuine gpt-4o-latest English generation).
  * ie_dlen chain-final arm: samples from the full-chain LLM
    (train_full_chain.py, Modern English endpoint).

Refinement: the surrogates are trained far longer than in the earlier
runs because Orin GPU time is cheap now — ByteLLM-Small 2000 steps and
GRU 3000 steps on the same human train slice — and the script detects
whether one extra refinement round lifts AUROC (the keep-refining loop).

No f-strings. Run: python3 -m ie_dlen.detect_latest_gpt
"""

import os

import torch

import ie_dlen.config as C
from ie_dlen.detect_selftest import (
    train_from_scratch, train_gru, d_scores, auroc, threshold_accuracy,
    perturbation_delta, byte_marginal)
from ie_dlen.detect_chatgpt_compare import (
    load_hc3_streams, chatgpt_rows, rows_from_raw)
from ie_dlen.modules.lm_scorer import ByteLLM
from ie_dlen.training.curvature_loss import FastDetectGPTCurvature


_GPT4O_PATH = "/tmp/gpt4o_raw.jsonl"
_REFINED_DIR = "/tmp/ie_dlen_refined/"
_CHAIN_FINAL = "/tmp/ie_dlen_chain/4-ModernEnglish.pt"


# ---------------------------------------------------------------------------
# Latest-GPT corpus
# ---------------------------------------------------------------------------

def load_gpt4o_stream(max_bytes=120_000):
    """Concatenated gpt-4o 'story' text (English, latest-era GPT)."""
    import json
    chunks, have = [], 0
    with open(_GPT4O_PATH, "rb") as fh:
        for line in fh:
            row = json.loads(line)
            story = row.get("story", "")
            if story:
                chunks.append(story)
                have += len(story)
            if have >= max_bytes:
                break
    text = " ".join(" ".join(chunks).split())
    return text.encode("ascii", errors="ignore")


def rows_from_stream(raw, n_rows, seq_len):
    rows = []
    for i in range(0, len(raw) - seq_len + 1, seq_len):
        rows.append(torch.tensor(list(raw[i:i + seq_len]),
                                 dtype=torch.long))
        if len(rows) == n_rows:
            break
    if len(rows) < n_rows:
        raise RuntimeError(
            "stream too small for {} rows of {}".format(n_rows, seq_len))
    return torch.stack(rows)


# ---------------------------------------------------------------------------
# Detection-rate metrics (the "how much is detected" question)
# ---------------------------------------------------------------------------

def tpr_at_fpr(human_scores, machine_scores, fpr_target=0.10):
    """Threshold on the FPR quantile of human scores; TPR of machine rows."""
    h = torch.tensor(human_scores, dtype=torch.float)
    m = torch.tensor(machine_scores, dtype=torch.float)
    thr = torch.quantile(h, 1.0 - fpr_target)
    tpr = (m >= thr).float().mean().item()
    return tpr, thr.item()


def detection_rate(machine_scores, human_scores):
    """Share of machine rows classified machine by the pooled median rule."""
    all_scores = torch.tensor(human_scores + machine_scores,
                              dtype=torch.float)
    thr = all_scores.median()
    mask = torch.tensor(machine_scores, dtype=torch.float)
    frac = (mask >= thr).float().mean().item()
    labels = torch.tensor([0] * len(human_scores) + [1] * len(machine_scores))
    pred = (all_scores >= thr).long()
    return frac, (pred == labels).float().mean().item()


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def main(n_rows=40, seq_len=160, steps_small=2000, steps_gru=3000,
         temp_stealth=0.7, refine_rounds=2):
    os.makedirs(_REFINED_DIR, exist_ok=True)
    torch.manual_seed(C.SEED + 17)
    from ie_dlen.modules.lm_scorer import default_device
    device = default_device()
    print("=" * 78)
    print("LATEST-GPT DETECTION TEST (refined surrogates, device={})"
          .format(str(device)))
    print("=" * 78)

    human_stream, chatgpt_stream = load_hc3_streams(
        need_human=400_000, need_chatgpt=20_000)
    gpt4o_stream = load_gpt4o_stream()
    print("corpora: HC3 human {} bytes | HC3 ChatGPT {} bytes | "
          "GPT-4o latest {} bytes".format(
              len(human_stream), len(chatgpt_stream), len(gpt4o_stream)))

    human_train, human_test = rows_from_raw(
        human_stream, n_rows=n_rows, seq_len=seq_len, train_frac=0.75)
    cg = chatgpt_rows(chatgpt_stream, n_rows=n_rows, seq_len=seq_len)
    g4 = rows_from_stream(gpt4o_stream, n_rows=n_rows, seq_len=seq_len)

    # chain-final ie_dlen model
    ours = ByteLLM().to(device)
    if os.path.exists(_CHAIN_FINAL):
        ours.load_state_dict(
            torch.load(_CHAIN_FINAL, map_location=device))
        print("chain-final ie_dlen model restored from {}".format(
            _CHAIN_FINAL))
    else:
        raise RuntimeError(
            "chain-final checkpoint missing; run train_full_chain first")

    # ------------------------------------------------------------------
    # refined surrogates (the keep-refining loop rounds)
    # ------------------------------------------------------------------
    marg = byte_marginal(human_train)
    results = []
    for rnd in range(refine_rounds):
        round_steps_small = steps_small * (rnd + 1)
        round_steps_gru = steps_gru * (rnd + 1)
        print("-" * 78)
        print("REFINE ROUND {} (ByteLLM-Small {} steps, GRU {} steps)"
              .format(rnd + 1, round_steps_small, round_steps_gru))
        torch.manual_seed(C.SEED + 43)
        small = ByteLLM(d_model=128, n_layer=4, n_head=4).to(device)
        small_ckpt = _REFINED_DIR + "small_r{}.pt".format(rnd + 1)
        if os.path.exists(small_ckpt):
            small.load_state_dict(
                torch.load(small_ckpt, map_location=device))
        else:
            small = train_from_scratch(small, human_train,
                                       round_steps_small, small_ckpt)
        gru = train_gru(human_train, round_steps_gru,
                        _REFINED_DIR + "gru_r{}.pt".format(rnd + 1))

        for scorer_name, scorer in (("ByteLLM-Small", small),
                                    ("GRU-Observer", gru)):
            curv_scorer = FastDetectGPTCurvature(observer=scorer)
            ds_h = d_scores(curv_scorer, human_test)
            delta_h = perturbation_delta(curv_scorer, human_test, marg)
            d_h = sum(ds_h) / len(ds_h)
            for arm, machine in (("ie_dlen-chain", None),
                                 ("ie_dlen-stealth", temp_stealth),
                                 ("ChatGPT-3.5(HC3)", None),
                                 ("GPT-4o-latest", None)):
                if arm == "ie_dlen-chain":
                    torch.manual_seed(C.SEED + 5)
                    machine = ours.sample(seq_len, n_rows,
                                           temperature=1.0)
                elif arm == "ie_dlen-stealth":
                    torch.manual_seed(C.SEED + 6)
                    machine = ours.sample(seq_len, n_rows,
                                           temperature=temp_stealth)
                elif arm == "ChatGPT-3.5(HC3)":
                    machine = cg
                else:
                    machine = g4
                machine = machine[:, -seq_len:]
                ds_m = d_scores(curv_scorer, machine)
                d_m = sum(ds_m) / len(ds_m)
                auc = auroc(ds_m, ds_h)
                tpr, thr = tpr_at_fpr(ds_h, ds_m)
                rate, acc = detection_rate(ds_h, ds_m)
                delta_m = perturbation_delta(curv_scorer, machine, marg)
                auc_p = auroc(delta_m, delta_h)
                results.append({
                    "round": rnd + 1, "scorer": scorer_name, "arm": arm,
                    "d_machine": d_m, "d_human": d_h, "auroc": auc,
                    "tpr@fpr10": tpr, "rate": rate, "midacc": acc,
                    "pert": auc_p,
                })
                print("  {:13s} arm={:16s} AUROC {:.4f}  TPR@FPR10 {:.2f}  "
                      "detect-rate {:.2f}  mid-acc {:.4f}  perturb {:.4f}"
                      .format(scorer_name, arm, auc, tpr, rate, acc,
                              auc_p))

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------
    final = {}
    for r in results:
        if r["round"] != refine_rounds:
            continue
        final[(r["scorer"], r["arm"])] = r
    print("=" * 78)
    print("FINAL TABLE (refined round {})".format(refine_rounds))
    print("{:16s} {:22s} {:>7s} {:>8s} {:>7s} {:>7s}".format(
        "scorer", "arm", "AUROC", "TPR@FPR10", "rate", "pert"))
    for (sname, arm), r in sorted(final.items()):
        print("{:16s} {:22s} {:7.4f} {:8.2f} {:7.2f} {:7.4f}".format(
            sname, arm, r["auroc"], r["tpr@fpr10"], r["rate"],
            r["pert"]))
    best = max((r["auroc"], r["arm"], r["scorer"]) for r in results)
    chatgpt_best = max(r["auroc"] for r in results
                       if "ChatGPT" in r["arm"])
    gpt4o_best = max(r["auroc"] for r in results
                     if "GPT-4o" in r["arm"])
    ours_best = max(r["auroc"] for r in results
                    if r["arm"].startswith("ie_dlen"))
    print("-" * 78)
    print("SUMMARY: best AUROC overall {:.4f} ({}, {})".format(
        best[0], best[1], best[2]))
    print("  ChatGPT-3.5 text: detected up to {:.2f} of the time"
          .format(chatgpt_best))
    print("  GPT-4o latest text: detected up to {:.2f} of the time"
          .format(gpt4o_best))
    print("  ie_dlen chain text: detected up to {:.2f} of the time"
          .format(ours_best))
    print("  (detect-rate = share of machine rows above the pooled median)")
    return results


if __name__ == "__main__":
    main()
