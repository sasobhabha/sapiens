"""Full diachronic chain training for ByteLLMV2 (train_chain_v2.py).

Same real-corpus curriculum as train_full_chain:

    Stratum 0  Sanskrit        Heritage corpus
    Stratum 1  Lithuanian      UD_ALKSNIS
    Stratum 2  Romanian        UD_RRT
    Stratum 3  Early Modern    KJV Bible
    Stratum 4  Modern English  HC3 human answers

Differences from the v1 chain:
  * the improved architecture (lm_v2.ByteLLMV2: RoPE / RMSNorm / SwiGLU /
    GQA / QK-norm / tied unigram head / ctx 320);
  * REPLAY: every later stage also re-sees a capped slice of all earlier
    strata (stops the v1 pattern of forgetting earlier languages when the
    final stratum dominates the last checkpoints);
  * per-stage GRU-surrogate detection check exactly like v1;
  * final head-to-head: v1 chain-final vs v2 chain-final, prompt-
    conditioned continuations scored by the REFINED GRU surrogate
    (the deployment-grade detector from detect_latest_gpt round 2).

Python v2 cannot seed from the Sanskrit p0 checkpoint (that state dict
is the v1 ByteLLM), so stage 0 trains from scratch here.

No pretrained models; corpora are data carry-ins. No f-strings.
Run: python3 -m ie_dlen.train_chain_v2
"""

import os

import torch

import ie_dlen.config as C
from ie_dlen.detect_selftest import (
    train_gru, d_scores, auroc, perturbation_delta, byte_marginal)
from ie_dlen.detect_chatgpt_compare import rows_from_raw
from ie_dlen.train_full_chain import (
    _LT_PATH, _RO_PATH, load_stratum_sanskrit, load_conllu_raw,
    load_kjv_raw, load_hc3_raw, eval_stage)
from ie_dlen.modules.lm_scorer import ByteLLM, default_device
from ie_dlen.modules.lm_v2 import ByteLLMV2, train_byte_llm_v2
from ie_dlen.training.curvature_loss import FastDetectGPTCurvature
from ie_dlen.detect_same_prompt import (
    finish_rows, load_refined_gru)
from ie_dlen.detect_local_vs_cloud import _PROMPTS


CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "checkpoints")
V2_DIR = CKPT_DIR + "/"
V1_FINAL = "/tmp/ie_dlen_chain/4-ModernEnglish.pt"


def train_from_scratch_v2(model, flat_ids, steps, ckpt, lr=4e-4, batch=10):
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        print("  restored v2 checkpoint {}".format(ckpt))
        return model.to(next(model.parameters()).device)
    model = train_byte_llm_v2(model, flat_ids.reshape(-1), steps=steps,
                              lr=lr, batch=batch)
    torch.save(model.state_dict(), ckpt)
    print("  trained and checkpointed {}".format(ckpt))
    return model


def main(steps_first=800, steps_rest=460, seq_len=160, n_rows=40,
         temp_stealth=0.7, n_prompts=16):
    os.makedirs(V2_DIR, exist_ok=True)
    device = default_device()
    torch.manual_seed(C.SEED)
    print("=" * 78)
    print("IE-DLEN FULL CHAIN V2: ByteLLMV2 architecture")
    print("=" * 78)

    strata = [
        ("0-Sanskrit", load_stratum_sanskrit),
        ("1-Lithuanian", lambda: load_conllu_raw(_LT_PATH)),
        ("2-Romanian", lambda: load_conllu_raw(_RO_PATH)),
        ("3-EarlyModern", load_kjv_raw),
        ("4-ModernEnglish", load_hc3_raw),
    ]

    model = ByteLLMV2().to(device)
    print("one ByteLLMV2 ({:.2f}M params) climbs the full chain".format(
        sum(p.numel() for p in model.parameters()) / 1e6))

    replay = None
    for idx, (name, loader) in enumerate(strata):
        print("-" * 78)
        steps = steps_first if idx == 0 else steps_rest
        print("STRATUM v2-{} ({} steps)".format(name, steps))
        raw = loader()
        train_ids, human_test = rows_from_raw(
            raw, n_rows=n_rows, seq_len=seq_len, train_frac=0.75)
        train_ids = train_ids.reshape(-1)
        stream = train_ids
        if replay is not None:
            stream = torch.cat([replay, train_ids])
            print("  replay +{} earlier bytes".format(replay.numel()))
        # cap replay for the next stage at 2x this stage's train size
        cap = max(1, int(2 * train_ids.numel()))
        replay = torch.cat([replay, train_ids])[-cap:] \
            if replay is not None else train_ids
        model = train_from_scratch_v2(
            model, stream, steps, V2_DIR + name + ".pt")
        stage = eval_stage("v2-" + name, model, train_ids, human_test,
                           temp_stealth=temp_stealth)
        for arm in ("standard", "stealth"):
            a = stage[arm]
            print("  [{}] d_machine {:+8.4f} vs d_human {:+8.4f} | "
                  "AUROC {:.4f} mid-acc {:.4f} | perturb AUROC {:.4f}"
                  .format(arm, a["d_machine"], a["d_human"], a["auroc"],
                          a["midacc"], a["pert_auroc"]))

    print("=" * 78)
    print("V2 CHAIN DONE - v1 vs v2 HEAD-TO-HEAD (refined GRU surrogate)")
    print("=" * 78)
    human_train, human_test = rows_from_raw(
        load_hc3_raw(), n_rows=n_rows, seq_len=seq_len, train_frac=0.75)
    gru = load_refined_gru(device, human_train)
    curv = FastDetectGPTCurvature(observer=gru)
    ds_h = d_scores(curv, human_test)
    texts = [p.split(": ", 1)[-1]
             for p in _PROMPTS[:n_prompts]]

    rows_v1 = None
    ds_v1 = None
    if os.path.exists(V1_FINAL):
        v1 = ByteLLM().to(device)
        v1.load_state_dict(torch.load(V1_FINAL, map_location=device))
        rows_v1 = finish_rows(v1, texts, seq_len, device, 1.0)
        ds_v1 = d_scores(curv, rows_v1)
        orient = -1.0 if auroc(ds_v1, ds_h) >= 0.5 else 1.0
    else:
        orient = -1.0
        print("  (v1 chain checkpoint missing - skipping the v1 arm)")
    s_h = [orient * v for v in ds_h]
    thr = torch.quantile(torch.tensor(s_h), 0.9).item()

    for label, rows, ds_m in (
            ("V1 chain", rows_v1, ds_v1),
            ("V2 chain", None, None)):
        if label.startswith("V1") and rows_v1 is None:
            continue
        if rows is None:
            rows = finish_rows(model, texts, seq_len, device, 1.0)
            ds_m = d_scores(curv, rows)
        s_m = [orient * v for v in ds_m]
        pct = 100.0 * sum(1 for s in s_m if s >= thr) / len(s_m)
        auc = auroc(ds_m, ds_h) if orient < 0 else 1.0 - auroc(ds_m, ds_h)
        preview = "".join(
            chr(b) for b in rows[0, :70].tolist()).replace("\n", " ")
        print("  {} d {:+8.4f} (human {:+8.4f})  AUROC {:.4f}  "
              "flagged {:.1f} percent @FPR10".format(
                  label, sum(ds_m) / len(ds_m),
                  sum(ds_h) / len(ds_h), auc, pct))
        print("     preview: {!r}".format(preview))

    print("V2 chain checkpoints saved in {}".format(V2_DIR))
    return True


if __name__ == "__main__":
    main()
