"""ChatGPT comparison (detect_chatgpt_compare.py).

Compares the detectability of ie_dlen's own from-scratch LLM against a
real "standard ChatGPT" text arm, under the identical Fast-DetectGPT /
DetectGPT surrogate-protocol used in detect_selftest.py.

Data: the HC3 benchmark (Hello-SimpleAI/HC3, all.jsonl) — 24,322 verified
QA pairs, each containing BOTH human answers and ChatGPT answers. That
gives us a genuine standard-ChatGPT text stream with no pretrained
models anywhere in THIS package (HC3 is a datasset carry-in, not a model
dependency).

Protocol:
  * Surrogates (the detectors), both trained from scratch on the ENGLISH
    human train slice: ByteLLM-Small (4 layers, d=128) and the package's
    GRU CausalByteObserver.
  * Human rows: held-out tail of the English human-answer stream.
  * Machine arms, scored by the same surrogates:
      - OURS-standard (T=1.0) ByteLLM samples after training on the same
        English train slice (same budget as the Sanskrit protocol)
      - OURS-stealth (T=0.7) near-mode arm
      - ChatGPT: real HC3 ChatGPT answer rows (unchanged)
  * Metrics: Fast-DetectGPT curvature d(Y) and the DetectGPT
    perturbation delta, AUROC over the identical human rows.

No f-strings anywhere. Run: python3 -m ie_dlen.detect_chatgpt_compare
"""

import os

import torch

import ie_dlen.config as C
from ie_dlen.detect_selftest import (
    train_from_scratch, train_gru, d_scores, auroc, threshold_accuracy,
    perturbation_delta, byte_marginal)
from ie_dlen.modules.lm_scorer import ByteLLM, train_byte_llm, default_device
from ie_dlen.training.curvature_loss import FastDetectGPTCurvature


_C_EN_P0 = "/tmp/ie_dlen_llm_detector_en.pt"
_C_EN_SMALL = "/tmp/ie_dlen_llm_detector_small_en.pt"
_C_EN_GRU = "/tmp/ie_dlen_gru_detector_en.pt"


# Same portability rule as train_full_chain: absolute path on the
# original training box, package-relative copy everywhere else.
if os.path.isdir("/media/shashwath/subbu/NovelModel"):
    _HC3_PATH = ("/media/shashwath/subbu/NovelModel/ie_dlen/data/"
                 "corpora/hc3_all.jsonl")
else:
    _HC3_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "corpora", "hc3_all.jsonl")
_HC3_URL = ("https://huggingface.co/datasets/Hello-SimpleAI/HC3/"
            "resolve/main/all.jsonl")


# ---------------------------------------------------------------------------
# HC3 loading
# ---------------------------------------------------------------------------

def ensure_hc3(max_bytes=3_000_000):
    """Fetch HC3 all.jsonl once (data only, no model weights)."""
    if os.path.exists(_HC3_PATH) and os.path.getsize(_HC3_PATH) > max_bytes:
        return _HC3_PATH
    import json
    import urllib.request
    req = urllib.request.Request(_HC3_URL)
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    with open(_HC3_PATH, "wb") as fh:
        fh.write(data)
    print("downloaded HC3: {} bytes -> {}".format(
        len(data), _HC3_PATH))
    json.loads(data.split(b"\n")[0])   # sanity check first row
    return _HC3_PATH


def load_hc3_streams(need_human=400_000, need_chatgpt=20_000):
    """Parse HC3; returns (human_stream, chatgpt_stream) ascii byte blobs,
    whitespace- and case-normalized answer text only."""
    import json
    ensure_hc3()
    human_chunks, chatgpt_chunks = [], []
    h_have = c_have = 0
    with open(_HC3_PATH, "rb") as fh:
        for line in fh:
            row = json.loads(line)
            for ans in row.get("human_answers", []):
                if h_have < need_human:
                    human_chunks.append(ans)
                    h_have += len(ans)
            for ans in row.get("chatgpt_answers", []):
                if c_have < need_chatgpt:
                    chatgpt_chunks.append(ans)
                    c_have += len(ans)
            if h_have >= need_human and c_have >= need_chatgpt:
                break
    def _norm(chunks):
        text = " ".join(" ".join(chunks).split())
        return text.encode("ascii", errors="ignore")
    return _norm(human_chunks), _norm(chatgpt_chunks)


def rows_from_raw(raw, n_rows, seq_len, train_frac):
    """Generic 75/25 split of a byte stream into train slice + test rows."""
    cut = int(len(raw) * train_frac)
    train_bytes = torch.tensor(list(raw[:cut]), dtype=torch.long)
    test_raw = raw[cut:]
    rows = []
    for i in range(0, len(test_raw) - seq_len + 1, seq_len):
        rows.append(torch.tensor(list(test_raw[i:i + seq_len]),
                                 dtype=torch.long))
        if len(rows) == n_rows:
            break
    if len(rows) < n_rows:
        raise RuntimeError(
            "test slice too small for {} rows".format(n_rows))
    return train_bytes, torch.stack(rows)


def chatgpt_rows(chatgpt_stream, n_rows, seq_len):
    """Slice the standard-ChatGPT stream into rows (machine class)."""
    rows = []
    for i in range(0, len(chatgpt_stream) - seq_len + 1, seq_len):
        rows.append(torch.tensor(list(chatgpt_stream[i:i + seq_len]),
                                 dtype=torch.long))
        if len(rows) == n_rows:
            break
    if len(rows) < n_rows:
        raise RuntimeError(
            "ChatGPT stream too small for {} rows".format(n_rows))
    return torch.stack(rows)


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def main(n_rows=40, seq_len=160, steps_ours=600, steps_small=300,
         steps_gru=300, temp_stealth=0.7):
    torch.manual_seed(C.SEED + 13)
    device = default_device()
    print("=" * 78)
    print("IE-DLEN vs STANDARD CHATGPT: detection self-test (English)")
    print("=" * 78)

    human_stream, chatgpt_stream = load_hc3_streams()
    print("HC3 corpus: {} human bytes / {} ChatGPT bytes".format(
        len(human_stream), len(chatgpt_stream)))

    human_train, human_test = rows_from_raw(
        human_stream, n_rows=n_rows, seq_len=seq_len, train_frac=0.75)
    cg = chatgpt_rows(chatgpt_stream, n_rows=n_rows, seq_len=seq_len)
    print("train slice: {} bytes | human test rows: {} | ChatGPT rows: {}"
          .format(human_train.numel(), human_test.shape[0], cg.shape[0]))

    # --- our model, trained on the same English human slice ---
    ours = ByteLLM().to(device)
    print("OURS ByteLLM: 6 layers, {:.2f}M params (English, from scratch)"
          .format(sum(p.numel() for p in ours.parameters()) / 1e6))
    ours = train_from_scratch(ours, human_train, steps_ours, _C_EN_P0)

    machine_arms = {}
    for name, temp in (("OURS-standard", 1.0),
                       ("OURS-stealth", temp_stealth)):
        torch.manual_seed(C.SEED + 2)
        m = ours.sample(seq_len, n_rows, temperature=temp)
        machine_arms[name] = m[:, -seq_len:]
        preview = "".join(
            chr(b) for b in m[0, :64].tolist()).replace("\n", " ")
        print("  sampled [{}] preview: {!r}".format(name, preview))
    preview = "".join(
        chr(b) for b in cg[0, :64].tolist()).replace("\n", " ")
    print("  sampled [ChatGPT-standard (real HC3 text)] preview: {!r}"
          .format(preview))

    # --- surrogates, trained on the English human slice ---
    torch.manual_seed(C.SEED + 43)
    small = ByteLLM(d_model=128, n_layer=4, n_head=4).to(device)
    small = train_from_scratch(small, human_train, steps_small, _C_EN_SMALL)
    gru = train_gru(human_train, steps_gru, _C_EN_GRU)
    print("surrogates ready (English): ByteLLM-Small + GRU observer")

    marg = byte_marginal(human_train)
    delta_h_small = perturbation_delta(
        FastDetectGPTCurvature(observer=small), human_test, marg)
    delta_h_gru = perturbation_delta(
        FastDetectGPTCurvature(observer=gru), human_test, marg)

    print("-" * 78)
    results = {}
    for scorer_name, scorer, delta_h in (
            ("ByteLLM-Small", small, delta_h_small),
            ("GRU-Observer", gru, delta_h_gru)):
        curv_scorer = FastDetectGPTCurvature(observer=scorer)
        for arm, machine in list(machine_arms.items()) + \
                [("ChatGPT-standard", cg)]:
            ds_m = d_scores(curv_scorer, machine)
            ds_h = d_scores(curv_scorer, human_test)
            d_h = sum(ds_h) / len(ds_h)
            d_m = sum(ds_m) / len(ds_m)
            auc = auroc(ds_m, ds_h)
            acc = threshold_accuracy(ds_h, ds_m)
            results[(scorer_name, arm, "curv")] = auc
            print("  scorer={:13s} arm={:19s} mean d = {:+9.4f} "
                  "(human {:+9.4f})  AUROC {:.4f}  mid-acc {:.4f}".format(
                      scorer_name, arm, d_m, d_h, auc, acc))
            delta_m = perturbation_delta(curv_scorer, machine, marg)
            auc_p = auroc(delta_m, delta_h)
            acc_p = threshold_accuracy(delta_h, delta_m)
            results[(scorer_name, arm, "pert")] = auc_p
            print("  scorer={:13s} arm={:19s} perturbation-delta "
                  "AUROC {:.4f}  mid-acc {:.4f}".format(
                      scorer_name, arm, auc_p, acc_p))

    print("-" * 78)
    print("SUMMARY (AUROC; chance 0.5)")
    ours_best = max([v for k, v in results.items() if "OURS" in k[1]])
    cg_best = max([v for k, v in results.items() if "ChatGPT" in k[1]])
    ours_avg = _mean([v for k, v in results.items() if "OURS" in k[1]])
    cg_avg = _mean([v for k, v in results.items() if "ChatGPT" in k[1]])
    print("  OURS  (from-scratch ByteLLM): best {:.4f}, avg {:.4f}"
          .format(ours_best, ours_avg))
    print("  ChatGPT (standard, HC3 real): best {:.4f}, avg {:.4f}"
          .format(cg_best, cg_avg))
    if ours_best > cg_best:
        verdict = ("ie_dlen's own outputs are EASIER to detect than "
                   "standard ChatGPT under this surrogate protocol")
    elif cg_best > ours_best:
        verdict = ("standard ChatGPT is MORE detectable than ie_dlen's "
                   "own outputs under this surrogate protocol")
    else:
        verdict = "indistinguishable detectability"
    print("COMPARISON VERDICT: {}".format(verdict))
    return results, verdict
def _mean(vals):
    return sum(vals) / len(vals)


if __name__ == "__main__":
    main()
