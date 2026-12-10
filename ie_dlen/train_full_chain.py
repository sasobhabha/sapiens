"""Full diachronic chain training + detection (train_full_chain.py).

Trains ONE ByteLLM sequentially through the complete IE-DLEN language
pathway, teaching human language patterns starting from our beginnings:

    Stratum 0  Sanskrit        Heritage corpus (classical prose)
    Stratum 1  Lithuanian      UD_Lithuanian-ALKSNIS (human treebank)
    Stratum 2  Romanian        UD_Romanian-RRT (human treebank)
    Stratum 3  Early Modern    King James Bible (Gutenberg #10, 1611)
    Stratum 4  Modern English  HC3 human answers (contemporary English)

Each stage CONTINUES training the same model (curriculum up the path),
holds out a real human test tail of that stratum, and evaluates
Fast-DetectGPT curvature + DetectGPT perturbation detection of the
stage's own machine samples (standard T=1.0 and near-mode stealth T=0.7)
against that stratum's humans via a fresh GRU surrogate. ONLY AFTER ALL
STAGES does the standard-ChatGPT comparison run at the Modern stage
(real HC3 ChatGPT answer rows vs the same human tail).

No pretrained models anywhere; corpora are datasset carry-ins with
recorded URLs. No f-strings.
Run: python3 -m ie_dlen.train_full_chain
"""

import os

import torch

import ie_dlen.config as C
from ie_dlen.detect_selftest import (
    _CKPT_P0 as _S0_SANSKRIT_CKPT, _CKPT_GRU as _S0_GRU_CKPT,
    train_from_scratch, train_gru, d_scores, auroc, threshold_accuracy,
    perturbation_delta, byte_marginal, build_human_rows)
from ie_dlen.detect_chatgpt_compare import (
    load_hc3_streams, chatgpt_rows, rows_from_raw)
from ie_dlen.modules.lm_scorer import ByteLLM, default_device
from ie_dlen.training.curvature_loss import FastDetectGPTCurvature


# The chain was first trained at this absolute root (the original Orin
# workdir). When that root is not present (a laptop checkout), fall back
# to the package-relative layout so every loader still finds data + ckpts.
_ROOT = "/media/shashwath/subbu/NovelModel/ie_dlen" \
    if os.path.isdir("/media/shashwath/subbu/NovelModel") \
    else os.path.dirname(os.path.abspath(__file__))
_CHAIN_DIR = _ROOT + "/checkpoints/"
_CORPORA = _ROOT + "/data/corpora/"
_LT_PATH = _CORPORA + "chain_lt.conllu"
_RO_PATH = _CORPORA + "chain_ro.conllu"
_KJV_PATH = _CORPORA + "chain_kjv.txt"


# ---------------------------------------------------------------------------
# Per-stratum corpora (real human text only)
# ---------------------------------------------------------------------------

def _conllu_forms(path, max_forms):
    """Real token forms from a UD treebank, sentence-ordered."""
    forms = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2 or "." in cols[0]:
                continue
            forms.append(cols[1])
            if len(forms) >= max_forms:
                break
    return " ".join(forms)


def _kjv_text(max_chars):
    """King James Bible: strip Gutenberg header/footer and verse numbers."""
    import re
    with open(_KJV_PATH, encoding="utf-8", errors="ignore") as fh:
        raw = fh.read()
    m = re.search(r"\*\*\* ?START OF .*?\*\*\*", raw)
    if m:
        raw = raw[m.end():]
    m = re.search(r"\*\*\* ?END OF", raw)
    if m:
        raw = raw[:m.start()]
    lines = []
    for ln in raw.splitlines():
        ln = re.sub(r"^\d+:\d+\s*", "", ln)
        if ln.strip():
            lines.append(ln)
    text = " ".join(" ".join(lines).split())
    return text[:max_chars]


def load_stratum_sanskrit(max_train=130_000):
    """Heritage Velthuis stream, exactly the detect_selftest split."""
    tokens = _heritage_tokens()
    raw = " ".join(tokens).encode("ascii", errors="ignore")
    return raw[:max_train + 12_000]


def load_conllu_raw(path, max_train=130_000):
    raw = _conllu_forms(path, max_forms=400_000)
    return raw.encode("utf-8", errors="ignore")[:max_train + 12_000]


def load_kjv_raw(max_train=130_000):
    raw = _kjv_text(max_train + 12_000).encode("utf-8", errors="ignore")
    return raw


def load_hc3_raw(max_train=130_000):
    human_stream, _ = load_hc3_streams(
        need_human=max_train + 12_000, need_chatgpt=20_000)
    return human_stream


def _heritage_tokens():
    from ie_dlen.data.cognate_bridge_loader import extract_velthuis_tokens \
        as _extract
    return _extract()


# ---------------------------------------------------------------------------
# Detection at one stage (GRU surrogate, curvature + perturbation)
# ---------------------------------------------------------------------------

def eval_stage(name, model, human_train, human_test, steps_gru=300,
               temp_stealth=0.7):
    torch.manual_seed(C.SEED + 9)
    gru = train_gru(human_train, steps_gru, _CHAIN_DIR + name + "_gru.pt")
    curv_scorer = FastDetectGPTCurvature(observer=gru)
    marg = byte_marginal(human_train)
    delta_h = perturbation_delta(curv_scorer, human_test, marg)
    ds_h = d_scores(curv_scorer, human_test)
    d_h = sum(ds_h) / len(ds_h)
    out = {}
    for arm, temp in (("standard", 1.0), ("stealth", temp_stealth)):
        torch.manual_seed(C.SEED + 3)
        machine = model.sample(human_test.shape[1], human_test.shape[0],
                                temperature=temp)[:, -human_test.shape[1]:]
        preview = "".join(
            chr(b) for b in machine[0, :60].tolist()).replace("\n", " ")
        ds_m = d_scores(curv_scorer, machine)
        d_m = sum(ds_m) / len(ds_m)
        out[arm] = {
            "d_machine": d_m, "d_human": d_h,
            "auroc": auroc(ds_m, ds_h),
            "midacc": threshold_accuracy(ds_h, ds_m),
            "pert_auroc": auroc(perturbation_delta(curv_scorer, machine,
                                                   marg), delta_h),
            "preview": preview,
        }
    return out


# ---------------------------------------------------------------------------
# The full chain
# ---------------------------------------------------------------------------

def _seed_sanskrit_checkpoint():
    """Reuse the already-trained 600-step Sanskrit p0 (same corpus and
    split) as the chain's starting point when present."""
    src = _S0_SANSKRIT_CKPT + ".seed"
    if os.path.exists(_S0_SANSKRIT_CKPT) \
            and not os.path.exists(_CHAIN_DIR + "0-Sanskrit.pt"):
        import shutil
        shutil.copyfile(_S0_SANSKRIT_CKPT, src)
    return src


def main(seq_len=160, n_rows=40, steps_first=600, steps_rest=400,
         temp_stealth=0.7, do_chatgpt=True):
    os.makedirs(_CHAIN_DIR, exist_ok=True)
    device = default_device()
    torch.manual_seed(C.SEED)
    print("=" * 78)
    print("IE-DLEN FULL CHAIN TRAINING: Sanskrit -> Lithuanian -> Romanian "
          "-> EarlyModern -> Modern")
    print("=" * 78)

    strata = [
        ("0-Sanskrit", load_stratum_sanskrit),
        ("1-Lithuanian", lambda: load_conllu_raw(_LT_PATH)),
        ("2-Romanian", lambda: load_conllu_raw(_RO_PATH)),
        ("3-EarlyModern", load_kjv_raw),
        ("4-ModernEnglish", load_hc3_raw),
    ]

    model = ByteLLM().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("one ByteLLM ( {:.2f}M params) climbs the full chain".format(
        n_params / 1e6))

    history = []
    for idx, (name, loader) in enumerate(strata):
        print("-" * 78)
        print("STRATUM {} ({} steps)".format(
            name, steps_first if idx == 0 else steps_rest))
        raw = loader()
        train_bytes, human_test = rows_from_raw(
            raw, n_rows=n_rows, seq_len=seq_len, train_frac=0.75)
        ckpt = _CHAIN_DIR + name + ".pt"
        if idx == 0:
            # the Sanskrit stage is already trained on this same corpus and
            # split (the detect_selftest checkpoint): seed the chain from it
            # instead of spending steps_first again
            if not os.path.exists(ckpt):
                seed = _seed_sanskrit_checkpoint()
                if os.path.exists(seed):
                    import shutil
                    shutil.copyfile(seed, ckpt)
                    print("  chain seeded from existing Sanskrit p0: {}"
                          .format(_S0_SANSKRIT_CKPT))
        model = train_from_scratch(model, train_bytes,
                                   steps_first if idx == 0 else steps_rest,
                                   ckpt)
        stage = eval_stage(name, model, train_bytes, human_test,
                           temp_stealth=temp_stealth)
        for arm in ("standard", "stealth"):
            a = stage[arm]
            print("  [{}] d_machine {:+8.4f} vs d_human {:+8.4f} | "
                  "AUROC {:.4f} mid-acc {:.4f} | perturb AUROC {:.4f}"
                  .format(arm, a["d_machine"], a["d_human"], a["auroc"],
                          a["midacc"], a["pert_auroc"]))
        history.append({"stratum": name, "stage": stage})

    if not do_chatgpt:
        print("full chain trained; ChatGPT comparison skipped by flag")
        return history

    # ------------------------------------------------------------------
    # AFTER ALL STAGES: standard-ChatGPT comparison on Modern English
    # ------------------------------------------------------------------
    print("=" * 78)
    print("ALL STAGES DONE - STANDARD CHATGPT COMPARISON (Modern English)")
    print("=" * 78)
    raw = load_hc3_raw()
    human_train, human_test = rows_from_raw(raw, n_rows=n_rows,
                                            seq_len=seq_len,
                                            train_frac=0.75)
    cg = chatgpt_rows(load_hc3_streams(need_human=1000, need_chatgpt=20_000
                                       )[1], n_rows=n_rows,
                      seq_len=seq_len)
    torch.manual_seed(C.SEED + 43)
    small = ByteLLM(d_model=128, n_layer=4, n_head=4).to(device)
    small = train_from_scratch(small, human_train, 300,
                               _CHAIN_DIR + "4-ModernEnglish_small.pt")
    marg = byte_marginal(human_train)
    separate = {}
    for scorer_name, scorer in (("ByteLLM-Small", small),):
        curv_scorer = FastDetectGPTCurvature(observer=scorer)
        delta_h = perturbation_delta(curv_scorer, human_test, marg)
        ds_h = d_scores(curv_scorer, human_test)
        d_h = sum(ds_h) / len(ds_h)
        for arm, temp in (("chain-final", 1.0),
                          ("chain-stealth", temp_stealth),
                          ("ChatGPT-real", None)):
            if temp is None:
                machine = cg
            else:
                torch.manual_seed(C.SEED + 5)
                machine = model.sample(seq_len, n_rows,
                                        temperature=temp)[:, -seq_len:]
            ds_m = d_scores(curv_scorer, machine)
            d_m = sum(ds_m) / len(ds_m)
            auc = auroc(ds_m, ds_h)
            acc = threshold_accuracy(ds_h, ds_m)
            delta_m = perturbation_delta(curv_scorer, machine, marg)
            auc_p = auroc(delta_m, delta_h)
            preview = "".join(
                chr(b) for b in machine[0, :60].tolist()).replace("\n", " ")
            print("  scorer={:13s} arm={:14s} d {:+8.4f} (human {:+8.4f})"
                  "  AUROC {:.4f} mid-acc {:.4f}  perturb {:.4f}  "
                  "preview {!r}".format(scorer_name, arm, d_m, d_h, auc,
                                        acc, auc_p, preview))
            separate[arm] = {"auroc": auc, "pert": auc_p, "midacc": acc}

    print("-" * 78)
    print("CHAIN-EASY SUMMARY (GRU surrogate per stratum, AUROC)")
    for h in history:
        a_std = h["stage"]["standard"]["auroc"]
        a_st = h["stage"]["stealth"]["auroc"]
        print("  {:14s} standard {:.4f} | stealth {:.4f}".format(
            h["stratum"], a_std, a_st))
    print("ChatGPT arms in the CHAIN-final context, best AUROC {:.4f}"
          .format(max(separate["ChatGPT-real"]["auroc"],
                      separate["ChatGPT-real"]["pert"])))
    return history, separate


if __name__ == "__main__":
    main()
