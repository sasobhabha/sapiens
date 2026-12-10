"""AI-detection self-test (detect_selftest.py): Fast-DetectGPT protocol
with a full from-scratch LLM as the model under test.

Protocol (Bao et al., ICLR 2024):

    E[j] = E_{y~p_obs(.|y_<j)} [log p_obs(y | y_<j)]
    V[j] = Var_{y~p_obs(.|y_<j)} [log p_obs(y | y_<j)]
    d(Y) = (sum_j log p_obs(y_j|y_<j) - sum_j E[j]) / sqrt(sum_j V[j])

d(Y) separates machine from human text most strongly when the SCORING
model differs from the SAMPLING model (in the paper: samples from GPT-Neo
scored by GPT-J). This script therefore runs the cross-model protocol:

  * p0 (sampling model, "the AI being tested"): ByteLLM, a full
    6-layer / d=256 / 4-head byte-level transformer decoder trained from
    scratch (modules/lm_scorer.py) on real classical Sanskrit prose bytes
    from the Heritage corpus dumps. Checkpointed after the one-time
    training, so re-runs are fast.
  * Scoring surrogates p_obs ("the detector"), both trained from scratch
    on the same train slice but architecturally DIFFERENT from p0:
      - ByteLLM-Small (4-layer / d=128, distinct seed)
      - CausalByteObserver (the package's 2-layer GRU observer)

  * Human rows: held-out tail of the same Heritage corpus (real human
    prose).
  * Machine arms: standard sampling (T = 1.0) and a low-temperature
    near-mode arm (the classic "greedy stealth" evasion).

No f-strings anywhere. Run: python3 -m ie_dlen.detect_selftest
"""

import os

import torch

import ie_dlen.config as C
from ie_dlen.data.cognate_bridge_loader import extract_velthuis_tokens \
    as _extract_tokens
from ie_dlen.modules.lm_scorer import ByteLLM, train_byte_llm, default_device
from ie_dlen.training.curvature_loss import (
    CausalByteObserver, FastDetectGPTCurvature)


_CKPT_P0 = "/tmp/ie_dlen_llm_detector.pt"
_CKPT_P0_TOTAL = "/tmp/ie_dlen_llm_detector_1200.pt"
_CKPT_SMALL = "/tmp/ie_dlen_llm_detector_small.pt"
_CKPT_GRU = "/tmp/ie_dlen_gru_detector.pt"


# ---------------------------------------------------------------------------
# Human corpus: real Heritage prose -> byte rows
# ---------------------------------------------------------------------------

def build_human_rows(n_rows, seq_len, train_frac):
    """Split the Heritage token stream into a train slice and held-out
    test byte rows of length seq_len."""
    tokens = _extract_tokens()
    text_stream = " ".join(tokens)
    raw = text_stream.encode("ascii", errors="ignore")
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
            "Heritage test slice too small for {} rows".format(n_rows))
    return train_bytes, torch.stack(rows)


# ---------------------------------------------------------------------------
# Training the from-scratch surrogates (different family from p0)
# ---------------------------------------------------------------------------

def train_from_scratch(llm, flat_ids, steps, ckpt, batch=8):
    if os.path.exists(ckpt):
        llm.load_state_dict(torch.load(ckpt, map_location=torch.device("cpu")))
        print("  restored {} from checkpoint".format(ckpt))
        return llm
    llm = train_byte_llm(llm, flat_ids, steps=steps, batch=batch)
    torch.save(llm.state_dict(), ckpt)
    print("  trained and checkpointed {}".format(ckpt))
    return llm


def train_gru(flat_ids, steps, ckpt, hidden=64, device=None):
    torch.manual_seed(C.SEED + 77)
    gru = CausalByteObserver(hidden=hidden)
    gru = gru.to(device or default_device())
    opt = torch.optim.AdamW(gru.parameters(), lr=1e-3)
    n = flat_ids.numel()
    win = 160
    gru.train()
    for step in range(steps):
        lo = int(torch.randint(0, n - win - 1, (1,)).item())
        s = flat_ids[lo:lo + win].unsqueeze(0).to(
            next(gru.parameters()).device)
        lp = gru.log_probs(s)
        tgt = s.unsqueeze(-1)
        loss = -lp.gather(-1, tgt).squeeze(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    gru.eval()
    for p in gru.parameters():
        p.requires_grad = False
    torch.save(gru.state_dict(), ckpt)
    print("  GRU observer trained ({} steps), ckpt {}".format(steps, ckpt))
    return gru


# ---------------------------------------------------------------------------
# Scoring / metrics
# ---------------------------------------------------------------------------

def d_scores(curv, rows):
    """Fast-DetectGPT curvature d(Y) per row of (B, T)."""
    return [curv.curvature(rows[i:i + 1])[0].item()
            for i in range(rows.shape[0])]


def auroc(pos_scores, neg_scores):
    """Mann-Whitney AUROC; positive class = machine rows.

    Detector ranking statistic s = -d (machine text sits lower).
    """
    pos = torch.tensor([-s for s in pos_scores], dtype=torch.float)
    neg = torch.tensor([-s for s in neg_scores], dtype=torch.float)
    n_p, n_n = pos.numel(), neg.numel()
    w = (pos.view(n_p, 1) > neg.view(1, n_n)).float().sum()
    w = w + 0.5 * (pos.view(n_p, 1) == neg.view(1, n_n)).float().sum()
    return (w / (n_p * n_n)).item()


def threshold_accuracy(ds_human, ds_machine):
    s = torch.tensor([-v for v in ds_human + ds_machine], dtype=torch.float)
    labels = torch.tensor([0] * len(ds_human) + [1] * len(ds_machine))
    thr = s.median()
    pred = (s >= thr).long()
    return (pred == labels).float().mean().item()


# ---------------------------------------------------------------------------
# Classic DetectGPT perturbation arm (second signal, different statistic)
# ---------------------------------------------------------------------------

def byte_marginal(flat_ids, vocab=256):
    """Byte frequency table of the train slice (the corruption model)."""
    counts = torch.bincount(flat_ids, minlength=vocab).float()
    return counts / counts.sum()


@torch.no_grad()
def perturb_rows(rows, marg, rate=0.15):
    """Marginal-corruption: rate fraction of positions are replaced by
    iid draws from the corpus byte marginal (no model involved)."""
    B, T = rows.shape
    draw = torch.multinomial(marg.expand(B, -1), T, replacement=True) \
        .to(rows.device)
    which = (torch.rand(B, T) < rate).to(rows.device)
    out = rows.clone()
    out[which] = draw[which]
    return out


@torch.no_grad()
def perturbation_delta(curv, rows, marg, n_per_row=6, rate=0.15):
    """DetectGPT statistic: d(x) - mean_k d(x~_k).

    Machine text lives where the score function is locally concave, so
    perturbation collapses conditional structure -> large positive delta.
    Human text sits near the mode with flat/convex neighbourhood -> ~0.
    Returns (B,) deltas.
    """
    deltas = []
    for i in range(rows.shape[0]):
        x = rows[i:i + 1]
        d_x = curv.curvature(x)[0].item()
        ds = []
        for _ in range(n_per_row):
            x2 = perturb_rows(x, marg, rate)
            ds.append(curv.curvature(x2)[0].item())
        deltas.append(d_x - sum(ds) / len(ds))
    return deltas


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def continue_sanskrit_training(extra_steps, n_rows=40, seq_len=160):
    """Restore the 600-step Sanskrit p0 and keep retraining it on the
    same corpus slice (kept set identical so the test split stays pure).
    Saves the longer-trained LLM to _CKPT_P0_TOTAL."""
    torch.manual_seed(C.SEED)
    human_train, _ = build_human_rows(
        n_rows=n_rows, seq_len=seq_len, train_frac=0.75)
    llm = ByteLLM()
    if os.path.exists(_CKPT_P0):
        llm.load_state_dict(torch.load(_CKPT_P0, map_location="cpu"))
        print("restored 600-step checkpoint for continued training")
    llm = train_byte_llm(llm, human_train, steps=extra_steps, lr=1.5e-4,
                         batch=8)
    torch.save(llm.state_dict(), _CKPT_P0_TOTAL)
    print("continued training done (+{} steps); saved {}".format(
        extra_steps, _CKPT_P0_TOTAL))
    return llm


def main(n_rows=40, seq_len=160, steps_p0=600, steps_small=300,
         steps_gru=300, temp_stealth=0.7, p0_ckpt=None):
    """Full Sanskrit-protocol run; p0_ckpt overrides the p0 checkpoint.
    When p0_ckpt exists pre-trained, steps_p0 is respected via the
    train_from_scratch cache logic."""
    torch.manual_seed(C.SEED)
    device = default_device()
    print("=" * 78)
    print("IE-DLEN AI-detection self-test (full LLM + cross-model scoring)")
    print("=" * 78)

    human_train, human_test = build_human_rows(
        n_rows=n_rows, seq_len=seq_len, train_frac=0.75)
    print("human corpus: {} train bytes, {} held-out rows of {} bytes"
          .format(human_train.numel(), human_test.shape[0], seq_len))

    # --- sampling model p0: the "AI" under test ---
    llm = ByteLLM().to(device)
    n_params = sum(p.numel() for p in llm.parameters())
    print("p0 ByteLLM: {} layers, {:.2f}M params (from scratch)".format(
        len(llm.blocks), n_params / 1e6))
    llm = train_from_scratch(llm, human_train, steps_p0, p0_ckpt or _CKPT_P0)

    # --- sampling the two machine arms from p0 ---
    machine_arms = {}
    for name, temp in (("standard", 1.0), ("near-mode stealth", temp_stealth)):
        torch.manual_seed(C.SEED + 1)
        m = llm.sample(seq_len, n_rows, temperature=temp)
        machine_arms[name] = m[:, -seq_len:]
        preview = "".join(chr(b) for b in m[0, :64].tolist())
        print("  sampled arm [{} (T={:.2f})] preview: {!r}".format(
            name, temp, preview))

    # --- scoring surrogates (different family / capacity than p0) ---
    torch.manual_seed(C.SEED + 41)
    small = ByteLLM(d_model=128, n_layer=4, n_head=4).to(device)
    print("scorer 1 ByteLLM-Small: 4 layers, {:.2f}M params".format(
        sum(p.numel() for p in small.parameters()) / 1e6))
    small = train_from_scratch(small, human_train, steps_small, _CKPT_SMALL)
    print("scorer 2 GRU CausalByteObserver (64 hidden):")
    gru = train_gru(human_train, steps_gru, _CKPT_GRU)

    ds_human_small = d_scores(FastDetectGPTCurvature(observer=small),
                              human_test)
    ds_human_gru = d_scores(FastDetectGPTCurvature(observer=gru),
                            human_test)
    d_h_s = sum(ds_human_small) / len(ds_human_small)
    d_h_g = sum(ds_human_gru) / len(ds_human_gru)

    marg = byte_marginal(human_train)
    delta_h_small = perturbation_delta(
        FastDetectGPTCurvature(observer=small), human_test, marg)
    delta_h_gru = perturbation_delta(
        FastDetectGPTCurvature(observer=gru), human_test, marg)

    print("-" * 78)
    results = {}
    for scorer_name, scorer, ds_h, d_h, delta_h in (
            ("ByteLLM-Small", small, ds_human_small, d_h_s, delta_h_small),
            ("GRU-Observer", gru, ds_human_gru, d_h_g, delta_h_gru)):
        curv_scorer = FastDetectGPTCurvature(observer=scorer)
        for arm, machine in machine_arms.items():
            ds_m = d_scores(curv_scorer, machine)
            d_m = sum(ds_m) / len(ds_m)
            auc = auroc(ds_m, ds_h)
            acc = threshold_accuracy(ds_h, ds_m)
            results[(scorer_name, arm)] = (d_m, auc, acc)
            print("  scorer={:13s} arm={:17s} mean d = {:+9.4f} "
                  "(human {:+9.4f})  AUROC {:.4f}  mid-acc {:.4f}".format(
                      scorer_name, arm, d_m, d_h, auc, acc))
            # DetectGPT perturbation arm on the same machine text
            delta_m = perturbation_delta(curv_scorer, machine, marg)
            auc_p = auroc(delta_m, delta_h)
            acc_p = threshold_accuracy(delta_h, delta_m)
            results[(scorer_name, arm + " + perturb")] = (0.0, auc_p, acc_p)
            print("  scorer={:13s} arm={:17s} perturbation-delta "
                  "AUROC {:.4f}  mid-acc {:.4f}".format(
                      scorer_name, arm, auc_p, acc_p))

    std_auc_s = results[("ByteLLM-Small", "standard")][1]
    std_auc_g = results[("GRU-Observer", "standard")][1]
    st_auc_s = results[("ByteLLM-Small", "near-mode stealth")][1]
    st_auc_g = results[("GRU-Observer", "near-mode stealth")][1]
    all_auc = [(k[0] + " / " + k[1], v[1]) for k, v in results.items()]
    best_name, best_auc = max(all_auc, key=lambda kv: kv[1])

    print("-" * 78)
    print("SUMMARY")
    print("  standard arm AUROC      : small {:.4f} | GRU {:.4f}"
          .format(std_auc_s, std_auc_g))
    print("  stealth arm AUROC       : small {:.4f} | GRU {:.4f}"
          .format(st_auc_s, st_auc_g))
    print("  standard+perturb AUROC  : small {:.4f} | GRU {:.4f}"
          .format(results[("ByteLLM-Small", "standard + perturb")][1],
                  results[("GRU-Observer", "standard + perturb")][1]))
    print("  stealth+perturb AUROC   : small {:.4f} | GRU {:.4f}"
          .format(results[("ByteLLM-Small", "near-mode stealth + perturb")][1],
                  results[("GRU-Observer", "near-mode stealth + perturb")][1]))
    print("  best detection AUROC    : {:.4f} ({})".format(best_auc, best_name))
    print("DETECTION VERDICT: {}".format(
        "LLM-generated text IS detectable (AUROC > 0.75)"
        if best_auc > 0.75 else
        "Machine text NOT separated (AUROC <= 0.75) - see arm breakdown"))
    return best_auc > 0.75


if __name__ == "__main__":
    import sys
    if "--continue" in sys.argv:
        idx = sys.argv.index("--continue")
        extra = int(sys.argv[idx + 1]) if len(sys.argv) > idx + 1 else 600
        continue_sanskrit_training(extra)
    elif "--eval-total" in sys.argv:
        ok = main(steps_p0=600, p0_ckpt=_CKPT_P0_TOTAL)
        raise SystemExit(0 if ok else 1)
    else:
        ok = main()
        raise SystemExit(0 if ok else 1)
