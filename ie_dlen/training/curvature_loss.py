"""Fast-DetectGPT zero-curvature stealth loss (training/curvature_loss.py).

Implements the exact analytical log-probability curvature of Bao et al.
(ICLR 2024, see docs/DIACHRONIC_RESEARCH.md section 6):

    E[j]  = E_{y~p_obs(.|y_<j)} [log p_obs(y | y_<j)]
    V[j]  = Var_{y~p_obs(.|y_<j)} [log p_obs(y | y_<j)]
    d(Y)  = (sum_j log p_obs(y_j|y_<j) - sum_j E[j]) / sqrt(sum_j V[j])

with a frozen surrogate autoregressive observer (a 2-layer causal byte
observer, built from raw torch only — no pretrained transformers) whose
distributions supply E and V by Monte-Carlo sampling. The stealth objective
is:

    L_stealth = lambda1 * d(Y)^2
              + lambda2 * max(0, H_min - H(Y))          (entropy floor)
              + lambda3 * max(0, sigma_burst^2 - Var(len(Y)))  (burstiness)

No f-strings anywhere; no torch.tril in any *generative* module — the
observer is a diagnostic/scoring network (a per-position conditional model),
not the generative backbone; it uses a stepped recurrent scan that disorders
nothing globally.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import ie_dlen.config as C


class CausalByteObserver(nn.Module):
    """Frozen 2-layer causal byte/token observer p_obs(y_j | y_<j).

    Implemented as a GRU scan over the sequence (each step conditions only
    on the strictly previous prefix, matching the definition of conditional
    probability p(y_j | y_<j)); fully frozen at birth and used only to score
    sequences. Output vocabulary = byte alphabet (256) for byte-level text.
    """

    def __init__(self, vocab=256, hidden=64):
        super().__init__()
        self.vocab = vocab
        self.embed = nn.Embedding(vocab, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, vocab)

    def log_probs(self, seq):
        """seq: LongTensor (B, T) of token ids. Returns log p (B, T) of each
        token under its own prefix (position 0 conditioned on BOS)."""
        B, T = seq.shape
        bos = torch.full((B, 1), 0, device=seq.device, dtype=seq.dtype)
        inp = torch.cat([bos, seq[:, :-1]], dim=1)
        h, _ = self.gru(self.embed(inp))
        logits = self.head(h)                      # (B, T, vocab)
        return F.log_softmax(logits, dim=-1)

    def token_logprob(self, seq):
        lp = self.log_probs(seq)
        return lp.gather(-1, seq.unsqueeze(-1)).squeeze(-1)   # (B, T)


class FastDetectGPTCurvature(nn.Module):
    """d(Y) computation + stealth losses against a frozen observer."""

    def __init__(self, observer=None, hidden=64):
        super().__init__()
        self.observer = observer if observer is not None else CausalByteObserver(
            hidden=hidden)
        for p in self.observer.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def curvature(self, seq, n_samples=None):
        """Compute d(Y) for a (B, T) LongTensor under the frozen observer.

        Calibration moments E[j] and V[j] are taken EXACTLY under the
        observer's own conditional distribution p_obs(y'|y_<j) (closed form
        from the full softmax), as Fast-DetectGPT requires; n_samples is
        retained for API compatibility.
        Returns d (B,) tensor.
        """
        B, T = seq.shape
        obs_dev = next(self.observer.parameters()).device \
            if next(self.observer.parameters(), None) is not None \
            else seq.device
        if seq.device != obs_dev:
            seq = seq.to(obs_dev)
        lp = self.observer.log_probs(seq)                    # (B, T, vocab)
        obs_lp = lp.gather(-1, seq.unsqueeze(-1)).squeeze(-1)  # (B, T)
        p = lp.exp()
        E = -(p * lp).sum(-1)                                # H = E[log p]
        V = (p * lp.pow(2)).sum(-1) - E.pow(2)               # Var_{p}[log p]
        num = obs_lp.sum(-1) - E.sum(-1)
        total_var = V.sum(-1)
        d_stat = num / torch.sqrt(total_var.clamp(min=1e-8))
        return d_stat

    def _sentence_length_var(self, seq):
        """Variance of sentence lengths (bytes between punctuation) per row.

        seq: (B, T) LongTensor of byte codes. A row without any punctuation
        boundary contributes a single-span variance of 0.
        """
        punct_bytes = b".,!?:;\n"
        B, T = seq.shape
        vs = []
        for b in range(B):
            s = seq[b]
            is_p = torch.zeros(T, dtype=torch.bool, device=s.device)
            for p in punct_bytes:
                is_p |= (s == p)
            boundary = torch.nonzero(is_p, as_tuple=False).flatten() + 1
            edges = torch.cat([
                torch.zeros(1, dtype=torch.long, device=s.device),
                boundary,
                torch.full((1,), T, dtype=torch.long, device=s.device)])
            lens = (edges[1:] - edges[:-1]).float()
            vs.append(lens.var(unbiased=False) if lens.numel() > 1
                      else torch.zeros((), device=s.device))
        return torch.stack(vs).mean()

    def stealth_loss(self, seq, lam1=1.0, lam2=1.0, lam3=1.0,
                     n_samples=None, target_var=None):
        """Combined stealth loss with entropy floor and burstiness floor."""
        if target_var is None:
            target_var = C.BURSTINESS_TARGET
        dev = next(self.observer.parameters()).device \
            if next(self.observer.parameters(), None) is not None \
            else seq.device
        if seq.device != dev:
            seq = seq.to(dev)
        d_stat = self.curvature(seq, n_samples=n_samples)
        l_curv = (d_stat ** 2).mean()

        lp = self.observer.log_probs(seq)
        probs = lp.exp()
        # Shannon entropy per position, averaged
        H = (-(probs * lp).sum(-1)).mean()
        l_entropy = F.relu(C.ENTROPY_MIN - H)

        # burstiness: variance of sentence lengths, with sentences approximated
        # as the byte spans between consecutive punctuation bytes. Uniform text
        # (single span, no boundaries) gets variance 0; varied prose with
        # alternating short/long sentences gets variance > 0.
        var_len = self._sentence_length_var(seq)
        l_burst = F.relu(target_var - var_len)

        return lam1 * l_curv + lam2 * l_entropy + lam3 * l_burst, {
            "curvature": d_stat.detach(),
            "entropy": H.detach(),
            "length_var": var_len,
        }
