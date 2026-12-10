"""Stratum-conditioned word-order pointer linearizer + burstiness controller
(modules/diachronic_linearizer.py).

Turns the evolved (Stratum 4) graph back into a surface plan (spec 5.4 tail
and 5.5): a pointer network chooses the linear order of nodes conditioned on
the stratum (Sanskrit/Lithuanian keep case-governed free order -> high
entropy of orderings; Romanian prefers verb-second-ish order; Modern English
is strictly SVO), while a Burstiness Controller modulates clause/sentence
length variance upward (stable traditional prose is monotonous; modern
high-burstiness prose alternates long hypotactic periods with short punchy
discourse clausules, cf. the Fast-DetectGPT/Binoculars stealth constraint).

No f-strings anywhere.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import ie_dlen.config as C


class PointerLinearizer(nn.Module):
    """Pointer network over graph nodes, conditioned on stratum embedding."""

    def __init__(self, d_model=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.d = d
        self.stratum_embed = nn.Embedding(C.NUM_STRATA, d)
        self.query_proj = nn.Linear(d, d)
        self.key_proj = nn.Linear(d, d)
        self.scale = 1.0 / (d ** 0.5)

    def forward(self, node_vecs, stratum, temperature=1.0):
        """node_vecs: (L, d). Returns (pointer_logits (L, L), order scores)."""
        s = self.stratum_embed.weight[stratum].unsqueeze(0)   # (1, d)
        q = self.query_proj(node_vecs + s)
        k = self.key_proj(node_vecs)
        logits = q @ k.t() * self.scale / temperature
        return logits


class BurstinessController(nn.Module):
    """Modulates per-clause lengths to raise sentence-length variance."""

    def __init__(self, d_model=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.length_head = nn.Linear(d, 1)
        self.target_head = nn.Linear(d, 2)  # short|long clause tendency

    def clause_lengths(self, node_vecs):
        """Predicted clause lengths (soft exponents) per node."""
        return F.softplus(self.length_head(node_vecs)).squeeze(-1)

    def variance_loss(self, node_vecs, target_var=None):
        if target_var is None:
            target_var = C.BURSTINESS_TARGET
        lens = self.clause_lengths(node_vecs)
        var = lens.var(unbiased=False) if lens.numel() > 1 else torch.zeros(())
        return F.relu(target_var - var), var, lens


class DiachronicLinearizer(nn.Module):
    """Full linearization stack: pointers + burstiness + stratum free order.

    Strata 0-1 keep permutation-equivariant pointer distributions (free
    word-order prior), strata 2-4 anneal the temperature downward (more
    deterministic orderings).
    """

    # per-stratum pointer temperature annealing (Skt/Lit free order -> SVO)
    STRATUM_TEMPERATURE = torch.tensor(
        [1.0, 0.8, 0.4, 0.15, 0.05], dtype=torch.float32)

    def __init__(self, d_model=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.pointer = PointerLinearizer(d_model=d)
        self.burst = BurstinessController(d_model=d)

    def pointer_distribution(self, node_vecs, stratum):
        temp = self.STRATUM_TEMPERATURE[stratum]
        return self.pointer(node_vecs, stratum, temperature=temp)

    def sample_order(self, node_vecs, stratum, greedy=False):
        logits = self.pointer_distribution(node_vecs, stratum)
        if greedy:
            order = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits, dim=-1)
            order = torch.multinomial(probs, num_samples=1).squeeze(-1)
        return order, logits

    def forward(self, node_vecs, stratum):
        """Returns dict with pointer logits, sampled order, burstiness stats."""
        logits = self.pointer_distribution(node_vecs, stratum)
        order, _ = self.sample_order(node_vecs, stratum, greedy=True)
        loss_burst, var, lens = self.burst.variance_loss(node_vecs)
        return {
            "pointer_logits": logits,
            "order": order,
            "burstiness_loss": loss_burst,
            "length_mean": lens.mean() if lens.numel() else torch.zeros(()),
            "length_var": var,
        }
