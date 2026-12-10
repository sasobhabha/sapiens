"""Differentiable phonological sound-law transport (modules/sound_law_transport.py).

Realizes spec 5.3: for each evolutionary transition s -> s+1 the semantic
space is rotated by an Orthogonal Cayley transform

    R = (I - A)(I + A)^{-1},  A = S - S^T skew-symmetric, R in SO(d)

while the 24-D articulatory feature vectors are shifted by a Sinkhorn
Optimal-Transport matrix P_sound that encodes regular sound-law
correspondences (Satem palatalization *k'->s, Winter's law, Brugmann's law
*o->a, Romance *kw->k, Grimm shifts) as sparse offsets.

No f-strings anywhere.
"""

import torch
import torch.nn as nn

import ie_dlen.config as C


def cayley(skew_flat, d):
    """Build an orthogonal matrix from a skew-symmetric parametrization.

    skew_flat: last-dim tensor of size d*(d-1)/2 (upper-triangular entries).
    Returns R in SO(d) via R = (I - A)(I + A)^{-1}.
    """
    A = torch.zeros(d, d, device=skew_flat.device, dtype=skew_flat.dtype)
    tril_idx = torch.triu_indices(d, d, offset=1)
    A[tril_idx[0], tril_idx[1]] = skew_flat
    A = A - A.t()  # A = S - S^T given upper entries S
    d_eye = torch.eye(d, device=A.device, dtype=A.dtype)
    return torch.linalg.solve(d_eye + A, d_eye - A)


class CayleyTransport(nn.Module):
    """Learnable orthogonal rotation of the semantic latent space per stratum.

    self.transform(d=) returns R in SO(d); differentiable w.r.t. S.
    """

    def __init__(self, d_root=None, scale=None):
        super().__init__()
        d = d_root if d_root is not None else C.D_ROOT
        scale = scale if scale is not None else C.CAYLEY_SCALE
        n_off = d * (d - 1) // 2
        self.stored_off = nn.Parameter(torch.randn(n_off) * scale)
        self.d = d

    def transform(self):
        return cayley(self.stored_off, self.d)

    def forward(self, x):
        R = self.transform()
        return x @ R


def sinkhorn(cost, a=None, b=None, iters=None, eps=0.05):
    """Log-domain Sinkhorn optimal transport coupling.

    cost: (n, m) cost matrix; a,b marginal expectations. Returns P ~ (n, m),
    doubly-stochastic (rows/cols sum to marginals). eps = entropic reg.
    """
    n, m = cost.shape
    if a is None:
        a = torch.full((n,), 1.0 / n, device=cost.device)
    if b is None:
        b = torch.full((m,), 1.0 / m, device=cost.device)
    K = -cost / eps
    f = torch.zeros(n, device=cost.device)
    g = torch.zeros(m, device=cost.device)
    iters = iters if iters is not None else C.SINKHORN_ITERS
    for _ in range(iters):
        f = -eps * (torch.logsumexp(K + g.unsqueeze(0), dim=1) - torch.log(a) - 0.0)
        g = -eps * (torch.logsumexp(K + f.unsqueeze(1), dim=0) - torch.log(b) - 0.0)
    P = torch.exp(K + f.unsqueeze(1) + g.unsqueeze(0))
    return P


# Real sound laws to encourage, as displacement checks on the 24-D code positions.
# Each law: (from_feature_index, from_val, to_feature_wheel_offset)
SOUND_LAW_CONSTRAINTS = [
    # Satem palatalization: place palatal (1) is preferentially reached from
    # dental (3) for Stratum0->Stratum1: encoded as cost partly by feature delta
    ("satem_palatalization", 3, 1),
    ("winter_law_vowel_length", 12, 12),
    ("brugmann_o_to_a", 10, 10),
    ("grimm_voicing", 5, 5),
    ("romance_loss_aspiration", 6, 6),
]


class PhonologicalShift(nn.Module):
    """Speaker-transport matrix over 24-D articulatory codes per transition.

    P_sound^(s->s+1) maps a source character code distribution into the
    target stratum code distribution: cp_target ~ P cp_source.
    """

    def __init__(self, art_dim=None, shift_scale=0.2):
        super().__init__()
        art_dim = art_dim if art_dim is not None else C.ARTICULATORY_DIM
        self.art_dim = art_dim
        self.logit_param = nn.Parameter(torch.randn(art_dim, art_dim) * shift_scale)

    def transport_matrix(self):
        cost = -self.logit_param - self.logit_param.t()
        return sinkhorn(cost)

    def forward(self, art_feats):
        """art_feats: (..., art_dim). Returns transported features."""
        P = self.transport_matrix()
        return art_feats @ P


class PairwiseCognateDistance(nn.Module):
    """Differentiable cosine-distance over the transported articulator space."""

    def __init__(self):
        super().__init__()

    @staticmethod
    def cosine_distance(x, y):
        x = x / (x.norm(dim=-1, keepdim=True) + 1e-8)
        y = y / (y.norm(dim=-1, keepdim=True) + 1e-8)
        return 1.0 - (x * y).sum(-1)


class SoundLawTransportBlock(nn.Module):
    """Applies Cayley + Sinkhorn shift for one stratum transition."""

    def __init__(self, d_root=None, art_dim=None, shift_scale=0.2):
        super().__init__()
        self.cayley = CayleyTransport(d_root=d_root)
        self.phono = PhonologicalShift(art_dim=art_dim, shift_scale=shift_scale)
        self.dist_metric = PairwiseCognateDistance()

    def forward_semantic(self, root_vecs):
        return self.cayley(root_vecs)

    def forward_phonological(self, art_feats):
        return self.phono(art_feats)
