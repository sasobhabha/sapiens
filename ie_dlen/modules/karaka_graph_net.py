"""Equivariant relational DAG attention over the Paninian Karaka graph
(modules/karaka_graph_net.py).

Implements spec 5.4 step 2: the Sutra seed recurses into an L-node directed
acyclic graph whose edges carry the eight karaka + discourse relations
(KARTR, KARMAN, KARANA, SAMPRADANA, APADANA, ADHIKARANA, SAMBANDHA, HETU).

Key property: the layer is *permutation equivariant* over nodes in the early
strata (Sanskrit/Lithuanian have case-governed free word order) so the same
graph yields the same representation regardless of surface linear order;
the stratum-conditioned linearizer (diachronic_linearizer.py) is what ties
word order down later.

All neural parts are raw torch.nn (no pretrained anything), graph walk is
iterative message passing over a DAG in topo order (no autoregressive
decoding, no causal masking anywhere).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import ie_dlen.config as C


class KarakaEdgeEmbedding(nn.Module):
    """Embeds the 8 karaka edge classes into relational feature space."""

    def __init__(self, d_model=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.embed = nn.Embedding(C.NUM_KARAKA + 1, d)  # +1 for EDGE_ROOT
        self.case_embed = nn.Embedding(C.NUM_CASES_SK + 1, d)  # +1 for -1 verb

    def forward(self, karaka_ids, case_ids):
        # -1 sentinels (EDGE_NULL verb node / caseless verb) map to the
        # reserved extra embedding slots instead of negative indices.
        k = torch.where(karaka_ids < 0,
                        torch.full_like(karaka_ids, C.NUM_KARAKA), karaka_ids)
        c = torch.where(case_ids < 0,
                        torch.full_like(case_ids, C.NUM_CASES_SK), case_ids)
        return self.embed(k) + self.case_embed(c)


class EquivariantMessagePassing(nn.Module):
    """One round of karaka-typed message passing over a DAG.

    Message from j -> i depends only on the RELATION class e_ij and node
    features, so for any permutation pi of node indices:
        f(pi X, pi E) = pi f(X, E)                       (equivariance)
    which preserves the case-governed free word order property.
    """

    def __init__(self, d_model=None, n_heads=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.d = d
        self.n_heads = n_heads if n_heads is not None else 4
        self.edge_embed = nn.Linear(d, self.n_heads * 3)  # q,k,v per head
        self.norm = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.edge_projection = nn.Linear(d, d)

    def forward(self, h, edges, karaka_ids):
        """h: (L, d) node feats; edges: (2, DE) child<-parent pairs;
        karaka_ids: (L,) edge relation per node (or -1 for roots).
        """
        L, d = h.shape
        aggr = torch.zeros_like(h)
        if edges.numel() == 0:
            return self.norm(h + self.mlp(h))
        parent = edges[0]
        child = edges[1]
        proj = self.edge_projection(h)
        # gather messages with relation-weighted scaling
        rel = F.one_hot((karaka_ids + 1).clamp(min=0),
                        num_classes=C.NUM_KARAKA + 1).to(h.dtype)  # (L, R+1)
        rel_parent = rel[parent]                                # (DE, R+1)
        rel_child = rel[child]
        w = (rel_parent * rel_child).sum(-1, keepdim=True) + 1.0  # (DE,1)
        msg = proj[parent] * w                                   # relation-typed
        scatter_idx = child.unsqueeze(1).expand(-1, d)
        aggr = aggr.index_put((child,), msg, accumulate=True) \
            if child.numel() > 0 else aggr
        h_new = self.norm(h + self.mlp(aggr))
        return h_new


def expand_sutra_recursive(z_sutra, depth=3):
    """Recursively expand a (1->4->16->64) Sutra tree into graph scaffolding.

    z_sutra: (d,) seed vector. depth: number of expansions (2 => 1+4+16).
    Returns (n_nodes, parent_index_list) where parent[i] = index in the
    immediately previous level, -1 for the root.
    """
    parents = [-1]
    level = [0]
    n = 1
    for _ in range(depth):
        new_level = []
        for p in level:
            for k in range(C.NODE_DEPTH_MULT):
                new_level.append(len(parents))
                parents.append(p)
        level = new_level
        n += len(new_level)
    return n, parents


class KarakaGraphNet(nn.Module):
    """Full representation stack: seed -> unfolded graph -> equivariant GNN."""

    def __init__(self, d_model=None, depth=3, rounds=2):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.d = d
        self.depth = depth
        self.rounds = rounds
        self.edge_embed = KarakaEdgeEmbedding(d)
        self.passing = nn.ModuleList(
            [EquivariantMessagePassing(d) for _ in range(rounds)])
        self.seed_proj = nn.Linear(d, d)

    def unfold(self, z_sutra):
        """z_sutra (d,) -> (n_nodes, parents list, node_feats (n,d))."""
        n, parents = expand_sutra_recursive(z_sutra, depth=self.depth)
        node_feats = self.seed_proj(
            z_sutra.unsqueeze(0).expand(n, -1).contiguous())
        return n, parents, node_feats

    def forward(self, z_sutra, karaka_ids, case_ids, edges=None):
        """Run equivariant rounds on the unfolded karaka graph.

        karaka_ids/case_ids: LongTensor (n,). If edges is None the recursive
        tree topology from unfold() is used.
        Returns final node_feats (n, d).
        """
        n, parents, h = self.unfold(z_sutra)
        if edges is None:
            pl = torch.tensor(parents, dtype=torch.long, device=h.device)
            child = torch.arange(n, device=h.device)
            # edges: parent -> child pairs; drop the root (parent == -1)
            keep = pl >= 0
            edges = torch.stack([pl[keep], child[keep]], dim=0)
        edge_feat = self.edge_embed(karaka_ids, case_ids)
        for layer in self.passing:
            h = layer(h, edges, karaka_ids)
        return h + edge_feat
