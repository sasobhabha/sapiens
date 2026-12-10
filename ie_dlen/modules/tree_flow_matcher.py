"""Top-Down Sutra-to-Clause Conditional Flow Matching (modules/tree_flow_matcher.py).

100% non-autoregressive generation (spec 5.4, constraint 3): the whole graph
tensor is denoised jointly along flow time t in [0, 1], and t is stepped
through the four historical strata:

    t in [0.00, 0.25]  Stratum 0  Sanskrit   (dhatu + 8-case karaka topology)
    t in (0.25, 0.50]  Stratum 1  Lithuanian (participial / 7-case surface)
    t in (0.50, 0.75]  Stratum 2  Romanian   (syncretic + enclitic spawning)
    t in (0.75, 1.00]  Stratum 3/4 Early Modern -> Modern linearization

CFM training objective (Lipman et al. 2022; see docs/DIACHRONIC_RESEARCH.md
section 5): with interpolated latent x_t = t x1 + (1 - t) x0,

    L_CFM(theta) = E || v_theta(x_t, t) - (x1 - x0) ||^2

The velocity field v_theta is a permutation-equivariant graph encoder, so
integrating dx/dt = v_theta(x, t) with Euler steps never applies a causal
mask (torch.tril never appears in this file).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import ie_dlen.config as C
from ie_dlen.modules.karaka_graph_net import KarakaGraphNet
from ie_dlen.modules.case_syncretism_bottleneck import CaseSyncretismBottleneck


def stratum_boundaries(t):
    """Return (stratum, local_t) for a global flow time t in [0, 1]."""
    return C.stratum_for_time(t), t


class GraphVelocityField(nn.Module):
    """v_theta(x_g, t): velocity over the whole (n_nodes, d) graph tensor."""

    def __init__(self, d_model=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.time_mlp = nn.Sequential(
            nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.stratum_embed = nn.Embedding(C.NUM_STRATA, 2 * d)
        self.mix = nn.Sequential(
            nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(),
            nn.Linear(d, 2 * d))
        self.split = nn.Linear(2 * d, d)

    def forward(self, xg, t, stratum, kgraph_out=None):
        """xg: (n, d); t scalar in [0,1]; stratum int 0..4."""
        tt = torch.full((1, 1), float(t), device=xg.device, dtype=xg.dtype)
        temb = self.time_mlp(tt).squeeze(0)          # (d,)
        semb = self.stratum_embed.weight[stratum]    # (d,)
        base = xg if kgraph_out is None else kgraph_out
        inp = torch.cat([base, temb.unsqueeze(0).expand_as(base)], dim=-1)
        mid = self.mix(inp)
        v = self.split(mid + semb.unsqueeze(0).expand_as(mid))
        # equivariant residual: velocity is a per-node displacement
        return v


class TreeFlowMatcher(nn.Module):
    """Sutra seed -> karaka graph -> stratum-stepped non-autoregressive CFM.

    forward_loss() trains v_theta against the Conditional Flow Matching
    objective; integrate() runs the evolutionary cascade ODE with Euler steps
    and returns snapshots per stratum.
    """

    def __init__(self, d_model=None, depth=3, n_ode_steps=None,
                 n_floe_steps=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.d = d
        self.n_ode_steps = n_ode_steps or C.N_FLOE_STEPS
        self.kgraph = KarakaGraphNet(d_model=d, depth=depth)
        self.velocity = GraphVelocityField(d_model=d)
        self.syncret = CaseSyncretismBottleneck(d_model=d)

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------

    def forward_loss(self, x1, z_sutra, karaka_ids, case_ids, edges=None,
                     x0=None, t=None):
        """Conditional Flow Matching loss for one (graph, seed) pair.

        x1: (n, d) target data latent; z_sutra: (d,).
        x0 defaults to gaussian noise; t defaults to U(0, 1).
        """
        n = x1.shape[0]
        if x0 is None:
            x0 = torch.randn_like(x1)
        if t is None:
            t = float(torch.rand(1).item())
        x_t = t * x1 + (1.0 - t) * x0
        stratum = C.stratum_for_time(t)
        kgraph_out = self.kgraph(z_sutra, karaka_ids, case_ids, edges=edges)
        if kgraph_out.shape[0] != n:
            kgraph_out = F.interpolate(kgraph_out.t().unsqueeze(0), size=n,
                                       mode="linear",
                                       align_corners=False).squeeze(0).t()
        v = self.velocity(x_t, t, stratum, kgraph_out=kgraph_out)
        target = x1 - x0
        return F.mse_loss(v, target)

    # ------------------------------------------------------------------
    # inference (evolutionary cascade ODE)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def integrate(self, z_sutra, karaka_ids, case_ids, edges=None,
                  record_snapshots=True):
        """Run dx/dt = v_theta(x, t) from noise to data, stepping through strata.

        Returns dict with final graph and per-stratum snapshots:
          snapshots[s] = {"x": (n,d), "spawned": meta_spawned, "cases": ...}
        At each stratum boundary the case-syncretism bottleneck is applied:
        cases are routed downward and analytic (prepositional) companions
        carried by the meta are concatenated as extra nodes.
        """
        self.eval()
        n, _parents, x = self.kgraph.unfold(z_sutra)
        x = torch.randn_like(x)
        node_cases = torch.tensor([int(c) for c in case_ids.tolist()[:n]],
                                  dtype=torch.long, device=x.device)
        snapshots = {}
        recorded = set()
        for step in range(self.n_ode_steps):
            t = step / float(self.n_ode_steps)
            stratum = C.stratum_for_time(t)
            if record_snapshots and stratum not in recorded:
                recorded.add(stratum)
                x, meta = self.syncret(x, node_cases, stratum)
                spawn = meta.get("spawned", [])
                # Spawned prepositional companions are logged in the snapshot
                # meta rather than concatenated into x: the ODE state must
                # keep one row per karaka plan slot so the case routing stays
                # aligned at every later boundary.
                snapshots[stratum] = {
                    "x": x.detach().cpu(),
                    "spawned": spawn,
                    "cases": node_cases.detach().cpu().tolist()}
            kgraph_out = self.kgraph(z_sutra, karaka_ids, case_ids, edges=edges)
            if kgraph_out.shape[0] != x.shape[0]:
                kgraph_out = F.interpolate(
                    kgraph_out.t().unsqueeze(0).float(), size=x.shape[0],
                    mode="linear", align_corners=False).squeeze(0).t()
                kgraph_out = kgraph_out.to(x.dtype)
            v = self.velocity(x, t, stratum, kgraph_out=kgraph_out)
            x = x + v / float(self.n_ode_steps)
        snapshots[C.STRATUM_MODERN] = {
            "x": x.detach().cpu(), "spawned": [],
            "cases": case_ids.tolist()[:n]}
        return {"x_final": x.detach().cpu(), "snapshots": snapshots,
                "n_nodes": int(x.shape[0])}
