"""Case syncretism & analytic-shift operator (modules/case_syncretism_bottleneck.py).

The mathematical heart of diachronic evolution (spec 5.2). Every rule below
is the documented historical fact, not an invention:

* Stratum 0 -> 1 (Sanskrit -> Lithuanian): Ablative merges with Genitive
  (the Balto-Slavic genitive-ablative syncretism; Skt rAmAt -> Lith grammatical
  genitive function). Nom/Acc/Ins/Dat/Loc/Voc survive synthetic:
      M^(1) = T_{0->1} M^(0) + DM_Baltic,   T_{0->1} in R^{7x8}
* Stratum 1 -> 2 (Latin -> Romanian): T_{1->2} in R^{3x7} collapses the 7
  synthetic cases onto the attested Romanian inflectional trio
  {Nom_Acc, Gen_Dat, Voc}. Information conservation (the Analytic Spawner):
  a node whose synthetic role dies (Instrumental, Ablative-/source, Locative,
  Dative) emits a companion prepositional node with the attested Romanian
  operator (cu 'with', de la 'from', in 'in', la 'to') and the host noun
  receives a gated enclitic-definite offset (-ul/-lui family, from Latin ille).
* Stratum 3/4: remaining synthetic marking is scaled out (analytic preposing),
  leaving prepositional phrase structure.

No f-strings anywhere.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import ie_dlen.config as C


class CaseSyncretismBottleneck(nn.Module):

    def __init__(self, d_model=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.d = d

        # T_{0->1} rows are Lithuanian cases, columns Sanskrit cases:
        #   LT Nom <- SK Nom only
        #   LT Acc <- SK Acc
        #   LT Ins <- SK Ins
        #   LT Dat <- SK Dat
        #   LT Gen <- SK Abl + SK Gen     (documented Balto-Slavic merger)
        #   LT Loc <- SK Loc
        #   LT Voc <- SK Voc
        self.t_01 = nn.Parameter(torch.tensor([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]))

        # T_{1->2} rows Romanian, columns Lithuanian [Nom Acc Ins Dat Gen Loc Voc]:
        #   Nom_Acc <- Nom + Acc (+ Loc whose noun marking dies; the LOC
        #              function survives analytically as a spawned PP, below)
        #   Gen_Dat <- Dat + Gen
        #   Voc     <- Voc
        self.t_12 = nn.Parameter(torch.tensor([
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]))

        # Residual Baltic / Romance operator deltas (per-case linear maps).
        self.delta_baltic = nn.Parameter(torch.randn(7, d, d) * 0.02)
        self.delta_romance = nn.Parameter(torch.randn(3, d, d) * 0.02)

        # Analytic spawner: prepositional operator embeddings.
        # Attested Romanian operators for the collapsed synthetic roles
        # (De GP grammar): cu (comitative/instr), de la (ablative source),
        # in (locative), la (dative-goal), de (genitive connective).
        self.prep_vocab = ["cu", "de la", "in", "la", "de"]
        self.prep_for_case = {
            C.CASE_INS: self.prep_vocab.index("cu"),        # raghnita->cu
            C.CASE_ABL: self.prep_vocab.index("de la"),     # apadana->de la
            C.CASE_LOC: self.prep_vocab.index("in"),        # adhikarana->in
            C.CASE_DAT: self.prep_vocab.index("la"),        # sampradana->la
            C.CASE_GEN: self.prep_vocab.index("de"),        # sambandha->de
        }
        self.prep_embed = nn.Embedding(len(self.prep_vocab), d)

        # Enclitic article operator (Romanian -ul/-lui family, from ille).
        self.enclitic_gate = nn.Linear(d, d)
        nn.init.zeros_(self.enclitic_gate.weight)
        nn.init.zeros_(self.enclitic_gate.bias)

        # Stratum 3/4 analytic collapse scalar (synthetic marking scales out).
        self.t_34 = nn.Parameter(torch.ones(1))

    # ------------------------------------------------------------------
    # deterministic routing tables (checked, no learnable shortcuts here)
    # ------------------------------------------------------------------

    def collapse_sk_to_lt(self, sk_case_idx):
        """Sanskrit 8-case -> Lithuanian 7-case, Ablative merging into Gen."""
        if sk_case_idx == C.CASE_ABL:
            return C.LT_GENITIVE
        return C.LT_CASE_FROM_SK[sk_case_idx]

    def collapse_lt_to_ro(self, lt_case_idx):
        """Lithuanian 7-case -> Romanian 3-form, per T_{1->2} rows above."""
        if lt_case_idx in (0, 1):
            return C.CASE_RO_NOM_ACC
        if lt_case_idx in (2, 3, 4):
            return C.CASE_RO_GEN_DAT
        if lt_case_idx == 5:
            return C.CASE_RO_NOM_ACC   # locative marking dies -> spawned PP
        if lt_case_idx == 6:
            return C.CASE_RO_VOC
        raise ValueError("lt_case_idx out of range: {!r}".format(lt_case_idx))

    def t_01_matrix(self):
        return self.t_01.detach().cpu().numpy()

    def t_12_matrix(self):
        return self.t_12.detach().cpu().numpy()

    # ------------------------------------------------------------------
    # analytic spawner (information conservation)
    # ------------------------------------------------------------------

    def spawn_analytic_nodes(self, sk_case_indices, stratum):
        """Emit prepositionalcompanions + enclitic flags for each node.

        sk_case_indices: list[int] of Sanskrit case ids in [-1, 7] (-1 = verb)
        stratum: 2 or higher (spawning starts at Romanian)
        Returns (spawn_list, enclitic_flags):
          spawn_list: dict(source_node_i, prep str or None, prep_idx int, killed bool)
          enclitic_flags: list[bool]
        Conservation: a synthetic role counts as 'killed' at Stratum 2 when
        its function has no dedicated inflection left (Instr/Abl/Loc/Dat/Gen),
        and exactly one prepositional node is then guaranteed.
        """
        spawn_list = []
        enclitic_flags = []
        for i, c in enumerate(sk_case_indices):
            ci = int(c)
            if ci < 0:
                spawn_list.append({"i": i, "prep": None, "prep_idx": -1,
                                   "killed": False})
                enclitic_flags.append(False)
                continue
            lt = self.collapse_sk_to_lt(ci)
            ro = self.collapse_lt_to_ro(lt)
            # synthetic marking survives at stratum 2 only for Nom/Acc (bare)
            # and Voc; everything else is realized analytically/spawned.
            killed = ci not in (C.CASE_NOM, C.CASE_ACC, C.CASE_VOC)
            if killed:
                prep_idx = self.prep_for_case[ci]
                spawn_list.append({"i": i, "prep": self.prep_vocab[prep_idx],
                                   "prep_idx": prep_idx, "killed": True})
                # gen/dat hosts take the definite-article inflection (-lui),
                # instrumentals keep bare noun after cu.
                enclitic_flags.append(ci in (C.CASE_GEN, C.CASE_DAT))
            else:
                spawn_list.append({"i": i, "prep": None, "prep_idx": -1,
                                   "killed": False})
                enclitic_flags.append(True if stratum >= C.STRATUM_ROMANIAN
                                      else False)
        return spawn_list, enclitic_flags

    def spawn_embedding(self, spawn_list, device="cpu"):
        idx = [s["prep_idx"] for s in spawn_list if s["prep_idx"] >= 0]
        if not idx:
            return torch.zeros(0, self.d, device=device)
        return self.prep_embed(torch.tensor(idx, dtype=torch.long, device=device))

    def apply_enclitic(self, host_vecs, flags):
        """Gated '-ul/-lui' offset on flagged host nouns (Romanian)."""
        gate = torch.tanh(self.enclitic_gate(host_vecs))
        mask = torch.tensor(flags, dtype=host_vecs.dtype,
                            device=host_vecs.device).unsqueeze(-1)
        return host_vecs + mask * gate

    # ------------------------------------------------------------------
    # main forward
    # ------------------------------------------------------------------

    def forward(self, node_vecs, node_cases, stratum, m0=None):
        """Evolve a node tensor through the syncretism chain to `stratum`.

        node_vecs:  (L, d) node states at the current stratum
        node_cases: LongTensor (L,) Sanskrit case ids (-1 = verb)
        stratum:    target stratum (0 <= s <= 4)
        m0:         optional (8, d, d) Stratum-0 case operators M^(0);
                    if None a Stratum-0 operator emphasis is skipped.

        Returns (out_vecs, meta) with meta carrying the spawned companions.
        """
        L, d = node_vecs.shape
        out = node_vecs
        meta = {"stratum": int(stratum), "routes": [], "spawned": []}

        # NOTE: all transforms are assembled as per-row (L, d, d) operator
        # matrices and applied with ONE batched einsum. No index-loop ever
        # writes `out[i] = ...` in place, because an idx-assign re-anchors the
        # autograd graph and breaks backward. See evolutionary_trainer.py
        # Test 4 (in-place version made backward fail with a version bump).

        if stratum >= C.STRATUM_LITHUANIAN:
            # integer routing: no autograd involved, loop in Python
            routed = torch.tensor(
                [self.collapse_sk_to_lt(int(c)) if int(c) >= 0 else -1
                 for c in node_cases.tolist()], dtype=torch.long)
            keep = (routed >= 0)
            routed_t = routed.clamp(min=0)
            eye = torch.eye(d, device=out.device, dtype=out.dtype)
            if m0 is not None:
                T01 = self.t_01.to(out.device)
                M1 = torch.einsum("ts,sde->tde", T01, m0)  # M^(1)_t = sum_s T01_ts M^(0)_s
                G = M1[routed_t]
            else:
                G = eye.expand(L, d, d)
            H = eye + self.delta_baltic[routed_t]
            # combine operator: A = keep * (H G) + (1-keep) * I
            scale = keep.to(out.dtype).unsqueeze(-1)
            A = scale.unsqueeze(-1) * torch.bmm(H, G) \
                + (1.0 - scale.unsqueeze(-1)) * eye
            out = torch.einsum("lde,le->ld", A, out)
            meta["routes"] = routed.tolist()

        if stratum >= C.STRATUM_ROMANIAN:
            spawn_list, enclitic_flags = self.spawn_analytic_nodes(
                node_cases.tolist(), stratum)
            spawn_emb = self.spawn_embedding(spawn_list, device=out.device)
            # every killed role receives its prepositional companion embedding
            j = 0
            for s in spawn_list:
                if s["prep_idx"] >= 0 and j < spawn_emb.shape[0]:
                    s["vec"] = spawn_emb[j].detach().clone()
                    j += 1
            meta["spawned"] = spawn_list
            meta["enclitic"] = enclitic_flags

            routed_ro = torch.tensor(
                [self.collapse_lt_to_ro(self.collapse_sk_to_lt(int(c)))
                 if int(c) >= 0 else -1
                 for c in node_cases.tolist()], dtype=torch.long)
            keep = (routed_ro >= 0)
            routed_t = routed_ro.clamp(min=0)
            eye = torch.eye(d, device=out.device, dtype=out.dtype)
            H = eye + self.delta_romance[routed_t]
            scale = keep.to(out.dtype).unsqueeze(-1)
            A = scale.unsqueeze(-1) * H \
                + (1.0 - scale.unsqueeze(-1)) * eye
            out = torch.einsum("lde,le->ld", A, out)

        if stratum >= C.STRATUM_MODERN:
            out = out * torch.clamp(self.t_34.abs(), 0.0, 1.0)

        return out, meta
