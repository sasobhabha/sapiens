"""Stratum-0 invariant root space + Ktavatu/Lrt/Vibhakti bilinear operators
(modules/dhatu_root_space.py).

Holds the frozen DhatuRootSpace R_0 in R^{N_roots x d_root} seeded with
Paninian dhatus (kR 'do', as 'be', gam 'go', dA 'give', bhU 'become' ...)
and the VerbParadigmEncoder that converts (root, tense, prayoga, voice,
person/number) queries into Ktavatu / Lrt / laT surface feature embeddings —
strictly enforcing spec constraint 4: past-active queries return Ktavatu
forms, future queries return Lrt forms, and any a-augment form is rejected.
"""

import torch
import torch.nn as nn

import ie_dlen.config as C


class DhatuRootSpace(nn.Module):
    """The invariant root space: an embedding table of Paninian dhatus.

    After Stratum-0 training the weights are frozen (spec constraint via
    freeze_all()); transitions s -> s+1 never touch this table.
    """

    def __init__(self, d_root=None):
        super().__init__()
        d_root = d_root if d_root is not None else C.D_ROOT
        self.d_root = d_root
        self.roots = list(C.DHATU_ROOTS)
        self.num_roots = len(self.roots)
        self.root_to_idx = {r: i for i, r in enumerate(self.roots)}
        self.embed = nn.Embedding(self.num_roots, d_root)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.05)

    def freeze_all(self):
        for p in self.parameters():
            p.requires_grad = False

    def frozen_state_dict(self):
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    def assert_unchanged_against(self, reference, atol=0.0):
        """Strict Test-4 check: 100% unchanged weights vs. a reference copy."""
        for key, value in reference.items():
            if not torch.equal(self.state_dict()[key], value):
                return False
        return True

    def lookup(self, root_name):
        if root_name not in self.root_to_idx:
            raise ValueError("unknown dhatu {!r}".format(root_name))
        idx = torch.tensor([self.root_to_idx[root_name]], dtype=torch.long)
        return self.embed(idx).squeeze(0)

    def forward(self, root_ids):
        return self.embed(root_ids)


class OrtelianCaseOperators(nn.Module):
    """Bilinear vibhakti operators M_c acting on dhatu root vectors.

    The spec (5.2.1) calls for a full 8 x d x d synthetic operator tensor:
        h_node^(0) = M_c^(0) r_dhatu,  c in {Nom, Acc, Ins, Dat, Abl, Gen, Loc, Voc}
    realized here as per-case bilinear maps W_c in R^{d x d} plus biases.
    """

    def __init__(self, d_root=None, rank=None):
        super().__init__()
        d = d_root if d_root is not None else C.D_ROOT
        rank = rank if rank is not None else C.CASE_TENSOR_RANK
        self.num_cases = C.NUM_CASES_SK
        # factorized M_c = U_c V_c^T with rank-r bottleneck R^{d x r} x R^{r x d}
        self.case_u = nn.Parameter(torch.randn(self.num_cases, d, rank) * 0.05)
        self.case_v = nn.Parameter(torch.randn(self.num_cases, rank, d) * 0.05)
        self.case_b = nn.Parameter(torch.zeros(self.num_cases, d))

    def freeze_all(self):
        for p in self.parameters():
            p.requires_grad = False

    def operator(self, case_idx=None):
        """Return the (num_cases, d, d) bilinear operator tensor M_c."""
        M = torch.einsum("cir,cro->cio", self.case_u, self.case_v)
        if case_idx is None:
            return M
        return M[case_idx]

    def forward(self, root_vecs, case_indices):
        """Apply the bilinear case operator per node.

        root_vecs: (B, d) or (d,); case_indices: LongTensor of case ids.
        If len(case_indices) != B, root_vecs are broadcast (cloned) to match,
        so a single dhatu vector can fan out over all 8 vibhakti.
        Returns (N, d) node vectors, one per case index.
        """
        if not torch.is_tensor(case_indices):
            case_indices = torch.tensor(case_indices, dtype=torch.long)
        if case_indices.dim() == 0:
            case_indices = case_indices.view(1)
        if root_vecs.dim() == 1:
            root_vecs = root_vecs.unsqueeze(0)
        B = root_vecs.shape[0]
        N = case_indices.shape[0]
        if N != B:
            root_vecs = root_vecs.unsqueeze(1).expand(B, N, -1).reshape(-1,
                                                                        root_vecs.shape[-1]) if N > B else root_vecs[:N]
            B = N
        M = self.operator()                        # (num_cases, d, d)
        Mc = M[case_indices]                       # (B, d, d)
        h = torch.einsum("bd,bdo->bo", root_vecs, Mc) + self.case_b[case_indices]
        return h


class VerbParadigmEncoder(nn.Module):
    """Encodes tense/prayoga/voice queries into feature embeddings using the
    verified paradigm tables (strict spec constraint 4).

    query_past_active() returns ONLY Ktavatu forms; query_future() returns
    ONLY Lrt forms; anything containing an a-augment is rejected (AssertionError)
    before it can reach the network.
    """

    def __init__(self, codec=None):
        super().__init__()
        self.codec = codec

    # -- strict validators ----------------------------------------------------

    @staticmethod
    def validate_ktavatu(forms, context="ktavatu"):
        C_banned = set(C.BANNED_AUGMENTED_FORMS)
        for w in forms:
            if w.lower() in C_banned:
                raise AssertionError(
                    "Stratum-0 violation ({}): a-augmented form {!r} is NOT a "
                    "Ktavatu member".format(context, w))
            if w.lower().startswith("a") and w[1:2] and w.lower() != "asti" \
                    and w[1].islower() and w[:1] == "a" and len(w) > 3 \
                    and w[1] in set("kgjctdbp") and "_" not in w:
                # a real Ktavatu form never starts with the augment a+stop
                raise AssertionError(
                    "Stratum-0 violation ({}): suspected augment in {!r}"
                    .format(context, w))
        return True

    def query_past_active(self, root="kR", voice=None):
        """Strict Stratum-0 past-active query: Ktavatu surface forms only."""
        forms = []
        table = C.PARADIGM_KTAVATU
        if voice == "m" or voice is None:
            forms = [v for k, v in sorted(table.items()) if k.startswith("m_")]
        elif voice == "f":
            forms = [v for k, v in sorted(table.items()) if k.startswith("f_")]
        elif voice == "n":
            forms = [v for k, v in sorted(table.items()) if k.startswith("n_")]
        else:
            raise ValueError("voice must be m/f/n/None")
        self.validate_ktavatu(forms, context="query_past_active")
        return forms

    def query_future(self, root="kR", prayoga=None):
        """Strict Stratum-0 future query: Lrt surface forms only, per prayoga."""
        if prayoga == C.PRAYOGA_ATMANE:
            forms = list(C.PARADIGM_LRT_ATMANE.values())
        elif prayoga == C.PRAYOGA_PARASMAI:
            forms = list(C.PARADIGM_LRT_PARASMAI.values())
        elif prayoga == C.PRAYOGA_UBHAYA or prayoga is None:
            forms = list(C.PARADIGM_LRT_PARASMAI.values()) + \
                list(C.PARADIGM_LRT_ATMANE.values())
        else:
            raise ValueError("prayoga must be P/A/U/None")
        self.validate_ktavatu(forms, context="query_future")
        return forms

    def query_periphrastic_future(self):
        """luT periphrastic future (kartA'smi paradigm; also augment-free)."""
        forms = list(C.PARADIGM_LUT.values())
        self.validate_ktavatu(forms, context="query_periphrastic_future")
        return forms

    def query_present(self, prayoga=None):
        forms = []
        if prayoga == C.PRAYOGA_PARASMAI:
            forms = list(C.PARADIGM_LATA_PARASMAI.values())
        elif prayoga == C.PRAYOGA_ATMANE:
            forms = list(C.PARADIGM_LATA_ATMANE.values())
        elif prayoga is None:
            forms = list(C.PARADIGM_LATA_PARASMAI.values()) + \
                list(C.PARADIGM_LATA_ATMANE.values()) + \
                list(C.PARADIGM_LATA_PASSIVE.values())
        self.validate_ktavatu(forms, context="query_present")
        return forms

    # -- embedding --------------------------------------------------------------

    def encode_forms(self, forms, codec=None):
        codec = codec if codec is not None else self.codec
        if codec is None:
            raise ValueError("VerbParadigmEncoder needs an articulatory codec")
        vecs = [codec.embed_word(w) for w in forms]
        return torch.stack(vecs, dim=0)
