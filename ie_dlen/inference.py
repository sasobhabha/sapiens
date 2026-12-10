"""Evolutionary inference (inference.py): evolve a prompt from a Sutra seed
into a full Karaka graph and step it through the four historical strata to
the modern surface plan (spec section 5.4).

Usage (module): build the trainer, run InferenceEngine.evolve(prompt) and
print the per-stratum snapshots. Verification Test 5 drives this file.
"""

import torch

import ie_dlen.config as C
from ie_dlen.modules.dhatu_root_space import VerbParadigmEncoder


class SutraSeedEncoder(torch.nn.Module):
    """Encodes a prompt string into the compressed Stratum-0 proposition
    vector z_sutra: articulatory byte pooling + root-space anchoring."""

    def __init__(self, codec, d_model=None, d_root=None):
        super().__init__()
        d = d_model if d_model is not None else C.D_MODEL
        self.codec = codec
        self.proj = torch.nn.Linear(C.ARTICULATORY_DIM + C.BYTE_FEATURE_DIM, d)
        self.encoder = VerbParadigmEncoder(codec=codec)

    def forward(self, prompt):
        """prompt: str -> z_sutra (d_model,)."""
        words = [w for w in prompt.split() if w]
        if not words:
            words = [C.DHATU_ROOTS[0]]
        codes = torch.stack([self.codec.embed_word(w) for w in words], dim=0)
        pooled = codes.mean(dim=0)
        z = self.proj(pooled)
        return z


def default_karaka_case_plan(n_nodes, tense=C.TENSE_FUTURE):
    """A canonical Paninian plan for an unfolded clause-like graph:
    node 0 is the dhatu/finite verb (case -1), the rest draw karaka roles
    in canonical order KARTR, KARMAN, KARANA, ... with their default
    vibhakti (spec 5.2: case-forwarded nodes)."""
    plan_k, plan_c = [], []
    for i in range(n_nodes):
        if i == 0:
            plan_k.append(C.EDGE_NULL)
            plan_c.append(-1)
        else:
            k = (i - 1) % C.NUM_KARAKA
            plan_k.append(k)
            plan_c.append(C.KARAKA_TO_CASE[C.KARAKA_NAMES[k]])
    return torch.tensor(plan_k, dtype=torch.long), \
        torch.tensor(plan_c, dtype=torch.long)


class InferenceEngine:
    """End-to-end evolutionary engine (Sutra seed -> Modern surface plan)."""

    def __init__(self, trainer, codec):
        self.trainer = trainer
        self.codec = codec
        self.seed_encoder = SutraSeedEncoder(codec)

    def evolve(self, prompt, record_snapshots=True):
        """Evolve a prompt through Sanskrit -> Lithuanian -> Romanian ->
        Early Modern -> Modern; returns the TreeFlowMatcher output plus the
        z_sutra seed and the Ktavatu/Lrt strict paradigm prelude."""
        z = self.seed_encoder(prompt)
        # the unfolded scaffold has sum_k NODE_DEPTH_MULT**k nodes over
        # kgraph.depth expansions; the karaka/case plan must cover all of them
        grp = self.trainer.flow.kgraph
        m = C.NODE_DEPTH_MULT
        n = sum(m ** k for k in range(grp.depth + 1))
        karaka_ids, case_ids = default_karaka_case_plan(n)
        out = self.trainer.flow.integrate(
            z, karaka_ids, case_ids, record_snapshots=record_snapshots)
        out["z_sutra"] = z.detach()
        out["paradigms"] = {
            "past_active_Ktavatu": self.trainer.paradigm_encoder \
                .query_past_active(),
            "future_Lrt_para": self.trainer.paradigm_encoder.query_future(
                prayoga=C.PRAYOGA_PARASMAI),
            "future_Lrt_atma": self.trainer.paradigm_encoder.query_future(
                prayoga=C.PRAYOGA_ATMANE),
        }
        return out

    def linearize(self, evolved, stratum=C.STRATUM_MODERN):
        """Produce the final surface plan (pointer order + burstiness)."""
        node_vecs = evolved["x_final"]
        plan = self.trainer.linearizer(node_vecs, stratum)
        evolved["surface_plan"] = {
            "order": plan["order"].tolist(),
            "length_mean": float(plan["length_mean"].detach()),
            "length_var": float(plan["length_var"].detach()),
        }
        return evolved


def main():
    torch.manual_seed(C.SEED)
    from ie_dlen.data.phonological_byte_codec import ArticulatoryByteCodec
    from ie_dlen.data.cognate_bridge_loader import CognateBridgeLoader
    from ie_dlen.training.evolutionary_trainer import EvolutionaryTrainer

    codec = ArticulatoryByteCodec()
    loader = CognateBridgeLoader()
    loader.validate_stratum0_paradigms(context="inference-main")
    trainer = EvolutionaryTrainer().eval()
    engine = InferenceEngine(trainer, codec)
    print("=== IE-DLEN evolutionary inference ===")
    print("prompt: 'the god walks into the woods'")
    evolved = engine.evolve("the god walks into the woods")
    evolved = engine.linearize(evolved)
    print("unfolded stratum snapshots:")
    for s in sorted(evolved["snapshots"].keys()):
        snap = evolved["snapshots"][s]
        name = C.STRATUM_NAMES.get(s, str(s))
        print("  stratum {} ({}): {} nodes".format(
            s, name, snap["x"].shape[0]))
        if snap.get("spawned"):
            preps = [sp["prep"] for sp in snap["spawned"] if sp.get("prep")]
            print("    spawned prepositions: {}".format(preps))
    print("surface plan: order={} length_var={:.3f}".format(
        evolved["surface_plan"]["order"], evolved["surface_plan"]["length_var"]))
    print("strict paradigms (Ktavatu / Lrt):")
    for key, forms in evolved["paradigms"].items():
        print("  {}: {}".format(key, forms))
    return evolved


if __name__ == "__main__":
    main()
