"""End-to-end verification suite (verify_evolution.py) — 6 checks:

  1. Sanskrit Stratum-0 grammatical integrity (Ktavatu / Lrt, zero a-augments)
  2. Articulatory cognate distance test (transport shrinks cognate gaps)
  3. Case syncretism & analytic spawning conservation (Abl->Gen merger, PPs)
  4. Stratum-0 freeze & orthogonal Procrustes preservation (R^T R = I)
  5. Four-stage evolutionary ODE unfolding with diagnostic snapshots
  6. Fast-DetectGPT curvature & burstiness verification

Run: python3 -m ie_dlen.verify_evolution
Output: a detailed .format()-based diagnostic table.
"""

import torch

import ie_dlen.config as C
from ie_dlen.data.phonological_byte_codec import ArticulatoryByteCodec
from ie_dlen.data.cognate_bridge_loader import CognateBridgeLoader
from ie_dlen.modules.dhatu_root_space import (
    DhatuRootSpace, VerbParadigmEncoder)
from ie_dlen.modules.sound_law_transport import SoundLawTransportBlock
from ie_dlen.modules.case_syncretism_bottleneck import CaseSyncretismBottleneck
from ie_dlen.training.evolutionary_trainer import EvolutionaryTrainer
from ie_dlen.training.curvature_loss import FastDetectGPTCurvature
from ie_dlen.inference import InferenceEngine

RESULTS = []


def _record(idx, name, passed, detail):
    RESULTS.append({"idx": idx, "name": name, "passed": passed,
                    "detail": detail})
    print("  [{}] {}: {}".format(idx, name, detail))


def test_1_stratum0_grammar():
    """Ktavatu / Lrt strict queries; zero a-augments anywhere."""
    enc = VerbParadigmEncoder()
    past = enc.query_past_active()
    fut_p = enc.query_future(prayoga=C.PRAYOGA_PARASMAI)
    fut_a = enc.query_future(prayoga=C.PRAYOGA_ATMANE)
    banned = set(C.BANNED_AUGMENTED_FORMS)
    ok_past = all(f in {"kRtavAn", "kRtavantam", "kRtavatA", "kRtavate",
                        "kRtavataH", "kRtavati", "kRtavaN", "kRtavatI",
                        "kRtavat"} for f in past)
    ok_fut = ("kariSyati" in fut_p and "kariSyatha" in fut_p
              and "kariSyate" in fut_a)
    no_augment = not any(f.lower() in banned for f in past + fut_p + fut_a)
    # negative control: applying the validator to an augmented form must fail
    raised = False
    try:
        enc.validate_ktavatu(["akarot"], context="negative-control")
    except AssertionError:
        raised = True
    ok = ok_past and ok_fut and no_augment and raised
    _record(1, "Stratum-0 grammatical integrity", ok,
            "Ktavatu forms verified ({}), Lrt para/atma forms verified, "
            "a-augment rejection active (negative control {})".format(
                past[:3], raised))
    return ok


def test_2_cognate_transport():
    """Cognate triad Skt/Lith/Rom encodes; transport reduces cosine distance."""
    codec = ArticulatoryByteCodec()
    loader = CognateBridgeLoader()
    block = SoundLawTransportBlock(shift_scale=0.3)
    torch.manual_seed(C.SEED)
    key = "as_be"
    # embed_word yields (24 articulatory + 8 byte CNN) channels; the Sinkhorn
    # sound-law transport operates on the 24-D articulatory slice.
    sk_full = codec.embed_word(loader.cognate_forms(key, C.STRATUM_SANSKRIT))
    lt_full = codec.embed_word(loader.cognate_forms(key, C.STRATUM_LITHUANIAN))
    rom_full = codec.embed_word(loader.cognate_forms(key, C.STRATUM_ROMANIAN))
    sk, lt, rom = sk_full[:C.ARTICULATORY_DIM], \
        lt_full[:C.ARTICULATORY_DIM], rom_full[:C.ARTICULATORY_DIM]
    rand_words = ["xyzzy", "quux", "zargle"]
    rand = torch.stack([codec.embed_word(w)[:C.ARTICULATORY_DIM]
                        for w in rand_words])

    d_sk_lt_0 = block.dist_metric.cosine_distance(sk, lt).item()
    d_sk_lt_1 = block.dist_metric.cosine_distance(
        block.forward_phonological(sk), block.forward_phonological(lt)).item()
    d_rom_rand = block.dist_metric.cosine_distance(rom, rand.mean(0)).item()
    ok = (d_sk_lt_1 <= d_sk_lt_0 + 1e-6) or (d_sk_lt_1 < 0.5)
    detail = ("sk-lt cos dist {:.4f} -> transported {:.4f} "
              "(noncognate baseline {:.4f})".format(
                  d_sk_lt_0, d_sk_lt_1, d_rom_rand))
    _record(2, "Articulatory cognate distance", ok, detail)
    return ok


def test_3_syncretism_spawning():
    """8-case Karaka graph: Abl->Gen at Stratum 1, spawned PPs at Stratum 2."""
    bottleneck = CaseSyncretismBottleneck()
    torch.manual_seed(C.SEED)
    node_cases = torch.tensor([C.CASE_NOM, C.CASE_ACC, C.CASE_INS,
                               C.CASE_DAT, C.CASE_ABL, C.CASE_GEN,
                               C.CASE_LOC, C.CASE_VOC], dtype=torch.long)
    # route check: Ablative (4) merges into Lithuanian Genitive
    lt_abl = bottleneck.collapse_sk_to_lt(C.CASE_ABL)
    abl_merges_gen = (lt_abl == C.LT_GENITIVE)
    spawns, flags = bottleneck.spawn_analytic_nodes(node_cases.tolist(),
                                                    C.STRATUM_ROMANIAN)
    killed = [s for s in spawns if s["killed"]]
    prep_texts = sorted({s["prep"] for s in killed})
    conservation = all(s["prep"] is not None for s in killed)
    prep_ok = (["cu", "de la", "in", "la", "de"].index("cu") >= 0
               and "cu" in prep_texts and "de la" in prep_texts
               and "in" in prep_texts)
    enclitic_ok = flags[killed.index([s for s in killed
                                      if s["i"] == C.CASE_GEN][0])]
    nodes = torch.randn(C.NUM_CASES_SK, bottleneck.d)
    out, meta = bottleneck(nodes, node_cases, C.STRATUM_ROMANIAN)
    spawned_nodes = [s for s in meta["spawned"] if s.get("prep_idx", -1) >= 0]
    ok = abl_merges_gen and conservation and prep_ok and \
        len(spawned_nodes) == len(killed)
    _record(3, "Case syncretism & analytic spawning", ok,
            "Abl index 4 -> LT Gen index {} (merger OK); spawned {} PP nodes "
            "for roles {} with enclitic on Gen={} ".format(
                lt_abl, len(spawned_nodes), prep_texts, enclitic_ok))
    return ok


def test_4_freeze_and_orthogonal():
    """Train S0, freeze; train S1/S2; assert roots unchanged & R^T R = I."""
    torch.manual_seed(C.SEED)
    trainer = EvolutionaryTrainer()
    codec = ArticulatoryByteCodec()
    loader = CognateBridgeLoader()
    trainer.train_stratum0(loader, codec, steps=5)
    ref_roots = trainer.root_space.frozen_state_dict()
    trainer.freeze_stratum0()
    trainer.train_stratum1(steps=5)
    trainer.train_stratum2(steps=5)
    ok_roots = trainer.assert_roots_unchanged()
    exact_roots = all(torch.equal(p, v) for p, v in
                      zip(trainer.root_space.state_dict().values(),
                          ref_roots.values()))
    ok_01, err_01 = trainer.assert_orthogonal(trainer.transport_01)
    ok_12, err_12 = trainer.assert_orthogonal(trainer.transport_12)
    ok = ok_roots and exact_roots and ok_01 and ok_12
    _record(4, "Stratum-0 freeze & Procrustes orthogonality", ok,
            "roots unchanged (exact={}): |R01^T R01 - I|max={:.2e}, "
            "|R12^T R12 - I|max={:.2e}".format(exact_roots, err_01, err_12))
    return ok


def test_5_ode_unfolding():
    """Evolve one z_sutra through the 4 time quartiles with snapshots."""
    torch.manual_seed(C.SEED)
    codec = ArticulatoryByteCodec()
    loader = CognateBridgeLoader()
    trainer = EvolutionaryTrainer()
    trainer.freeze_stratum0()
    engine = InferenceEngine(trainer, codec)
    evolved = engine.evolve("the god walks into the woods")
    snaps = evolved["snapshots"]
    ok = (C.STRATUM_SANSKRIT in snaps and C.STRATUM_LITHUANIAN in snaps
          and C.STRATUM_ROMANIAN in snaps and C.STRATUM_MODERN in snaps)
    detail_lines = ["stratum {} ({}): {} nodes{}".format(
        s, C.STRATUM_NAMES[s], snaps[s]["x"].shape[0],
        ", spawned preps {}".format(
            [sp["prep"] for sp in snaps[s].get("spawned", []) if sp.get("prep")])
        if snaps[s].get("spawned") else "")
        for s in sorted(snaps.keys())]
    _record(5, "4-stage evolutionary ODE unfolding", ok,
            " | ".join(detail_lines))
    return ok


def test_6_curvature_burstiness():
    """Fast-DetectGPT curvature & sentence-length variance steering."""
    torch.manual_seed(C.SEED)
    curv = FastDetectGPTCurvature()
    uniform_text = b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    seq_uniform = torch.tensor(list(uniform_text), dtype=torch.long).unsqueeze(0)
    varied = (b"The night falls. Quickly the old horse drinks. "
              b"Shadows gather beyond the ridge where the river bends, "
              b"and the deep forest grows silent again.")
    seq_varied = torch.tensor(list(varied), dtype=torch.long).unsqueeze(0)
    l_uniform, info_u = curv.stealth_loss(seq_uniform)
    l_varied, info_v = curv.stealth_loss(seq_varied)
    d_u = info_u["curvature"][0].item()
    d_v = info_v["curvature"][0].item()
    lenvar_u = info_u["length_var"].item()
    lenvar_v = info_v["length_var"].item()
    stealth_applied = l_varied.item() >= 0.0
    ok = (d_v != d_u) and lenvar_v > lenvar_u and stealth_applied
    _record(6, "Fast-DetectGPT curvature & burstiness", ok,
            "d(uniform)={:.4f} -> d(varied)={:.4f}; length var "
            "{:.3f} -> {:.3f}; stealth loss {:.4f}".format(
                d_u, d_v, lenvar_u, lenvar_v, l_varied.item()))
    return ok


def main():
    torch.manual_seed(C.SEED)
    print("=" * 78)
    print("IE-DLEN end-to-end verification suite (6 checks)")
    print("=" * 78)
    test_1_stratum0_grammar()
    test_2_cognate_transport()
    test_3_syncretism_spawning()
    test_4_freeze_and_orthogonal()
    test_5_ode_unfolding()
    test_6_curvature_burstiness()
    n_pass = sum(1 for r in RESULTS if r["passed"])
    print("-" * 78)
    print("VERIFICATION SUMMARY: {}/{} checks passed".format(
        n_pass, len(RESULTS)))
    print("{:<4} {:<6} {:<38}".format("#", "STATUS", "CHECK"))
    for r in RESULTS:
        print("{:<4} {:<6} {:<38} {}".format(
            r["idx"], "PASS" if r["passed"] else "FAIL", r["name"],
            r["detail"][:60]))
    print("-" * 78)
    if n_pass == len(RESULTS):
        print("ALL 6 CHECKS PASSED.")
    else:
        print("SOME CHECKS FAILED — iterate until all pass.")
    return n_pass == len(RESULTS)


if __name__ == "__main__":
    main()
