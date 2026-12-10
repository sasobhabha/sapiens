# MASTER SPEC (archived): Indo-European Diachronic Linguistic Evolution Network (IE-DLEN)

Condensed statement of the specification this package implements. The full
research synthesis lives in `ie_dlen/docs/DIACHRONIC_RESEARCH.md`.

## Mission

Build a from-scratch PyTorch architecture (`ie_dlen`) that models diachronic
Indo-European evolution as a chain of strata,

    Stratum 0  Paninian Sanskrit  (8 vibhakti, Root-Karaka kernel, Ktavatu/Lrt)
    Stratum 1  Lithuanian         (7 cases, mobile pitch accent, participles)
    Stratum 2  Latin -> Romanian  (case syncretism + postposed enclitic article)
    Stratum 3  Early Modern analytic prose (prepositions, auxiliaries, periods)
    Stratum 4  Contemporary high-burstiness Modern English

so that the final surface generator inherits deep, non-standard structural
priors (free early-stratum word order, syncretic case bottlenecks, enclitic
spawning, bbox burstiness) instead of the flat uniform statistics that
autoregressive web-LLMs exhibit.

## Hard engineering constraints

1. NO f-strings in any .py file (use .format() / % only).
2. NO pretrained transformers, transformers, tiktoken, sentencepiece, tokenizers.
   All neural modules are raw torch / torch.nn from scratch.
3. NO causal masks in the generative backbone: generation is 100%
   non-autoregressive top-down tree flow matching (never torch.tril).
4. Strict Sanskrit grammar: past-active queries return Ktavatu forms
   (kRtavAn ...), future queries return Lrt forms (kariSyati ...), and an
   automated assertion rejects any a-augment prefix in those paradigms.
5. No stubs, no TODOs: every forward() is implemented and executable.

## Repository layout

    ie_dlen/
    ├── docs/DIACHRONIC_RESEARCH.md        # Phase 0 research synthesis
    ├── config.py                          # hyperparameters / enums
    ├── data/phonological_byte_codec.py    # 24-D articulatory + byte codec
    ├── data/cognate_bridge_loader.py      # parallel corpora loader + strict Skt validators
    ├── data/ud_conllu_parser.py           # CoNLL-U -> (root, case-op, Karaka DAG)
    ├── modules/dhatu_root_space.py        # frozen Stratum-0 root space + bilinear case ops
    ├── modules/sound_law_transport.py     # Cayley transform + Sinkhorn sound-law matrix
    ├── modules/case_syncretism_bottleneck.py  # 8 -> 7 -> syncretic/enclitic collapse
    ├── modules/karaka_graph_net.py        # equivariant DAG attention (order invariant)
    ├── modules/tree_flow_matcher.py       # non-autoregressive CFM over the graph
    ├── modules/diachronic_linearizer.py   # stratum-conditioned pointer linearizer + burstiness
    ├── training/curvature_loss.py         # Fast-DetectGPT zero-curvature + entropy floor
    ├── training/evolutionary_trainer.py   # sequential stratum trainer, Procrustes locked
    ├── inference.py                       # z_sutra -> graph -> 4-stratum evolution -> surface
    └── verify_evolution.py                # 6-check end-to-end verification suite

## Mathematical core

* Sound-law transport between strata: Cayley orthogonal transform
  R = (I - A)(I + A)^{-1}, A = S - S^T skew, R in SO(d); plus a
  Sinkhorn optimal-transport phonological shift over articulatory space.
* Non-autoregressive CFM: rectilinear conditional path x_t = t x1 + (1-t) x0,
  L_CFM = E || v_theta(x_t, t) - (x1 - x0) ||^2, with the ODE stepped through
  quartiles t in [0,.25] Sanskrit -> [.25,.5] Lithuanian -> [.5,.75] Romanian
  -> [.75,1] Modern.
* Case syncretism: learned transition matrices T_{0->1} in R^{7x8}
  (Ablative merges into Genitive) and T_{1->2} in R^{3x7} (Nom_Acc, Gen_Dat,
  Voc), with an analytic spawner that emits prepositional nodes
  (cu / de la / in / la / de) and enclitic definite suffixes whenever a
  synthetic case role collapses, so mutual information with the original
  Karaka role is conserved.
* Stealth objective: Fast-DetectGPT conditional probability curvature
  d(Y) = (sum log p(y_j) - sum E[log p(~y)]) / sqrt(sum Var[log p(~y)]) driven
  to 0, Shannon entropy floor H >= H_min, and sentence-length variance floor
  (burstiness).

## Verification suite (python -m ie_dlen.verify_evolution)

1. Stratum-0 grammatical integrity (Ktavatu / Lrt, zero a-augments)
2. Articulatory cognate distance (transport shrinks Skt/Lith/Rom cognate gaps)
3. Case syncretism + analytic spawning information conservation
4. Stratum-0 freeze + Procrustes orthogonality (R^T R = I, weights unchanged)
5. Four-stage evolutionary ODE unfolding with intermediate snapshots
6. Fast-DetectGPT curvature & burstiness convergence
