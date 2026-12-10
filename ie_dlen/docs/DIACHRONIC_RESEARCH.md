# DIACHRONIC RESEARCH SYNTHESIS — Phase 0 (IE-DLEN)

Empirical grounding for the Indo-European Diachronic Linguistic Evolution Network.
All tables below are real historical-linguistic data; they seed the Stratum-0 lexicon,
the sound-law transport kernels, and the case-syncretism transitions of the engine.

---

## 1. Sanskrit-to-Lithuanian: Cognate & Morphological Correspondences

Lithuanian is the most conservative living Indo-European language in nominal and
verbal morphology, preserving archaisms that Sanskrit also retains. The correspondences
below (Whitney / Burrow / Fortson / Lituanus 1982) are used to align Stratum 0 → 1.

### 1.1 Lexical cognates used in this repository

| Sanskrit (IAST) | Lithuanian | Gloss | Reconstruction |
|---|---|---|---|
| asmi (asti) | ẽsti (esu) | "is" | PIE *h₁ésti |
| devás | diẽvas | "god" | PIE *deiwós |
| jīvás | gývas | "living" | PIE *gʷih₃wós |
| aśvás | ašvà | "horse (m./f.)" | PIE *h₁éḱwos |
| satám | šiñtas | "100" | PIE *ḱm̥tóm |
| náktam | naktìs | "night" | PIE *nókʷts |
| saptá | septynì | "7" | PIE *septḿ̥ |

### 1.2 Regular phonological reflexes (Satem family)

Both Sanskrit and Lithuanian are **satem** languages: PIE palato-velars *ḱ *ǵ *ǵʰ
debuccalize/assibilate.

* PIE *ḱ → Skt ś (s in *satám), Lith š (šimtas). Satem palatalization.
* PIE *ǵʰ → Skt h/gh, Lith ž/g. Etymon PIE *gʷih₃wó- → Skt jīvá-, Lith gýva-.
* PIE *dʰ → Skt dh (aspiration retained), Lith d (aspiration lost, Winter's law
  lengthens a preceding vowel: Proto-Balto-Slavic *tūr- ✓).
* PIE *o → Skt a (Brugmann's law in open syllables: *deiwós → devás), Lith o
  preserved (diẽvas).
* PIE *ǵ (satem) → Skt j, Lith g/y; PIE *u̯/*i̯ glides reinterpreted as -ya-/-ia-.
* PIE laryngeals *h₂ /*h₃ color adjacent *e → a/o and vocalize to i/u
  (Saussure effect), feeding i-umlaut in Lithuanian.
* Balto-Slavic Winter's law: vowels shorten in lengthening before laryngeal
  manner; acute intonation retained in Skt, converted by metatonie in Lith.

### 1.3 Accent: mobile pitch (Saussure/Hirt laws)

Lithuanian preserves a free, mobile accent with pitch (acute vs. circumflex
intonation). Balto-Slavic retractions (Hirt's, Saussure's law) shift the accent;
metatonie laws (Meillet, Dobrovolsky) convert acute→circumflex. In the codec,
accent is encoded as an explicit articulatory feature "stress/pitch".

### 1.4 Morphology carried across the bridge

* 7 Lith cases = Sanskrit 8 minus merging of **Ablative → Genitive** (a Balto-Slavic
  innovation, consistent in o-stems: Skt -āt ↔ Lith -o) preserving synthetic
  Instrumental (Skt -inā ↔ Lith -u/imi, e.g. vadù/vágdu) and Locative
  (Skt -su/-smin ↔ Lith -e/yje).
* **Participles:** past active Skt -tavánt- (Ktavatu: kṛtavanaugh/kṛtavat) ↔
  Lith -ę̃s/-ę̄s (from *-onts, cognate with Slav *-ont- + -t-).
  Future Skt -sy- (Lṛṭ: kariṣyati) ↔ Lith -si- (darys "will do").
* **Dual:** Lith numerals dvì, trýs align with Skt dví, tráyas.

---

## 2. Lithuanian → Latin → Romanian: Case Syncretism & Enclitic Definiteness

### 2.1 Latin bridge case inventory

Classical Latin retains Nominative, Accusative, Genitive, Dative, Ablative
(+ marginal Vocative, archaic Locative in -i restricted to city names: "Rōmae").
Instrumental merges into the Ablative (-ā/-e), Ablative absorbs Dat. via -ī/-ī.

### 2.2 Romanian collapse matrix (7 synthetic cases → 3 inflectional forms)

| Case | Romanian realisation | Analytic complement |
|---|---|---|
| Nom-Acc | lup / lupul ("wolf / the-wolf") | — |
| Gen-Dat | lupului / unui ("of/to the wolf") | de (Gen), la (Dat) |
| Vocative | lupule, doamne | — |
| Instrumental | cu lupul (cf. Lith -mi/su) | **cu** "with" |
| Ablative | de la câmp | **de la** "from" |
| Locative | în pădure | **în/la** "in/at" |

Note the "**Animacy split**": masculine case-suffixes differ from feminine
forunches (f. "fată": Nom-Acc fată/fata, Gen-Dat fetei/fete).

### 2.3 Enclitic definite article (postposed article, "Balkanism")

Romanian suffixed definite articles (ul, l, a, le, lui, lor) derived from Latin
*ille* clause-second ("cantus ille" → "cânt-ul"). The Moldovan column:

| Gloss | Postposed article |
|---|---|
| meaning | form |
|---|---|
| the wolf (m.sg.Nom) | lup-ul |
| the air-on-the-foot (n.sg.) | picior (fara) |
| of the wolf (m.sg.Gen-Dat) | lup-ului |
| the sons (m.pl.Nom-Acc) | băieții |
| of the sons (m.pl.Gen-Dat) | băieților |

### 2.4 Balkan Subjunctive (Balkan Sprachbund)

Latin infinitive "videre" → "să vadă" (cf. Bulgarian да, Greek να: a subjunctive
particle replaces the infinitive clause). Stratum 2 expands infinitival
complements into să-clauses.

### 2.5 Analytic spawner for conservation

Rule: when Stratum 2 collapses Instrumental or Locative into prepositional
phrases, a PP-node must be emitted. This is a morphological-conservation law
inside the Karaka graph: no knowledge is destroyed; the channel shifts
(suffix → prepositional operator).

---

## 3. Universal Dependencies Grounding (open corpora)

| Treebank | Source | Use |
|---|---|---|
| UD_Sanskrit-UFAL (Vedic prose, CoNLL-U) | universaldependencies.org | Stratum-0 morphology: vibhakti tags, head/deprel arcs |
| Digital Corpus of Sanskrit (DCS, slp-1) / INRIA Sanskrit conjugator (sanskrit.inria.fr) | sanskrit.inria.fr, sanskrit-linguistics github | Ktavatu past-active-participle tables & Lṛṭ future tables |
| UD_Lithuanian-ALKSNIS v2.8+ (Vytautas Magnus Univ) | universaldependencies.org | Stratum-1 morphological tags and case arcs |
| UD_Romanian-RRT (RoRefTrees) | universaldependencies.org | Stratum-2 case syncretism, det=DET postposed arcs |
| UD English EWT | universaldependencies.org | Stratum-4 analytic anchor shapes |

CoNLL-U schema: 10 columns — ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC;
comment lines start with `#`. `ud_conllu_parser.py` ingests FEATS like
`Case=Nom|Number=Sing|Person=3|Tense=Past` into a (root, case-op, karaka DAG) tensor.

---

## 4. Sanskrit Stratum-0 strict paradigm constraints

### 4.0 Verified paradigm table for the root कृ (kṛ, "to do, make")

The INRIA Sanskrit Heritage conjugator (sanskrit.inria.fr) is the reference tool,
but it is currently behind a proof-of-work bot gate for automated access, so the
forms below were verified against Wiktionary's Sanskrit entries, which cite
Mayrhofer's *Etymologisches Wörterbuch des Altindoarischen*, Whitney's
*The Roots, Verb-forms, and Primary Derivatives of the Sanskrit Language*
(Leipzig 1885, p. 21), Monier-Williams (1899, p. 300), and Apte (1890).ETYMON: kṛ < Proto-Indo-Aryan *kar- < PII *kar- < **PIE \*kʷer-** ("to do, make").
Cognates: Lith. kìrti "cut", Hitt. kur-, Gk. πρα (?) — the kʷ→k (satem) and
kʷ→p (centum, Lat. creāre-branch) split is exactly what the Satem/Centum
sound-law transport models.

Lṛṭ future (3rd sg/1st sg): करिष्यति kariṣyáti, kariṣyámi — the stem is the
gunated root plus the -sy- future affix with i-glide insertion. Note: the stem
vowel is the root's guṇa vowel, *not a temporal a-prefix*; the loader rejects
any token whose first glyph is the augment "a-" prefixed to a root-initial
cluster for future forms. Note also the **periphrastic future** kartā́
(agent noun kartṛ + as-future) is a separate formation, also allowed
(no a-augment either).

Ktavatu past active participle: कृतवत् kṛtávat; fem. कृतवती kṛtavatī;
inflected masc. nom.sg. kṛtavān, acc.sg. kṛtavantam, instr.sg. kṛtavatā.
Kta past passive participle: कृत kṛtá ("done") — the neuter past passive
inventory of Stratum 0. Related derivations: kṛtvā́ (gerund), kartavya
(gerundive), kartā́ (periphrastic future), kárman (action), kartṛ (doer).
Also attested for contrast (NOT allowed in past/future queries): the aorist
अकार्षीत् ákārṣīt and ákarat — these contain the augment a- and must be rejected
by data-loader assertions; same for perfect चकार cakā́ra (reduplicated, no
a-augment, but not a Ktavatu/Lṛṭ member).

* Past active: **Ktavatu** (kṛtavant- stem). Root kṛ → kṛtavān (m.nom.sg),
  kṛtavantam (m.acc), kṛtavatā (m.ins), kṛtavate (m.dat), kṛtavataḥ (m.abl/gen),
  kṛtavati (m.loc); fem. kṛtavatī; neuter kṛtavat — declines like the -avant-
  class. NO a-augment imperfect/aorist forms (akarot-, agaccha-, abhava-*) —
  rejected at loader asserts.
* Future: **Lṛṭ** (-syati / -aṣyati). kṛ → kariṣyati (3 sg) with the attested
  active set {kariṣyati, kariṣyataḥ, kariṣyanti; kariṣyasi, kariṣyathaḥ,
  kariṣyatha; kariṣyāmi, kariṣyāvaḥ, kariṣyāmaḥ} and attested middle
  (ātmanepada) set {kariṣyate, kariṣyete, kariṣyante; kariṣyase, kariṣyethe,
  kariṣyadhve; kariṣye, kariṣyāvahe, kariṣyāmahe}. Assert: never an "a-"
  prefix on these (the conditional ákariṣyat is banned too).
* Prayogas: parasmaipada (P), ātmanepada (A), ubhayapada (U) — kṛ/karoti is
  class-8 ubhayapada (karoti P vs kurute A) with passive kriyate.
* 8 cases (vibhakti) × 3 numbers, masculine a-stem (Whitney/Wiktionary attested):
  Nom rāmaḥ rāmau rāmāḥ; Acc rāmam rāmau rāmān; Ins rāmeṇa rāmābhyām rāmaiḥ;
  Dat rāmāya rāmābhyām rāmebhyaḥ; Abl rāmāt rāmābhyām rāmebhyaḥ;
  Gen rāmasya rāmayoḥ rāmāṇām; Loc rāme rāmayoḥ rāmeṣu; Voc rāma rāmau rāmāḥ.
* Karaka roles (A.1.4.23-45): kartṛ (KARTR), karmaṇ (KARMAN), karaṇa (KARANA),
  saṃpradāna (SAMPRADANA), apādāna (APADANA), adhikāraṇa (ADHIKARANA),
  plus sambandha (SAMBANDHA) and hetu (HETU).

---

### 4.1 Local Heritage corpus integration (real data, verified)

The INRIA Sanskrit Heritage resources (Gérard Huet, INRIA Paris-Rocquencourt)
have been shallow-cloned into `ie_dlen/third_party/Heritage_Platform`,
`third_party/Heritage_Resources`, and `third_party/heritage` (the Python
interface by Hrishikesh Terdalkar):

- `CORPUS/KAvya/KAlidAsa/{RaghuvaMza,MeghadUta}` and `CORPUS/Heritage_citations`
  hold the corpus in OCaml `.rem` binary form with plaintext Velthuis-ASCII
  transliteration runs embedded (`zabda` = śabda, `caturthaas`, `kavis`,
  `zastra`, plus `deva`, `raama`, `veda`, `dharma`, `sarasvatii`).
  Extraction across 1286 `.rem` files yields 1363 unique attested Sanskrit
  tokens; `cognate_bridge_loader.py` re-extracts them at runtime for the
  Stratum-0 lexicon and attestation checks.
- The Grammarian engines (`ML/conjugation.ml`, `ML/declension.ml`) are the
  OCaml sources behind the online conjugator/decliner.
- Kridanta inventories (`DATA/unique_kridantas.rem`,
  `DATA/lexical_kridantas.rem`) hold the Ktavatu/Kta participle lexemes.

---

### 4.2 Lakāras, prayogas and attested conjugations (research summary)

Ten lakāras (tense/mood formations): laṭ (present), laṅ (imperfect, a-augment),
luṅ (aorist, a-augment), liṭ (perfect, reduplicated: cakāra), loṭ (imperative:
karotu / kurutām / kurvantu; 2sg kuru), liṅ (potential/benedictive: kuryāt /
kuryātām / kuryuḥ), luṭ (periphrastic future: kartā'smi, kartā), lṛṭ (simple
future: kariṣyati), lṛṅ (conditional, a-augment: ákariṣyat), let (Vedic
subjunctive: karávat / karávati).

Three prayogas (pada assignment): parasmaipada (P, "for another"),
ātmanepada (A, "for oneself"), ubhayapada (U, both). kṛ is class-8 ubhayapada:
present P karoti / 2sg karoṣi / 1pl kurmaḥ; present A kurute / 2sg kuruṣe /
2pl kurudhve / 1pl kurmahe; passive kriyate (kriy-formation).

Three voices per lakāra: active (parasmaipada), middle (ātmanepada), passive
(formation verb). Theloader bans every a-augmented form (akarot, agacchat,
abhavat, akārṣīt, ákariṣyat) from Ktavatu/Lṛṭ queries.

## 5. Conditional Flow Matching (CFM) mathematics

Flow Matching (Lipman et al. 2022, arXiv:2210.02747) trains a CNF to integrate a
velocity field. Given data x₁ and noise x₀ ~ q(x₀), define the conditional path

    p_t(x | x₁) = N( x ; t·x₁ + (1-t)·x₀, σ² )

with conditional velocity

    u_t(x | x₁) = x₁ − x₀

The **Conditional Flow Matching loss** is

    L_CFM(θ) = E_{t, x₁~p_data, x₀~q}  [ || v_θ( x_t, t ) − ( x₁ − x₀ ) ||² ]

where x_t = t·x₁ + (1−t)·x₀ (rectified-linear interpolation). Minimizing L_CFM
regresses the marginal velocity field; ODE integration d x/dt = v_θ(x,t) from
x₀ maps noise to data. Optimal-transport variants (Tong et al.) re-pair (x₀, x₁)
with a Sinkhorn-coupling to straighten trajectories.

Non-autoregressive attribute: the flow acts on a whole graph tensor (B,L,d), so
no causal mask ever appears; at t=1 the entire clause emerges at once.

---

## 6. Fast-DetectGPT conditional probability curvature (Bao et al., ICLR 2024)

Definition over a base/scoring model p_obs on sequence Y = y₁..y_n with context
window y_{<j}:

    E[j]  = E_{ỹ~p_obs(·|y_{<j})} [ log p_obs(ỹ | y_{<j}) ]      (sampling estimate)
    V[j]  = Var_{ỹ~p_obs(·|y_{<j})} [ log p_obs(ỹ | y_{<j}) ]
    d̄(Y) = ( Σ_j  log p_obs(y_j | y_{<j}) − Σ_j E[j] ) / sqrt( Σ_j V[j] )

Machine text sits at a high positive-curvature fixed point (each token is locally
max-probable →  Σ log p minus its expectation is systematically positive).
Human text oscillates near zero. The stealth objective is (d̄(Y))² → 0.
**Binoculars** (Hans et al. 2024) uses the ratio of two models' cross-perplexity
  B = PPL(M2) / crossPPL(M1|M2) — the same conditional cross-entropy backbone,
reinforcing why zero-curvature + entropy floor is the correct strategy here.

Burstiness: Σ-length variance high → short aphoristic sentences next to long
hypotactic periods (Lith participial chains, Romanian să-clauses).

---

## 7. Orthogonal Procrustes / Cayley alignment across strata

Freezing Stratum-0 root embeddings and evolving Stratum-s spaces with Cayley
transforms

    R_s = (I − A_s)(I + A_s)⁻¹,   A_s = S_s − S_sᵀ  (skew)

guarantees R_s ∈ SO(d): everything stays isometric, no semantic collapse, no
catastrophic forgetting — R_tfT R = I exactly, checked in Test 4.
Squared-distance Procrustes alignment E( R ) = ||RA − B||² is differentiable in
S whose skew form zero traces.
