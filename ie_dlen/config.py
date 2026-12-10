"""Stratum configuration for the Indo-European Diachronic Linguistic Evolution Network (IE-DLEN).

Encodes the hyperparameters, articulatory feature dimensions, and the
Karaka / Case / Stratum enums across the five evolutionary strata:

  Stratum 0: Paninian Sanskrit (8 vibhakti, Ktavatu / Lrt paradigms)
  Stratum 1: Conservative Balto-Slavic bridge (Lithuanian, 7 cases)
  Stratum 2: Balkan Romance bridge (Latin -> Romanian, syncretic + enclitic)
  Stratum 3: Early Modern analytic Philological bridge
  Stratum 4: Contemporary high-burstiness target language

No f-strings are used anywhere in this repository (use .format() / %).
"""

import math


# ---------------------------------------------------------------------------
# Strata
# ---------------------------------------------------------------------------

STRATUM_SANSKRIT = 0
STRATUM_LITHUANIAN = 1
STRATUM_ROMANIAN = 2
STRATUM_EARLY_MODERN = 3
STRATUM_MODERN = 4

NUM_STRATA = 5

STRATUM_NAMES = {
    STRATUM_SANSKRIT: "Sanskrit",
    STRATUM_LITHUANIAN: "Lithuanian",
    STRATUM_ROMANIAN: "Romanian",
    STRATUM_EARLY_MODERN: "EarlyModern",
    STRATUM_MODERN: "Modern",
}

# Flow-matching time quartiles (Stratum-0 denoising -> Modern linearization).
STRATUM_TIME_BOUNDS = [
    (0.00, 0.25, STRATUM_SANSKRIT),
    (0.25, 0.50, STRATUM_LITHUANIAN),
    (0.50, 0.75, STRATUM_ROMANIAN),
    (0.75, 1.00, STRATUM_EARLY_MODERN),  # Early Modern -> Modern share the tail
]


def stratum_for_time(t):
    """Map a flow time t in [0, 1] onto its diachronic stratum index."""
    for lo, hi, s in STRATUM_TIME_BOUNDS:
        if lo <= t <= hi:
            return s
    return STRATUM_MODERN


# ---------------------------------------------------------------------------
# Paninian cases (vibhakti) — full 8-case synthetic inventory of Stratum 0
# ---------------------------------------------------------------------------

CASE_NOM = 0
CASE_ACC = 1
CASE_INS = 2
CASE_DAT = 3
CASE_ABL = 4
CASE_GEN = 5
CASE_LOC = 6
CASE_VOC = 7

CASE_NAMES = [
    "Nom", "Acc", "Ins", "Dat", "Abl", "Gen", "Loc", "Voc",
]
NUM_CASES_SK = 8

# Lithuanian 7-case system: Ablative merged into Genitive (Balto-Slavic).
NUM_CASES_LT = 7
ABL_MERGES_INTO_GEN = True

# Romanian 3-form syncretic system: Nom_Acc, Gen_Dat, Voc (+ analytic PPs).
NUM_CASES_RO = 3
CASE_RO_NOM_ACC = 0
CASE_RO_GEN_DAT = 1
CASE_RO_VOC = 2
CASE_RO_NAME = [
    "Nom_Acc", "Gen_Dat", "Voc",
]

# Lithuanian case index = Sanskrit case index with Ablative dropped.
# Sanskrit Ablative (4) is absorbed by Genitive (5).
LT_CASE_FROM_SK = {
    CASE_NOM: 0,
    CASE_ACC: 1,
    CASE_INS: 2,
    CASE_DAT: 3,
    CASE_GEN: 4,
    CASE_LOC: 5,
    CASE_VOC: 6,
}
SK_CASE_FOR_LT = {
    0: CASE_NOM, 1: CASE_ACC, 2: CASE_INS, 3: CASE_DAT,
    4: CASE_GEN, 5: CASE_LOC, 6: CASE_VOC,
}
# Sanskrit Ablative (index 4 in SK_CASE_FOR_SK ordering) maps to Lt Genitive.
SK_ABLATIVE = CASE_ABL
LT_GENITIVE = 4

# Romanian index: cases whose synthetic marking disappears and must spawn a
# prepositional node (analytic spawner). Instrumental / Ablative / Locative
# collapse: Ins->cu, Abl->de la, Loc->in/la, Dat/Gen -> Gen_Dat suffix + la/de.
ROMANIAN_PREPOSITIONS = {
    CASE_INS: "cu",
    CASE_ABL: "de la",
    CASE_LOC: "in",
}

# Enclitic definite article operators (stratum 2), spawner emits these on a
# host noun vector: masculine sg Nom-Acc -ul, Gen-Dat -ului, masc pl -ii/-ilor.
ENCLITIC_ARTICLES = {
    "m_sg_nomacc": "ul",
    "m_sg_gendat": "ului",
    "m_pl_nomacc": "ii",
    "m_pl_gendat": "ilor",
    "f_sg_nomacc": "a",
    "f_sg_gendat": "ei",
    "f_pl_nomacc": "ele",
    "f_pl_gendat": "elor",
    "n_sg_nomacc": "ul",
    "n_pl_nomacc": "ele",
}

# Romanian pre-analytic role vocabulary heads used by the linearizer.
ROMANIAN_ROLES = {
    CASE_INS: "cu",
    CASE_ABL: "de la",
    CASE_LOC: "in",
    CASE_DAT: "la",
    CASE_GEN: "de",
}

# Strata 3/4: synthetic cases replaced by prepositions/analytics.
ENGLISH_PREPOSITIONS = {
    CASE_INS: "with",
    CASE_ABL: "from",
    CASE_LOC: "in",
    CASE_DAT: "to",
    CASE_GEN: "of",
}

# ---------------------------------------------------------------------------
# Paninian Karaka relations (A.1.4.23-45) + discourse edges
# ---------------------------------------------------------------------------

KARAKA_NAMES = [
    "KARTR",        # agent (kartR)
    "KARMAN",       # patient / object
    "KARANA",       # instrument
    "SAMPRADANA",   # recipient / dative
    "APADANA",      # source / ablative
    "ADHIKARANA",   # locus / locative
    "SAMBANDHA",    # possessive / genitive
    "HETU",         # cause
]
NUM_KARAKA = 8

KARAKA_TO_CASE = {
    # default vibhakti assignment per Panini (A.1.4.42-45, 2.3.2-2.3.36)
    "KARTR": CASE_NOM,
    "KARMAN": CASE_ACC,
    "KARANA": CASE_INS,
    "SAMPRADANA": CASE_DAT,
    "APADANA": CASE_ABL,
    "ADHIKARANA": CASE_LOC,
    "SAMBANDHA": CASE_GEN,
    "HETU": CASE_ABL,
}

EDGE_ROOT = 0          # clause root (dhatu / finite verb)
EDGE_NULL = -1         # no edge

# ---------------------------------------------------------------------------
# Tense / lakAra & prayoga enums (strict Stratum-0 grammar, Whitney-verified)
# ---------------------------------------------------------------------------

# 10 lakAras (tense/mood formations):
#   laT present, la\u00f1 imperfect, lu\u00f1 aorist, liT perfect,
#   loT imperative, li\u00f1 potential/benedictive, luT periphrastic future,
#   lRT simple future, lRN conditional, let Vedic subjunctive.
LAKARA_NAMES = ["laT", "laN", "luN", "liT", "loT", "liN", "luT", "lrtT",
                "lrnN", "let"]
# which lakAras take the la-gaNa augment 'a-' (imperfect/aorist/conditional)
AUGMENTED_LAKARAS = {"laN", "luN", "lrnN"}

# prayogas (voices) — pada assignment:
#   parasmaipada (P, "for another"), Atmanepada (A, "for oneself"),
#   ubhayapada (U, both).
PRAYOGA_PARASMAI = "P"
PRAYOGA_ATMANE = "A"
PRAYOGA_UBHAYA = "U"

TENSE_PAST_ACTIVE = 0    # Ktavatu (kRtavAn paradigm)
TENSE_FUTURE = 1         # lRT  (kariSyati paradigm)
TENSE_PRESENT = 2        # laT  (karoti / kurute paradigm)
TENSE_PAST_PASSIVE = 3   # Kta  (kRta)

# --- Ktavatu (past active participle, krtavant- declension), verified via
#     Wiktionary "kRtavat" entry (declines like the -avant- class):
#     masc nom sg kRtavAn, acc sg kRtavantam, ins sg kRtavatA, dat sg kRtavate,
#     abl/gen sg kRtavataH, loc sg kRtavati; fem nom kRtavatI; neuter kRtavat.
PARADIGM_KTAVATU = {
    "m_nom_sg": "kRtavAn", "m_acc_sg": "kRtavantam", "m_ins_sg": "kRtavatA",
    "m_dat_sg": "kRtavate", "m_abl_sg": "kRtavataH", "m_gen_sg": "kRtavataH",
    "m_loc_sg": "kRtavati", "m_voc_sg": "kRtavaN",
    "f_nom_sg": "kRtavatI", "n_nom_sg": "kRtavat", "n_acc_sg": "kRtavat",
}

# --- lRT future of kR, parasmaipada — verified against Wiktionary "kariSyati":
#     active: kariSyati / kariSyataH / kariSyanti,
#             kariSyasi / kariSyathaH / kariSyatha,
#             kariSyAmi / kariSyAvaH / kariSyAmaH
#     Atmanepada: kariSyate / kariSyete / kariSyante, kariSyase / kariSyethe /
#     kariSyadhve, kariSye / kariSyAvahe / kariSyAmahe
PARADIGM_LRT_PARASMAI = {
    "3_sg": "kariSyati", "3_du": "kariSyataH", "3_pl": "kariSyanti",
    "2_sg": "kariSyasi", "2_du": "kariSyathaH", "2_pl": "kariSyatha",
    "1_sg": "kariSyAmi", "1_du": "kariSyAvaH", "1_pl": "kariSyAmaH",
}
PARADIGM_LRT_ATMANE = {
    "3_sg": "kariSyate", "3_du": "kariSyete", "3_pl": "kariSyante",
    "2_sg": "kariSyase", "2_du": "kariSyethe", "2_pl": "kariSyadhve",
    "1_sg": "kariSye", "1_du": "kariSyAvahe", "1_pl": "kariSyAmahe",
}
# periphrastic future (luT): agent noun karta + finite as
PARADIGM_LUT = {
    "1_sg": "kartA'smi", "2_sg": "kartA'si", "3_sg": "kartA",
    "3_du": "kartArau", "3_pl": "kartAraH",
}

# --- laT present of kR (class 8, ubhayapada — verified against Wiktionary "karoti":
#     active: karoti / kurutaH / kurvanti, karoSi / kuruthaH / kurutha,
#     karomi / kurvaH / kurmaH
#     Atmanepada: kurute / kurvAte / kurvate, kuruSe / kurvAthe / kurudhve,
#     kurve / kurvahe / kurmahe
#     passive (kriyate-formation): kriyate / kriyete / kriyante ...
PARADIGM_LATA_PARASMAI = {
    "3_sg": "karoti", "3_du": "kurutaH", "3_pl": "kurvanti",
    "2_sg": "karoSi", "2_du": "kuruthaH", "2_pl": "kurutha",
    "1_sg": "karomi", "1_du": "kurvaH", "1_pl": "kurmaH",
}
PARADIGM_LATA_ATMANE = {
    "3_sg": "kurute", "3_du": "kurvAte", "3_pl": "kurvate",
    "2_sg": "kuruSe", "2_du": "kurvAthe", "2_pl": "kurudhve",
    "1_sg": "kurve", "1_du": "kurvahe", "1_pl": "kurmahe",
}
PARADIGM_LATA_PASSIVE = {
    "3_sg": "kriyate", "3_du": "kriyete", "3_pl": "kriyante",
    "2_sg": "kriyase", "2_du": "kriyethe", "2_pl": "kriyadhve",
    "1_sg": "kriye", "1_du": "kriyAvahe", "1_pl": "kriyAmahe",
}

# --- liN potential (optative): kuryAt / kuryAtAm / kuryuH ...
PARADIGM_LIN_OPTATIVE_PARASMAI = {
    "3_sg": "kuryAt", "3_du": "kuryAtAm", "3_pl": "kuryuH",
    "2_sg": "kuryAH", "2_du": "kuryAtam", "2_pl": "kuryAta",
    "1_sg": "kuryAm", "1_du": "kuryAva", "1_pl": "kuryAma",
}
PARADIGM_LIN_OPTATIVE_ATMANE = {
    "3_sg": "kurvIta", "3_du": "kurvIyAtAm", "3_pl": "kurvIran",
    "2_sg": "kurvIthAH", "2_du": "kurvIyAtAm", "2_pl": "kurvIdhvam",
    "1_sg": "kurvIya", "1_du": "kurvIvahi", "1_pl": "kurvImahi",
}

# --- loT imperative: karotu / kurutAm / kurvantu; kuru(2sg)
PARADIGM_LOT_IMPERATIVE = {
    "3_sg": "karotu", "3_du": "kurutAm", "3_pl": "kurvantu",
    "2_sg": "kuru", "2_du": "kurutAm", "2_pl": "kuruta",
    "1_sg": "karavANi", "1_du": "karavAva", "1_pl": "karavAma",
}

# --- laT present of as (copula): asmi/asi/asti; dual svaH/sthaH/staH;
#     plural smaH/sTha/santi (Whitney, Roots p. 187)
PARADIGM_AS_LATA = {
    "1_sg": "asmi", "2_sg": "asi", "3_sg": "asti",
    "1_du": "svaH", "2_du": "sthaH", "3_du": "staH",
    "1_pl": "smaH", "2_pl": "sTha", "3_pl": "santi",
}

# --- liT perfect (no augment): cakAra / cakratuH / cakruH
PARADIGM_LIT_PERFECT = {
    "3_sg": "cakAra", "3_du": "cakratuH", "3_pl": "cakruH",
    "2_sg": "cakartha", "1_sg": "cakAra",
}

# Banned (augmented) imperfect/aorist/conditional laN/luN/lRN forms of kR / gam /
# bhU / dA — their presence in any Ktavatu / lRT query must raise AssertionError.
BANNED_AUGMENTED_FORMS = [
    "akarot", "akaroH", "akaravam", "akurvan", "akuruta", "akurvata",
    "agacchat", "agacchaT", "agamamI", "abhavat", "abhavaT", "abhavaH",
    "akarSat", "akarSAT", "akariSyat", "akariSyata", "adAsinn", "adadat",
]

# --- Vibhakti declensions (8 cases x 3 numbers), verified via Wiktionary
#     "rAma" masculine/neuter a-stem: singular rAmaH/ rAmam / rAmeNa / rAmAya /
#     rAmAt / rAmasya / rAme / rAma; dual rAmau|...; plural rAmAH / rAmAn / rAmaiH
#     / rAmebhyaH / rAmebhyaH / rAmANAm / rAmeSu / rAmAH.
PARADIGM_RAMAH_M = {
    "Nom": ["rAmaH", "rAmau", "rAmAH"],
    "Acc": ["rAmam", "rAmau", "rAmAn"],
    "Ins": ["rAmeNa", "rAmAbhyAm", "rAmaiH"],
    "Dat": ["rAmAya", "rAmAbhyAm", "rAmebhyaH"],
    "Abl": ["rAmAt", "rAmAbhyAm", "rAmebhyaH"],
    "Gen": ["rAmasya", "rAmayoH", "rAmANAm"],
    "Loc": ["rAme", "rAmayoH", "rAmeSu"],
    "Voc": ["rAma", "rAmau", "rAmAH"],
}
# Feminine rAmA a-stem: rAmA / rAmAm / rAmayA / rAmAyai / rAmAyAH / rAmAyAH /
# rAmAyAm / rAme (+ loc.pl rAmAsu)
PARADIGM_RAMAA_F = {
    "Nom": ["rAmA", "rAme", "rAmAH"],
    "Acc": ["rAmAm", "rAme", "rAmAH"],
    "Ins": ["rAmayA", "rAmAbhyAm", "rAmAbhiH"],
    "Dat": ["rAmAyai", "rAmAbhyAm", "rAmabhyaH"],
    "Abl": ["rAmAyAH", "rAmAbhyAm", "rAmabhyaH"],
    "Gen": ["rAmAyAH", "rAmayoH", "rAmANAm"],
    "Loc": ["rAmAyAm", "rAmayoH", "rAmAsu"],
    "Voc": ["rAme", "rAme", "rAmAH"],
}
# Neuter a-stem: Nom/Acc sg/du/pl: rAmam / rAme / rAmANi
PARADIGM_RAMAM_N = {
    "Nom": ["rAmam", "rAme", "rAmANi"],
    "Acc": ["rAmam", "rAme", "rAmANi"],
    "Ins": ["rAmeNa", "rAmAbhyAm", "rAmaiH"],
    "Dat": ["rAmAya", "rAmAbhyAm", "rAmebhyaH"],
    "Abl": ["rAmAt", "rAmAbhyAm", "rAmebhyaH"],
    "Gen": ["rAmasya", "rAmayoH", "rAmANAm"],
    "Loc": ["rAme", "rAmayoH", "rAmeSu"],
    "Voc": ["rAma", "rAme", "rAmANi"],
}

# Stratum-0 roots (dhatu) seeded into DhatuRootSpace.
DHATU_ROOTS = [
    "kR",     # do / make (kavalu: PIE *kWer-)
    "as",     # be / exist (PIE *h1es-) -- Sanskrit asti ~ Lithuanian esti
    "gam",    # go (PIE *gWem-)
    "dA",     # give (PIE *deh3-)
    "bhU",    # become (PIE *bWeu-)
    "vid",    # know (PIE *Weid-)
    "pat",    # fall (PIE *pet-)
    "kar",    # befall (PIE *kor-)
]

# Stratum-0 nouns: word, gloss, gender (m/f/n), stem class.
NOUN_STEMS_SK = [
    ("deva", "god", "m"),
    ("jIva", "life-being", "m"),
    ("aSva", "horse", "m"),
    ("satam", "hundred", "n"),
    ("nakti", "night", "f"),
    ("vasu", "good", "n"),
]

# Cognate triads across strata (SK, LT, RO, EN or SK, LT, EN) for Test 2.
COGNATE_SETS = {
    "as_be": {
        STRATUM_SANSKRIT: "asti",
        STRATUM_LITHUANIAN: "esti",
        STRATUM_ROMANIAN: "este",
        STRATUM_MODERN: "is",
    },
    "dyaus_god": {
        STRATUM_SANSKRIT: "deva",
        STRATUM_LITHUANIAN: "dievas",
        STRATUM_ROMANIAN: "zeu",
        STRATUM_MODERN: "deity",
    },
    "sata_hundred": {
        STRATUM_SANSKRIT: "satam",
        STRATUM_LITHUANIAN: "simtas",
        STRATUM_ROMANIAN: "suta",
        STRATUM_MODERN: "hundred",
    },
    "asva_horse": {
        STRATUM_SANSKRIT: "asva",
        STRATUM_LITHUANIAN: "asva",
        STRATUM_MODERN: "equine",
    },
    "jiva_living": {
        STRATUM_SANSKRIT: "jiva",
        STRATUM_LITHUANIAN: "gyvas",
        STRATUM_MODERN: "alive",
    },
}

# -----------------------------------------------------------------------
# Articulatory features (Paninian pratyahara, 24-D)
# -----------------------------------------------------------------------
# Feature layout (index -> articulatory channel):
#  0-4    place: KanThya(velar) TAlavya(palatal) MUrdhanya(retroflex)
#               Dantya(dental) OSThya(labial)
#  5      ghoSa    (voicing)
#  6      mahAprANa (aspiration)
#  7      anusvAra  (nasality)
#  8      sibilance
#  9-12   vowel: height(low mid high), backness(front mid back) -- compressed to
#         three slots: height(9) backness(10) roundness(11)
#  12     length (dhIrgha)
#  13     retroflex flap / r-colored
#  14     lateral
#  15     gemination
#  16     pitch accent (udAtta svarita)
#  17     stop/plosive manner
#  18     sonorant manner
#  19     semivowel (y v r l)
#  20     visarga / h
#  21     vowel vs consonant
#  22     diacritic / case-marker slot
#  23     sandhi boundary slot
ARTICULATORY_DIM = 24
BYTE_FEATURE_DIM = 8     # 1D-CNN over UTF-8 bytes: channels
PLACE_VELAR = 0
PLACE_PALATAL = 1
PLACE_RETROFLEX = 2
PLACE_DENTAL = 3
PLACE_LABIAL = 4


# ---------------------------------------------------------------------------
# Network hyperparameters
# ---------------------------------------------------------------------------

D_MODEL = 64            # latent node embedding width
D_ROOT = 32             # dhatu root vector width (N_roots x D_ROOT frozen)
DBHATU_ROOT_SPACE = D_ROOT
N_MAX_NODES = 64        # max graph nodes in unfolding (1 -> 4 -> 16 -> 64)
N_MAX_EDGES = 128
NODE_DEPTH_MULT = 4     # 1 -> 4 -> 16 -> 64

N_FLOE_STEPS = 16       # ODE integration steps (Euler)
SEED_DIM = D_MODEL

# Sound-law transport
SINKHORN_ITERS = 12
CAYLEY_SCALE = 0.1      # init scale of skew matrix S

# Case operators
CASE_TENSOR_RANK = 32   # bilinear case operator rank

# Trainer
TRAIN_ITERS = 8
LR = 1e-2
SEED = 1337

# Curvature / stealth
CURV_SAMPLES = 32       # samples for curvature expectation
ENTROPY_MIN = 0.9
BURSTINESS_TARGET = 22.0  # variance floor of sentence lengths
DETECT_MIN_SENTS = 6

# Vocabulary limits for byte-level surface codec
MAX_WORD_BYTES = 24


def default_device():
    return "cpu"
