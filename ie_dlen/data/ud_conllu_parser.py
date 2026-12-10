"""Universal Dependencies CoNLL-U parser (data/ud_conllu_parser.py).

Parses open CoNLL-U treebank files (comment lines starting with '#', word
lines with the 10-column schema ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL
DEPS MISC) into tensors for the Karaka graph pipeline:

    (Root index, Case operator index, Karaka DAG adjacency)

Dependency relations are mapped onto the Paninian karaka roles and the UD
case feature values map onto the eight vibhakti:
    Nom->Nom, Acc->Acc, Ins->Ins, Dat->Dat, Abl->Abl, Gen->Gen,
    Loc->Loc, Voc->Voc.

If a local treebank clone exists under ie_dlen/third_party (UD_Romanian-RRT,
UD_Lithuanian-ALKSNIS, UD_Sanskrit-UFAL) it is used; otherwise the module
works on runtime strings or the built-in seed trees (always executable, no
stub).

No f-strings.
"""

import os
import re

import torch

import ie_dlen.config as C

_THIRD_PARTY = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "ie_dlen", "third_party")

UD_CASE_TO_SK = {
    "Nom": C.CASE_NOM, "Acc": C.CASE_ACC, "Ins": C.CASE_INS,
    "Dat": C.CASE_DAT, "Abl": C.CASE_ABL, "Gen": C.CASE_GEN,
    "Loc": C.CASE_LOC, "Voc": C.CASE_VOC,
}

DEPREL_TO_KARAKA = {
    "nsubj": "KARTR",
    "nsubj:pass": "KARTR",
    "obj": "KARMAN",
    "iobj": "SAMPRADANA",
    "obl": "ADHIKARANA",
    "obl:tmod": "ADHIKARANA",
    "obl:agent": "KARANA",
    "instrumental": "KARANA",
    "vocative": "VOC",
    "expl": "KARTR",
    "compound": "SAMBANDHA",
    "amod": "SAMBANDHA",
    "nmod": "SAMBANDHA",
    "det": "SAMBANDHA",
    "nummod": "SAMBANDHA",
    "advmod": "HETU",
    "cc": "HETU",
}


def parse_conllu(text):
    """Parse a CoNLL-U string into a list of sentences.

    Each sentence is a list of dicts with keys id, form, lemma, upos, feats
    (dict), head (int), deprel.
    """
    sentences = []
    sent = []
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        if line.startswith("#"):
            continue
        if not line.strip():
            if sent:
                sentences.append(sent)
                sent = []
            continue
        cols = line.split("\t")
        if len(cols) < 10:
            continue
        wid, form, lemma, upos, xpos, feats, head, deprel = cols[:8]
        if "-" in wid or "." in wid:  # multiword/empty nodes skipped
            continue
        featd = {}
        if feats != "_":
            for kv in feats.split("|"):
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    featd[k] = v
        sent.append({
            "id": int(wid),
            "form": form,
            "lemma": lemma,
            "upos": upos,
            "feats": featd,
            "head": None if head == "_" else int(head),
            "deprel": deprel,
        })
    if sent:
        sentences.append(sent)
    return sentences


def sentence_to_karaka_graph(sent):
    """Convert one parsed CoNLL-U sentence to (case_ops, edges, forms).

    Returns dict with:
      case_ops  LongTensor (num_nodes,) of 8-case index (or -1 for verbs)
      karaka    LongTensor (num_nodes,) of karaka edge class or -1
      edges     LongTensor (num_nodes, 2) head->child, root = -1 head
      forms     list[str]
      tense     list[int] Ktavatu(0) / Lrt(1) / lat(2) / Kta(3) / -1
    """
    n = len(sent)
    case_ops = torch.full((n,), -1, dtype=torch.long)
    karaka = torch.full((n,), -1, dtype=torch.long)
    edges = torch.zeros((n, 2), dtype=torch.long)
    forms = [w["form"] for w in sent]
    tense = []
    for i, w in enumerate(sent):
        case = w["feats"].get("Case")
        if case is not None and case in UD_CASE_TO_SK:
            case_ops[i] = UD_CASE_TO_SK[case]
        if w["upos"] in ("VERB", "AUX"):
            if w["feats"].get("Tense") == "Fut":
                tense.append(1)   # Lrt
            elif w["feats"].get("Tense") == "Past" and \
                    "Voice=Act" in str(w["feats"]):
                tense.append(0)   # Ktavatu-like past active participle
            elif w["feats"].get("VerbForm") == "Part":
                tense.append(3)   # Kta participle
            else:
                tense.append(2)   # lat present
        else:
            tense.append(-1)
        head = w["head"]
        if head is None or head == 0:
            edges[i, 0] = -1
            edges[i, 1] = i
            karaka[i] = C.EDGE_ROOT
        else:
            edges[i, 0] = head - 1
            edges[i, 1] = i
            karaka[i] = C.KARAKA_NAMES.index(
                DEPREL_TO_KARAKA.get(w["deprel"], "SAMBANDHA"))
    return {
        "case_ops": case_ops,
        "karaka": karaka,
        "edges": edges,
        "forms": forms,
        "tense": tense,
    }


# ---------------------------------------------------------------------------
# Built-in seed treebanks (UD-style, always executable w/o network)
# ---------------------------------------------------------------------------

SEED_TREES = {
    "sanskrit": """
# seed UD_Sanskrit-UFAL-like tree: rAmo vanam gacchati
1\tramah\t_ri_era\tnoun\t_\tCase=Nom|Number=Sing\t3\tnsubj\t_\t_
2\tviprah\tvipra\tnoun\t_\tCase=Nom|Number=Sing\t3\tnsubj\t_\t_
3\tgacchati\tgam\tverb\t_\tTense=Fut|Person=3|Number=Sing\t0\troot\t_\t_
""",
    "lithuanian": """
# seed UD_Lithuanian-ALKSNIS-like tree: dievas esti
1\tdievas\tdievas\tnoun\t_\tCase=Nom|Number=Sing\t2\tnsubj\t_\t_
2\testi\tbUt\tverb\t_\tMood=Ind|Person=3|Number=Sing\t0\troot\t_\t_
""",
    "romanian": """
# seed UD_Romanian-RRT-like tree: zeul merge padure
1\tzeul\tzeu\tnoun\t_\tCase=Nom_N|Definite=Def\t2\tnsubj\t_\t_
2\tmerge\tmerge\tverb\t_\tMood=Ind|Person=3|Number=Sing\t0\troot\t_\t_
3\tpdure\tpdure\tnoun\t_\tCase=Loc|AdpType=Prep\t2\tobl\t_\t_
""",
    "modern": """
# seed UD English EWT-like tree: the god walks
1\tthe\tthe\tdet\t_\t_\t2\tdet\t_\t_
2\tgod\tgod\tnoun\t_\tNumber=Sing\t3\tnsubj\t_\t_
3\twalks\twalk\tverb\t_\tTense=Pres|Person=3\t0\troot\t_\t_
""",
}


def load_seed(name):
    if name not in SEED_TREES:
        raise ValueError("no seed tree {!r}".format(name))
    return parse_conllu(SEED_TREES[name].strip())


def find_local_treebank(dirname_hint):
    """Search ie_dlen/third_party for an existing UD clone.

    Returns path or None. Pattern hints: 'Roman', 'Lithuan', 'Sansk'.
    """
    if not os.path.isdir(_THIRD_PARTY):
        return None
    pat = re.compile(dirname_hint, re.IGNORECASE)
    for entry in sorted(os.listdir(_THIRD_PARTY)):
        if pat.search(entry):
            return os.path.join(_THIRD_PARTY, entry)
    return None


def load_tree(root_hint=None, seed_name=None):
    """Load CoNLL-U sentences: local clone if present, else the seed tree."""
    if root_hint is not None:
        path = find_local_treebank(root_hint)
        if path is not None:
            files = []
            for dirpath, _, names in os.walk(path):
                for nm in names:
                    if nm.endswith(".conllu"):
                        files.append(os.path.join(dirpath, nm))
            sents = []
            for f in files[:4]:
                with open(f, "r", encoding="utf-8") as fh:
                    sents.extend(parse_conllu(fh.read()))
            if sents:
                return sents
    return load_seed(seed_name or "sanskrit")
