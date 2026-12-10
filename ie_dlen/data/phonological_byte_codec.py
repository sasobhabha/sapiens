"""Articulatory-Paninian phonological byte codec (data/phonological_byte_codec.py).

Represents surface words at the sub-character level so that Sanskrit, Lithuanian,
Romanian and English words can be compared and transported in a shared phonological
space without any BPE/sentencepiece tokenizer (hard spec constraint 2).

Two complementary representations:

1. cp(c) in R^24: a hand-derived **Paninian Pratyahara articulatory feature
   vector** for each orthographic character across IAST Sanskrit, Lithuanian
   (a, c, e, e, i, s, u, u, z), Romanian (a, a, i, s, t) and English. Feature
   layout follows ie_dlen/config.py (places of articulation: velar/palatal/
   retroflex/dental/labial; voicing; aspiration; nasality; sibilance; vowel
   height/backness/roundness/length; pitch accent; manner classes; sandhi slot).

2. A trainable 1D-CNN over the raw UTF-8 byte sequence, so the network can
   perceive sub-linear regularities (e.g. shared Devanagari byte prefixes, or
   diacritic codepoints in ISO-8859/Latin Extended ranges).

The two are concatenated along the channel axis: code(c) in R^(24+8) per
character-position, and pooled over the word to give a word-level embedding.

No f-strings anywhere.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import ie_dlen.config as C


# ---------------------------------------------------------------------------
# Place-of-articulation helpers building 24-D vectors
# ---------------------------------------------------------------------------

ART = C.ARTICULATORY_DIM  # 24


def _feat(place, voiced, aspirated, nasal, sibilant, height, backness,
          rounded, length, rcol, lateral, geminate, accented, stop,
          sonorant, semivowel, visarga, is_vowel, diacritic, sandhi):
    v = [0.0] * ART
    if place is not None:
        v[place] = 1.0
    v[5] = float(voiced)
    v[6] = float(aspirated)
    v[7] = float(nasal)
    v[8] = float(sibilant)
    v[9] = height        # 0=low 0.5=mid 1=high (or -1 for consonants)
    v[10] = backness     # 0=front 0.5=central 1=back
    v[11] = float(rounded)
    v[12] = float(length)
    v[13] = float(rcol)
    v[14] = float(lateral)
    v[15] = float(geminate)
    v[16] = float(accented)
    v[17] = float(stop)
    v[18] = float(sonorant)
    v[19] = float(semivowel)
    v[20] = float(visarga)
    v[21] = float(is_vowel)
    v[22] = float(diacritic)
    v[23] = float(sandhi)
    return v


# Base articulation table over IAST + Lithuanian + Romanian + English letters.
# place index: 0 velar, 1 palatal, 2 retroflex, 3 dental, 4 labial.
_CHAR_FEATURES = {}


def _reg(chars, **kw):
    for ch in chars:
        _CHAR_FEATURES[ch] = _feat(**kw)


# Vowels (short): height 0/0.5/1, backness 0 front / 1 back.
_reg("aeA", place=None, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=0.0, backness=0.0, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=False,
     semivowel=False, visarga=False, is_vowel=True, diacritic=False, sandhi=False)
_reg("Ai", place=None, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=0.5, backness=0.0, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=False,
     semivowel=False, visarga=False, is_vowel=True, diacritic=False, sandhi=False)
_reg("iu", place=None, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=1.0, backness=0.0, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=False,
     semivowel=False, visarga=False, is_vowel=True, diacritic=False, sandhi=False)
_reg("IoU", place=None, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=1.0, backness=1.0, rounded=True, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=False,
     semivowel=False, visarga=False, is_vowel=True, diacritic=False, sandhi=False)
_reg("e", place=None, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=0.5, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=False,
     semivowel=False, visarga=False, is_vowel=True, diacritic=False, sandhi=False)
_reg("o", place=None, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=0.5, backness=1.0, rounded=True, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=False,
     semivowel=False, visarga=False, is_vowel=True, diacritic=False, sandhi=False)

# R-colored vowel / syllabic r (IAST r, Lithuanian r-syllabic).
_reg("r", place=3, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=0.5, backness=0.5, rounded=False, length=False, rcol=True,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=True,
     semivowel=True, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("l", place=3, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=True, geminate=False, accented=False, stop=False, sonorant=True,
     semivowel=True, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("m", place=4, voiced=True, aspirated=False, nasal=True, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=True,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("n", place=3, voiced=True, aspirated=False, nasal=True, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=True,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("N", place=2, voiced=True, aspirated=False, nasal=True, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=True,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)

# Stops: velar, palatal, retroflex, dental, labial x voiced/voiceless x aspiration
_reg("kg", place=0, voiced=False, aspirated=False, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("gh", place=0, voiced=True, aspirated=True, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("cj", place=1, voiced=False, aspirated=False, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("ptb", place=4, voiced=False, aspirated=False, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("dtd", place=3, voiced=False, aspirated=False, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("bh", place=4, voiced=True, aspirated=True, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("F", place=4, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("v", place=4, voiced=True, aspirated=False, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=True, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=True,
     semivowel=True, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("s", place=3, voiced=False, aspirated=False, nasal=False, sibilant=True,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("S", place=2, voiced=False, aspirated=False, nasal=False, sibilant=True,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("z", place=1, voiced=True, aspirated=False, nasal=False, sibilant=True,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("x", place=1, voiced=False, aspirated=False, nasal=False, sibilant=True,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=True, sonorant=False,
     semivowel=False, visarga=False, is_vowel=False, diacritic=False, sandhi=False)
_reg("H", place=0, voiced=False, aspirated=True, nasal=False, sibilant=False,
     height=-1, backness=0.5, rounded=False, length=False, rcol=False,
     lateral=False, geminate=False, accented=False, stop=False, sonorant=True,
     semivowel=False, visarga=True, is_vowel=False, diacritic=False, sandhi=False)

# Punctuation/space as neutral phonetic fillers.
_reg(" -.,;:!?()", place=None, voiced=False, aspirated=False, nasal=False,
     sibilant=False, height=-1, backness=0.5, rounded=False, length=False,
     rcol=False, lateral=False, geminate=False, accented=False, stop=False,
     sonorant=False, semivowel=False, visarga=False, is_vowel=False,
     diacritic=False, sandhi=True)


def default_feature_table():
    """Return a dict char -> tensor(24,) from the static Paninian table."""
    table = {}
    for ch, vec in _CHAR_FEATURES.items():
        table[ch] = torch.tensor(vec, dtype=torch.float32)
    return table


class ArticulatoryByteCodec(nn.Module):
    """Maps a word string to per-character articulatory features fused with a
    learnable 1D-CNN over raw UTF-8 bytes.

    Output for a word of length L (clipped/padded to max_len): a tensor of
    shape (L, 24 + BYTE_FEATURE_DIM). Also provides a pooled word embedding
    of shape (24 + BYTE_FEATURE_DIM,).
    """

    def __init__(self, max_len=None):
        super().__init__()
        self.max_len = max_len if max_len is not None else C.MAX_WORD_BYTES
        self.art = C.ARTICULATORY_DIM
        self.byte_ch = C.BYTE_FEATURE_DIM
        # byte-level conv: 1 -> byte_ch with receptive field 3
        self.byte_conv = nn.Conv1d(in_channels=1, out_channels=self.byte_ch,
                                   kernel_size=3, padding=1)
        # articulatory mixer (context smoothing, learnable)
        self.art_conv = nn.Conv1d(in_channels=self.art,
                                  out_channels=C.ARTICULATORY_DIM,
                                  kernel_size=3, padding=1,
                                  groups=1, bias=False)
        # seed the articulatory mixer as a center-delta so initial features are
        # faithful to the hand table (identity + small neighbor smoothing)
        with torch.no_grad():
            k = torch.zeros(C.ARTICULATORY_DIM, C.ARTICULATORY_DIM, 3)
            for i in range(C.ARTICULATORY_DIM):
                k[i, i, 1] = 1.0
            self.art_conv.weight.copy_(k)
        self.register_buffer("table_keys", torch.zeros(0, dtype=torch.uint8))
        self.table = default_feature_table()

    def _char_art(self, ch):
        if ch in self.table:
            return self.table[ch]
        # unseen char: fall back to a neutral diacritic-ish vector on the fly
        v = self.table.get(" ")
        if v is None:
            return torch.zeros(ART)
        return v * 0.5 + 0.5 * torch.eye(ART)[C.ARTICULATORY_DIM - 2]

    def encode_word(self, word):
        """Return (art_feats (L,24), byte_seq tensor(1, L)) for one word."""
        word = word[: self.max_len]
        L = len(word)
        feats = torch.stack([self._char_art(w) for w in word], dim=0) \
            if L > 0 else torch.zeros(0, ART)
        raw = word.encode("utf-8")
        byte_t = torch.tensor(list(raw), dtype=torch.float32).unsqueeze(0)  # (1, Nbytes)
        return feats, byte_t

    def forward(self, word):
        """Encode one word to a fixed-width feature map (L, 24+8) -> pooled (32,)."""
        feats, byte_t = self.encode_word(word)
        # byte CNN (padded to L positions)
        L = feats.shape[0]
        if L == 0:
            return torch.zeros(self.art + self.byte_ch)
        b = byte_t
        if b.shape[1] != L:
            b = F.interpolate(b.unsqueeze(0), size=L, mode="linear",
                              align_corners=False).squeeze(0)
        bfeat = self.byte_conv(b.unsqueeze(0))            # (1, byte_ch, L)
        bfeat = bfeat.squeeze(0).transpose(0, 1)          # (L, byte_ch)
        afeat = self.art_conv(feats.transpose(0, 1).unsqueeze(0)).squeeze(0).transpose(0, 1)  # (L,24)
        out = torch.cat([afeat, torch.tanh(bfeat)], dim=-1)  # (L, 32)
        return out

    def embed_word(self, word):
        """Mean-pool the per-character codes to a single (32,) vector."""
        out = self.forward(word)
        if out.dim() == 1:
            return out
        return out.mean(dim=0)
