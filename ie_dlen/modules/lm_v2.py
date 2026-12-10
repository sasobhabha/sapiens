"""ByteLLMV2 (lm_v2.py) — improved from-scratch autoregressive byte LLM.

Upgrades over the v1 ByteLLM (same from-scratch rules: raw torch only, no
pretrained weights, no tokenizers):

  * RoPE rotary relative positions — no learned position table, so the
    context window no longer clips generated text (the root cause of the
    v1 sliding-window positional-index crash under prompt continuation).
  * RMSNorm pre-norm blocks + QK-norm for stable higher-LR training.
  * SwiGLU feed-forward (better quality per parameter than GELU MLP).
  * Grouped-query attention (4x smaller KV matrices, faster decode).
  * Tied token-embedding/unembedding weights + a zero-initialised
    unigram-bias head (learns byte frequencies almost immediately from
    a cheap vector instead of burning gradient on the full matrix).
  * Scale: 8 layers x d=320, ctx=320 (v1: 6 x 256, ctx=160).
  * Trainer: linear warmup + cosine decay, larger batch.

ROLE CONSTRAINT unchanged (spec): the package's generative CFM backbone
stays non-autoregressive and mask-free; THIS class is the DetectGPT
sampling/scoring surrogate LLM exactly like lm_scorer.ByteLLM.

No f-strings anywhere.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_VOCAB = 256
DEFAULT_D_MODEL = 320
DEFAULT_N_LAYER = 8
DEFAULT_N_HEAD = 8
DEFAULT_N_KV = 2
DEFAULT_CTX = 320
ROPE_BASE = 10000.0


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RMSNorm(nn.Module):
    """Root-mean-square norm with a learned scale (no mean subtraction)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        ms = x.float().pow(2).mean(-1, keepdim=True) + self.eps
        x = x * torch.rsqrt(ms).to(x.dtype)
        return x * self.scale


def _rope_cos_sin(pos, half, device):
    """pos: (T,) integer positions -> (cos, sin) each (T, half)."""
    inv = 1.0 / (ROPE_BASE ** (
        torch.arange(0, half, device=device, dtype=torch.float32) / half))
    ang = pos.to(device=device, dtype=torch.float32).unsqueeze(-1) * inv
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, pos):
    """Rotate x (B, H, T, dh) by the positions pos (T,)."""
    half = x.shape[-1] // 2
    cos, sin = _rope_cos_sin(pos, half, x.device)
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class GroupedAttention(nn.Module):
    """Grouped-query causal self-attention with RoPE and QK-norm."""

    def __init__(self, d_model, n_head, n_kv, dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0 and n_head % n_kv == 0
        self.n_head = n_head
        self.n_kv = n_kv
        self.d_head = d_model // n_head
        self.group = n_head // n_kv
        self.q_proj = nn.Linear(d_model, n_head * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.o_proj = nn.Linear(n_head * self.d_head, d_model, bias=False)
        self.q_norm = RMSNorm(self.d_head)
        self.k_norm = RMSNorm(self.d_head)
        self.drop = nn.Dropout(dropout)

    def _split(self, x, h):
        B, T, _ = x.shape
        return (x.view(B, T, h, self.d_head).transpose(1, 2))

    def forward(self, x, pos, kv=None):
        B, T, _ = x.shape
        q = self._split(self.q_proj(x), self.n_head)
        k = self._split(self.k_proj(x), self.n_kv)
        v = self._split(self.v_proj(x), self.n_kv)
        q = apply_rope(self.q_norm(q), pos)
        k = apply_rope(self.k_norm(k), pos)
        if self.n_kv != self.n_head:
            k = k.repeat_interleave(self.group, dim=1)
            v = v.repeat_interleave(self.group, dim=1)
        if kv is not None:
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if kv is None:
            mask = torch.tril(torch.ones(
                T, T, device=x.device, dtype=torch.bool))
            att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(y), (k, v)


class SwiGLU(nn.Module):
    """Gated FFN: out = W_o( silu(W(x)) * G(x) )."""

    def __init__(self, d_model, hidden):
        super().__init__()
        self.w = nn.Linear(d_model, hidden, bias=False)
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.o = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x):
        return self.o(F.silu(self.w(x)) * self.gate(x))


class V2Block(nn.Module):
    def __init__(self, d_model, n_head, n_kv, hidden, dropout=0.0):
        super().__init__()
        self.n1 = RMSNorm(d_model)
        self.attn = GroupedAttention(d_model, n_head, n_kv, dropout)
        self.n2 = RMSNorm(d_model)
        self.ff = SwiGLU(d_model, hidden)

    def forward(self, x, pos, kv=None):
        a, new_kv = self.attn(self.n1(x), pos, kv)
        x = x + a
        x = x + self.ff(self.n2(x))
        return x, new_kv


class ByteLLMV2(nn.Module):
    """Improved byte-level autoregressive LLM (same public interfaces as
    ByteLLM: forward_logits / log_probs / token_logprob / sample)."""

    def __init__(self, vocab=DEFAULT_VOCAB, d_model=DEFAULT_D_MODEL,
                 n_layer=DEFAULT_N_LAYER, n_head=DEFAULT_N_HEAD,
                 n_kv=DEFAULT_N_KV, ctx=DEFAULT_CTX, dropout=0.0):
        super().__init__()
        hidden = int(round(8.0 / 3.0 * d_model / 64.0)) * 64
        self.vocab = vocab
        self.ctx = ctx
        self.n_layer = n_layer
        self.tok = nn.Embedding(vocab, d_model)
        self.blocks = nn.ModuleList(
            [V2Block(d_model, n_head, n_kv, hidden, dropout)
             for _ in range(n_layer)])
        self.ln_f = RMSNorm(d_model)
        self.bias = nn.Parameter(torch.zeros(vocab))

    # ------------------------------------------------------------------
    # forward paths
    # ------------------------------------------------------------------
    def forward_logits(self, seq, past_len=0):
        T = seq.shape[1]
        pos = torch.arange(past_len, past_len + T, device=seq.device)
        h = self.tok(seq)
        for blk in self.blocks:
            h, _ = blk(h, pos)
        return F.linear(self.ln_f(h), self.tok.weight) + self.bias

    def log_probs(self, seq):
        return F.log_softmax(self.forward_logits(seq), dim=-1)

    def token_logprob(self, seq):
        lp = self.log_probs(seq)
        return lp.gather(-1, seq.unsqueeze(-1)).squeeze(-1)

    # ------------------------------------------------------------------
    # decode path (KV cache over GLOBAL rotary positions + sliding trim)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def decode_logits(self, seq, cache, gpos):
        """seq (B, T_small) continues a prefix whose last token was at
        global position gpos - 1. cache: per block (k, v) where keys were
        rotated at their own global positions. Returns
        (last_logits, new_cache, gpos_new = gpos + T)."""
        T = seq.shape[1]
        if cache is not None and cache[0][0].shape[2] + T > self.ctx:
            keep = max(self.ctx - T, 0)
            cache = [(k[:, :, -keep:], v[:, :, -keep:]) for k, v in cache]
        pos = torch.arange(gpos, gpos + T, device=seq.device)
        h = self.tok(seq)
        new_cache = []
        for blk, kv in zip(self.blocks,
                           cache if cache is not None
                           else [None] * self.n_layer):
            h, new_kv = blk(h, pos, kv)
            new_cache.append(new_kv)
        logits = F.linear(self.ln_f(h), self.tok.weight) + self.bias
        return logits, new_cache, gpos + T

    # ------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, seq_len, batch, temperature=1.0, top_k=None,
               prefix=None, device=None):
        """Autoregressive draws with O(1)-per-token KV cache. Same
        signature/semantics as ByteLLM.sample (prefix optional)."""
        self.eval()
        device = device or default_device()
        if prefix is None:
            prefix = torch.randint(0, self.vocab, (batch, 1), device=device)
        prev = prefix.to(device)
        out = prev
        cache = None
        gpos = 0
        for i in range(seq_len):
            feed = out if i == 0 else out[:, -1:]
            logits, cache, gpos = self.decode_logits(feed, cache, gpos)
            logits = logits[:, -1, :]
            probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
            if top_k is not None and top_k < probs.shape[-1]:
                topv, topi = probs.topk(top_k, dim=-1)
                keep = torch.zeros_like(probs).scatter_(1, topi, topv)
                probs = keep / keep.sum(-1, keepdim=True)
            nxt = torch.multinomial(probs, 1)
            out = torch.cat([out, nxt], dim=1)
            if i == 0:
                gpos = prev.shape[1]
        return out


_ARANGE_CACHE = {}


def get_data(flat, batch, ctx, dev, lo=None, jitter=0):
    """Vectorized batch window gather from a 1D token tensor."""
    n = flat.numel()
    max_start = n - ctx - 1
    if max_start <= 0:
        raise RuntimeError("corpus slice too small to train on")
    src_dev = flat.device
    if jitter > 0:
        if lo is None:
            lo = int(torch.randint(0, max_start, (1,)).item())
        offsets = torch.randint(-jitter, 1, (batch,), device=src_dev)
        starts = torch.clamp(lo + offsets, 0, max_start)
    else:
        starts = torch.randint(0, max_start, (batch,), device=src_dev)
    key = (ctx, src_dev)
    ar = _ARANGE_CACHE.get(key)
    if ar is None:
        ar = torch.arange(ctx, dtype=torch.long, device=src_dev).unsqueeze(0)
        _ARANGE_CACHE[key] = ar
    idx = starts.unsqueeze(1) + ar
    out = flat[idx]
    if out.device != dev or out.dtype != torch.long:
        out = out.to(dev, dtype=torch.long, non_blocking=True)
    return out


def train_byte_llm_v2(model, flat_ids, steps, lr=4e-4, batch=10,
                      seq_win=None, warmup=80, log_every=50):
    """CE training: linear warmup then cosine decay; random shifted
    windows; grad-clipped AdamW (betas 0.9/0.95, wd 0.1)."""
    seq_win = seq_win or model.ctx
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    n = flat_ids.numel()
    if n <= seq_win + 1:
        raise RuntimeError("corpus slice too small to train on")
    dev = next(model.parameters()).device
    flat = flat_ids.reshape(-1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    model.train()
    for step in range(steps):
        warm = min(1.0, (step + 1) / max(warmup, 1))
        for g in opt.param_groups:
            g["lr"] = lr * (0.05 + 0.95 * warm) \
                if step < warmup else sched.get_last_lr()[0]
        y = get_data(flat, batch, seq_win, dev, jitter=seq_win // 4)
        logits = model.forward_logits(y[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab),
                               y[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            print("  v2 step {:4d}  ce {:.4f}  lr {:.2e}".format(
                step, loss.item(),
                opt.param_groups[0]["lr"]), flush=True)
    model.eval()
    return model
