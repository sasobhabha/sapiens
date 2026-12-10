"""From-scratch autoregressive LLM (lm_scorer.py) — diagnostic DetectGPT
scorer / sampling model for ie_dlen.

This is a full byte-level transformer decoder LLM implemented from raw
torch (no pretrained weights, no HuggingFace, no tiktoken): learned
embeddings, pre-LayerNorm causal self-attention blocks with GELU MLPs and
a linear head. Autoregressive generation uses an append-only KV cache
(O(1) decode per token).

ROLE CONSTRAINT (spec): inside ie_dlen the generative backbone (the CFM
velocity field in modules/tree_flow_matcher.py) is strictly
non-autoregressive and never applies a causal mask. THIS module is the
language-model counterpart used only as the DetectGPT sampling/scoring
surrogate p_obs (the same diagnostic role as CausalByteObserver in
training/curvature_loss.py): an autoregressive probability model by
definition, its causality is provided by the scanner/prefix structure of
the DetectGPT protocol itself, not by the evolving ODE graph.

No f-strings anywhere.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_VOCAB = 256        # byte-level alphabet
DEFAULT_D_MODEL = 256
DEFAULT_N_LAYER = 6
DEFAULT_N_HEAD = 4
DEFAULT_FF_MULT = 4
DEFAULT_CTX = 160
DEFAULT_DROPOUT = 0.0


def default_device():
    """Auto-select: NVIDIA GPU when available (Jetson CUDA), else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional KV-cache decode.

    Training / full-teacher-forcing path: forward(x) computes strictly
    causal (lower-triangular) attention over [0, T).
    Generation path: forward(x, kv=PAST) attends the new token(s) only
    against the cached prefix keys/values, so each decode step is O(T).
    """

    def __init__(self, d_model, n_head, dropout=DEFAULT_DROPOUT):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

    def _split_heads(self, x):
        B, T, _ = x.shape
        return (x.view(B, T, self.n_head, self.d_head)
                 .transpose(1, 2))                      # (B, H, T, dh)

    def forward(self, x, kv=None):
        """x: (B, T, D). kv: cached (k, v) each (B, H, P, dh) or None.
        Returns (out (B, T, D), new_kv (k, v))."""
        B, T, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q, k, v = (self._split_heads(t) for t in (q, k, v))
        if kv is not None:
            k = torch.cat([kv[0], k], dim=2)
            v = torch.cat([kv[1], v], dim=2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if kv is None:
            # full-sequence mode: strictly causal prefix condition
            T = x.shape[1]
            mask = torch.tril(torch.ones(
                T, T, device=x.device, dtype=torch.bool))
            att = att.masked_fill(~mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = (att @ v).transpose(1, 2).contiguous()      # (B, T, H, dh)
        out = self.resid_drop(self.proj(y.view(B, T, -1)))
        return out, (k, v)


class Block(nn.Module):
    def __init__(self, d_model, n_head, ff_mult=DEFAULT_FF_MULT,
                 dropout=DEFAULT_DROPOUT):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Linear(ff_mult * d_model, d_model),
            nn.Dropout(dropout))

    def forward(self, x, kv=None):
        a, new_kv = self.attn(self.ln1(x), kv)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, new_kv


class ByteLLM(nn.Module):
    """Full autoregressive byte-level LLM p(y_t | y_<t)."""

    def __init__(self, vocab=DEFAULT_VOCAB, d_model=DEFAULT_D_MODEL,
                 n_layer=DEFAULT_N_LAYER, n_head=DEFAULT_N_HEAD,
                 ff_mult=DEFAULT_FF_MULT, ctx=DEFAULT_CTX,
                 dropout=DEFAULT_DROPOUT):
        super().__init__()
        self.vocab = vocab
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(ctx, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, ff_mult, dropout)
             for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def _embed(self, seq, past_len):
        pos = torch.arange(past_len, past_len + seq.shape[1],
                           device=seq.device)
        return self.drop(self.tok(seq) + self.pos(pos).unsqueeze(0))

    def forward_logits(self, seq, past_len=0):
        """seq: (B, T) token ids -> logits (B, T, vocab). No cache."""
        h = self._embed(seq, past_len)
        for blk in self.blocks:
            h, _ = blk(h)
        return self.head(self.ln_f(h))

    def log_probs(self, seq):
        """(B, T) -> log p(y_t | y_<t) full-vocab log-softmax (B, T, vocab).

        Same interface as CausalByteObserver.log_probs so that
        FastDetectGPTCurvature can wrap it directly as p_obs.
        """
        return F.log_softmax(self.forward_logits(seq), dim=-1)

    def token_logprob(self, seq):
        lp = self.log_probs(seq)
        return lp.gather(-1, seq.unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def decode_logits(self, seq, cache):
        """Decode path: seq (B, T_small) continues a cached prefix.
        cache: list per block of (k, v). Returns (last_logits, new_cache).

        Sliding-window semantics: when the cached prefix plus the new
        tokens would exceed ctx, the OLDEST cached positions are dropped
        so positional indices stay inside the learned embedding table
        (the window always spans the last <= ctx tokens).
        """
        if cache is not None:
            past_len = cache[0][0].shape[2]
            if past_len + seq.shape[1] > self.ctx:
                keep = max(self.ctx - seq.shape[1], 0)
                cache = [(k[:, :, -keep:], v[:, :, -keep:])
                         for k, v in cache]
        past_len = 0 if cache is None else cache[0][0].shape[2]
        h = self._embed(seq, past_len)
        new_cache = []
        for blk, kv in zip(self.blocks,
                           cache if cache is not None
                           else [None] * len(self.blocks)):
            h, new_kv = blk(h, kv)
            new_cache.append(new_kv)
        logits = self.head(self.ln_f(h))
        return logits, new_cache

    @torch.no_grad()
    def sample(self, seq_len, batch, temperature=1.0, top_k=None,
               prefix=None, device=None):
        """Autoregressive draws x ~ p^(1/T) with an O(1)-per-token KV cache.

        prefix: optional (B, P) seed tokens; defaults to one random byte.
        Returns (B, seq_len + P).
        """
        self.eval()
        device = device or default_device()
        if prefix is None:
            prefix = torch.randint(0, self.vocab, (batch, 1), device=device)
        prev = prefix.to(device)
        out = prev
        cache = None
        for i in range(seq_len):
            logits, cache = self.decode_logits(out if i == 0
                                               else out[:, -1:],
                                               cache)
            logits = logits[:, -1, :]
            probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
            if top_k is not None and top_k < probs.shape[-1]:
                topv, topi = probs.topk(top_k, dim=-1)
                keep = torch.zeros_like(probs).scatter_(1, topi, topv)
                probs = keep / keep.sum(-1, keepdim=True)
            nxt = torch.multinomial(probs, 1)                  # (B, 1)
            out = torch.cat([out, nxt], dim=1)
        return out


def train_byte_llm(model, flat_ids, steps, lr=3e-4, batch=8, seq_win=None,
                   log_every=50):
    """Cross-entropy LM training over a 1-D LongTensor of byte ids.

    Each step draws batch random shifted windows of the corpus so that the
    full byte LM conditions every position on its own prefix.
    """
    seq_win = seq_win or model.ctx
    n = flat_ids.numel()
    if n <= seq_win + 1:
        raise RuntimeError("corpus slice too small to train on")
    dev = next(model.parameters()).device          # GPU when available
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    model.train()
    for step in range(steps):
        lo = int(torch.randint(0, n - seq_win - 1, (1,)).item())
        xs = []
        for _ in range(batch):
            s0 = max(0, min(n - seq_win - 1,
                            lo + int(torch.randint(-seq_win // 4, 1, (1,)))))
            xs.append(flat_ids[s0:s0 + seq_win])
        y = torch.stack(xs).to(dev)
        logits = model.forward_logits(y[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab),
                               y[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            print("  llm step {:4d}  ce {:.4f}  lr {:.2e}".format(
                step, loss.item(), sched.get_last_lr()[0]), flush=True)
    model.eval()
    return model
