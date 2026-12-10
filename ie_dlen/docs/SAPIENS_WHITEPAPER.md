# Sapiens: AI, Pre-Humanized

**Ground-Up Evolutionary Byte-Level Language Modeling**

---

## Abstract

Modern large language models typically begin pretraining on uncurated web scrapes using subword tokenizers (BPE/Unigram) and rely on post-hoc alignment to approximate human-like expression. **Sapiens** takes the opposite approach: it is trained from the ground up along the evolutionary arc of human language—from highly inflected ancestral and classical Indo-European texts into modern English—using a tokenizer-free, byte-level Transformer architecture (`ByteLLMV2`).

---

## 1. Motivation: Why Pre-Humanized?

Standard BPE pipelines introduce two structural artifacts early in training:
1. **Subword boundary drift**: Rare or inflected words are split into arbitrary fragments, leading small models to blend unrelated stems and suffixes.
2. **Post-hoc alignment**: Grammatical and conversational coherence are bolted onto raw web-text statistics rather than learned from structured linguistic foundations.

Sapiens addresses both by:
- Operating directly on **raw UTF-8 bytes (`vocab = 256`)**, eliminating tokenizer vocabulary lock-in and subword-splitting artifacts.
- Using a **diachronic, evolutionary curriculum** that exposes the model to highly structured, inflected languages (Sanskrit, Classical Greek/Latin, Lithuanian, Romanian) before transitioning into modern English literature and human-written Q&A.

---

## 2. Architecture (`ByteLLMV2`)

Sapiens is implemented as a decoder-only Transformer (`ByteLLMV2`) operating on byte sequences:

| Parameter | 8M Configuration (`sapiens-34m-chat.pt`) | 703M (`big700`) Configuration |
|---|---|---|
| Exact Parameters | `8,526,016` | `~703M` |
| Vocabulary (`vocab`) | `256` (raw UTF-8 bytes) | `256` (raw UTF-8 bytes) |
| Hidden dimension (`d_model`) | `320` | `2048` |
| Layers (`n_layer`) | `8` | `16` |
| Query heads (`n_head`) | `8` | `32` |
| KV heads (`n_kv`, GQA) | `2` | `8` |
| Context window (`ctx`) | `320` bytes | `320` bytes |
| Normalization | RMSNorm + Q/K Norm | RMSNorm + Q/K Norm |
| Position Encoding | Rotary Position Embeddings (RoPE) | Rotary Position Embeddings (RoPE) |
| Feed-Forward | SwiGLU | SwiGLU |

### Inference & Decoding
- **KV-cached autoregressive decoding** (`decode_logits`) for low-latency byte-by-byte generation.
- **Quality-controlled sampling** (`_sample_quality`): printable-byte filtering, trigram repetition blocking (after 2 occurrences), frequency penalty, and candidate reranking by continuation log-probability (`_cont_logprob`).

---

## 3. Evolutionary Curriculum & Data Pipeline

Data acquisition is handled by `ie_dlen.get_data`, which fetches and prepares corpora across the evolutionary chain:

- **Sanskrit & Indic**: Original Devanagari Sanskrit (`sa.wikipedia.org` -> `sanskrit_core.txt`) and classical Indic texts (`indic_other.txt`).
- **Classical West**: Homer (*Iliad*, *Odyssey*), Virgil (*Aeneid*), Plato (*Republic*), Marcus Aurelius (*Meditations*) (`classical_west.txt`).
- **Diachronic Bridges**: Lithuanian (`chain_lt.conllu`) and Romanian (`chain_ro.conllu`) Universal Dependencies.
- **Modern English & Human Q&A**: Public-domain literature (`gutenberg_en.txt`, `19.19 MB`) and human-written Q&A pairs (`hc3_all.jsonl`, `70 MB`).

### Training Loop Optimizations
- **Vectorized `get_data`**: Replaced per-batch Python gather loops with a cached `arange` offset tensor and single-shot device transfer (`non_blocking=True`).
- **Memory & Kernel Hygiene**: `opt.zero_grad(set_to_none=True)` and fp32 execution on Apple Silicon `mps` (after A/B benchmarking showed `bf16` autocast yielded only `1.21x` vs. a `1.5x` gate).

---

## 4. Empirical Results (8M Sapiens on Apple Silicon M5 GPU)

1. **Pretraining (`--sanskrit --gate modern`)**:
   - Converged to **modern held-out CE = `1.3330` nats/byte (`1.923 bpb`)** at step `2,799`.
2. **Supervised Fine-Tuning (`chat_sft.py`, human Q&A)**:
   - 1,000 steps: **val answer CE = `1.2959` nats/byte (`1.870 bpb`)**.
   - 4,000 steps: **val answer CE = `1.2232` nats/byte (`1.765 bpb`)**.
3. **Inference Benchmark (`8,526,016` params, KV-cached)**:
   - **CPU throughput**: `354.8 bytes/s` (`2.82 ms/byte`, ~70–75 words/s or ~90–100 subword-equivalent tokens/s).
   - **Parameter efficiency**: With `vocab = 256`, nearly all `8,526,016` parameters reside in active Transformer layers rather than a 32K–50K BPE embedding matrix, allowing the full model (~17 MB FP16 / ~8.5 MB INT8) to fit in CPU L2/L3 cache.
4. **Deployment**:
   - Served live via FastAPI (`ie_dlen.webchat`) at `https://sapiens.educhange.app` over Cloudflare Tunnel, with automatic checkpoint reload on page refresh.

---

## 5. Limitations & Path to Frontier Scale

- **Byte-level sequence length**: Because each byte carries ~3.5–4× less information than a BPE token, `ctx=320` bytes corresponds to ~65–80 words, and pretraining requires proportionally more steps.
- **8M capacity**: At 8M parameters (`8,526,016`), the model learns clean English morphology and clause structure, while factual world knowledge remains bounded by parameter count.
- **Scaling**: Pairing `ByteLLMV2` with dynamic byte-patching (e.g., latent-patch transformers) and scaling to `703M+` parameters removes the sequence-length compute penalty while preserving tokenizer-free universality.
