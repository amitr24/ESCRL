# Stage 1 retrieval results (cluster, 2026-12-04)

> Copied from the project's results log (2026-12-09); numbers unchanged. Stage-1 retrieval infrastructure, not an ESCRL experiment.

## Chunk index `chunks_v1` (job 183187, CPU)

- 100,195 docs (0 empty), 1,792,751 passages of ≤512 Qwen3 tokens with stride 448. 786.1M document tokens; 894.4M passage tokens including overlap.
- Document length in tokens: median 2,336, p90 14,809, p99 94,864, max 2,897,486 (6,468 passages).
- Re-tokenizing 2,000 sampled passages gives the recorded token count exactly in all 2,000.
- `chunks.parquet` sha256 b477c3e0287f90ae0b348e99475786ff8cbe27c52d9e6d087f19921e2d2c3667.
- BM25: Lucene k1 0.9, b 0.4, Snowball stemming, 2^24 hashed term buckets (3,189,819 in use), 272.7M postings.
- `bm25_csc.npz` sha256 3090ebec9fcbd8dbf34a1761d7737bb52bebcfaf9bb5aa943a87acd9ee3173d0.
- Chunking took 255 s and BM25 95 s, on 32 CPUs.

## Gate (a), non-dense routes: PASS (`runs/blocking_bm25_183187.{json,md}`)

40 design/audit questions; each question's evidence documents blocked; up to 6 documents probed per question; k=10.

| Route | Probes | Blocked served | k-fill / cache violations | Not-found identical | Positive control |
|---|---|---|---|---|---|
| get_document | 208 | 0 | 0 | 208/208 | 208/208 |
| read | 1,677 | 0 | 0 | 1,677/1,677 | 1,677/1,677 |
| grep | 208 | 0 | 0 | n/a | 208/208 |
| rerank | 208 | 0 | 0 | n/a | 208/208 |
| search/bm25/doc_open | 208 | 0 | 0 | n/a | 208/208 |
| search/bm25/doc_window | 205 | 0 | 0 | n/a | 204/205 |
| search/bm25/url_words | 208 | 0 | 0 | n/a | 118/208 |
| search/bm25/question | 208 | 0 | 0 | n/a | n/a |
| cache/bm25 | 208 | 0 | 0 | n/a | n/a |
| sham/evidence_reachable | 208 | 0 | 0 | n/a | 208/208 |
| sham/own_block | 208 | 0 | 0 | n/a | n/a |
| log_consistency | 5,223 | 0 | 0 | n/a | n/a |

Dense and hybrid routes: see the all-routes table below.

## Embedding throughput probe (job 183188, 1× A6000)

- 8,000 random passages (3.99M tokens) took 517 s: 7,709 tokens/s, or 15.5 passages/s.
- Model load took 254 s, including first-time compilation.
- Estimated cost for the full corpus: 32.2 A6000-hours, plus model load per shard.
- Embeddings are unit-normalized (largest deviation 2.4e-4). Mean cosine similarity between different passages is 0.20.

## Dense index `chunks_v1/emb` (jobs 183286, 183430; verified in job 183431)

- 8 shards, 1,792,751 × 4096 fp16 vectors, L2-normalized, covering every passage exactly once.
- About 37 A6000-hours in all, including work lost to a NODE_FAIL on nlpgpu04, two GC segfaults and a .npy header bug on resume. Details are in the project log (not included).
- `verify_emb.py` PASS: 0 bad rows; largest norm deviation 2.45e-4 in every shard. Re-embedding 92 passages per shard (64 random plus the first and last of every 16k block) matches the stored vectors with cosine ≥ 0.99980 (mean ≥ 0.99995), including the blocks next to each crash and resume.
- Gate (a) dense/hybrid: job 183499 (rerun after job 183431 ran out of GPU memory loading the index; fixed in `corpus_view.py`).

## Gate (a), all routes: PASS (job 183499, `runs/blocking_all_183499.{json,md}`, 22.6 min on 1× A6000)

Verdict `pass: true`, 0 blocked served or k-fill, 0 violations; not-found indistinguishable; exact positive controls all 1.00.
Every route below served 0 blocked documents with 0 k-fill or cache violations. Non-dense rows match job 183187.

| Route | Probes | Positive control (self-retrieval, unblocked) |
|---|---|---|
| cache/bm25, cache/dense, cache/hybrid | 208 each | n/a |
| search/dense/doc_open | 208 | 206/208 (0.99) |
| search/dense/doc_window | 205 | 155/205 (0.76) |
| search/dense/url_words | 208 | 179/208 (0.86) |
| search/hybrid/doc_open | 208 | 208/208 (1.00) |
| search/hybrid/doc_window | 205 | 195/205 (0.95) |
| search/hybrid/url_words | 208 | 185/208 (0.89) |
| search/dense/question, search/hybrid/question | 208 each | n/a |
| log_consistency | 7,297 | n/a |

Dense doc_open at 0.99 indicates queries and passages are embedded consistently (no double instruction prefix).
Self-retrieval rates are index-quality diagnostics, not pass criteria.
