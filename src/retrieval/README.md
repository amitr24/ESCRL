# gpu_v2/retrieval: chunk index and gate-(a) blocking tests

Cluster copy: `$P/code/retrieval/`. Index output: `$P/index/chunks_v1/`. Test output: `$P/runs/`.

| File | Role |
|---|---|
| `common.py` | Pinned revisions, paths, corpus/query loaders (decrypts IDs in memory only), BM25 term hashing |
| `chunk_corpus.py` | 512-token windows, stride 448, Qwen3 tokenizer, exact character offsets → `chunks.parquet` |
| `build_bm25.py` | Lucene BM25 (k1 0.9, b 0.4) as a chunks × 2^24 sparse matrix → `bm25_csc.npz` |
| `embed_chunks.py` | Qwen3-Embedding-8B via vLLM, fp16 L2-normalized shards → `emb/emb_NNN.npy`; `--probe` measures throughput |
| `corpus_view.py` | The only tool interface: search (bm25/dense/hybrid RRF), get_document, read, grep, rerank, all blocked per view |
| `test_blocking.py` | Gate (a) on the 40 design/audit questions; writes `<out>.json` and `<out>.md` (IDs and counts only) |
| `test_unit.py` | Synthetic-corpus unit tests, including 7 mutation tests that the gate harness must catch |
| `build_cpu.sbatch`, `probe_gpu.sbatch` | Stage 1 jobs: CPU build + non-dense gate (a); GPU throughput probe |

Design notes: blocking masks scores over the full ranking (no over-fetch); not-found replies are identical for
blocked and nonexistent IDs; result caches are per view; query embeddings are the only shared cache.
Grep is a case-insensitive literal match. Rerank currently re-scores with the dense embedder (BM25 when no dense
index is loaded); a dedicated reranker is not chosen yet.

Local check (run here, no cluster): `python -I gpu_v2/retrieval/test_unit.py`. Last result: ALL UNIT TESTS PASSED
(2026-12-04).
