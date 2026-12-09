"""BM25 over the chunk passages as one sparse weight matrix (chunks x 2^HASH_BITS term buckets).

Terms come from common.terms (lowercase, stopwords dropped, Snowball stem when PyStemmer is present)
and are hashed with crc32, so the build is parallel and deterministic without a vocabulary merge.
Weights are Lucene BM25 (k1=0.9, b=0.4): a query's score for every chunk is a column sum, which lets
the tool layer mask blocked chunks over the *full* ranking instead of over-fetching.

Writes INDEX/bm25_csc.npz and bm25_meta.json.  Usage: python -I build_bm25.py [--workers 32]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from common import BM25_B, BM25_K1, HASH_BITS, INDEX, _stemmer, dump, load_corpus, sha256_file, term_ids, terms  # noqa: E402

G = {}


def _work(rng):
    a, b = rng
    texts, di, st, en = G["texts"], G["di"], G["st"], G["en"]
    cols, cnts, rows, lens = [], [], [], np.zeros(b - a, np.int32)
    for k, c in enumerate(range(a, b)):
        w = terms(texts[di[c]][st[c]:en[c]])
        lens[k] = len(w)
        if w:
            u, n = np.unique(term_ids(w), return_counts=True)
            cols.append(u)
            cnts.append(n)
            rows.append(np.full(len(u), c, np.int64))
    cat = lambda xs, t: np.concatenate(xs).astype(t) if xs else np.zeros(0, t)
    return a, cat(rows, np.int64), cat(cols, np.int64), cat(cnts, np.float32), lens


def build(texts, di, st, en, workers=1, log=print):
    """-> (CSC float32 weights of shape (n_chunks, 2^HASH_BITS), meta)."""
    import scipy.sparse as sp
    n = len(di)
    G.update(texts=texts, di=di, st=st, en=en)
    ranges = [(i, min(i + 5000, n)) for i in range(0, n, 5000)]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            res = list(pool.imap(_work, ranges))
    else:
        res = [_work(r) for r in ranges]
    rows = np.concatenate([r[1] for r in res])
    cols = np.concatenate([r[2] for r in res])
    tf = np.concatenate([r[3] for r in res])
    dl = np.concatenate([r[4] for r in res]).astype(np.float32)
    log(f"bm25: {n} chunks, {len(tf)} postings")
    V = 1 << HASH_BITS
    df = np.bincount(cols, minlength=V).astype(np.float64)
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    avgdl = float(dl.mean()) if n else 1.0
    norm = BM25_K1 * (1 - BM25_B + BM25_B * dl[rows] / avgdl)
    w = idf[cols] * tf * (BM25_K1 + 1) / (tf + norm)
    W = sp.csc_matrix((w.astype(np.float32), (rows, cols)), shape=(n, V))
    W.sum_duplicates()
    meta = {"k1": BM25_K1, "b": BM25_B, "hash_bits": HASH_BITS, "stemmer": bool(_stemmer()),
            "n_chunks": n, "postings": int(W.nnz), "avg_terms_per_chunk": round(avgdl, 2),
            "distinct_buckets": int(np.sum(df > 0))}
    return W, meta


def query_scores(W, query):
    """BM25 score of every chunk for a query (unique query terms, Lucene-style)."""
    ids = np.unique(term_ids(terms(query)))
    if len(ids) == 0:
        return np.zeros(W.shape[0], np.float32)
    return np.asarray(W[:, ids].sum(axis=1)).ravel().astype(np.float32)


def main():
    import pyarrow.parquet as pq
    import scipy.sparse as sp
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    a = ap.parse_args()
    t0 = time.time()
    _, texts, _ = load_corpus()
    ch = pq.read_table(os.path.join(INDEX, "chunks.parquet"), columns=["doc_idx", "start", "end"])
    di, st, en = (ch.column(c).to_numpy() for c in ("doc_idx", "start", "end"))
    W, meta = build(texts, di, st, en, a.workers, log=lambda m: print(m, flush=True))
    path = os.path.join(INDEX, "bm25_csc.npz")
    sp.save_npz(path, W, compressed=False)
    meta.update(sha256=sha256_file(path), seconds=round(time.time() - t0))
    dump(meta, os.path.join(INDEX, "bm25_meta.json"))
    print(meta, flush=True)


if __name__ == "__main__":
    main()
