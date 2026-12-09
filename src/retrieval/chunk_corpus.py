"""Split the BCP corpus into ~512-token passages with the Qwen3-Embedding tokenizer.

Each passage is an exact character span [start, end) of one document, so evidence spans map
back to doc/chunk IDs by offsets. Windows of CHUNK_TOK tokens advance by STRIDE tokens.
Empty documents get no chunk (still reachable by get_document).

Writes INDEX/chunks.parquet (chunk_id, doc_idx, docid, start, end, n_tok) and chunk_stats.json.
Usage: python -I chunk_corpus.py [--workers 32]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from common import CHUNK_TOK, INDEX, REVS, STRIDE, dump, load_corpus, sha256_file, snap  # noqa: E402

TEXTS = None
TOK = None


def _init():
    global TOK
    from transformers import AutoTokenizer
    TOK = AutoTokenizer.from_pretrained(snap("embedder"))


def spans(offs, n_tok_cap=CHUNK_TOK, stride=STRIDE):
    """offs: list of (char_start, char_end) per token -> list of (start, end, n_tok)."""
    n, out, s = len(offs), [], 0
    if n == 0:
        return out
    while True:
        e = min(s + n_tok_cap, n)
        out.append((offs[s][0], offs[e - 1][1], e - s))
        if e == n:
            return out
        s += stride


def _work(rng):
    a, b = rng
    enc = TOK(TEXTS[a:b], add_special_tokens=False, return_offsets_mapping=True)
    rows, ntok = [], []
    for j, offs in enumerate(enc["offset_mapping"]):
        ntok.append(len(offs))
        rows += [(a + j, s, e, n) for s, e, n in spans(offs)]
    return a, rows, ntok


def main():
    global TEXTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    import multiprocessing as mp
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    docids, TEXTS, _ = load_corpus()
    print(f"loaded {len(docids)} docs in {time.time() - t0:.0f}s", flush=True)
    ranges = [(i, min(i + a.batch, len(TEXTS))) for i in range(0, len(TEXTS), a.batch)]
    parts, doc_tok = {}, np.zeros(len(TEXTS), np.int64)
    with mp.get_context("fork").Pool(a.workers, initializer=_init) as pool:
        for k, (i, rows, ntok) in enumerate(pool.imap_unordered(_work, ranges, chunksize=4)):
            parts[i] = rows
            doc_tok[i:i + len(ntok)] = ntok
            if k % 200 == 0:
                print(f"{k}/{len(ranges)} batches, {time.time() - t0:.0f}s", flush=True)
    rows = [r for i in sorted(parts) for r in parts[i]]
    di = np.array([r[0] for r in rows], np.int32)
    st = np.array([r[1] for r in rows], np.int64)
    en = np.array([r[2] for r in rows], np.int64)
    nt = np.array([r[3] for r in rows], np.int32)
    assert np.all(np.diff(di) >= 0), "chunks must be grouped by document in corpus order"
    assert np.all(en > st) and np.all(nt > 0)
    os.makedirs(INDEX, exist_ok=True)
    path = os.path.join(INDEX, "chunks.parquet")
    pq.write_table(pa.table({"chunk_id": np.arange(len(rows), dtype=np.int64), "doc_idx": di,
                             "docid": [docids[i] for i in di], "start": st, "end": en, "n_tok": nt}), path)
    # round-trip check on a sample: re-tokenizing a span gives about the recorded token count
    _init()
    rs = np.random.default_rng(0).choice(len(rows), size=min(2000, len(rows)), replace=False)
    re_n = np.array([len(TOK(TEXTS[di[i]][st[i]:en[i]], add_special_tokens=False)["input_ids"]) for i in rs])
    dev = np.abs(re_n - nt[rs])
    stats = {
        "corpus_revision": REVS["corpus"][1], "tokenizer_revision": REVS["embedder"][1],
        "chunk_tokens": CHUNK_TOK, "stride": STRIDE,
        "n_docs": len(docids), "n_empty_docs": int(np.sum(doc_tok == 0)), "n_chunks": len(rows),
        "doc_tokens_total": int(doc_tok.sum()), "chunk_tokens_total": int(nt.sum()),
        "doc_tokens_pct": {str(p): int(v) for p, v in zip((50, 90, 99, 100), np.percentile(doc_tok, (50, 90, 99, 100)))},
        "chunks_per_doc_max": int(np.bincount(di).max()),
        "retokenize_check": {"n": int(len(rs)), "exact": float(np.mean(dev == 0)), "within_2": float(np.mean(dev <= 2)),
                             "max_abs_dev": int(dev.max())},
        "chunks_parquet_sha256": sha256_file(path), "seconds": round(time.time() - t0),
    }
    dump(stats, os.path.join(INDEX, "chunk_stats.json"))
    print(stats, flush=True)


if __name__ == "__main__":
    main()
