"""Condition-aware tool layer over the chunk index (plan v2 Sec 5.3: removal in *all* access paths).

CorpusIndex holds the shared, condition-free index (texts, chunks, BM25 matrix, dense matrix).
CorpusView is the only object an agent or replay talks to. One view per (query, condition):
  * blocking is applied before anything is served, over the full ranking (masked scores), so
    search still returns k eligible hits whenever k exist;
  * get_document / read on a blocked ID return exactly the response for a nonexistent ID;
  * grep, rerank and every search mode filter blocked documents;
  * result caches live on the view, never on the shared index (query embeddings, which carry
    no document content, are the only shared cache);
  * every call appends a schema-shaped tool record (requested / blocked / returned IDs, ranks,
    scores, shown spans). blocked_ids lists what the mask removed; it is logged, never shown.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from build_bm25 import query_scores  # noqa: E402
from common import INDEX, QUERY_PREFIX  # noqa: E402

RRF_K, POOL = 60, 100
NEG = np.float32(-np.inf)


def _not_found_doc(docid):
    return {"error": "document not found", "docid": docid}


def _not_found_chunk(chunk_id):
    return {"error": "passage not found", "chunk_id": chunk_id}


def _topk(scores, k, keep):
    """Indices of the k largest scores among rows where keep is True and score is finite, ties by index."""
    s = np.where(keep, scores, NEG)
    cand = np.flatnonzero(np.isfinite(s))
    if len(cand) > k:
        part = cand[np.argpartition(-s[cand], k - 1)[:k]]
        thr = s[part].min()
        cand = np.flatnonzero(s >= thr)             # include ties at the threshold, then cut deterministically
    order = np.lexsort((cand, -s[cand]))
    return cand[order][:k]


class CorpusIndex:
    def __init__(self, docids, texts, urls, doc_idx, start, end, bm25=None, dense=None, embed_query=None,
                 device=None):
        self.docids, self.texts, self.urls = list(docids), texts, urls
        self.pos = {d: i for i, d in enumerate(self.docids)}
        self.doc_idx = np.asarray(doc_idx, np.int64)
        self.start, self.end = np.asarray(start, np.int64), np.asarray(end, np.int64)
        self.n_chunks = len(self.doc_idx)
        first = np.searchsorted(self.doc_idx, np.arange(len(self.docids) + 1))
        self.doc_first = first                      # chunks of doc i are [first[i], first[i+1])
        self.bm25 = bm25
        self.dense = dense
        self.device = device
        self.embed_query = embed_query              # callable: list[str] -> (n, dim) float array, L2-normalized
        self._qcache = {}
        self._lower = None

    @classmethod
    def load(cls, index_dir=INDEX, dense=True, embed_query=None, device="cuda"):
        import glob

        import pyarrow.parquet as pq
        import scipy.sparse as sp

        from common import load_corpus
        docids, texts, urls = load_corpus()
        ch = pq.read_table(os.path.join(index_dir, "chunks.parquet"), columns=["doc_idx", "start", "end"])
        di, st, en = (ch.column(c).to_numpy() for c in ("doc_idx", "start", "end"))
        W = sp.load_npz(os.path.join(index_dir, "bm25_csc.npz")).tocsc()
        E = None
        if dense:
            shards = sorted(glob.glob(os.path.join(index_dir, "emb", "emb_*.npy")))
            parts = [np.load(f, mmap_mode="r") for f in shards]
            assert sum(len(p) for p in parts) == len(di), "dense shards do not cover every chunk"
            import torch
            # Fill one preallocated tensor block by block: torch.cat over on-device shards needs twice the
            # index size (2 x 14.7 GB), which with the query embedder's vLLM instance overflowed a 48 GB GPU.
            E = torch.empty((len(di), parts[0].shape[1]), dtype=torch.float16, device=device)
            off = 0
            for p in parts:
                for i in range(0, len(p), 65536):
                    blk = torch.from_numpy(np.array(p[i:i + 65536], dtype=np.float16))  # writable CPU copy
                    E[off + i:off + i + len(blk)].copy_(blk)
                off += len(p)
        return cls(docids, texts, urls, di, st, en, bm25=W, dense=E, embed_query=embed_query, device=device)

    # ------------------------------------------------------------ scorers (condition-free)
    def chunk_text(self, c):
        return self.texts[self.doc_idx[c]][self.start[c]:self.end[c]]

    def doc_chunks(self, i):
        return np.arange(self.doc_first[i], self.doc_first[i + 1])

    def qvec(self, query):
        if query not in self._qcache:
            self._qcache[query] = np.asarray(self.embed_query([QUERY_PREFIX + query])[0], np.float32)
        return self._qcache[query]

    def dense_scores(self, query):
        q = self.qvec(query)
        if not isinstance(self.dense, np.ndarray):  # torch tensor
            import torch
            qt = torch.from_numpy(q).to(self.dense.device, self.dense.dtype)
            return (self.dense @ qt).float().cpu().numpy()
        return np.asarray(self.dense, np.float32) @ q

    def bm25_scores(self, query):
        s = query_scores(self.bm25, query)
        return np.where(s > 0, s, NEG)              # no matching term -> not a BM25 hit

    def lowered(self):
        """Lowercased concatenation for literal grep; docs whose length changes on lower() are scanned separately."""
        if self._lower is None:
            low = [t.lower() for t in self.texts]
            same = np.array([len(a) == len(b) for a, b in zip(low, self.texts)])
            starts = np.zeros(len(low) + 1, np.int64)
            starts[1:] = np.cumsum([len(x) + 1 for x in low])
            self._lower = ("\x00".join(low), starts, same)
        return self._lower


class CorpusView:
    def __init__(self, index, blocked_docids=(), condition_id="full"):
        self.ix = index
        self.condition_id = condition_id
        self.blocked = frozenset(index.pos[d] for d in blocked_docids if d in index.pos)
        self.chunk_blocked = np.zeros(index.n_chunks, bool)
        for i in self.blocked:
            self.chunk_blocked[index.doc_first[i]:index.doc_first[i + 1]] = True
        self.keep = ~self.chunk_blocked
        self.log = []
        self._cache = {}

    # ------------------------------------------------------------ helpers
    def _rec(self, tool, inp, requested=(), blocked=(), returned=(), ranks=(), scores=(), spans=()):
        self.log.append({"step": len(self.log), "tool": tool, "input": inp, "requested_ids": list(requested),
                         "blocked_ids": sorted(set(blocked)), "returned_ids": list(returned),
                         "ranks": list(ranks), "scores": [float(s) for s in scores], "shown_spans": list(spans)})

    def _hits(self, idx, scores):
        ix = self.ix
        return [{"rank": r, "chunk_id": int(c), "docid": ix.docids[ix.doc_idx[c]], "score": float(scores[c]),
                 "text": ix.chunk_text(c)} for r, c in enumerate(idx)]

    def _spans(self, hits, stage="retrieved"):
        ix = self.ix
        return [{"doc_id": h["docid"], "chunk_id": str(h["chunk_id"]), "start": int(ix.start[h["chunk_id"]]),
                 "end": int(ix.end[h["chunk_id"]]), "stage": stage} for h in hits]

    def _would_block(self, scores, k):
        """Blocked doc IDs that the unmasked top-k would have contained (logged only)."""
        top = _topk(scores, k, np.ones_like(self.keep))
        return [self.ix.docids[self.ix.doc_idx[c]] for c in top if self.chunk_blocked[c]]

    # ------------------------------------------------------------ tools
    def search(self, query, k=10, mode="hybrid"):
        key = ("search", query, k, mode)
        if key not in self._cache:
            ix = self.ix
            if mode == "dense":
                s = ix.dense_scores(query)
            elif mode == "bm25":
                s = ix.bm25_scores(query)
            elif mode == "hybrid":
                sd, sb = ix.dense_scores(query), ix.bm25_scores(query)
                s = np.full(ix.n_chunks, NEG, np.float32)
                fused = {}
                for part in (sd, sb):
                    for r, c in enumerate(_topk(part, POOL, self.keep)):
                        fused[c] = fused.get(c, 0.0) + 1.0 / (RRF_K + r + 1)
                for c, v in fused.items():
                    s[c] = v
                # what the unmasked fusion would have surfaced (log only)
                sraw = np.full(ix.n_chunks, NEG, np.float32)
                fr = {}
                for part in (sd, sb):
                    for r, c in enumerate(_topk(part, POOL, np.ones_like(self.keep))):
                        fr[c] = fr.get(c, 0.0) + 1.0 / (RRF_K + r + 1)
                for c, v in fr.items():
                    sraw[c] = v
                idx = _topk(s, k, self.keep)
                self._cache[key] = (self._hits(idx, s), self._would_block(sraw, k))
            else:
                raise ValueError(mode)
            if mode != "hybrid":
                idx = _topk(s, k, self.keep)
                self._cache[key] = (self._hits(idx, s), self._would_block(s, k))
        hits, wb = self._cache[key]
        self._rec("search", query, blocked=wb, returned=[h["docid"] for h in hits], ranks=[h["rank"] for h in hits],
                  scores=[h["score"] for h in hits], spans=self._spans(hits))
        return [dict(h) for h in hits]

    def get_document(self, docid):
        i = self.ix.pos.get(docid)
        if i is None or i in self.blocked:
            self._rec("get_document", docid, requested=[docid], blocked=[docid] if i is not None else [])
            return _not_found_doc(docid)
        t = self.ix.texts[i]
        self._rec("get_document", docid, requested=[docid], returned=[docid],
                  spans=[{"doc_id": docid, "chunk_id": None, "start": 0, "end": len(t), "stage": "shown"}])
        return {"docid": docid, "url": self.ix.urls[i], "text": t}

    def read(self, chunk_id):
        c = int(chunk_id) if str(chunk_id).lstrip("-").isdigit() else -1
        if not (0 <= c < self.ix.n_chunks) or self.chunk_blocked[c]:
            d = self.ix.docids[self.ix.doc_idx[c]] if 0 <= c < self.ix.n_chunks else None
            self._rec("read", str(chunk_id), requested=[str(chunk_id)], blocked=[d] if d else [])
            return _not_found_chunk(chunk_id)
        h = self._hits([c], np.zeros(self.ix.n_chunks, np.float32))[0]
        self._rec("read", str(chunk_id), requested=[str(chunk_id)], returned=[h["docid"]],
                  spans=self._spans([h], "shown"))
        return {"chunk_id": c, "docid": h["docid"], "text": h["text"]}

    def grep(self, pattern, k=10, context=200):
        """Case-insensitive literal match; first match per document, documents in corpus order."""
        key = ("grep", pattern, k)
        if key not in self._cache:
            ix, p = self.ix, pattern.lower()
            big, starts, same = ix.lowered()
            out, blk, pos = [], [], 0
            while p and len(out) < k:
                j = big.find(p, pos)
                if j < 0:
                    break
                i = int(np.searchsorted(starts, j, side="right") - 1)
                pos = starts[i + 1]                 # next document
                if i in self.blocked:
                    blk.append(ix.docids[i])
                    continue
                off = j - starts[i]
                if not same[i]:                     # lower() changed lengths: locate in the original text
                    import re
                    m = re.search(re.escape(pattern), ix.texts[i], re.IGNORECASE)
                    if not m:
                        continue
                    off = m.start()
                a, b = max(0, off - context), min(len(ix.texts[i]), off + len(pattern) + context)
                out.append({"docid": ix.docids[i], "start": int(a), "end": int(b), "text": ix.texts[i][a:b]})
            self._cache[key] = (out, blk)
        out, blk = self._cache[key]
        self._rec("grep", pattern, blocked=blk, returned=[o["docid"] for o in out],
                  spans=[{"doc_id": o["docid"], "chunk_id": None, "start": o["start"], "end": o["end"],
                          "stage": "shown"} for o in out])
        return [dict(o) for o in out]

    def rerank(self, query, chunk_ids, k=10):
        """Re-score candidate passages; blocked candidates are dropped before scoring."""
        ids = [int(c) for c in chunk_ids if 0 <= int(c) < self.ix.n_chunks]
        blk = [self.ix.docids[self.ix.doc_idx[c]] for c in ids if self.chunk_blocked[c]]
        ok = [c for c in ids if not self.chunk_blocked[c]]
        s = self.ix.dense_scores(query) if self.ix.dense is not None else self.ix.bm25_scores(query)
        keep = np.zeros(self.ix.n_chunks, bool)
        keep[ok] = True
        s = np.where(np.isfinite(s), s, np.float32(-1e30))  # candidates with no BM25 term still rank, last
        idx = _topk(s, k, keep)
        hits = self._hits(idx, s)
        self._rec("rerank", query, requested=[str(c) for c in chunk_ids], blocked=blk,
                  returned=[h["docid"] for h in hits], ranks=[h["rank"] for h in hits],
                  scores=[h["score"] for h in hits], spans=self._spans(hits))
        return [dict(h) for h in hits]
