"""CPU unit tests on a synthetic corpus: the tool layer, the gate-(a) harness, and that the harness
catches deliberately broken blocking (mutation tests). No benchmark data.
Usage: python -I test_unit.py
"""
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import build_bm25  # noqa: E402
import corpus_view as cv  # noqa: E402
import test_blocking as tb  # noqa: E402
from chunk_corpus import spans  # noqa: E402

rng = np.random.default_rng(0)
VOCAB = [f"w{i}" for i in range(3000)]


def doc(n):
    return " ".join(rng.choice(VOCAB, size=n))


def fake_embed(texts, dim=256):
    out = np.zeros((len(texts), dim), np.float32)
    for r, t in enumerate(texts):
        for w in t.lower().split():
            out[r, zlib.crc32(w.encode()) % dim] += 1
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def build_index(n_docs=300):
    docids = [str(1000 + i) for i in range(n_docs)]
    texts = [doc(int(rng.integers(30, 900))) for _ in range(n_docs)]
    texts[5] = ""                                             # empty document
    texts[7] = "İSTANBUL " + texts[7]                         # lower() changes length
    urls = [f"https://site{i}.example/page-{i}" for i in range(n_docs)]
    rows = []
    for i, t in enumerate(texts):                             # whitespace "tokens" stand in for the tokenizer
        offs, p = [], 0
        for w in t.split(" "):
            if w:
                offs.append((p, p + len(w)))
            p += len(w) + 1
        rows += [(i, s, e) for s, e, _ in spans(offs, 64, 48)]
    di, st, en = (np.array(c) for c in zip(*rows))
    W, _ = build_bm25.build(texts, di, st, en)
    ix = cv.CorpusIndex(docids, texts, urls, di, st, en, bm25=W, embed_query=lambda xs: fake_embed(xs))
    ix.dense = fake_embed([ix.chunk_text(c) for c in range(len(di))])
    return ix


def main():
    ix = build_index()
    # --- chunking: spans cover every token, overlap = 64-48
    assert all(ix.end[c] > ix.start[c] for c in range(ix.n_chunks))
    assert len(ix.doc_chunks(5)) == 0, "empty doc has no chunks"
    # --- tool basics
    full, rem = cv.CorpusView(ix, [], "full"), cv.CorpusView(ix, ["1010", "1011"], "removed")
    q = ix.chunk_text(ix.doc_chunks(10)[0])
    for mode in ("bm25", "dense", "hybrid"):
        h = full.search(q, 10, mode)
        assert h[0]["docid"] == "1010", (mode, h[0]["docid"])
        h = rem.search(q, 10, mode)
        assert len(h) == 10 and not {x["docid"] for x in h} & {"1010", "1011"}, mode
        assert "1010" in rem.log[-1]["blocked_ids"], "blocked hit must be logged"
    assert rem.get_document("1010") == {"error": "document not found", "docid": "1010"}
    assert rem.get_document("nope") == {"error": "document not found", "docid": "nope"}
    assert "text" in rem.get_document("1012")
    c = int(ix.doc_chunks(10)[0])
    assert rem.read(c) == {"error": "passage not found", "chunk_id": c} and "text" in full.read(c)
    lit = ix.texts[10][50:90]
    assert "1010" in {o["docid"] for o in full.grep(lit, 1000)}
    assert "1010" not in {o["docid"] for o in rem.grep(lit, 1000)}
    lit7 = ix.texts[7][200:240]                                # doc whose lower() changes length
    g = [o for o in full.grep(lit7, 1000) if o["docid"] == "1007"]
    assert g and lit7.lower() in g[0]["text"].lower(), "offset mapping on length-changing lower()"
    assert not {h["docid"] for h in rem.rerank(q, list(ix.doc_chunks(10)) + [0, 1, 2])} & {"1010"}
    # --- harness on a correct implementation
    queries = {f"q{i}": {"q": doc(15), "ev": [str(1000 + j) for j in rng.choice(300, 4, replace=False)], "gold": []}
               for i in range(8)}
    T, viol = tb.run(ix, list(queries), queries, ["bm25", "dense", "hybrid"], 4, log=lambda m: None)
    v = tb.verdict(T, viol)
    assert v["pass"], (v, viol[:3])
    print(tb.md(T, v, {"index_dir": "synthetic", "modes": "all", "n_questions": 8, "max_docs": 4}))
    # --- mutation tests: each broken path must be caught
    muts = {
        "get_document ignores block": ("get_document", lambda self, d: {"docid": d, "url": "", "text": self.ix.texts[self.ix.pos[d]]}
                                       if d in self.ix.pos else cv._not_found_doc(d)),
        "read ignores block": ("read", lambda self, c: {"chunk_id": int(c), "docid": self.ix.docids[self.ix.doc_idx[int(c)]], "text": "x"}
                               if 0 <= int(c) < self.ix.n_chunks else cv._not_found_chunk(c)),
        "grep ignores block": ("grep", lambda self, p, k=10, context=200: [{"docid": d, "start": 0, "end": 1, "text": ""}
                               for d in self.ix.docids if p.lower() in self.ix.texts[self.ix.pos[d]].lower()][:k]),
        "rerank ignores block": ("rerank", lambda self, q, ids, k=10: [{"chunk_id": int(c), "docid": self.ix.docids[self.ix.doc_idx[int(c)]]}
                                 for c in ids][:k]),
        "not-found reveals blocking": ("get_document", lambda self, d, _o=cv.CorpusView.get_document: (
            {"error": "document removed", "docid": d} if self.ix.pos.get(d) in self.blocked else _o(self, d))),
    }
    orig_keep = None
    for name, (meth, fn) in muts.items():
        orig = getattr(cv.CorpusView, meth)
        setattr(cv.CorpusView, meth, fn)
        try:
            T, viol = tb.run(ix, list(queries)[:3], queries, ["bm25"], 3, log=lambda m: None)
            assert not tb.verdict(T, viol)["pass"], f"mutation not caught: {name}"
        finally:
            setattr(cv.CorpusView, meth, orig)
        print(f"mutation caught: {name}")
    # search mask disabled
    orig_init = cv.CorpusView.__init__

    def leaky_init(self, *a, **k):
        orig_init(self, *a, **k)
        self.keep = np.ones_like(self.keep)
    cv.CorpusView.__init__ = leaky_init
    try:
        T, viol = tb.run(ix, list(queries)[:3], queries, ["bm25", "dense", "hybrid"], 3, log=lambda m: None)
        assert not tb.verdict(T, viol)["pass"], "mutation not caught: search mask off"
        assert any(p.startswith("search/") and r["blocked_served"] for p, r in T.items())
    finally:
        cv.CorpusView.__init__ = orig_init
    print("mutation caught: search mask off")
    # shared result cache across views
    shared = {}
    def shared_init(self, *a, **k):
        orig_init(self, *a, **k)
        self._cache = shared
    cv.CorpusView.__init__ = shared_init
    try:
        T, viol = tb.run(ix, list(queries)[:3], queries, ["bm25"], 3, log=lambda m: None)
        assert not tb.verdict(T, viol)["pass"], "mutation not caught: shared cache"
    finally:
        cv.CorpusView.__init__ = orig_init
    print("mutation caught: shared cache across conditions")
    print("ALL UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
