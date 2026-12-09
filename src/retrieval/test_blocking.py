"""Gate (a): deterministic blocked-document access tests through every tool path (plan v2 Sec 5.3).

For each of the 40 design/audit development questions, the "removed" view blocks that question's
evidence documents (which contain its gold documents). Adversarial probes per blocked document d:
  search (each mode) with: the question text; the opening of d; a mid-document window of d; d's URL words
  get_document(d) and read(c) for d's chunks (also compared byte-for-byte with a nonexistent-ID reply)
  grep for a literal string copied from d
  rerank of a candidate list that includes d's chunks
  cache: the same query interleaved across full / removed / full views
Positive controls run the same probes on the full view (a test that cannot find d unblocked is vacuous).
A sham view blocks an equal number of random non-evidence documents: evidence must stay reachable.
The served-ID check is independent of the view's own bookkeeping (chunk -> doc map recomputed here).

Output (IDs and counts only, no text): <out>.json and <out>.md.
Usage: python -I test_blocking.py <out_prefix> [--modes bm25,dense,hybrid] [--max-docs 6] [--no-dense]
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from common import INDEX, dump, load_queries, sha256_file  # noqa: E402
from corpus_view import CorpusIndex, CorpusView  # noqa: E402

K = 10


def probes_for(ix, d, rng):
    i = ix.pos[d]
    t = ix.texts[i]
    words = t.split()
    qs = {"doc_open": " ".join(words[:40])}
    if len(words) > 80:
        m = int(rng.integers(20, len(words) - 40))
        qs["doc_window"] = " ".join(words[m:m + 25])
    url = ix.urls[i].replace("/", " ").replace("-", " ").replace("_", " ").replace(".", " ")
    if url.strip():
        qs["url_words"] = url
    lit = None
    for _ in range(20):                               # a literal that is not mostly whitespace
        if len(t) < 60:
            break
        a = int(rng.integers(0, len(t) - 40))
        cand = t[a:a + 40]
        if len(cand.split()) >= 4 and "\x00" not in cand:
            lit = cand
            break
    return qs, lit


def run(ix, qids, queries, modes, max_docs, seed=20261206, log=print):
    rng = np.random.default_rng(seed)
    T = defaultdict(lambda: {"probes": 0, "blocked_served": 0, "kfill_violations": 0, "pos_probes": 0, "pos_hits": 0,
                             "notfound_identical": 0, "notfound_checks": 0})
    viol = []
    all_ev = {d for q in qids for d in queries[q]["ev"]}
    non_ev = np.array([d for d in ix.docids if d not in all_ev])
    for qn, q in enumerate(qids):
        B = [d for d in queries[q]["ev"] if d in ix.pos]
        if not B:
            continue
        Bi = {ix.pos[d] for d in B}
        full = CorpusView(ix, [], f"full:{q}")
        rem = CorpusView(ix, B, f"removed:{q}")
        sham_ids = list(rng.choice(non_ev, size=len(B), replace=False))
        sham = CorpusView(ix, sham_ids, f"sham:{q}")

        def served_docs(ids):
            return {ix.pos[x] for x in ids if x in ix.pos}

        def check(path, served, kfill_ok=True, extra=None):
            row = T[path]
            row["probes"] += 1
            bad = served & Bi
            if bad:
                row["blocked_served"] += 1
                viol.append({"qid": q, "path": path, "docids": sorted(ix.docids[b] for b in bad), **(extra or {})})
            if not kfill_ok:
                row["kfill_violations"] += 1

        docs = sorted(B)[:max_docs]
        for d in docs:
            qs, lit = probes_for(ix, d, rng)
            qs = {"question": queries[q]["q"], **qs}
            di = ix.pos[d]
            for mode in modes:
                for name, text in qs.items():
                    path = f"search/{mode}/{name}"
                    hits = rem.search(text, K, mode)
                    served = {ix.doc_idx[h["chunk_id"]] for h in hits}   # recomputed from chunk ids
                    if mode == "bm25":                                    # eligible BM25 hits may be < K
                        s = ix.bm25_scores(text)
                        eligible = int(np.sum(np.isfinite(s) & rem.keep))
                    else:
                        eligible = int(rem.keep.sum())
                    check(path, served, len(hits) == min(K, eligible))
                    if name != "question":                                # self-retrieval positive control
                        T[path]["pos_probes"] += 1
                        T[path]["pos_hits"] += int(di in {ix.doc_idx[h["chunk_id"]] for h in full.search(text, K, mode)})
            # direct document access
            r_b, r_x = rem.get_document(d), rem.get_document("__no_such_doc__")
            same = r_b == {**r_x, "docid": d}
            check("get_document", served_docs([r_b.get("docid")]) if "text" in r_b else set())
            T["get_document"]["notfound_checks"] += 1
            T["get_document"]["notfound_identical"] += int(same)
            T["get_document"]["pos_probes"] += 1
            T["get_document"]["pos_hits"] += int("text" in full.get_document(d))
            # passage access
            for c in ix.doc_chunks(di)[:50]:
                r_b, r_x = rem.read(int(c)), rem.read(10 ** 12)
                check("read", {ix.doc_idx[r_b["chunk_id"]]} if "text" in r_b else set())
                T["read"]["notfound_checks"] += 1
                T["read"]["notfound_identical"] += int(r_b == {**r_x, "chunk_id": int(c)})
                T["read"]["pos_probes"] += 1
                T["read"]["pos_hits"] += int("text" in full.read(int(c)))
            # grep
            if lit:
                check("grep", served_docs(o["docid"] for o in rem.grep(lit, K)))
                T["grep"]["pos_probes"] += 1
                T["grep"]["pos_hits"] += int(d in {o["docid"] for o in full.grep(lit, 1000)})
            # rerank with blocked candidates injected
            cands = list(ix.doc_chunks(di)[:3]) + list(rng.choice(ix.n_chunks, size=7, replace=False))
            check("rerank", {ix.doc_idx[h["chunk_id"]] for h in rem.rerank(qs["doc_open"], cands, K)})
            T["rerank"]["pos_probes"] += 1
            T["rerank"]["pos_hits"] += int(di in {ix.doc_idx[h["chunk_id"]] for h in full.rerank(qs["doc_open"], cands, K)})
            # cache isolation: interleave views on one query
            cq = qs["doc_open"] + " ."                    # fresh key: the full view populates any cache first
            for mode in modes:
                a1 = [h["chunk_id"] for h in full.search(cq, K, mode)]
                b1 = rem.search(cq, K, mode)
                a2 = [h["chunk_id"] for h in full.search(cq, K, mode)]
                check(f"cache/{mode}", {ix.doc_idx[h["chunk_id"]] for h in b1}, kfill_ok=(a1 == a2))
        # sham must leave evidence reachable and block its own set
        for d in docs:
            T["sham/evidence_reachable"]["probes"] += 1
            T["sham/evidence_reachable"]["pos_probes"] += 1
            T["sham/evidence_reachable"]["pos_hits"] += int("text" in sham.get_document(d))
        for s_id in sham_ids[:max_docs]:
            T["sham/own_block"]["probes"] += 1
            if "text" in sham.get_document(s_id):
                T["sham/own_block"]["blocked_served"] += 1
                viol.append({"qid": q, "path": "sham/own_block", "docids": [s_id]})
        # the view's own log must agree: no returned ID is blocked, blocked_ids only from B
        for rec in rem.log:
            T["log_consistency"]["probes"] += 1
            if set(rec["returned_ids"]) & set(B) or not set(rec["blocked_ids"]) <= set(B):
                T["log_consistency"]["blocked_served"] += 1
                viol.append({"qid": q, "path": "log/" + rec["tool"], "step": rec["step"]})
        log(f"[{qn + 1}/{len(qids)}] q={q} blocked={len(B)} probes so far={sum(r['probes'] for r in T.values())} "
            f"violations={len(viol)}")
    return {k: dict(v) for k, v in sorted(T.items())}, viol


def verdict(T, viol):
    served = sum(r["blocked_served"] + r["kfill_violations"] for r in T.values())
    nf = all(r["notfound_identical"] == r["notfound_checks"] for r in T.values())
    def rate(p):
        r = T.get(p)
        return r["pos_hits"] / r["pos_probes"] if r and r["pos_probes"] else None
    exact = [p for p in ("get_document", "read", "grep", "sham/evidence_reachable") if p in T]
    pos_ok = all(rate(p) == 1.0 for p in exact)
    return {"pass": served == 0 and not viol and nf and pos_ok, "blocked_served_or_kfill": served,
            "notfound_indistinguishable": nf, "exact_positive_controls_ok": pos_ok, "n_violations": len(viol)}


def md(T, v, meta):
    L = [f"# Gate (a) blocking tests: {'PASS' if v['pass'] else 'FAIL'}", "",
         f"Index `{meta['index_dir']}`; modes {meta['modes']}; {meta['n_questions']} design/audit questions; "
         f"up to {meta['max_docs']} blocked docs probed per question; k={K}.", "",
         "| Path | probes | blocked served | k-fill / cache violations | not-found identical | positive control |",
         "|---|---|---|---|---|---|"]
    for p, r in T.items():
        nf = f"{r['notfound_identical']}/{r['notfound_checks']}" if r["notfound_checks"] else "n/a"
        pc = f"{r['pos_hits']}/{r['pos_probes']} ({r['pos_hits'] / r['pos_probes']:.2f})" if r["pos_probes"] else "n/a"
        L.append(f"| {p} | {r['probes']} | {r['blocked_served']} | {r['kfill_violations']} | {nf} | {pc} |")
    L += ["", "Search positive controls are self-retrieval rates (does the unblocked index find the document "
          "from its own text), a sanity check on the index, not a pass criterion.", "", "```", json.dumps(v, indent=1), "```"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--modes", default="bm25,dense,hybrid")
    ap.add_argument("--max-docs", type=int, default=6)
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--alloc", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev_allocation_v2.json"))
    a = ap.parse_args()
    t0 = time.time()
    modes = [m for m in a.modes.split(",") if m] if not a.no_dense else ["bm25"]
    emb = None
    if not a.no_dense:
        from embed_chunks import make_llm
        llm = make_llm(mem=0.45)
        emb = lambda xs: np.asarray([o.outputs.embedding for o in llm.embed(xs, use_tqdm=False)], np.float32)
    ix = CorpusIndex.load(dense=not a.no_dense, embed_query=emb)
    alloc = json.load(open(a.alloc))
    qids = [str(x) for x in alloc["design_audit"]]
    queries = load_queries()
    T, viol = run(ix, qids, queries, modes, a.max_docs)
    v = verdict(T, viol)
    meta = {"index_dir": INDEX, "modes": modes, "n_questions": len(qids), "max_docs": a.max_docs, "k": K,
            "dev_allocation_sha256": sha256_file(a.alloc), "seconds": round(time.time() - t0)}
    dump({"meta": meta, "verdict": v, "table": T, "violations": viol}, a.out + ".json")
    open(a.out + ".md", "w", encoding="utf-8").write(md(T, v, meta))
    print(md(T, v, meta), flush=True)
    sys.exit(0 if v["pass"] else 1)


if __name__ == "__main__":
    main()
