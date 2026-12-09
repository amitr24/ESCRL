"""CF-1 stage A (CPU): build fixed replay contexts for the 40 design/audit questions (SPEC §1).

Experimenter-side: uses benchmark evidence/gold labels and the reference answer to construct contexts and
evaluation interventions. Writes
  <out>/contexts.private.jsonl   PRIVATE: question, answer, component passage texts
  <out>/meta.jsonl               IDs/labels/flags only (shareable for analysis)
Usage: python -I build_cf_contexts.py <out_dir> [--qids a,b,c] [--limit N]
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrieval"))
import numpy as np  # noqa: E402

from cf_common import text_contains_answer  # noqa: E402

MAX_EVIDENCE, N_DISTRACT, POOL = 8, 3, 300


def load_answers():
    import pyarrow.parquet as pq
    from common import _parquets, dec
    out = {}
    for f in _parquets("queries"):
        t = pq.read_table(f, columns=["query_id", "answer"]).to_pylist()
        for r in t:
            out[str(r["query_id"])] = dec(r["answer"])
    return out


def main():
    import pyarrow.parquet as pq
    import scipy.sparse as sp
    from build_bm25 import query_scores
    from common import INDEX, load_corpus, load_queries
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--qids", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--alloc", default=os.path.join(HERE, "..", "retrieval", "dev_allocation_v2.json"))
    ap.add_argument("--key", default="design_audit", help="list in --alloc: design_audit, or questions for "
                    "cf_extended_qids.json (200 h1_train_reserved questions; never eval or dev-pool)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    qids = [str(x) for x in json.load(open(a.alloc))[a.key]]
    if a.qids:
        want = set(a.qids.split(","))
        qids = [q for q in qids if q in want]
    if a.limit:
        qids = qids[:a.limit]
    queries, answers = load_queries(), load_answers()
    docids, texts, _ = load_corpus()
    pos = {d: i for i, d in enumerate(docids)}
    ch = pq.read_table(os.path.join(INDEX, "chunks.parquet"), columns=["doc_idx", "start", "end"])
    di, st, en = (ch.column(c).to_numpy() for c in ("doc_idx", "start", "end"))
    assert np.all(np.diff(di) >= 0), "chunks must be in document order"
    first = np.searchsorted(di, np.arange(len(docids) + 1))
    W = sp.load_npz(os.path.join(INDEX, "bm25_csc.npz")).tocsc()
    ctext = lambda c: texts[di[c]][st[c]:en[c]]

    with open(os.path.join(a.out, "contexts.private.jsonl"), "w", encoding="utf-8") as fp, \
            open(os.path.join(a.out, "meta.jsonl"), "w", encoding="utf-8") as fm:
        for qid in qids:
            q, ans = queries[qid]["q"], answers[qid]
            ev, gold = queries[qid]["ev"], set(queries[qid]["gold"])
            sc = query_scores(W, q)
            comps = []
            for d in ev:
                if d not in pos:
                    continue
                i = pos[d]
                cs = np.arange(first[i], first[i + 1])
                if len(cs) == 0:
                    continue
                hit = [c for c in cs if text_contains_answer(ctext(c), ans)] if d in gold else []
                c = int(hit[0]) if hit else int(cs[np.argmax(sc[cs])])
                comps.append({"chunk": c, "doc": d, "type": "gold" if d in gold else "evidence",
                              "doc_score": float(sc[cs].max())})
            for cmp in comps:
                cmp["ans_vis"] = text_contains_answer(ctext(cmp["chunk"]), ans)
            if len(comps) > MAX_EVIDENCE:
                keep = [c for c in comps if c["type"] == "gold" or c["ans_vis"]]
                rest = sorted([c for c in comps if c not in keep], key=lambda c: -c["doc_score"])
                comps = keep + rest[:max(0, MAX_EVIDENCE - len(keep))]
            evset = set(ev)
            n_d = 0
            for c in np.argsort(-sc)[:POOL]:
                d = docids[di[c]]
                if d in evset or any(x["doc"] == d for x in comps) or text_contains_answer(ctext(c), ans):
                    continue
                comps.append({"chunk": int(c), "doc": d, "type": "distractor", "doc_score": float(sc[c]),
                              "ans_vis": False})
                n_d += 1
                if n_d == N_DISTRACT:
                    break
            rng = random.Random(int(qid) * 7919 + 1)
            rng.shuffle(comps)
            n = len(comps)
            idx = list(range(n))
            N = [i for i in idx if comps[i]["type"] == "gold" or comps[i]["ans_vis"]]
            D = [i for i in idx if comps[i]["type"] == "distractor"]
            Eo = [i for i in idx if comps[i]["type"] == "evidence" and not comps[i]["ans_vis"]]
            ctxs = {"intact": idx}
            eligible = len(N) > 0 and len(N) < n and any(comps[i]["ans_vis"] for i in idx)
            if eligible:
                nec = [i for i in idx if i not in N]
                ctxs["nec"] = nec
                m = min(len(N), len(D))
                if m:
                    drop = set(rng.sample(D, m))
                    ctxs["irr"] = [i for i in idx if i not in drop]
                ctxs["restored"] = nec + N
                if len(Eo) >= 2:
                    drop2 = set(rng.sample(Eo, 2))
                    ctxs["joint2"] = [i for i in idx if i not in drop2]
            fp.write(json.dumps({"qid": qid, "question": q, "answer": ans,
                                 "passages": [ctext(c["chunk"]) for c in comps]}) + "\n")
            fm.write(json.dumps({"qid": qid, "n_components": n, "eligible": eligible,
                                 "components": [{"i": i, "type": c["type"], "ans_vis": c["ans_vis"], "doc": c["doc"],
                                                 "chunk": c["chunk"]} for i, c in enumerate(comps)],
                                 "eval_contexts": ctxs, "n_gold_in_context": sum(c["type"] == "gold" for c in comps),
                                 "n_answer_visible": sum(c["ans_vis"] for c in comps)}) + "\n")
            print(f"{qid}: components {n} (N {len(N)}, distract {len(D)}, other-ev {len(Eo)}) eligible={eligible}",
                  flush=True)


if __name__ == "__main__":
    main()
