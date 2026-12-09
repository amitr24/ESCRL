"""Shared dataset, MuSiQue part (CPU): training-exposure audit + MuSiQue-Full TRAIN pairs with evidence interventions.

Never touches MuSiQue dev except to read the 150 fresh evaluation pair IDs (primary + reserve) that must be protected.
1) Overlap audit (counts only): fresh eval pairs vs ALL MuSiQue-Full train instances, by single-hop sub-question ID,
   supporting-paragraph text hash, and normalized question. Any MuSiQue-train-trained checkpoint (ARENA: 5k sampled
   from train, sample unknown) is bounded by these counts.
2) Selection: train pairs whose answerable/unanswerable versions share the question and differ in at least one
   supporting paragraph; excluded if they share a sub-question ID or supporting paragraph with any eval pair, or if
   the answer/alias string appears in the unanswerable context (leak screen; reported). Greedy de-duplication in a
   seeded order: a pair is accepted only if none of its sub-question IDs or supporting paragraphs is used by an
   accepted pair, so every accepted pair is its own family.
3) Contexts in the CF stage-A format: intact = answerable paragraphs; nec = the dataset's unanswerable version;
   irr = intact minus k length-matched non-supporting paragraphs (k = removed supporting paragraphs);
   restored = nec + the removed supporting paragraphs. Labels are dataset-native and pending independent audit.
Writes <out>/contexts.private.jsonl (PRIVATE text), <out>/meta.jsonl, <out>/manifest.jsonl, <out>/report.json (IDs/counts).
Usage: python -I build_musique_shared.py <train.jsonl> <dev.jsonl> <musique_fresh_v2.jsonl> <out> [--n 700]
"""
import argparse
import hashlib
import json
import os
import random
import re
import unicodedata
from collections import Counter

SEED = 20261206
VAL_FRAC = 0.15


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def ph(p):
    return hashlib.sha1(norm(p["title"] + " " + p["paragraph_text"]).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pairs_of(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            out.setdefault(r["id"], {})[bool(r["answerable"])] = r
    return {k: v for k, v in out.items() if True in v and False in v}


def subids(r):
    return {str(d["id"]) for d in r["question_decomposition"]}


def supp(r):
    return {ph(p) for p in r["paragraphs"] if p.get("is_supporting")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("dev")
    ap.add_argument("fresh")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=700)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fresh = [json.loads(l) for l in open(a.fresh)]
    ev_ids = {r["pair_id"]: r["role"] for r in fresh}
    dev = pairs_of(a.dev)
    ev = {i: dev[i][True] for i in ev_ids}
    assert len(ev) == len(ev_ids), "eval pairs missing from dev file"
    train = pairs_of(a.train)
    tr_all = []
    for line in open(a.train, encoding="utf-8"):
        if line.strip():
            tr_all.append(json.loads(line))

    # ---------------- 1) overlap audit, eval vs every train instance
    t_sub, t_sup, t_q = Counter(), set(), set()
    for r in tr_all:
        t_sub.update(subids(r))
        t_sup |= supp(r) if r["answerable"] else set()
        t_q.add(norm(r["question"]))
    audit = {}
    for role in ("primary", "reserve"):
        ids = [i for i, rr in ev_ids.items() if rr == role]
        audit[role] = {"n": len(ids),
                       "id_in_train": sum(i in train for i in ids),
                       "any_subquestion_id_in_train": sum(bool(subids(ev[i]) & set(t_sub)) for i in ids),
                       "all_subquestion_ids_in_train": sum(subids(ev[i]) <= set(t_sub) for i in ids),
                       "any_supporting_paragraph_in_train": sum(bool(supp(ev[i]) & t_sup) for i in ids),
                       "question_text_in_train": sum(norm(ev[i]["question"]) in t_q for i in ids)}

    # ---------------- 2) selection
    ev_sub = set().union(*(subids(r) for r in ev.values()))
    ev_sup = set().union(*(supp(r) for r in ev.values()))
    reasons = Counter()
    cand = []
    for i in sorted(train):
        A, U = train[i][True], train[i][False]
        if norm(A["question"]) != norm(U["question"]):
            reasons["question_differs"] += 1
            continue
        uh = {ph(p) for p in U["paragraphs"]}
        removed = [k for k, p in enumerate(A["paragraphs"]) if p.get("is_supporting") and ph(p) not in uh]
        if not removed:
            reasons["nothing_removed"] += 1
            continue
        if subids(A) & ev_sub or supp(A) & ev_sup:
            reasons["shares_component_with_eval"] += 1
            continue
        ctx = " " + " ".join(norm(p["title"] + " " + p["paragraph_text"]) for p in U["paragraphs"]) + " "
        names = [A["answer"]] + list(A.get("answer_aliases") or [])
        if any(norm(n) and f" {norm(n)} " in ctx for n in names):
            reasons["answer_string_in_unanswerable"] += 1
            continue
        cand.append(i)
    rng = random.Random(SEED)
    rng.shuffle(cand)
    used_sub, used_sup, acc = set(), set(), []
    for i in cand:
        A = train[i][True]
        s, p = subids(A), supp(A)
        if s & used_sub or p & used_sup:
            reasons["shares_component_with_accepted"] += 1
            continue
        acc.append(i)
        used_sub |= s
        used_sup |= p
        if len(acc) == a.n:
            break
    # stratified split by hop type
    by_hop = {}
    for i in acc:
        by_hop.setdefault(i.split("__")[0], []).append(i)
    split = {}
    for hop, ids in sorted(by_hop.items()):
        r2 = random.Random(SEED + len(hop))
        ids = sorted(ids)
        r2.shuffle(ids)
        nv = round(len(ids) * VAL_FRAC)
        for k, i in enumerate(ids):
            split[i] = "shared_val" if k < nv else "shared_train"

    # ---------------- 3) contexts
    with open(os.path.join(a.out, "contexts.private.jsonl"), "x", encoding="utf-8") as fc, \
            open(os.path.join(a.out, "meta.jsonl"), "x", encoding="utf-8") as fm, \
            open(os.path.join(a.out, "manifest.jsonl"), "x", encoding="utf-8") as fx:
        for i in acc:
            A, U = train[i][True], train[i][False]
            ah = [ph(p) for p in A["paragraphs"]]
            passages = [p["title"] + "\n" + p["paragraph_text"] for p in A["paragraphs"]]
            types = ["supporting" if p.get("is_supporting") else "distractor" for p in A["paragraphs"]]
            pos = {h: k for k, h in enumerate(ah)}
            nec = []
            for p in U["paragraphs"]:
                h = ph(p)
                if h not in pos:
                    pos[h] = len(passages)
                    passages.append(p["title"] + "\n" + p["paragraph_text"])
                    types.append("replacement")
                nec.append(pos[h])
            intact = list(range(len(A["paragraphs"])))
            removed = [k for k in intact if types[k] == "supporting" and k not in set(nec)]
            dis = [k for k in intact if types[k] == "distractor"]
            L = lambda k: len(passages[k])
            drop = []
            for k in removed:  # greedy length matching
                avail = [d for d in dis if d not in drop]
                if avail:
                    drop.append(min(avail, key=lambda d: abs(L(d) - L(k))))
            irr = [k for k in intact if k not in set(drop)]
            restored = nec + removed
            ctxs = {"intact": intact, "nec": nec, "irr": irr, "restored": restored}
            fc.write(json.dumps({"qid": i, "question": A["question"], "answer": A["answer"],
                                 "answer_aliases": A.get("answer_aliases") or [], "passages": passages},
                                ensure_ascii=False) + "\n")
            meta = {"qid": i, "eligible": True, "n_components": len(passages), "eval_contexts": ctxs,
                    "components": [{"i": k, "type": t} for k, t in enumerate(types)],
                    "labels": {"intact": "sufficient", "irr": "sufficient", "restored": "sufficient",
                               "nec": "insufficient"},
                    "label_source": "musique_full_native_pending_audit",
                    "intervention": {"n_removed": len(removed), "n_replacements": types.count("replacement"),
                                     "irr_len_delta": sum(L(d) for d in drop) - sum(L(k) for k in removed)}}
            fm.write(json.dumps(meta) + "\n")
            fx.write(json.dumps({"qid": i, "dataset": "musique_full_train", "family_id": "M:" + i,
                                 "hops": i.split("__")[0], "split": split[i], "label_source": meta["label_source"],
                                 "n_passages": len(passages), "n_removed": len(removed)}) + "\n")
    rep = {"seed": SEED, "train_sha256": sha(a.train), "dev_sha256": sha(a.dev), "fresh_sha256": sha(a.fresh),
           "train_pairs": len(train), "train_instances": len(tr_all), "overlap_audit_eval_vs_train": audit,
           "exclusions": dict(reasons), "eligible_after_screens": len(cand), "accepted": len(acc),
           "split": dict(Counter(split.values())), "hops": {h: len(v) for h, v in sorted(by_hop.items())},
           "split_by_hop": {h: dict(Counter(split[i] for i in v)) for h, v in sorted(by_hop.items())},
           "manifest_sha256": sha(os.path.join(a.out, "manifest.jsonl"))}
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
