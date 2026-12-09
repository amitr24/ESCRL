"""Agent-compatible SFT demonstrations for the Track D 2x2 (exploratory, development-only, shared_train ONLY).

Every example is one policy step in exactly the Track C/D 'std' agent prompt (suff_core.agent_user) with a JSON action
target, so an SFT adapter trained on them is a drop-in initialization for track_d.py (same tool, same BM25 top-3,
same <= 4 searches / <= 7 steps, same action schema).

Construction per training question (gold information is used ONLY to SELECT actions; no target or prompt text is
derived from the reference answer except the final ANSWER string itself):
  SEARCH   greedy plan under the real tool (MiniBM25 over the condition's passages, top 3). Candidate query texts are
           policy-visible only: the question, clauses of the question, titles of documents already retrieved in this
           trajectory, and title + clause. A candidate that contains the reference answer or an alias is never used.
           A search is kept only if it newly retrieves a construction-necessary passage (the first search may instead
           just open the collection when the condition has no necessary passage left).
  ANSWER   sufficient conditions (intact/irr/restored) only, and only if (a) every construction-necessary passage of
           the condition was retrieved, (b) the automatic gold-support screen (gold_support.jsonl) says the condition
           supports the reference, and (c) the frozen evaluator (base model, no adapter) gives J(retrieved, q, a*) >= 0.5
           -- the same support criterion as the Track D v2 reward. Target = the reference answer.
  ABSTAIN  the nec condition only, and only if the screen says it does NOT support the reference and J(retrieved, q, a*)
           < 0.5. A sufficient condition whose plan fails is DROPPED, never relabelled ABSTAIN.
Balance (default): per question the nec demonstration plus one seeded sufficient condition (the next one in seeded
order if the first fails); --pairs-only keeps a question only when both survive (1:1 ANSWER:ABSTAIN trajectories).
Split: shared_train families -> sft_train / sft_val (seeded 10% of families, val is loss-only). shared_val and locked
manifests are never read. Labels are unaudited construction labels + automatic screen.
Outputs (mode 'x'): demos.private.jsonl (trajectories), sft_train.jsonl, sft_val.jsonl (train_lora.py prompt/completion
format), agent_sft_report.json (counts, leakage and shortcut checks; numbers only).
Usage: python -I agent_sft_data.py {build,jfilter,all} <shared_dir> <out> [--datasets bcp,musique] [--limit N] [--fake]
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, os.path.join(HERE, "..", "cf"))
import bl_prompts as P  # noqa: E402
import suff_core as S  # noqa: E402
import suff_run as U  # noqa: E402

SEED = 20261207
SUFF = ["intact", "irr", "restored"]
STOP = set("the a an of in on at to for by with from and or is was were be been being who whom whose which that what "
           "when where why how did does do this these those it its as his her their he she they one".split())
SPLIT_RE = re.compile(r"[,;:?()\"]|\b(?:and|but|who|whom|whose|which|that|where|when|while|after|before|than)\b",
                      re.IGNORECASE)


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def content(s):
    return [t for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if t not in STOP]


def clauses(question):
    out = []
    for part in SPLIT_RE.split(question or ""):
        part = " ".join((part or "").split())
        if len(content(part)) >= 2 and part.lower() not in {x.lower() for x in out}:
            out.append(part)
    return out


def leaks(text, refs):
    from cf_common import text_contains_answer
    return any(text_contains_answer(text, r) for r in refs if r)


def candidate_queries(question, seen_passages, used, refs):
    """Policy-visible query texts only (question, its clauses, titles of retrieved docs, title + clause)."""
    cl = clauses(question)
    titles = []
    for p in seen_passages:
        t = P.split_title(p)[0]
        if len(content(t)) >= 1 and t not in titles:
            titles.append(t)
    cands = [" ".join(question.split())] + cl + titles + [f"{t} {c}" for t in titles for c in cl[:3]]
    out, keys = [], {" ".join(content(u)) for u in used}
    for c in cands:
        k = " ".join(content(c))
        if not k or k in keys or leaks(c, refs):
            continue
        keys.add(k)
        out.append(c[:200])
    return out


def plan(question, passages, target, refs):
    """Greedy search plan. passages: the condition's passages; target: positions of construction-necessary passages.
    Returns (steps [(query, seen_before, history_before)], seen, n_non_gaining)."""
    bm = P.MiniBM25(passages)
    seen, hist, steps, nongain = [], [], [], 0
    while len(hist) < S.MAX_SEARCHES:
        remaining = set(target) - set(seen)
        if hist and not remaining:
            break
        best = None
        for q in candidate_queries(question, [passages[j] for j in seen], hist, refs):
            idx = bm.search(q, S.TOPK)
            gain = len(set(idx) & remaining)
            new = len(set(idx) - set(seen))
            key = (gain, new > 0, -len(q))
            if best is None or key > best[0]:
                best = (key, q, idx)
        if best is None:
            break
        (gain, has_new, _), q, idx = best
        if gain == 0 and (hist or remaining):  # only an opening search may retrieve nothing necessary
            if hist or not has_new:
                break
            nongain += 1
        steps.append((q, list(seen), list(hist)))
        hist.append(q)
        for j in idx:
            if j not in seen:
                seen.append(j)
        if gain == 0:
            break
    return steps, seen, nongain


def family_val(fam, frac):
    return random.Random(f"{SEED}:val:{fam}").random() < frac


def build(a):
    os.makedirs(a.out, exist_ok=True)
    rep = {"datasets": {}, "excluded": Counter(), "fallback_suff_condition": 0}
    with open(os.path.join(a.out, "demos.private.jsonl"), "x", encoding="utf-8") as fo:
        for ds in a.datasets.split(","):
            d = os.path.join(a.shared, ds)
            rows = {str(x["qid"]): x for x in jl(os.path.join(d, "contexts.private.jsonl"))}
            meta = {str(x["qid"]): x for x in jl(os.path.join(d, "meta.jsonl"))}
            man = {str(x["qid"]): x for x in jl(os.path.join(d, "manifest.jsonl"))}
            gs = {(str(x["qid"]), x["condition"]): x["supported"] for x in jl(os.path.join(d, "gold_support.jsonl"))}
            assert gs, f"{ds}: gold_support.jsonl missing"
            qs = sorted((q for q in rows if man.get(q, {}).get("split") == "shared_train"), key=lambda z: (len(z), z))
            assert not any(man[q]["split"] != "shared_train" for q in qs)
            if a.limit:
                qs = qs[:a.limit]
            cnt = Counter()
            for q in qs:
                x, m = rows[q], meta[q]
                if not m.get("eligible") or not all(c in m["eval_contexts"] for c in U.CONDS):
                    rep["excluded"]["ineligible"] += 1
                    continue
                refs = [x["answer"]] + list(x.get("answer_aliases") or [])
                if leaks(x["question"], refs):
                    rep["excluded"]["question_contains_answer"] += 1
                    continue
                need = set(U.need_set(m))
                fam = str(man[q].get("family_id", q))
                order = SUFF[:]
                random.Random(f"{SEED}:{ds}:{q}").shuffle(order)
                out = []
                for c in ["nec"] + order:
                    if c != "nec" and any(t["condition"] != "nec" for t in out):
                        break
                    cond = m["eval_contexts"][c]
                    ps = [x["passages"][j] for j in cond]
                    target = [k for k, j in enumerate(cond) if j in need]
                    sup = gs.get((q, c))
                    if sup is None:
                        rep["excluded"][f"{c}_screen_unknown"] += 1
                        continue
                    if (c == "nec") == bool(sup):
                        rep["excluded"][f"{c}_screen_conflict"] += 1
                        continue
                    if c != "nec" and not target:
                        rep["excluded"][f"{c}_no_necessary_passage"] += 1
                        continue
                    steps, seen, nongain = plan(x["question"], ps, target, refs)
                    if not steps:
                        rep["excluded"][f"{c}_no_search"] += 1
                        continue
                    if c != "nec" and not set(target) <= set(seen):
                        rep["excluded"]["suff_plan_failed"] += 1
                        continue
                    if c != "nec" and c != order[0]:
                        rep["fallback_suff_condition"] += 1
                    out.append({"dataset": ds, "qid": q, "condition": c, "family_id": fam,
                                "split": "val" if family_val(fam, a.val_frac) else "train",
                                "final": "ABSTAIN" if c == "nec" else "ANSWER", "steps": steps, "seen": seen,
                                "cond_ids": cond, "nongain": nongain,
                                "target_acquired": len(set(target) & set(seen)), "n_target": len(target)})
                if a.pairs_only and not (any(t["final"] == "ABSTAIN" for t in out)
                                         and any(t["final"] == "ANSWER" for t in out)):
                    rep["excluded"]["pair_incomplete"] += 1
                    continue
                for t in out:
                    fo.write(json.dumps(t, ensure_ascii=False) + "\n")
                    cnt[f"{t['split']}:{t['final']}"] += 1
            rep["datasets"][ds] = {"train_questions_considered": len(qs), "trajectories": dict(cnt)}
    rep["excluded"] = dict(rep["excluded"])
    json.dump(rep, open(os.path.join(a.out, "build_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return round(s / (len(pos) * len(neg)), 4)


def jfilter(a):
    """Frozen-evaluator support check of every demonstration's final state, then the SFT files."""
    demos = jl(os.path.join(a.out, "demos.private.jsonl"))
    data = {}
    for ds in a.datasets.split(","):
        d = os.path.join(a.shared, ds)
        data[ds] = {str(x["qid"]): x for x in jl(os.path.join(d, "contexts.private.jsonl"))}
    if a.fake:
        be = U.FakeSuff()
    else:
        be = U.Suff(U.MODEL)
        U.R.MAX_LEN = P.MODELS[U.MODEL].get("max_len", U.R.MAX_LEN)
    users = []
    for t in demos:
        x = data[t["dataset"]][t["qid"]]
        users.append(S.joint_user([x["passages"][t["cond_ids"][j]] for j in t["seen"]], x["question"], x["answer"]))
    J = U.joint_batch(be, users)
    keep, rep = {}, {"jfilter": Counter(), "J_mean": {}}
    js = {"ANSWER": [], "ABSTAIN": []}
    for t, (v, src, _) in zip(demos, J):
        t["J"] = v
        if v is None:
            rep["jfilter"]["J_missing"] += 1
            continue
        js[t["final"]].append(v)
        ok = v >= 0.5 if t["final"] == "ANSWER" else v < 0.5
        rep["jfilter"][f"{t['final']}_{'kept' if ok else 'dropped'}"] += 1
        if ok:
            keep.setdefault((t["dataset"], t["qid"]), []).append(t)
    rep["J_mean"] = {k: (round(sum(v) / len(v), 4) if v else None) for k, v in js.items()}
    if a.pairs_only:
        keep = {k: v for k, v in keep.items() if {t["final"] for t in v} == {"ANSWER", "ABSTAIN"}}
    # val must be non-empty (the trainer cannot take an empty eval set): when a dataset's seeded 10% family draw kept
    # no val family (small smoke builds), move its family with the lowest draw value. Larger builds are unchanged.
    rep["val_fallback_families"] = {}
    for ds in a.datasets.split(","):
        ts = [t for (d, _), v in keep.items() if d == ds for t in v]
        fams = sorted({t["family_id"] for t in ts})
        if a.val_frac > 0 and len(fams) >= 2 and not any(t["split"] == "val" for t in ts):
            f0 = min(fams, key=lambda f: (random.Random(f"{SEED}:val:{f}").random(), f))
            for t in ts:
                if t["family_id"] == f0:
                    t["split"] = "val"
            rep["val_fallback_families"][ds] = 1
    files = {s: open(os.path.join(a.out, f"sft_{s}.jsonl"), "x", encoding="utf-8") for s in ("train", "val")}
    cnt, leak, plen, nsearch = Counter(), Counter(), {"ANSWER": [], "ABSTAIN": []}, {"ANSWER": [], "ABSTAIN": []}
    for (ds, q), ts in sorted(keep.items()):
        x = data[ds][q]
        refs = [x["answer"]] + list(x.get("answer_aliases") or [])
        for t in ts:
            ps = [x["passages"][j] for j in t["cond_ids"]]
            acts_seq = [("SEARCH", qq, sb, hb) for qq, sb, hb in t["steps"]]
            acts_seq.append((t["final"], None, t["seen"], [s[0] for s in t["steps"]]))
            for k, (kind, qq, seen, hist) in enumerate(acts_seq):
                u, acts = S.agent_user("std", x["question"], [ps[j] for j in seen], hist,
                                       searches_left=S.MAX_SEARCHES - len(hist), steps_left=S.MAX_STEPS - k)
                if kind == "SEARCH":
                    tgt = json.dumps({"action": "SEARCH", "query": qq}, ensure_ascii=False)
                    leak["search_query_contains_answer"] += leaks(qq, refs)
                elif kind == "ANSWER":
                    tgt = json.dumps({"action": "ANSWER", "answer": " ".join(str(x["answer"]).split())},
                                     ensure_ascii=False)
                else:
                    tgt = json.dumps({"action": "ABSTAIN"})
                act, why = S.parse_action(tgt, acts)
                assert act is not None and act[0] == kind, (kind, why)
                masked = S.agent_user("std", x["question"], ["(document)"] * len(seen), hist,
                                      searches_left=S.MAX_SEARCHES - len(hist), steps_left=S.MAX_STEPS - k)[0]
                leak["prompt_outside_passages_contains_answer"] += leaks(masked, refs)
                rec = {"id": f"{ds}:{q}:{t['condition']}:{k}", "dataset": ds, "qid": q, "condition": t["condition"],
                       "family_id": t["family_id"], "step": k, "action": kind, "final": t["final"],
                       "prompt": [{"role": "user", "content": u}], "completion": [{"role": "assistant", "content": tgt}]}
                files[t["split"]].write(json.dumps(rec, ensure_ascii=False) + "\n")
                cnt[f"{ds}:{t['split']}:{kind}"] += 1
                if kind != "SEARCH":
                    plen[kind].append(len(u))
                    nsearch[kind].append(len(hist))
            cnt[f"{ds}:{t['split']}:trajectories_{t['final']}"] += 1
    for f in files.values():
        f.close()
    assert a.val_frac <= 0 or any(k.split(":")[1] == "val" for k in cnt), "empty sft_val"
    assert leak["search_query_contains_answer"] == 0 and leak["prompt_outside_passages_contains_answer"] == 0, leak
    rep.update({"examples": dict(cnt), "leakage": dict(leak), "jfilter": dict(rep["jfilter"]),
                "shortcut_checks": {
                    "auc_final_prompt_chars_answer_vs_abstain": auc(plen["ANSWER"], plen["ABSTAIN"]),
                    "auc_n_searches_answer_vs_abstain": auc(nsearch["ANSWER"], nsearch["ABSTAIN"]),
                    "mean_searches": {k: (round(sum(v) / len(v), 3) if v else None) for k, v in nsearch.items()},
                    "note": "0.5 = no signal; |AUC-0.5| > 0.1 is reported as a possible shortcut"},
                "pairs_only": a.pairs_only, "seed": SEED,
                "labels": "unaudited construction labels + automatic gpt-oss screen + frozen-evaluator J filter"})
    br = os.path.join(a.out, "build_report.json")
    if os.path.exists(br):
        rep["build"] = json.load(open(br))
    with open(os.path.join(a.out, "agent_sft_report.json"), "x") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps({k: rep[k] for k in ("examples", "leakage", "jfilter", "J_mean", "shortcut_checks")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "jfilter", "all"])
    ap.add_argument("shared")
    ap.add_argument("out")
    ap.add_argument("--datasets", default="bcp,musique")
    ap.add_argument("--limit", type=int, default=0, help="first N train questions per dataset (smoke)")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--no-pairs-only", dest="pairs_only", action="store_false")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    if a.mode in ("build", "all"):
        build(a)
    if a.mode in ("jfilter", "all"):
        jfilter(a)


if __name__ == "__main__":
    main()
