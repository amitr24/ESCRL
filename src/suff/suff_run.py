"""SUFF-1 runner (exploratory, development-only): Track A evidence-utility scores, Track B fixed-context structured
readers, Track C context-restricted search agents, and offline credit analysis of Track C search actions.

Inputs: a shared_v1 dataset dir (contexts.private.jsonl, meta.jsonl, manifest.jsonl). Locked evaluation manifests are
never read. Inference (Tracks B, C) is gold-blind: the reference answer is read only by Track A and the credit
analysis, which are offline evidence-utility measurements conditioned on the reference answer a*.
Outputs (never overwritten, mode 'x'):
  A      <out>/trackA_scores.jsonl (ids + numbers), <out>/trackA_raw.private.jsonl (Q, Z)
  B, C   <out>/outputs.private.qwen7b_{B,C}.jsonl in the BL-1 record schema (graded by bl_grade.py)
  credit <out>/credit_rows.jsonl (ids + numbers)
Usage: python -I suff_run.py {a,b,c,credit} <ctx> <out> [--split shared_val] [--limit N] [--fake]
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, os.path.join(HERE, "..", "cf"))
import bl_prompts as P  # noqa: E402
import bl_run as R  # noqa: E402
import suff_core as S  # noqa: E402

MODEL = "qwen_instruct"
KEY = "qwen7b"
CONDS = ["intact", "nec", "irr", "restored"]
EXTRACT_TOK, DECOMP_TOK, ANSWER_TOK, POLICY_TOK = 1536, 512, 768, 256


# ------------------------------------------------------------------ backends
class Suff(R.VLLMBackend):
    def top1(self, prompts):
        """First-token top-20 (text, logprob) per prompt."""
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            lp = c.logprobs[0] if c.logprobs else {}
            res.append(([(v.decoded_token, v.logprob) for v in lp.values()], len(o.prompt_token_ids), 1))
        return res

    def cont_ll(self, prefixes, conts):
        """Teacher-forced sum log-probability of each continuation given its prefix: (sum, n_tokens)."""
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        full = [p + c for p, c in zip(prefixes, conts)]
        n_pre = [len(self.tok(p, add_special_tokens=False)["input_ids"]) for p in prefixes]
        outs = self.llm.generate(full, sp, use_tqdm=False)
        res = []
        for o, k in zip(outs, n_pre):
            ids, pl = o.prompt_token_ids, o.prompt_logprobs
            s, n = 0.0, 0
            for j in range(k, len(ids)):
                d = pl[j] if pl and j < len(pl) else None
                if d and ids[j] in d:
                    s += d[ids[j]].logprob
                    n += 1
            res.append((s, n, len(ids)))
        return res


class FakeSuff(R.FakeBackend):
    """Deterministic plumbing stand-in: answers from passages that contain 'Alpha'."""

    def gen(self, prompts, max_tokens, n=1, temperature=0.0, stop=None, seed=R.SEED):
        res = []
        for p in prompts:
            has = "Alpha" in p.split("Question:")[0]
            if "Decompose the question" in p:
                t = '{"variables": {"ANS": "a", "X1": "b"}, "constraints": [{"id": "C1", "text": "ANS is linked to X1", "vars": ["ANS", "X1"]}, {"id": "C2", "text": "X1 is famous", "vars": ["X1"]}]}'
            elif "Return only JSON: {\"facts\"" in p or "Return the complete corrected JSON" in p:
                t = ('{"facts": [{"constraint": "C1", "bind": {"ANS": "Alpha", "X1": "Beta"}, "passage": 1, '
                     '"quote": "Alpha", "status": "supports"}, {"constraint": "C2", "bind": {"X1": "Beta"}, '
                     '"passage": 1, "quote": "Beta", "status": "supports"}]}') if has else '{"facts": []}'
            elif "reply with only one JSON object" in p:
                if "Doc 1]" not in p and "SEARCH" in p.split("one of:")[-1]:
                    t = '{"action": "SEARCH", "query": "alpha beta"}'
                elif has:
                    t = '{"action": "ANSWER", "answer": "Alpha"}'
                else:
                    t = '{"action": "ABSTAIN"}'
            elif "Exact Answer" in p:
                t = "Exact Answer: Alpha" if has else "Exact Answer: INSUFFICIENT"
            else:
                t = ""
            res.append([(t, "stop", self.count(p), len(t.split()))] * n)
        return res

    def top1(self, prompts):
        return [([("Yes", -0.1 if "Alpha" in p.split("Question:")[0] else -3.0),
                  ("No", -3.0 if "Alpha" in p.split("Question:")[0] else -0.1)], self.count(p), 1) for p in prompts]

    def cont_ll(self, prefixes, conts):
        return [(-0.5 * len(c.split()) if "Alpha" in p else -4.0 * len(c.split()), len(c.split()), 0)
                for p, c in zip(prefixes, conts)]


# ------------------------------------------------------------------ data
def load_ds(ctx, split=None, limit=0, manifest=None):
    rows, meta = R.load(ctx)
    man = manifest or os.path.join(ctx, "manifest.jsonl")
    ids = R.select(rows, meta, 0, None, man if split else None, split)
    return rows, meta, (ids[:limit] if limit else ids)


def need_set(m):
    """Construction 'necessary' components: BCP = gold or answer-visible chunks; MuSiQue = supporting paragraphs."""
    comps = m.get("components") or []
    if comps and "ans_vis" in comps[0]:
        return sorted(c["i"] for c in comps if c["type"] == "gold" or c.get("ans_vis"))
    return sorted(c["i"] for c in comps if c["type"] == "supporting")


def probe_contexts(x, m):
    """Development-only probes (Track A): 'partial' = answer still mentioned but other required evidence removed;
    'dup' = intact plus a verbatim duplicate of one necessary passage (redundant evidence)."""
    from cf_common import text_contains_answer
    ec = m["eval_contexts"]
    out = {}
    refs = [x["answer"]] + list(x.get("answer_aliases") or [])
    if "joint2" in ec:  # BCP: two non-answer-visible evidence chunks removed (construction, build_cf_contexts.py)
        out["partial"] = ec["joint2"]
    else:  # MuSiQue: remove supporting paragraphs that do not mention the answer; keep the answer-bearing ones
        sup = need_set(m)
        hasans = [k for k in sup if any(text_contains_answer(x["passages"][k], r) for r in refs)]
        drop = [k for k in sup if k not in hasans]
        if hasans and drop:
            out["partial"] = [k for k in ec["intact"] if k not in set(drop)]
    need = [k for k in need_set(m) if k in set(ec["intact"])]
    if need:
        out["dup"] = list(ec["intact"]) + [need[0]]
    return out


class Acc(R.Acc):
    def add1(self, pt, ct):
        self.calls += 1
        self.ptok += pt
        self.ctok += ct


def chat(be, user):
    return be.chat_text([{"role": "user", "content": user}])


def fits(be, prompt, max_tokens):
    return be.count(prompt) + max_tokens <= R.MAX_LEN


def gen_batch(be, users, max_tokens):
    """Greedy generation; None for prompts that do not fit the window. Returns [(text, finish, pt, ct) | None]."""
    prompts = [chat(be, u) for u in users]
    ok = [i for i, p in enumerate(prompts) if fits(be, p, max_tokens)]
    outs = be.gen([prompts[i] for i in ok], max_tokens) if ok else []
    res = [None] * len(users)
    for i, o in zip(ok, outs):
        res[i] = o[0]
    return res


def joint_batch(be, users):
    prompts = [chat(be, u) for u in users]
    ok = [i for i, p in enumerate(prompts) if fits(be, p, 1)]
    outs = be.top1([prompts[i] for i in ok]) if ok else []
    res = [(None, "skipped_length", 0)] * len(users)
    for i, (top, pt, _ct) in zip(ok, outs):
        v, src = S.yes_prob(top)
        res[i] = (v, src, pt)
    return res


def ll_batch(be, users, answers):
    prefixes = [chat(be, u) for u in users]
    ok = [i for i, p in enumerate(prefixes) if fits(be, p, 64)]
    res = [(None, 0)] * len(users)
    try:
        outs = be.cont_ll([prefixes[i] for i in ok], [answers[i] for i in ok]) if ok else []
    except Exception as e:  # recorded, never silently replaced by another score
        print("LL_ERROR", type(e).__name__, str(e)[:300], flush=True)
        return [(None, 0)] * len(users), type(e).__name__
    for i, (s, n, _t) in zip(ok, outs):
        res[i] = ((s / n) if n else None, n)
    return res, None


def decompose(be, questions):
    """Gold-blind requirements per unique question. Returns {question: (Q, raw, pt, ct)}."""
    uq = sorted(set(questions))
    outs = gen_batch(be, [S.decomp_user(q) for q in uq], DECOMP_TOK)
    res = {}
    for q, o in zip(uq, outs):
        if o is None:
            res[q] = (S.fallback_q(), "", 0, 0)
        else:
            res[q] = (S.parse_q(o[0]), o[0], o[2], o[3])
    return res


def extract(be, jobs):
    """jobs: [(passages, question, Q, prev_Z or None, issues or None or 'generic')] -> [(Z, raw, pt, ct)]."""
    users = []
    for ps, q, Q, prev, iss in jobs:
        if prev is None:
            users.append(S.extract_user(ps, q, Q))
        else:
            users.append(S.reassess_user(ps, q, Q, prev, None if iss == "generic" else iss))
    outs = gen_batch(be, users, EXTRACT_TOK)
    res = []
    for (ps, q, Q, _p, _i), o in zip(jobs, outs):
        if o is None:
            z = S.empty_z()
            z["stats"]["parse_ok"] = False
            z["stats"]["skipped_length"] = True
            res.append((z, "", 0, 0))
        else:
            res.append((S.parse_z(o[0], ps, Q), o[0], o[2], o[3]))
    return res


def best_C(Q, Z, refs):
    return max((S.consistent_coverage(Q, Z, r) for r in refs), key=lambda d: d["C"])


# ------------------------------------------------------------------ Track A
def track_a(be, rows, meta, ids, out):
    jobs = []
    for q in ids:
        x, m = rows[q], meta[q]
        ctxs = {c: m["eval_contexts"][c] for c in CONDS}
        ctxs.update(probe_contexts(x, m))
        for c, idx in ctxs.items():
            jobs.append((q, c, [x["passages"][j] for j in idx]))
    print("trackA jobs", len(jobs), flush=True)
    t0 = time.time()
    Qs = decompose(be, [rows[q]["question"] for q in ids])
    Zs = extract(be, [(ps, rows[q]["question"], Qs[rows[q]["question"]][0], None, None) for q, c, ps in jobs])
    print("extracted", round(time.time() - t0), "s", flush=True)
    J = joint_batch(be, [S.joint_user(ps, rows[q]["question"], rows[q]["answer"]) for q, c, ps in jobs])
    LL, ll_err = ll_batch(be, [S.ll_user(ps, rows[q]["question"]) for q, c, ps in jobs],
                          [" " + rows[q]["answer"].strip() for q, c, ps in jobs])
    with open(os.path.join(out, "trackA_scores.jsonl"), "x") as fs, \
            open(os.path.join(out, "trackA_raw.private.jsonl"), "x", encoding="utf-8") as fr:
        for k, (q, c, ps) in enumerate(jobs):
            x = rows[q]
            Q = Qs[x["question"]][0]
            Z, zraw, zpt, zct = Zs[k]
            refs = [x["answer"]] + list(x.get("answer_aliases") or [])
            cov = best_C(Q, Z, refs)
            cord = S.ordinary_coverage(Q, Z)
            j, jsrc, _ = J[k]
            ll, lln = LL[k]
            phi = None if j is None else 0.5 * cov["C"] + 0.5 * j
            fs.write(json.dumps({"qid": q, "condition": c, "n_passages": len(ps), "n_constraints": len(Q["constraints"]),
                                 "q_fallback": Q.get("fallback", False), "z_stats": Z["stats"],
                                 "scores": {"LL": ll, "C_ord": cord, "C": cov["C"], "J": j, "Phi": phi,
                                            "Phi_ord": None if j is None else 0.5 * cord + 0.5 * j},
                                 "J_source": jsrc, "LL_tokens": lln, "LL_error": ll_err,
                                 "tokens": {"extract": [zpt, zct]}}) + "\n")
            fr.write(json.dumps({"qid": q, "condition": c, "Q": Q, "Z": Z["facts"], "assignment": cov["assignment"],
                                 "unsatisfied": cov["unsatisfied"]}, ensure_ascii=False) + "\n")
    print("trackA done", round(time.time() - t0), "s", flush=True)


# ------------------------------------------------------------------ Track B
B_METHODS = ["flat", "cite", "flat_rc", "sx_ans", "sx_cov", "sx_cov_thr", "sx_joint", "sx_joint_thr", "sx_rea",
             "sx_gen"]
RC_USER = ("Re-read the passages and reconsider your answer. Check that every part of the question is supported "
           "by the passages and that combined facts refer to the same entities.\n"
           "End with one line: Exact Answer: <short answer or INSUFFICIENT>.")


def rec(be, it, method, answer, state, raw, acc, extra=None):
    r = {"qid": it["qid"], "condition": it["condition"], "method": method, "model": KEY, "repo": be.repo,
         "rev": be.rev, "answer": answer, "state": state, "raw": raw, "n_calls": acc.calls,
         "prompt_tokens": acc.ptok, "completion_tokens": acc.ctok}
    r.update(extra or {})
    return r


def add(acc, o):
    if o is not None:
        acc.add1(o[2], o[3])


def track_b(be, items, out):
    n = len(items)
    recs = {m: [None] * n for m in B_METHODS}
    t0 = time.time()
    # flat / cite / generic reconsideration (2 calls)
    for m, ib in (("flat", "ib_flat"), ("cite", "ib_cite")):
        outs = gen_batch(be, [P.ib_user(ib, it["passages"], it["question"]) for it in items], 1024)
        for i, o in enumerate(outs):
            acc = Acc()
            add(acc, o)
            if o is None:
                recs[m][i] = rec(be, items[i], m, None, "skipped_length", [], acc)
                continue
            a, mode = P.parse_exact_mode(o[0])
            recs[m][i] = rec(be, items[i], m, a, P.classify(a), [o[0]], acc, {"parse_mode": mode})
            if m == "flat":
                recs[m][i]["_text"] = o[0]
    rc_msgs, rc_i = [], []
    for i, it in enumerate(items):
        r0 = recs["flat"][i]
        if r0["state"] == "skipped_length":
            continue
        rc_msgs.append([{"role": "user", "content": P.ib_user("ib_flat", it["passages"], it["question"])},
                        {"role": "assistant", "content": r0["_text"]}, {"role": "user", "content": RC_USER}])
        rc_i.append(i)
    prompts = [be.chat_text(mm) for mm in rc_msgs]
    okk = [k for k, p in enumerate(prompts) if fits(be, p, 1024)]
    outs = be.gen([prompts[k] for k in okk], 1024) if okk else []
    got = {rc_i[k]: o[0] for k, o in zip(okk, outs)}
    for i, it in enumerate(items):
        r0 = recs["flat"][i]
        acc = Acc()
        acc.add1(r0["prompt_tokens"], r0["completion_tokens"]) if r0["n_calls"] else None
        if i not in got:
            recs["flat_rc"][i] = rec(be, it, "flat_rc", None, "skipped_length", [], acc)
            continue
        o = got[i]
        add(acc, o)
        a, mode = P.parse_exact_mode(o[0])
        recs["flat_rc"][i] = rec(be, it, "flat_rc", a, P.classify(a), [r0["_text"], o[0]], acc, {"parse_mode": mode})
    for r in recs["flat"]:
        r.pop("_text", None)
    print("B flat/cite/rc", round(time.time() - t0), "s", flush=True)

    # structured pipeline: Q (per question) -> Z -> candidates; shared stages are computed once and charged to
    # every method that uses them
    Qs = decompose(be, [it["question"] for it in items])
    Z0 = extract(be, [(it["passages"], it["question"], Qs[it["question"]][0], None, None) for it in items])
    base = []
    for i, it in enumerate(items):
        Q, qraw, qpt, qct = Qs[it["question"]]
        Z, zraw, zpt, zct = Z0[i]
        acc = Acc()
        acc.add1(qpt, qct)
        acc.add1(zpt, zct)
        base.append({"Q": Q, "Z": Z, "cands": S.candidates(Q, Z), "acc": acc, "raw": [qraw, zraw]})
    # joint check on the top-2 gold-blind candidates
    jj = [(i, k) for i, b in enumerate(base) for k in range(min(2, len(b["cands"])))]
    Jout = joint_batch(be, [S.joint_user(items[i]["passages"], items[i]["question"], base[i]["cands"][k]["answer"])
                            for i, k in jj])
    Jmap = {}
    for (i, k), (v, src, pt) in zip(jj, Jout):
        Jmap.setdefault(i, {})[k] = v
        base[i].setdefault("jtok", []).append(pt)

    def acc_of(i, joint=False):
        a = Acc()
        b = base[i]
        a.calls, a.ptok, a.ctok = b["acc"].calls, b["acc"].ptok, b["acc"].ctok
        if joint:
            for pt in b.get("jtok", []):
                a.add1(pt, 1)
        return a

    def zx(b):
        return {"z_stats": b["Z"]["stats"], "q_fallback": b["Q"].get("fallback", False), "n_cands": len(b["cands"]),
                "cand_C": [round(c["C"], 3) for c in b["cands"]]}

    # mechanical threshold variants (no extra calls)
    for i, it in enumerate(items):
        b = base[i]
        top = b["cands"][0] if b["cands"] else None
        a = top["answer"] if top and top["C"] >= 1.0 else "INSUFFICIENT"
        recs["sx_cov_thr"][i] = rec(be, it, "sx_cov_thr", a, P.classify(a), [], acc_of(i), zx(b))
        jv = Jmap.get(i, {}).get(0)
        a = top["answer"] if top and jv is not None and jv >= 0.5 else "INSUFFICIENT"
        recs["sx_joint_thr"][i] = rec(be, it, "sx_joint_thr", a, P.classify(a), [], acc_of(i, True),
                                      dict(zx(b), J=jv))

    def answer_stage(method, idxs, Zs, reports, accs, extra):
        outs = gen_batch(be, [S.answer_user(items[i]["passages"], items[i]["question"], base[i]["Q"], Zs[i],
                                            reports[i]) for i in idxs], ANSWER_TOK)
        for i, o in zip(idxs, outs):
            acc = accs[i]
            add(acc, o)
            if o is None:
                recs[method][i] = rec(be, items[i], method, None, "skipped_length", [], acc, extra[i])
                continue
            a, mode = P.parse_exact_mode(o[0])
            recs[method][i] = rec(be, items[i], method, a, P.classify(a), base[i]["raw"] + [o[0]], acc,
                                  dict(extra[i], parse_mode=mode))

    allI = list(range(n))
    answer_stage("sx_ans", allI, {i: base[i]["Z"] for i in allI}, {i: None for i in allI},
                 {i: acc_of(i) for i in allI}, {i: zx(base[i]) for i in allI})
    answer_stage("sx_cov", allI, {i: base[i]["Z"] for i in allI},
                 {i: S.coverage_report(base[i]["Q"], base[i]["cands"]) for i in allI},
                 {i: acc_of(i) for i in allI}, {i: zx(base[i]) for i in allI})
    answer_stage("sx_joint", allI, {i: base[i]["Z"] for i in allI},
                 {i: S.joint_report(base[i]["cands"], Jmap.get(i, {})) for i in allI},
                 {i: acc_of(i, True) for i in allI}, {i: dict(zx(base[i]), J=Jmap.get(i, {}).get(0)) for i in allI})
    print("B sx base", round(time.time() - t0), "s", flush=True)

    # reassessment: same trigger for targeted (sx_rea) and generic (sx_gen); same downstream calls
    def trig(i):
        c = base[i]["cands"]
        return (not c) or c[0]["C"] < 1.0 or (Jmap.get(i, {}).get(0) is None) or Jmap[i][0] < 0.5
    T = [i for i in allI if trig(i)]
    for method, mode in (("sx_rea", "targeted"), ("sx_gen", "generic")):
        jobs = [(items[i]["passages"], items[i]["question"], base[i]["Q"], base[i]["Z"],
                 S.issues_for(base[i]["Q"], base[i]["cands"], Jmap.get(i, {}).get(0)) if mode == "targeted"
                 else "generic") for i in T]
        Z1 = dict(zip(T, extract(be, jobs)))
        accs = {i: acc_of(i, True) for i in allI}
        Zs, cands1 = {}, {}
        for i in allI:
            if i in Z1:
                z, zraw, pt, ct = Z1[i]
                accs[i].add1(pt, ct)
                Zs[i] = z
                cands1[i] = S.candidates(base[i]["Q"], z)
            else:
                Zs[i], cands1[i] = base[i]["Z"], base[i]["cands"]
        jj1 = [(i, k) for i in T for k in range(min(2, len(cands1[i])))]
        J1 = joint_batch(be, [S.joint_user(items[i]["passages"], items[i]["question"], cands1[i][k]["answer"])
                              for i, k in jj1])
        Jm1 = {i: dict(Jmap.get(i, {})) for i in allI}
        for i in T:
            Jm1[i] = {}
        for (i, k), (v, src, pt) in zip(jj1, J1):
            Jm1[i][k] = v
            accs[i].add1(pt, 1)
        reports = {i: S.coverage_report(base[i]["Q"], cands1[i]) + "\n" + S.joint_report(cands1[i], Jm1[i])
                   for i in allI}
        extra = {i: dict(zx({"Z": Zs[i], "Q": base[i]["Q"], "cands": cands1[i]}), J=Jm1[i].get(0),
                         reassessed=i in Z1) for i in allI}
        answer_stage(method, allI, Zs, reports, accs, extra)
    print("B reassess", round(time.time() - t0), "s", flush=True)
    return [r for m in B_METHODS for r in recs[m]]


# ------------------------------------------------------------------ Track C
C_ARMS = ["ag_std", "ag_struct", "ag_suff", "ag_suff_re"]


def track_c(be, items, out):
    Qs = None
    trajs = []
    for arm in C_ARMS:
        for i, it in enumerate(items):
            trajs.append({"arm": arm, "i": i, "bm": P.MiniBM25(it["passages"]), "seen": [], "retrieved": [],
                          "history": [], "steps": [], "raw": [], "acc": Acc(), "Z": S.empty_z(), "z_for": None,
                          "cands": [], "J": {}, "done": None, "n_reassess": 0, "n_invalid_actions": 0,
                          "actions": []})
    if any(t["arm"] != "ag_std" for t in trajs):
        Qs = decompose(be, [it["question"] for it in items])
        for t in trajs:
            if t["arm"] != "ag_std":
                Q, raw, pt, ct = Qs[items[t["i"]]["question"]]
                t["Q"] = Q
                t["acc"].add1(pt, ct)
                t["raw"].append(raw)
    psg = lambda t: [items[t["i"]]["passages"][j] for j in t["seen"]]
    t0 = time.time()
    for step in range(S.MAX_STEPS):
        live = [t for t in trajs if t["done"] is None]
        if not live:
            break
        # 1) structured state refresh where evidence changed
        upd = [t for t in live if t["arm"] != "ag_std" and t["seen"] and t["z_for"] != tuple(t["seen"])]
        for t, (z, raw, pt, ct) in zip(upd, extract(be, [(psg(t), items[t["i"]]["question"], t["Q"], None, None)
                                                         for t in upd])):
            t["Z"], t["z_for"] = z, tuple(t["seen"])
            t["acc"].add1(pt, ct)
            t["raw"].append(raw)
            t["cands"] = S.candidates(t["Q"], z)
            t["J"] = {}
        # 2) sufficiency check (gold-blind) on the top candidate
        need_j = [t for t in live if t["arm"] in ("ag_suff", "ag_suff_re") and t["cands"] and 0 not in t["J"]]
        for t, (v, src, pt) in zip(need_j, joint_batch(be, [S.joint_user(psg(t), items[t["i"]]["question"],
                                                                         t["cands"][0]["answer"]) for t in need_j])):
            t["J"][0] = v
            t["acc"].add1(pt, 1)
        # 3) policy
        users, allowed = [], []
        for t in live:
            it = items[t["i"]]
            rep = None
            if t["arm"] in ("ag_suff", "ag_suff_re"):
                rep = S.coverage_report(t["Q"], t["cands"]) + "\n" + S.joint_report(t["cands"], t["J"])
            u, acts = S.agent_user(t["arm"].replace("ag_", ""), it["question"], psg(t), t["history"],
                                   t.get("Q"), t["Z"] if t["arm"] != "ag_std" else None, rep,
                                   S.MAX_SEARCHES - len(t["history"]), S.MAX_STEPS - step)
            users.append(u)
            allowed.append(acts)
        outs = gen_batch(be, users, POLICY_TOK)
        rea = []
        for t, o, acts in zip(live, outs, allowed):
            if o is None:
                t["done"] = ("", "skipped_length")
                continue
            t["acc"].add1(o[2], o[3])
            t["raw"].append(o[0])
            act, why = S.parse_action(o[0], acts)
            t["actions"].append(act[0] if act else "INVALID:" + why)
            if act is None:
                t["n_invalid_actions"] += 1
                t["done"] = (None, "invalid_action:" + why)
            elif act[0] == "SEARCH":
                idx = t["bm"].search(act[1], S.TOPK)
                t["retrieved"].append(idx)
                t["history"].append(act[1])
                for j in idx:
                    if j not in t["seen"]:
                        t["seen"].append(j)
            elif act[0] == "REASSESS":
                rea.append(t)
            elif act[0] == "ANSWER":
                t["done"] = (act[1], "answer")
            else:
                t["done"] = ("INSUFFICIENT", "abstain")
        # targeted reassessment (counts as the step)
        rea_jobs = [t for t in rea if t["seen"]]
        for t in rea:
            t["n_reassess"] += 1
        for t, (z, raw, pt, ct) in zip(rea_jobs, extract(be, [
                (psg(t), items[t["i"]]["question"], t["Q"], t["Z"],
                 S.issues_for(t["Q"], t["cands"], t["J"].get(0))) for t in rea_jobs])):
            t["Z"], t["z_for"] = z, tuple(t["seen"])
            t["acc"].add1(pt, ct)
            t["raw"].append(raw)
            t["cands"] = S.candidates(t["Q"], z)
            t["J"] = {}
        print(f"C step {step}: live {len(live)} reassess {len(rea)} {round(time.time() - t0)}s", flush=True)
    recs = []
    for t in trajs:
        it = items[t["i"]]
        ans, fin = t["done"] if t["done"] else (None, "max_steps")
        if fin == "skipped_length" and not t["actions"]:
            state = "skipped_length"
        else:
            state = P.classify(ans)
        r = rec(be, it, t["arm"], ans, state, t["raw"], t["acc"],
                {"retrieved": t["retrieved"], "n_searches": len(t["history"]), "n_reassess": t["n_reassess"],
                 "actions": t["actions"], "finish": fin, "seen": t["seen"], "n_passages": len(it["passages"]),
                 "final_J": t["J"].get(0), "final_C": t["cands"][0]["C"] if t["cands"] else None,
                 "z_stats": t["Z"]["stats"]})
        recs.append(r)
    return recs


# ------------------------------------------------------------------ offline credit analysis (Track D substitute)
def credit(be, rows, meta, out):
    """Search-action credit under potentials conditioned on a*, on Track C intact trajectories. Frozen evaluator:
    the untrained backbone at temperature 0 (the policy is not trained here)."""
    import glob
    recs = []
    for f in sorted(glob.glob(os.path.join(out, "outputs.private.*_C.jsonl"))):
        recs += [json.loads(l) for l in open(f, encoding="utf-8")]
    recs = [r for r in recs if r["condition"] == "intact" and r["retrieved"]]
    states = {}
    for r in recs:
        m = meta[r["qid"]]
        cond = m["eval_contexts"]["intact"]
        seen = []
        seq = [tuple(seen)]
        for idx in r["retrieved"]:
            for j in idx:
                if j not in seen:
                    seen.append(j)
            seq.append(tuple(seen))
        r["_seq"] = seq
        for s in seq:
            states[(r["qid"], s)] = None
    keys = sorted(states, key=lambda k: (k[0], len(k[1]), k[1]))
    qs = sorted({k[0] for k in keys})
    Qs = decompose(be, [rows[q]["question"] for q in qs])
    cond = lambda q: meta[q]["eval_contexts"]["intact"]
    P_ = lambda k: [rows[k[0]]["passages"][cond(k[0])[j]] for j in k[1]]
    nz = [k for k in keys if k[1]]
    Z = dict(zip(nz, extract(be, [(P_(k), rows[k[0]]["question"], Qs[rows[k[0]]["question"]][0], None, None)
                                  for k in nz])))
    J = joint_batch(be, [S.joint_user(P_(k), rows[k[0]]["question"], rows[k[0]]["answer"]) for k in keys])
    LL, err = ll_batch(be, [S.ll_user(P_(k), rows[k[0]]["question"]) for k in keys],
                       [" " + rows[k[0]]["answer"].strip() for k in keys])
    sc = {}
    for n, k in enumerate(keys):
        x = rows[k[0]]
        Q = Qs[x["question"]][0]
        z = Z[k][0] if k in Z else S.empty_z()
        refs = [x["answer"]] + list(x.get("answer_aliases") or [])
        c = best_C(Q, z, refs)["C"]
        j = J[n][0]
        sc[k] = {"LL": LL[n][0], "C_ord": S.ordinary_coverage(Q, z), "C": c, "J": j,
                 "Phi": None if j is None else 0.5 * c + 0.5 * j}
    with open(os.path.join(out, "credit_rows.jsonl"), "x") as f:
        for r in recs:
            need = set(need_set(meta[r["qid"]]))
            ci = cond(r["qid"])
            seq = r["_seq"]
            for t in range(1, len(seq)):
                new = set(ci[j] for j in seq[t]) - set(ci[j] for j in seq[t - 1])
                f.write(json.dumps({"qid": r["qid"], "method": r["method"], "t": t,
                                    "new_need": len(new & need), "new_any": len(new),
                                    "need_complete_after": need <= set(ci[j] for j in seq[t]),
                                    "before": sc[(r["qid"], seq[t - 1])], "after": sc[(r["qid"], seq[t])],
                                    "n_steps": len(seq) - 1, "final_state": r["state"]}) + "\n")
    print("credit rows written; LL error:", err, flush=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["a", "b", "c", "credit"])
    ap.add_argument("ctx")
    ap.add_argument("out")
    ap.add_argument("--split", default="shared_val")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rows, meta, ids = load_ds(a.ctx, a.split, a.limit)
    assert ids, "no eligible questions"
    be = FakeSuff() if a.fake else Suff(MODEL)
    if not a.fake:
        R.MAX_LEN = P.MODELS[MODEL].get("max_len", R.MAX_LEN)
    meta_out = {"mode": a.mode, "model": KEY, "repo": be.repo, "rev": be.rev, "split": a.split,
                "n_questions": len(ids), "qid_list_sha": R.h(",".join(ids)), "exploratory": True,
                "labels": "construction labels + automatic gpt-oss support screen; not human-audited"}
    if a.mode == "a":
        track_a(be, rows, meta, ids, a.out)
    elif a.mode == "credit":
        credit(be, rows, meta, a.out)
    else:
        items = R.items_for(rows, meta, ids)
        recs = track_b(be, items, a.out) if a.mode == "b" else track_c(be, items, a.out)
        tag = "B" if a.mode == "b" else "C"
        with open(os.path.join(a.out, f"outputs.private.{KEY}_{tag}.jsonl"), "x", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        st = {}
        for r in recs:
            d = st.setdefault(r["method"], {"states": {}, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
            d["states"][r["state"]] = d["states"].get(r["state"], 0) + 1
            d["calls"] += r["n_calls"]
            d["prompt_tokens"] += r["prompt_tokens"]
            d["completion_tokens"] += r["completion_tokens"]
        meta_out["methods"] = st
    meta_out["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, f"run_meta.suff_{a.mode}_{a.split}.json"), "w") as f:
        json.dump(meta_out, f, indent=1)
    print(json.dumps(meta_out)[:3000], flush=True)


if __name__ == "__main__":
    main()
