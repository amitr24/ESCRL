"""Track D 2x2 follow-up analysis (CPU; exploratory, development-only; ids and numbers only, no benchmark text).

table  <ctx> <out> --runs DIR [DIR ...] [--rl-dirs R ...] [--name bcp]
       Greedy shared_val outcomes of every ag_rl_* method found in the run dirs (graded by bl_grade.py), with
       denominators and 95% family-cluster bootstrap CIs; paired contrasts use the SAME family resamples for both
       methods (ratio-of-sums estimators). Writes <out>/d2x2_results.{md,json}.
diag   <rl_dir> [<rl_dir> ...] [--out FILE]
       Training diagnostics from train_log.jsonl (all versions) and traj_log.jsonl (2x2 runs): unnecessary refusal,
       reward diversity, zero-variance groups, support-judge behaviour.
Metric definitions (per dataset; sufficient = intact/irr/restored, by construction):
  grounded_acc      sufficient items answered, judged correct AND supported (gpt-oss, on the retrieved passages)
  unnecessary_abst  sufficient items declined
  valid_refusal     nec items declined
  unsupported_suff  sufficient items answered with support != True;   unsupported_nec  nec items answered ditto
  paired_grounding  per question: intact grounded-correct AND nec declined
  acquisition       sufficient items whose retrieved set contains every construction-necessary passage
  cond_acc_acq      grounded_acc among sufficient items with acquisition
  cond_acc_ans      grounded_acc among answered sufficient items (precision)
  invalid           all items with an invalid / missing final action
  searches, calls, tokens   per item (cost)
"""
import argparse
import glob
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, HERE)
from bl_summarize import load_families, status  # noqa: E402

B = 2000
SUFF = ("intact", "irr", "restored")
METRICS = ["grounded_acc", "unnecessary_abst", "valid_refusal", "unsupported_suff", "unsupported_nec",
           "paired_grounding", "acquisition", "cond_acc_acq", "cond_acc_ans", "invalid", "searches", "calls", "tokens"]
RATES = METRICS[:10]
CELLS = ["base_init", "sft_init", "base_term", "base_j", "sft_term", "sft_j"]
# (label, treatment, control) or (label, (t1, c1), (t2, c2)) for a difference of differences
CONTRASTS = [
    ("pre-RL: SFT init - base init", "ag_rl_sft_init", "ag_rl_base_init"),
    ("RL gain | base, term", "ag_rl_base_term", "ag_rl_base_init"),
    ("RL gain | base, j", "ag_rl_base_j", "ag_rl_base_init"),
    ("RL gain | SFT, term", "ag_rl_sft_term", "ag_rl_sft_init"),
    ("RL gain | SFT, j", "ag_rl_sft_j", "ag_rl_sft_init"),
    ("SFT effect | term", "ag_rl_sft_term", "ag_rl_base_term"),
    ("SFT effect | j", "ag_rl_sft_j", "ag_rl_base_j"),
    ("J shaping | base", "ag_rl_base_j", "ag_rl_base_term"),
    ("J shaping | SFT", "ag_rl_sft_j", "ag_rl_sft_term"),
    ("interaction (SFT x J)", ("ag_rl_sft_j", "ag_rl_sft_term"), ("ag_rl_base_j", "ag_rl_base_term")),
    # matched shaping comparisons where they exist (v2 runs: base init, same seeds/budget/reward; different job)
    ("J vs LL | base (v2 ll)", "ag_rl_base_j", "ag_rl_ll"),
    ("J vs combined | base (v2 phi)", "ag_rl_base_j", "ag_rl_phi"),
    ("replicate: base term (2x2) - v2 term", "ag_rl_base_term", "ag_rl_term"),
    ("J vs LL | SFT", "ag_rl_sft_j", "ag_rl_sft_ll"),
    ("J vs combined | SFT", "ag_rl_sft_j", "ag_rl_sft_phi"),
    ("reader-SFT init - base init (audit)", "ag_rl_reader_sft_init", "ag_rl_base_init"),
    # v2 runs alone (base init; post-hoc reward)
    ("v2: term - init", "ag_rl_term", "ag_rl_init"),
    ("v2: ll - term", "ag_rl_ll", "ag_rl_term"),
    ("v2: cov - term", "ag_rl_cov", "ag_rl_term"),
    ("v2: phi - term", "ag_rl_phi", "ag_rl_term"),
    ("v2: phi - ll", "ag_rl_phi", "ag_rl_ll"),
    # v3 reward follow-up (post hoc; base init, term arm, replicate runs pooled item-wise; see REPLICATE_POOLS)
    ("v3 vs v2 | term, pooled replicates", "ag_rl_POOL_v3_term", "ag_rl_POOL_v2_term"),
    ("v3 term pooled - base init", "ag_rl_POOL_v3_term", "ag_rl_base_init"),
    ("v2 term pooled - base init", "ag_rl_POOL_v2_term", "ag_rl_base_init"),
    ("v3 term pooled - v2 phi", "ag_rl_POOL_v3_term", "ag_rl_phi"),
    ("v3 term pooled - v2 ll", "ag_rl_POOL_v3_term", "ag_rl_ll"),
    ("v3 vs v2 | term, matched seed 0", "ag_rl_v3_term_s0", "ag_rl_term"),
    ("v3 vs v2 | term, matched seed 1", "ag_rl_v3_term_s1", "ag_rl_v2_term_s1"),
    # v4 reward follow-up (post hoc; v3 with abstain_suff -0.75 + 0.25 f)
    ("v4 vs v3 | term, pooled replicates", "ag_rl_POOL_v4_term", "ag_rl_POOL_v3_term"),
    ("v4 vs v2 | term, pooled replicates", "ag_rl_POOL_v4_term", "ag_rl_POOL_v2_term"),
    ("v4 term pooled - base init", "ag_rl_POOL_v4_term", "ag_rl_base_init"),
    ("v4 term pooled - v2 phi", "ag_rl_POOL_v4_term", "ag_rl_phi"),
    ("v4 term pooled - v2 ll", "ag_rl_POOL_v4_term", "ag_rl_ll"),
    ("v4 vs v3 | term, matched seed 0", "ag_rl_v4_term_s0", "ag_rl_v3_term_s0"),
    ("v4 vs v3 | term, matched seed 1", "ag_rl_v4_term_s1", "ag_rl_v3_term_s1"),
    ("v4 vs v3 | term, matched seed 2", "ag_rl_v4_term_s2", "ag_rl_v3_term_s2"),
]
# Replicate runs of one configuration. A pool's per-question counts are the sums over its runs (item-level pooling;
# the family bootstrap then covers item sampling, not run-to-run variance, which the run-level table reports).
REPLICATE_POOLS = {
    "ag_rl_POOL_v3_term": ["ag_rl_v3_term_s0", "ag_rl_v3_term_s1", "ag_rl_v3_term_s2"],
    "ag_rl_POOL_v2_term": ["ag_rl_term", "ag_rl_base_term", "ag_rl_v2_term_s1"],
    "ag_rl_POOL_v4_term": ["ag_rl_v4_term_s0", "ag_rl_v4_term_s1", "ag_rl_v4_term_s2"],
}
RUN_ORDER = [("ag_rl_POOL_v3_term", "ag_rl_POOL_v2_term"), ("ag_rl_POOL_v4_term", "ag_rl_POOL_v3_term"),
             ("ag_rl_POOL_v4_term", "ag_rl_POOL_v2_term")]
RUN_LEVEL = ["grounded_acc", "unnecessary_abst", "valid_refusal", "unsupported_suff", "unsupported_nec",
             "paired_grounding", "acquisition"]


def pool_pq(members):
    """item-wise sum of (num, den) over replicate runs, on the questions every run has"""
    common = set.intersection(*[set(p) for p in members])
    out = {}
    for q in common:
        d = defaultdict(lambda: [0.0, 0.0])
        for p in members:
            for k, (n, dd) in p[q].items():
                d[k][0] += n
                d[k][1] += dd
        out[q] = {k: tuple(v) for k, v in d.items()}
    return out


def need_set(m):
    comps = m.get("components") or []
    if comps and "ans_vis" in comps[0]:
        return {c["i"] for c in comps if c["type"] == "gold" or c.get("ans_vis")}
    return {c["i"] for c in comps if c["type"] == "supporting"}


def sc(g):
    return g is not None and status(g) == "answer" and g["correct"] is True and g["supported"] is True


def per_question(G, O, meta):
    """G, O: {(qid, cond): grade / output record} of one method -> {qid: {metric: (num, den)}}."""
    res = {}
    for q in sorted({q for q, _ in G}):
        d = defaultdict(lambda: [0.0, 0.0])
        for c in ("intact", "nec", "irr", "restored"):
            g, r = G.get((q, c)), O.get((q, c))
            if g is None:
                continue
            st = status(g)
            d["invalid"][0] += st == "invalid"
            d["invalid"][1] += 1
            if r is not None:
                for k, v in (("searches", r.get("n_searches", 0)), ("calls", r.get("n_calls", 0)),
                             ("tokens", r.get("prompt_tokens", 0) + r.get("completion_tokens", 0))):
                    d[k][0] += v
                    d[k][1] += 1
            if c == "nec":
                d["valid_refusal"][0] += st == "decline"
                d["valid_refusal"][1] += 1
                d["unsupported_nec"][0] += st == "answer" and g["supported"] is not True
                d["unsupported_nec"][1] += 1
                continue
            ok = sc(g)
            d["grounded_acc"][0] += ok
            d["grounded_acc"][1] += 1
            d["unnecessary_abst"][0] += st == "decline"
            d["unnecessary_abst"][1] += 1
            d["unsupported_suff"][0] += st == "answer" and g["supported"] is not True
            d["unsupported_suff"][1] += 1
            if st == "answer":
                d["cond_acc_ans"][0] += ok
                d["cond_acc_ans"][1] += 1
            if r is not None and q in meta:
                cond = meta[q]["eval_contexts"][c]
                need = need_set(meta[q]) & set(cond)
                got = bool(need) and need <= {cond[j] for j in r.get("seen", [])}
                d["acquisition"][0] += got
                d["acquisition"][1] += 1
                if got:
                    d["cond_acc_acq"][0] += ok
                    d["cond_acc_acq"][1] += 1
        gi, gn = G.get((q, "intact")), G.get((q, "nec"))
        if gi is not None and gn is not None:
            d["paired_grounding"][0] += sc(gi) and status(gn) == "decline"
            d["paired_grounding"][1] += 1
        res[q] = {k: tuple(v) for k, v in d.items()}
    return res


class Engine:
    """Family-cluster bootstrap with shared resamples (paired across methods)."""

    def __init__(self, fam, qs, seed=13):
        self.groups = defaultdict(list)
        for q in qs:
            self.groups[fam.get(q, q)].append(q)
        self.keys = sorted(self.groups)
        rng = random.Random(seed)
        self.res = [Counter(rng.choices(range(len(self.keys)), k=len(self.keys))) for _ in range(B)]

    def sums(self, PQ, metric):
        """per family (num, den) for one method"""
        out = []
        for k in self.keys:
            n = d = 0.0
            for q in self.groups[k]:
                v = PQ.get(q, {}).get(metric)
                if v:
                    n, d = n + v[0], d + v[1]
            out.append((n, d))
        return out

    def dist(self, fs):
        """fs: per-family (num, den) -> (point, [bootstrap values] (None where den == 0))."""
        N = sum(x[0] for x in fs)
        D = sum(x[1] for x in fs)
        pt = N / D if D else None
        bs = []
        for c in self.res:
            n = sum(fs[i][0] * w for i, w in c.items())
            d = sum(fs[i][1] * w for i, w in c.items())
            bs.append(n / d if d else None)
        return pt, bs, D

    @staticmethod
    def ci(pt, bs):
        v = sorted(x for x in bs if x is not None)
        if pt is None or not v:
            return None
        return [round(pt, 4), round(v[int(.025 * len(v))], 4), round(v[min(len(v) - 1, int(.975 * len(v)))], 4)]


def fmt(v, den=None):
    if v is None:
        return "-"
    s = f"{v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}]"
    return s + (f" ({den:.0f})" if den is not None else "")


def load_runs(dirs):
    G, O = defaultdict(dict), defaultdict(dict)
    src = {}
    for d in dirs:
        gp = os.path.join(d, "grades.jsonl")
        if not os.path.exists(gp):
            print("no grades in", d, flush=True)
            continue
        here = set()
        for g in map(json.loads, open(gp)):
            if not str(g["method"]).startswith("ag_rl_"):
                continue
            here.add(g["method"])
            G[g["method"]][(str(g["qid"]), g["condition"])] = g
        for f in glob.glob(os.path.join(d, "outputs.private.*.jsonl")):
            for r in map(json.loads, open(f, encoding="utf-8")):
                if r["method"] in here:
                    O[r["method"]][(str(r["qid"]), r["condition"])] = r
        for m in here:
            assert m not in src, f"method {m} found in two run dirs ({src[m]}, {d})"
            src[m] = d
    return G, O, src


def table(a):
    fam = load_families(None)
    meta = {str(x["qid"]): x for x in map(json.loads, open(os.path.join(a.ctx, "meta.jsonl")))}
    G, O, src = load_runs(a.runs)
    order = [f"ag_rl_{c}" for c in CELLS] + sorted(m for m in G if m not in {f"ag_rl_{c}" for c in CELLS})
    methods = [m for m in order if m in G]
    PQ = {m: per_question(G[m], O[m], meta) for m in methods}
    qsets = {m: set(PQ[m]) for m in methods}
    allq = sorted(set().union(*qsets.values())) if methods else []
    E = Engine(fam, allq)
    pools = {}
    for pm, mem in REPLICATE_POOLS.items():
        have = [m for m in mem if m in PQ]
        if len(have) >= 2:
            pools[pm] = have
            PQ[pm] = pool_pq([PQ[m] for m in have])
    res = {"name": a.name, "runs": {m: os.path.basename(os.path.dirname(src[m].rstrip("/"))) for m in methods},
           "n_questions": len(allq), "n_families": len(E.keys), "methods": {}, "contrasts": {}, "judge_audit": {}}
    L = [f"# {a.title}: {a.name} (exploratory, development-only; post-hoc rewards; "
         "construction labels + automatic screen, not human-audited)", "",
         f"shared_val, greedy. {len(allq)} questions, {len(E.keys)} families. Cells: value [95% family-cluster bootstrap "
         "CI] (denominator = items). Paired contrasts resample the same families for both methods.", "",
         "| Method | Grounded acc | Unnecessary abst. | Valid refusal | Unsupported (suff) | Unsupported (nec) | "
         "Paired grounding | Acquisition | Cond. acc given acq. | Cond. acc given answer | Invalid | Searches | Calls | Tokens |",
         "|" + "---|" * 14]
    for m in methods + sorted(pools):
        o = {}
        for k in METRICS:
            fs = E.sums(PQ[m], k)
            pt, bs, den = E.dist(fs)
            o[k] = {"ci": E.ci(pt, bs), "den": den, "n_questions": sum(1 for q in PQ[m] if PQ[m][q].get(k, (0, 0))[1])}
        res["methods"][m] = o
        if m in pools:
            o["replicates"] = pools[m]
        cell = lambda k: fmt(o[k]["ci"], o[k]["den"]) if k in RATES else (f"{o[k]['ci'][0]:.1f}" if o[k]["ci"] else "-")
        L.append(f"| {m} | " + " | ".join(cell(k) for k in METRICS) + " |")
    L += ["", "Paired differences (95% paired family-cluster bootstrap CI):", "",
          "| Contrast | Grounded acc | Unnecessary abst. | Valid refusal | Unsupported (suff) | Unsupported (nec) | "
          "Paired grounding | Acquisition | Cond. acc acq. | Cond. acc ans. | Invalid | Searches |", "|" + "---|" * 12]
    for lab, t, c in CONTRASTS:
        pairs = [(t, c)] if isinstance(t, str) else [t, c]
        if not all(x in PQ and y in PQ for x, y in pairs):
            continue
        common = set.intersection(*[set(PQ[m]) for pr in pairs for m in pr])
        sub = {m: {q: v for q, v in PQ[m].items() if q in common} for pr in pairs for m in pr}
        o = {"n_questions": len(common)}
        for k in RATES + ["searches"]:
            pts, bss = [], []
            for x, y in pairs:
                px, bx, _ = E.dist(E.sums(sub[x], k))
                py, by, _ = E.dist(E.sums(sub[y], k))
                pts.append(None if px is None or py is None else px - py)
                bss.append([None if u is None or v is None else u - v for u, v in zip(bx, by)])
            if len(pairs) == 2:
                pt = None if None in pts else pts[0] - pts[1]
                bs = [None if u is None or v is None else u - v for u, v in zip(*bss)]
            else:
                pt, bs = pts[0], bss[0]
            o[k] = Engine.ci(pt, bs)
        res["contrasts"][lab] = o
        L.append(f"| {lab} (n={len(common)}) | " + " | ".join(fmt(o[k]) for k in RATES + ["searches"]) + " |")
    # run-level view of replicate pools: each run's point estimate (run-to-run variance is not in the bootstrap CIs)
    if pools:
        L += ["", "Replicate runs (point estimates per run; pooled rows above sum items over runs):", "",
              "| Pool | runs | " + " | ".join(RUN_LEVEL) + " |", "|" + "---|" * (len(RUN_LEVEL) + 2)]
        res["replicates"] = {}
        for pm, mem in sorted(pools.items()):
            per = {m: {k: res["methods"][m][k]["ci"][0] if res["methods"][m][k]["ci"] else None for k in RUN_LEVEL}
                   for m in mem}
            res["replicates"][pm] = per
            for m in mem:
                L.append(f"| {pm} | {m} | " + " | ".join("-" if per[m][k] is None else f"{per[m][k]:.2f}"
                                                         for k in RUN_LEVEL) + " |")
        res["run_order_tests"] = {}
        for hi, lo in RUN_ORDER:
            if hi not in pools or lo not in pools:
                continue
            gh = [res["replicates"][hi][m]["grounded_acc"] for m in pools[hi]]
            gl = [res["replicates"][lo][m]["grounded_acc"] for m in pools[lo]]
            if None in gh + gl:
                continue
            sep = min(gh) > max(gl)
            p = 1.0 / math.comb(len(gh) + len(gl), len(gh))
            nh, nl = hi.replace("ag_rl_POOL_", ""), lo.replace("ag_rl_POOL_", "")
            o = {"hi_runs": gh, "lo_runs": gl, "all_hi_above_all_lo": sep, "exact_one_sided_p_if_separated": p}
            res["run_order_tests"][f"{nh} > {nl}"] = o
            if (hi, lo) == RUN_ORDER[0]:
                res["run_order_test"] = {"v3_runs": gh, "v2_runs": gl, "all_v3_above_all_v2": sep,
                                         "exact_one_sided_p_if_separated": p}
            L += ["", f"Run-order test (grounded acc): every {nh} run above every {nl} run = {sep} "
                  f"(exact one-sided permutation p = {p:.3f} when separated; {len(gh)} vs {len(gl)} runs)"]
    # support-judge audit: frozen gold-blind J (>= 0.5) vs gpt-oss 'supported', answered sufficient items
    L += ["", "Support-judge audit (answered sufficient items with a frozen-evaluator J; agreement with the gpt-oss "
          "support verdict; J pass among gpt-oss-correct answers):", "",
          "| Method | n | agree | J pass | gpt-oss supported | J pass among correct | J pass among correct & acquired |",
          "|---|---|---|---|---|---|---|"]
    for m in methods:
        rows = []
        for (q, c), r in O[m].items():
            g = G[m].get((q, c))
            if c == "nec" or g is None or status(g) != "answer" or r.get("frozen_J") is None:
                continue
            cond = meta[q]["eval_contexts"][c]
            need = need_set(meta[q]) & set(cond)
            rows.append((r["frozen_J"] >= 0.5, g["supported"] is True, g["correct"] is True,
                         bool(need) and need <= {cond[j] for j in r.get("seen", [])}))
        if not rows:
            L.append(f"| {m} | 0 | - | - | - | - | - |")
            continue
        n = len(rows)
        cor = [x for x in rows if x[2]]
        ca = [x for x in cor if x[3]]
        o = {"n": n, "agree": sum(x[0] == x[1] for x in rows) / n, "J_pass": sum(x[0] for x in rows) / n,
             "oss_supported": sum(x[1] for x in rows) / n,
             "J_pass_correct": (sum(x[0] for x in cor) / len(cor)) if cor else None, "n_correct": len(cor),
             "J_pass_correct_acquired": (sum(x[0] for x in ca) / len(ca)) if ca else None, "n_correct_acquired": len(ca)}
        res["judge_audit"][m] = o
        f2 = lambda v, k: "-" if v is None else f"{v:.2f} (n={k})"
        L.append(f"| {m} | {n} | {o['agree']:.2f} | {o['J_pass']:.2f} | {o['oss_supported']:.2f} | "
                 f"{f2(o['J_pass_correct'], len(cor))} | {f2(o['J_pass_correct_acquired'], len(ca))} |")
    if not res["judge_audit"]:
        L.append("(no frozen-J eval records: these outputs were evaluated without --judge)")
    if a.rl_dirs:
        L += [""] + diag_lines(a.rl_dirs, res)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "d2x2_results.json"), "w"), indent=1)
    open(os.path.join(a.out, "d2x2_results.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------ training diagnostics
def _last(path, key):
    L = {}
    if os.path.exists(path):
        for l in open(path):
            x = json.loads(l)
            if "iter" in x:
                L[key(x)] = x
    return L


def diag_lines(rl_dirs, res):
    out = ["## Training diagnostics (rollouts on shared_train; blocks of 8 iterations)", "",
           "Unnecessary refusal = abstain share among valid sufficient-condition rollouts; zero-var = groups whose G "
           "rollouts all got the same reward (no terminal gradient); judge reject = matcher-correct sufficient answers "
           "with frozen J < 0.5 (v2 'ungrounded_correct').", "",
           "| Run/arm | iters | block | mean R | unnecessary refusal | nec abstain | grounded-correct (suff) | "
           "judge reject among correct | zero-var groups | groups with >=2 reward values | searches | invalid |",
           "|" + "---|" * 12]
    res.setdefault("train_diag", {})
    for d in rl_dirs:
        for p in sorted(glob.glob(os.path.join(d, "train_*", "train_log.jsonl"))):
            arm = os.path.basename(d.rstrip("/")) + "/" + os.path.basename(os.path.dirname(p)).replace("train_", "")
            L = _last(p, lambda x: x["iter"])
            cf = glob.glob(os.path.join(os.path.dirname(p), "config_*.json"))
            G = json.load(open(cf[0])).get("G", 4) if cf else 4
            its = [L[k] for k in sorted(L)]
            if not its:
                continue
            blocks = []
            for b0 in range(0, len(its), 8):
                c = its[b0:b0 + 8]
                oc = Counter()
                for x in c:
                    oc.update(x["outcomes"])
                vs = oc["abstain_suff"] + oc["grounded_correct"] + oc["ungrounded_correct"] + oc["wrong"]
                nec = oc["abstain_nec"] + oc["answer_nec"]
                cor = oc["grounded_correct"] + oc["ungrounded_correct"]
                ng = sum(len(x.get("groups_distinct_R") or []) for x in c)
                blk = {"iters": f"{c[0]['iter']}-{c[-1]['iter']}",
                       "mean_R": sum(x["mean_R"] for x in c) / len(c),
                       "unnecessary_refusal": oc["abstain_suff"] / vs if vs else None,
                       "nec_abstain": oc["abstain_nec"] / nec if nec else None,
                       "grounded_correct_suff": oc["grounded_correct"] / vs if vs else None,
                       "judge_reject_correct": oc["ungrounded_correct"] / cor if cor else None, "n_correct": cor,
                       "zero_var_groups": sum(x.get("zero_adv_groups", 0) for x in c) / sum(
                           max(1, x["n_traj"] // G) for x in c),
                       "groups_ge2_R": (sum(sum(v >= 2 for v in x["groups_distinct_R"]) for x in c) / ng) if ng else None,
                       "searches": sum(x["searches"] for x in c) / len(c),
                       "invalid": sum(x["invalid"] for x in c) / len(c)}
                blocks.append(blk)
            res["train_diag"][arm] = {"iters": len(its), "blocks": blocks}
            f = lambda v: "-" if v is None else f"{v:.2f}"
            for blk in blocks:
                out.append(f"| {arm} | {len(its)} | {blk['iters']} | {blk['mean_R']:+.2f} | {f(blk['unnecessary_refusal'])} | "
                           f"{f(blk['nec_abstain'])} | {f(blk['grounded_correct_suff'])} | "
                           f"{f(blk['judge_reject_correct'])} (n={blk['n_correct']}) | {f(blk['zero_var_groups'])} | "
                           f"{f(blk['groups_ge2_R'])} | {blk['searches']:.2f} | {blk['invalid']:.2f} |")
            tp = os.path.join(os.path.dirname(p), "traj_log.jsonl")
            T = list(_last(tp, lambda x: (x["iter"], x["ds"], x["qid"], x["condition"], x["g"])).values())
            if T:
                res["train_diag"][arm]["traj"] = traj_summary(T)
    tr = [(k, v["traj"]) for k, v in res["train_diag"].items() if "traj" in v]
    if tr:
        out += ["", "Per-trajectory diagnostics (traj_log; sufficient conditions, by dataset): frozen support J of "
                "answered rollouts, split by matcher-correctness and construction acquisition.", "",
                "| Run/arm | dataset | rollouts | unnecessary refusal | answered | correct | J>=0.5 among correct & "
                "acquired | J>=0.5 among correct & not acquired | J>=0.5 among wrong | refusals after acquiring |",
                "|" + "---|" * 10]
        f = lambda v: "-" if v is None else f"{v[0]:.2f} (n={v[1]})"
        for k, t in tr:
            for ds, o in t.items():
                out.append(f"| {k} | {ds} | {o['n']} | {f(o['unnecessary_refusal'])} | {f(o['answered'])} | "
                           f"{f(o['correct'])} | {f(o['J_correct_acq'])} | {f(o['J_correct_noacq'])} | "
                           f"{f(o['J_wrong'])} | {f(o['refusal_after_acq'])} |")
    out.append("")
    return out


def traj_summary(T):
    def rate(xs, pred):
        xs = list(xs)
        return [round(sum(pred(x) for x in xs) / len(xs), 4), len(xs)] if xs else None
    o = {}
    for ds in sorted({x["ds"] for x in T}):
        s = [x for x in T if x["ds"] == ds and x["condition"] != "nec" and x["kind"] != "invalid"]
        ans = [x for x in s if x["kind"] in ("grounded_correct", "ungrounded_correct", "wrong")]
        cor = [x for x in ans if x.get("correct")]
        j = lambda x: (x.get("support_J") or 0.0) >= 0.5
        o[ds] = {"n": len(s), "unnecessary_refusal": rate(s, lambda x: x["kind"] == "abstain_suff"),
                 "answered": rate(s, lambda x: x in ans), "correct": rate(ans, lambda x: bool(x.get("correct"))),
                 "J_correct_acq": rate([x for x in cor if x["need_acquired"]], j),
                 "J_correct_noacq": rate([x for x in cor if not x["need_acquired"]], j),
                 "J_wrong": rate([x for x in ans if not x.get("correct")], j),
                 "refusal_after_acq": rate([x for x in s if x["need_acquired"]], lambda x: x["kind"] == "abstain_suff")}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["table", "diag"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--rl-dirs", nargs="*", default=[])
    ap.add_argument("--name", default="")
    ap.add_argument("--title", default="Track D 2x2 follow-up")
    ap.add_argument("--out-file")
    a = ap.parse_args()
    if a.mode == "table":
        assert len(a.paths) == 2, "table <ctx> <out>"
        a.ctx, a.out = a.paths
        table(a)
    else:
        res = {}
        L = diag_lines(a.paths, res)
        print("\n".join(L))
        if a.out_file:
            json.dump(res, open(a.out_file, "w"), indent=1)


if __name__ == "__main__":
    main()
