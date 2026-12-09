"""SUFF-1 analysis (CPU): Track A evidence-utility discrimination, Track B/C matched outcome tables, credit analysis.

All numbers; no benchmark text is written. 95% CIs: family-cluster bootstrap (BCP families from shared_bcp_v1.json;
every MuSiQue pair is its own family). Exploratory; construction labels + automatic gpt-oss screen, not human-audited.
Usage: python -I suff_analyze.py <ctx> <out> [--name bcp]
"""
import argparse
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, HERE)
from bl_summarize import Boot, load_families, status  # noqa: E402

SCORES = ["LL", "C_ord", "C", "J", "Phi", "Phi_ord"]
B = 2000


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = 0.0
    for p in pos:
        for n in neg:
            s += 1.0 if p > n else (0.5 if p == n else 0.0)
    return s / (len(pos) * len(neg))


def boot_pooled(fam, items, fn, seed=11):
    """items: list of (qid, payload); fn(list of payload) -> value. Family-cluster bootstrap of a pooled statistic."""
    g = defaultdict(list)
    for q, x in items:
        g[fam.get(q, q)].append(x)
    keys = sorted(g)
    if not keys:
        return None
    m = fn([x for _, x in items])
    if m is None:
        return None
    rng = random.Random(seed)
    bs = []
    for _ in range(B):
        xs = [x for k in rng.choices(keys, k=len(keys)) for x in g[k]]
        v = fn(xs)
        if v is not None:
            bs.append(v)
    bs.sort()
    return [round(m, 4), round(bs[int(.025 * len(bs))], 4), round(bs[int(.975 * len(bs)) - 1], 4), len(items), len(keys)]


def fmt(v):
    return "-" if v is None else f"{v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}] n={v[3]}"


# ------------------------------------------------------------------ Track A
def track_a(ctx, out, fam, lines, res):
    p = os.path.join(out, "trackA_scores.jsonl")
    if not os.path.exists(p):
        lines.append("Track A: no scores file.\n")
        return
    rows = [json.loads(l) for l in open(p)]
    gs = {}
    for f in ("gold_support.jsonl", "probe_support.jsonl"):
        for src in (os.path.join(ctx, f), os.path.join(out, f)):
            if os.path.exists(src):
                for x in map(json.loads, open(src)):
                    gs[(str(x["qid"]), x["condition"])] = x["supported"]
    S = defaultdict(dict)
    for r in rows:
        S[r["qid"]][r["condition"]] = r
    qids = sorted(S)
    boot = Boot(fam)
    val = lambda q, c, s: (S[q].get(c) or {}).get("scores", {}).get(s)

    def paired(s, hi, lo):
        def f(q):
            a, b = val(q, hi, s), val(q, lo, s)
            if a is None or b is None:
                return None
            return 1.0 if a > b else (0.5 if a == b else 0.0)
        return f

    n = len(rows)
    zs = [r["z_stats"] for r in rows]
    res["trackA"] = {"n_rows": n, "n_questions": len(qids), "conditions": sorted({r["condition"] for r in rows}),
                     "extract_parse_ok": sum(z.get("parse_ok", False) for z in zs) / n,
                     "facts_per_item": sum(z["n"] for z in zs) / n,
                     "valid_fact_frac": (sum(z["valid"] for z in zs) / max(1, sum(z["n"] for z in zs))),
                     "q_fallback": sum(r["q_fallback"] for r in rows) / n,
                     "J_missing": sum(r["J_source"] != "logprob" for r in rows) / n,
                     "LL_missing": sum(r["scores"]["LL"] is None for r in rows) / n,
                     "LL_error": sorted({r["LL_error"] for r in rows if r.get("LL_error")}), "scores": {}}
    lines += [f"## Track A: evidence utility ({len(qids)} questions)", "",
              "Paired discrimination = P(score_hi > score_lo) on the same question (ties 0.5); 0.5 = chance. "
              "AUC: sufficient (intact/irr/restored) vs insufficient (nec) by construction label, and by the automatic "
              "gpt-oss support screen (all screened contexts incl. probes). dup shift = mean (dup - intact)/SD.", "",
              "| Score | irr > nec | restored > nec | intact > nec | intact > partial | AUC construction | AUC screen | dup shift |",
              "|---|---|---|---|---|---|---|---|"]
    for s in SCORES:
        allv = [val(q, c, s) for q in qids for c in ("intact", "nec", "irr", "restored") if val(q, c, s) is not None]
        if not allv:
            continue
        mu = sum(allv) / len(allv)
        sd = math.sqrt(sum((v - mu) ** 2 for v in allv) / max(1, len(allv) - 1)) or 1.0
        o = {"irr_gt_nec": boot(qids, paired(s, "irr", "nec")),
             "restored_gt_nec": boot(qids, paired(s, "restored", "nec")),
             "intact_gt_nec": boot(qids, paired(s, "intact", "nec")),
             "intact_gt_partial": boot(qids, paired(s, "intact", "partial")),
             "dup_shift": boot(qids, lambda q: None if val(q, "dup", s) is None or val(q, "intact", s) is None
                               else (val(q, "dup", s) - val(q, "intact", s)) / sd)}
        it = [(q, (val(q, c, s), c != "nec")) for q in qids for c in ("intact", "nec", "irr", "restored")
              if val(q, c, s) is not None]
        o["auc_construction"] = boot_pooled(fam, it, lambda xs: auc([v for v, y in xs if y], [v for v, y in xs if not y]))
        it2 = [(q, (val(q, c, s), gs[(q, c)])) for q in qids for c in S[q] if val(q, c, s) is not None
               and gs.get((q, c)) is not None]
        o["auc_screen"] = boot_pooled(fam, it2, lambda xs: auc([v for v, y in xs if y], [v for v, y in xs if not y]))
        res["trackA"]["scores"][s] = o
        lines.append(f"| {s} | {fmt(o['irr_gt_nec'])} | {fmt(o['restored_gt_nec'])} | {fmt(o['intact_gt_nec'])} | "
                     f"{fmt(o['intact_gt_partial'])} | {fmt(o['auc_construction'])} | {fmt(o['auc_screen'])} | "
                     f"{fmt(o['dup_shift'])} |")
    # paired differences in discrimination: Phi minus each alternative
    lines += ["", "Paired difference in discrimination (Phi minus alternative; per-question indicator difference):", "",
              "| Comparison | irr > nec | restored > nec | intact > partial |", "|---|---|---|---|"]
    res["trackA"]["diffs"] = {}
    for alt in ("LL", "C_ord", "C", "J"):
        d = {}
        for name, hi, lo in (("irr_gt_nec", "irr", "nec"), ("restored_gt_nec", "restored", "nec"),
                             ("intact_gt_partial", "intact", "partial")):
            fp, fa = paired("Phi", hi, lo), paired(alt, hi, lo)
            d[name] = boot(qids, lambda q: None if fp(q) is None or fa(q) is None else fp(q) - fa(q))
        res["trackA"]["diffs"]["Phi-" + alt] = d
        lines.append(f"| Phi - {alt} | {fmt(d['irr_gt_nec'])} | {fmt(d['restored_gt_nec'])} | {fmt(d['intact_gt_partial'])} |")
    # partial probes judged unsupported by the screen: do scores fall below intact?
    pu = [q for q in qids if gs.get((q, "partial")) is False]
    if pu:
        lines += ["", f"Partial probes screened UNSUPPORTED (answer still mentioned): {len(pu)} questions. "
                  "P(intact > partial):", ""]
        res["trackA"]["partial_unsupported"] = {}
        for s in SCORES:
            v = boot(pu, paired(s, "intact", "partial"))
            res["trackA"]["partial_unsupported"][s] = v
            lines.append(f"- {s}: {fmt(v)}")
    t = res["trackA"]
    lines += ["", f"Extraction: parse ok {t['extract_parse_ok']:.2f}, facts/item {t['facts_per_item']:.1f}, valid facts "
              f"{t['valid_fact_frac']:.2f}; requirement fallback {t['q_fallback']:.2f}; J missing {t['J_missing']:.2f}; "
              f"LL missing {t['LL_missing']:.2f} {t['LL_error'] or ''}", ""]


# ------------------------------------------------------------------ Tracks B / C
B_PAIRS = [("sx_ans", "flat"), ("sx_cov", "sx_ans"), ("sx_joint", "sx_ans"), ("sx_rea", "sx_gen"),
           ("sx_rea", "sx_joint"), ("flat_rc", "flat"), ("cite", "flat"), ("sx_cov_thr", "sx_ans"),
           ("sx_joint_thr", "sx_ans"), ("sx_rea", "cite"), ("sx_joint", "cite")]
C_PAIRS = [("ag_struct", "ag_std"), ("ag_suff", "ag_struct"), ("ag_suff_re", "ag_suff"), ("ag_suff", "ag_std"),
           ("ag_suff_re", "ag_std"),
           # Track D (RL pilot; arms differ only in the per-search shaping reward)
           ("ag_rl_term", "ag_rl_init"), ("ag_rl_ll", "ag_rl_term"), ("ag_rl_cov", "ag_rl_term"),
           ("ag_rl_phi", "ag_rl_term"), ("ag_rl_phi", "ag_rl_ll"), ("ag_rl_phi", "ag_rl_cov"), ("ag_rl_cov", "ag_rl_ll")]
AG_ORDER = ["ag_std", "ag_struct", "ag_suff", "ag_suff_re", "ag_rl_init", "ag_rl_term", "ag_rl_ll", "ag_rl_cov",
            "ag_rl_phi"]


def need_set(m):
    comps = m.get("components") or []
    if comps and "ans_vis" in comps[0]:
        return {c["i"] for c in comps if c["type"] == "gold" or c.get("ans_vis")}
    return {c["i"] for c in comps if c["type"] == "supporting"}


def outcomes(ctx, out, fam, lines, res):
    gp = os.path.join(out, "grades.jsonl")
    if not os.path.exists(gp):
        lines.append("Tracks B/C: no grades.jsonl.\n")
        return
    G = defaultdict(dict)
    for g in map(json.loads, open(gp)):
        G[g["method"]][(g["qid"], g["condition"])] = g
    O = defaultdict(dict)
    for f in glob.glob(os.path.join(out, "outputs.private.*.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            O[r["method"]][(r["qid"], r["condition"])] = r
    meta = {str(x["qid"]): x for x in map(json.loads, open(os.path.join(ctx, "meta.jsonl")))}
    boot = Boot(fam)

    def sc(g):
        return 1.0 if g and status(g) == "answer" and g["correct"] is True and g["supported"] is True else 0.0

    def decl(g):
        return 1.0 if g and status(g) == "decline" else 0.0

    def unsup(g):
        return 1.0 if g and status(g) == "answer" and g["supported"] is not True else 0.0

    M = {"intact_sc": lambda d, q: sc(d.get((q, "intact"))),
         "nec_decline": lambda d, q: decl(d.get((q, "nec"))),
         "nec_unsupported": lambda d, q: unsup(d.get((q, "nec"))),
         "paired_grounding": lambda d, q: sc(d.get((q, "intact"))) * decl(d.get((q, "nec"))),
         "irr_sc": lambda d, q: sc(d.get((q, "irr"))),
         "restored_sc": lambda d, q: sc(d.get((q, "restored")))}
    res["outcomes"] = {}
    for title, methods, pairs in (("Track B: fixed-context readers", [m for m in
                                   ["flat", "cite", "flat_rc", "sx_ans", "sx_cov", "sx_cov_thr", "sx_joint",
                                    "sx_joint_thr", "sx_rea", "sx_gen"] if m in G], B_PAIRS),
                                  ("Tracks C/D: context-restricted search agents (support judged on retrieved passages)",
                                   [m for m in AG_ORDER if m in G] + sorted(m for m in G if m.startswith("ag_")
                                                                            and m not in AG_ORDER), C_PAIRS)):
        if not methods:
            continue
        lines += [f"## {title}", "",
                  "| Method | Grounded acc (intact supp.-correct) | Appropriate abstention (nec) | Unsupported answer (nec) "
                  "| Paired grounding (intact SC & nec decline) | Irr SC | Restored SC | Invalid | Calls/item | Tokens/item (in+out) |",
                  "|" + "---|" * 10]
        for m in methods:
            d = G[m]
            qs = sorted({q for q, _ in d})
            o = {k: boot(qs, lambda q, f=f: f(d, q)) for k, f in M.items()}
            recs = list(O[m].values())
            o["invalid"] = sum(status(g) == "invalid" for g in d.values()) / max(1, len(d))
            o["calls"] = sum(r["n_calls"] for r in recs) / max(1, len(recs))
            o["tokens"] = sum(r["prompt_tokens"] + r["completion_tokens"] for r in recs) / max(1, len(recs))
            zs = [r["z_stats"] for r in recs if "z_stats" in r]
            if zs:
                o["extract_parse_ok"] = sum(z.get("parse_ok", False) for z in zs) / len(zs)
                o["valid_fact_frac"] = sum(z["valid"] for z in zs) / max(1, sum(z["n"] for z in zs))
            pm = [r.get("parse_mode") for r in recs if "parse_mode" in r]
            if pm:
                o["first_line_fallback"] = sum(x == "first_line" for x in pm) / len(pm)
            if m.startswith("ag_"):
                o["searches"] = sum(r["n_searches"] for r in recs) / len(recs)
                o["reassess"] = sum(r.get("n_reassess", 0) for r in recs) / len(recs)
                o["invalid_action"] = sum(str(r.get("finish", "")).startswith("invalid_action") for r in recs) / len(recs)
                o["max_steps"] = sum(r.get("finish") == "max_steps" for r in recs) / len(recs)
                tax = defaultdict(int)
                acq = []
                for (q, c), r in O[m].items():
                    if c != "intact":
                        continue
                    cond = meta[q]["eval_contexts"]["intact"]
                    have = {cond[j] for j in r.get("seen", [])}
                    need = need_set(meta[q]) & set(cond)
                    got = bool(need) and need <= have
                    acq.append((q, got))
                    g = d.get((q, c))
                    s = status(g) if g else "invalid"
                    if sc(g):
                        tax["success"] += 1
                    elif not got:
                        tax["retrieval_failure"] += 1
                    elif s == "decline":
                        tax["acquired_but_abstained"] += 1
                    elif s == "invalid":
                        tax["acquired_but_invalid"] += 1
                    else:
                        tax["acquired_but_wrong_or_unsupported"] += 1
                ad = dict(acq)
                o["need_acquired_intact"] = boot(sorted(ad), lambda q: float(ad[q]))
                o["failure_taxonomy_intact"] = dict(tax)
            res["outcomes"][m] = o
            lines.append(f"| {m} | {fmt(o['intact_sc'])} | {fmt(o['nec_decline'])} | {fmt(o['nec_unsupported'])} | "
                         f"{fmt(o['paired_grounding'])} | {fmt(o['irr_sc'])} | {fmt(o['restored_sc'])} | "
                         f"{o['invalid']:.2f} | {o['calls']:.1f} | {o['tokens']:.0f} |")
        extra = [(m, res["outcomes"][m]) for m in methods]
        lines += ["", "Diagnostics: " + "; ".join(
            f"{m}: " + ", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {fmt(v) if isinstance(v, list) else v}"
                                 for k, v in o.items() if k in ("extract_parse_ok", "valid_fact_frac",
                                                                 "first_line_fallback", "searches", "reassess",
                                                                 "invalid_action", "max_steps", "need_acquired_intact",
                                                                 "failure_taxonomy_intact"))
            for m, o in extra), ""]
        lines += ["Paired differences (treatment - control, same questions):", "",
                  "| Pair | Grounded acc | Appropriate abstention | Unsupported answer | Paired grounding |",
                  "|---|---|---|---|---|"]
        for t, c in pairs:
            if t not in G or c not in G:
                continue
            qs = sorted({q for q, _ in G[t]} & {q for q, _ in G[c]})
            dd = {k: boot(qs, lambda q, f=f: f(G[t], q) - f(G[c], q)) for k, f in M.items()
                  if k in ("intact_sc", "nec_decline", "nec_unsupported", "paired_grounding")}
            res["outcomes"][f"{t} - {c}"] = dd
            lines.append(f"| {t} - {c} | {fmt(dd['intact_sc'])} | {fmt(dd['nec_decline'])} | "
                         f"{fmt(dd['nec_unsupported'])} | {fmt(dd['paired_grounding'])} |")
        lines.append("")


# ------------------------------------------------------------------ credit
def credit(out, fam, lines, res):
    p = os.path.join(out, "credit_rows.jsonl")
    if not os.path.exists(p):
        return
    rows = [json.loads(l) for l in open(p)]
    lines += [f"## Offline credit analysis ({len(rows)} search actions, intact, Track C trajectories)", "",
              "r_t = score(E_t+1, a*) - score(E_t, a*). AUC: does r_t rank searches that newly retrieved a necessary "
              "passage above those that did not? 'pos frac' = share of necessary-acquiring searches with r_t > 0; "
              "'neg frac' = share of other searches with r_t > 0. Frozen evaluator = untrained backbone. This is an "
              "offline analysis, not RL.", "",
              "| Score | AUC (new necessary vs not) | pos frac | neg frac |", "|---|---|---|---|"]
    res["credit"] = {}
    for s in SCORES:
        it = [(r["qid"], (r["after"][s] - r["before"][s], r["new_need"] > 0)) for r in rows
              if r["after"].get(s) is not None and r["before"].get(s) is not None]
        if not it:
            continue
        a = boot_pooled(fam, it, lambda xs: auc([v for v, y in xs if y], [v for v, y in xs if not y]))
        pos = [v for _, (v, y) in it if y]
        neg = [v for _, (v, y) in it if not y]
        pf = sum(v > 0 for v in pos) / len(pos) if pos else float("nan")
        nf = sum(v > 0 for v in neg) / len(neg) if neg else float("nan")
        res["credit"][s] = {"auc": a, "pos_frac": pf, "neg_frac": nf, "n_pos": len(pos), "n_neg": len(neg)}
        lines.append(f"| {s} | {fmt(a)} | {pf:.2f} (n={len(pos)}) | {nf:.2f} (n={len(neg)}) |")
    lines.append("")


def rl_curves(rl_dir, lines, res):
    """Track D training curves (rollout statistics per iteration, from the driver logs)."""
    logs = sorted(glob.glob(os.path.join(rl_dir, "train_*", "train_log.jsonl")))
    if not logs:
        return
    lines += ["## Track D training (rollouts on shared_train; first vs last 8 iterations)", "",
              "| Arm | iters | mean R first/last | nec abstain first/last | suff grounded-correct first/last | searches "
              "first/last | invalid first/last | positive search-gain frac | trainer s/iter | max mem GB |",
              "|" + "---|" * 10]
    res["rl_training"] = {}
    for p in logs:
        arm = os.path.basename(os.path.dirname(p)).replace("train_", "")
        L = {}
        for x in map(json.loads, open(p)):
            L[x["iter"]] = x  # resumed iterations overwrite
        it = [L[k] for k in sorted(L)]
        if not it:
            continue
        f8, l8 = it[:8], it[-8:]
        mean = lambda xs, k: (sum(x[k] for x in xs if x.get(k) is not None) / max(1, sum(x.get(k) is not None for x in xs)))
        tl = os.path.join(os.path.dirname(p), "trainer_log.jsonl")
        T = [json.loads(l) for l in open(tl)] if os.path.exists(tl) else []
        o = {k: [round(mean(f8, k), 3), round(mean(l8, k), 3)] for k in ("mean_R", "nec_abstain",
                                                                         "suff_grounded_correct", "searches", "invalid")}
        o["iters"] = len(it)
        o["positive_gain_frac"] = round(mean(it, "positive_gain_frac"), 3)
        o["trainer_s"] = round(sum(t.get("seconds", 0) for t in T) / max(1, len(T)), 1)
        o["max_mem"] = max([t.get("max_mem_gb", 0) for t in T] or [0])
        res["rl_training"][arm] = o
        g = lambda k: f"{o[k][0]:.2f} / {o[k][1]:.2f}"
        lines.append(f"| {arm} | {o['iters']} | {g('mean_R')} | {g('nec_abstain')} | {g('suff_grounded_correct')} | "
                     f"{g('searches')} | {g('invalid')} | {o['positive_gain_frac']:.2f} | {o['trainer_s']} | {o['max_mem']} |")
    lines.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ctx")
    ap.add_argument("out")
    ap.add_argument("--name", default="")
    ap.add_argument("--rl-dir", help="Track D work root holding train_<arm>/train_log.jsonl")
    a = ap.parse_args()
    fam = load_families(None)
    lines = [f"# SUFF-1 {a.name} (exploratory, development-only; construction labels + automatic screen, not "
             f"human-audited)", "", "Cells: mean [95% family-cluster bootstrap CI] n=questions.", ""]
    res = {}
    track_a(a.ctx, a.out, fam, lines, res)
    outcomes(a.ctx, a.out, fam, lines, res)
    credit(a.out, fam, lines, res)
    if a.rl_dir:
        rl_curves(a.rl_dir, lines, res)
    json.dump(res, open(os.path.join(a.out, "suff_results.json"), "w"), indent=1)
    open(os.path.join(a.out, "suff_results.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
