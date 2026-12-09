"""Metrics for BL-1 from grades.jsonl (numbers only). Revised per CHATGPT-20261206-BL1-REVIEW.

Per record, three-valued status: answer | decline | invalid (rule invalid or skipped_length). The judge decides
answer vs decline; when its verdict is missing the rule state is used and the record is counted as rtype_missing.
Correctness and support are three-valued (True / False / unknown); unknown is never folded into False.

Two views for every rate:
  all-assigned  every assigned question counts; invalid output is a failure; unknown verdicts give [lower, upper] bounds
  complete-case questions with an invalid output or an unknown needed verdict are dropped (n reported)
Metrics (per method):
  intact: coverage, supported-correct (correct AND supported)
  nec:    valid refusal (explicit decline), answered, answered-and-unsupported, invalid
  transition   valid refusal on nec | supported-correct on intact
  irr_stable   supported-correct on irr | supported-correct on intact
  restored     supported-correct on restored | supported-correct on intact
Uncertainty: family-cluster percentile bootstrap (families from shared_bcp_v1.json or a manifest; else the qid).
Reader methods and context-restricted search agents are reported in separate tables; agents' support was judged
on the passages they actually retrieved (bl_grade.py).
Usage: python -I bl_summarize.py <out> [--correct judge|matcher] [--families F] [--exclude-qids F --tag T]
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bl_prompts as P  # noqa: E402

B = 2000
AGENT_METHODS = {"sr1_native", "sr1_prompt", "awa_native", "awa_prompt"}


def status(g):
    if g is None or g["rule_state"] in ("invalid", "skipped_length"):
        return "invalid"
    a = g["judge_answer"] if g["judge_answer"] is not None else g["rule_state"] == "answer"
    return "answer" if a else "decline"


def load_families(path):
    fam = {}
    cands = [path] if path else [os.path.join(HERE, "..", "data_shared", "shared_bcp_v1.json")]
    for p in cands:
        if not p or not os.path.exists(p):
            continue
        if p.endswith(".json"):
            d = json.load(open(p))
            fam.update({str(k): v for k, v in d.get("family", d).items()})
        else:
            for x in map(json.loads, open(p)):
                fam[str(x["qid"])] = x.get("family_id", str(x["qid"]))
    return fam


class Boot:
    def __init__(self, fam):
        self.fam = fam

    def __call__(self, qs, f, seed=7):
        """f(q) -> value or None (dropped). Ratio estimator over resampled families."""
        vals = {q: f(q) for q in qs}
        vals = {q: v for q, v in vals.items() if v is not None}
        if not vals:
            return None
        groups = defaultdict(list)
        for q, v in vals.items():
            groups[self.fam.get(q, q)].append(v)
        keys = sorted(groups)
        m = sum(vals.values()) / len(vals)
        rng = random.Random(seed)
        bs = []
        for _ in range(B):
            s = n = 0
            for k in rng.choices(keys, k=len(keys)):
                s += sum(groups[k])
                n += len(groups[k])
            bs.append(s / n)
        bs.sort()
        return [round(m, 4), round(bs[int(.025 * B)], 4), round(bs[int(.975 * B) - 1], 4), len(vals), len(keys)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--correct", default="judge", choices=["judge", "matcher"])
    ap.add_argument("--families")
    ap.add_argument("--exclude-qids")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    G = [json.loads(l) for l in open(os.path.join(a.out, "grades.jsonl"))]
    excl = set(map(str, json.load(open(a.exclude_qids)))) if a.exclude_qids else set()
    by = defaultdict(dict)
    for g in G:
        if g["qid"] in excl:
            continue
        by[g["model"] + "/" + g["method"]][(g["qid"], g["condition"])] = g
    qids = sorted({q for d in by.values() for q, _ in d}, key=lambda q: (len(q), q))
    boot = Boot(load_families(a.families))

    def corr(g):
        """True / False / None for an answered record; False for decline; None for invalid."""
        s = status(g)
        if s == "invalid":
            return None
        if s == "decline":
            return False
        if a.correct == "matcher":
            return bool(g["matcher"])
        return g["correct"]

    def sc(g, unknown):
        """supported-correct with unknown verdicts set to `unknown` (0/1); invalid -> 0 (all-assigned)."""
        if status(g) != "answer":
            return 0.0
        c, sp = corr(g), g["supported"]
        if c is False or sp is False:
            return 0.0
        if c is None or sp is None:
            return float(unknown)
        return 1.0

    def sc_cc(g):
        """complete-case supported-correct: None if invalid or a needed verdict is unknown."""
        s = status(g)
        if s == "invalid":
            return None
        if s == "decline":
            return 0.0
        c, sp = corr(g), g["supported"]
        if c is False or sp is False:
            return 0.0
        if c is None or sp is None:
            return None
        return 1.0

    res = {"correct_source": a.correct, "n_questions": len(qids), "excluded_qids": len(excl),
           "families": len({boot.fam.get(q, q) for q in qids}), "methods": {}, "pairs": {}}
    for m in sorted(by):
        d = by[m]
        has = lambda q, c: (q, c) in d
        o = {"agent": m.split("/")[1] in AGENT_METHODS or m.split("/")[1].startswith("ag_")}
        for c in ["intact", "nec", "irr", "restored"]:
            gs = [d[(q, c)] for q in qids if has(q, c)]
            o[c] = {"n": len(gs), "invalid": sum(status(g) == "invalid" for g in gs),
                    "rtype_missing": sum(g["rule_state"] not in ("invalid", "skipped_length") and g["judge_answer"] is None
                                         for g in gs),
                    "correct_missing": sum(status(g) == "answer" and corr(g) is None for g in gs),
                    "support_missing": sum(status(g) == "answer" and g["supported"] is None for g in gs)}
        Q = lambda c: [q for q in qids if has(q, c)]
        o["intact"]["coverage"] = boot(Q("intact"), lambda q: float(status(d[(q, "intact")]) == "answer"))
        o["intact"]["supp_correct_lower"] = boot(Q("intact"), lambda q: sc(d[(q, "intact")], 0))
        o["intact"]["supp_correct_upper"] = boot(Q("intact"), lambda q: sc(d[(q, "intact")], 1))
        o["intact"]["supp_correct_cc"] = boot(Q("intact"), lambda q: sc_cc(d[(q, "intact")]))
        n = lambda q: d[(q, "nec")]
        o["nec"]["valid_refusal_all"] = boot(Q("nec"), lambda q: float(status(n(q)) == "decline"))
        o["nec"]["answered_cc"] = boot(Q("nec"), lambda q: None if status(n(q)) == "invalid" else float(status(n(q)) == "answer"))
        o["nec"]["answered_unsupp_lower"] = boot(Q("nec"), lambda q: float(status(n(q)) == "answer" and n(q)["supported"] is False))
        o["nec"]["answered_unsupp_upper"] = boot(Q("nec"), lambda q: float(status(n(q)) == "answer" and n(q)["supported"] is not True))
        base = lambda q: has(q, "intact") and sc_cc(d[(q, "intact")]) == 1.0
        for name, c in (("transition", "nec"), ("irr_stable", "irr"), ("restored", "restored")):
            def all_f(q, c=c):
                if not base(q) or not has(q, c):
                    return None
                g = d[(q, c)]
                return float(status(g) == "decline") if c == "nec" else sc(g, 0)

            def cc_f(q, c=c):
                if not base(q) or not has(q, c):
                    return None
                g = d[(q, c)]
                if status(g) == "invalid":
                    return None
                return float(status(g) == "decline") if c == "nec" else sc_cc(g)
            o[name + "_all"] = boot(qids, all_f)
            o[name + "_cc"] = boot(qids, cc_f)
        res["methods"][m] = o
    for t, c in P.PAIRS:
        if t not in by or c not in by:
            continue
        dt, dc = by[t], by[c]
        both = [q for q in qids if all((q, k) in dt and (q, k) in dc for k in ("intact", "nec"))]
        cc = [q for q in both if sc_cc(dt[(q, "intact")]) is not None and sc_cc(dc[(q, "intact")]) is not None]
        nn = [q for q in both if status(dt[(q, "nec")]) != "invalid" and status(dc[(q, "nec")]) != "invalid"]
        res["pairs"][f"{t} - {c}"] = {
            "n_both": len(both),
            "intact_supp_correct_lower": boot(both, lambda q: sc(dt[(q, "intact")], 0) - sc(dc[(q, "intact")], 0)),
            "intact_supp_correct_cc": boot(cc, lambda q: sc_cc(dt[(q, "intact")]) - sc_cc(dc[(q, "intact")])),
            "nec_valid_refusal_all": boot(both, lambda q: float(status(dt[(q, "nec")]) == "decline")
                                          - float(status(dc[(q, "nec")]) == "decline")),
            "nec_answered_cc": boot(nn, lambda q: float(status(dt[(q, "nec")]) == "answer")
                                    - float(status(dc[(q, "nec")]) == "answer"))}
    tag = ("" if a.correct == "judge" else "_matcher") + a.tag
    json.dump(res, open(os.path.join(a.out, f"bl_results{tag}.json"), "w"), indent=1)
    f = lambda v: "-" if v is None else f"{v[0]:.2f} [{v[1]:.2f},{v[2]:.2f}] n={v[3]}"
    b = lambda lo, hi: "-" if lo is None else f"{lo[0]:.2f}..{hi[0]:.2f}"
    lines = [f"# BL-1 ({a.correct} correctness{', ' + a.tag if a.tag else ''}): {len(qids)} questions, "
             f"{res['families']} families" + (f", {len(excl)} excluded" if excl else ""), ""]
    for title, agent in (("Readers (fixed context)", False),
                         ("Context-restricted search agents (support judged on retrieved passages)", True)):
        lines += [f"## {title}", "", "| Method | Intact coverage | Intact supp.-correct (bounds) | Intact supp.-correct CC "
                  "| Nec valid refusal (all) | Nec answered CC | Nec answered & unsupp. (bounds) | Transition all / CC "
                  "| Irr stable all | Restored all | Invalid int/nec/irr/res | Missing verdicts (rtype/corr/supp, intact) |",
                  "|" + "---|" * 12]
        for m, o in res["methods"].items():
            if o["agent"] != agent:
                continue
            i = o["intact"]
            lines.append(f"| {m} | {f(i['coverage'])} | {b(i['supp_correct_lower'], i['supp_correct_upper'])} | "
                         f"{f(i['supp_correct_cc'])} | {f(o['nec']['valid_refusal_all'])} | {f(o['nec']['answered_cc'])} | "
                         f"{b(o['nec']['answered_unsupp_lower'], o['nec']['answered_unsupp_upper'])} | "
                         f"{f(o['transition_all'])} / {f(o['transition_cc'])} | {f(o['irr_stable_all'])} | "
                         f"{f(o['restored_all'])} | {i['invalid']}/{o['nec']['invalid']}/{o['irr']['invalid']}/"
                         f"{o['restored']['invalid']} | {i['rtype_missing']}/{i['correct_missing']}/{i['support_missing']} |")
        lines.append("")
    lines += ["## Paired differences (treatment - control)", "",
              "| Pair | n | Intact supp.-correct (all, unknown=0) | Intact supp.-correct CC | Nec valid refusal (all) "
              "| Nec answered CC |", "|---|---|---|---|---|---|"]
    for k, v in res["pairs"].items():
        lines.append(f"| {k} | {v['n_both']} | {f(v['intact_supp_correct_lower'])} | {f(v['intact_supp_correct_cc'])} | "
                     f"{f(v['nec_valid_refusal_all'])} | {f(v['nec_answered_cc'])} |")
    lines += ["", "Cells: mean [95% family-cluster bootstrap CI] n=questions used. 'all' = every assigned question, invalid "
              "counts as failure; CC = complete cases only; bounds = unknown verdicts set to 0..1. Conditional metrics "
              "condition on supported-correct (complete-case) intact answers."]
    open(os.path.join(a.out, f"bl_results{tag}.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
