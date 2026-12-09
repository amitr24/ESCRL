"""Off-policy re-scoring of logged Track D rollouts under alternative terminal rewards (CPU; ids and numbers only).

Reads traj_log.jsonl (per-trajectory kind, n_search, iteration, item) of finished runs, recomputes the terminal reward
and the GRPO group-normalized advantage A = (R - mean) / sd (0 if sd == 0, as in track_d.py) under each variant, and
reports what the update would reinforce on those same rollouts:
  zero-var        share of groups with no reward variance (no terminal gradient)
  abstain push    mean over groups of the summed advantage of abstaining trajectories (> 0: abstention reinforced)
  answer push     ditto for matcher-correct answers (sufficient groups)
  search effect   among abstaining trajectories, mean A after >= 3 searches minus mean A after <= 1 search
This is a gradient-direction diagnostic on fixed (v2-policy) rollouts, not a prediction of training outcomes.
Usage: python -I v3_rescore.py <run_root_or_train_dir> [...] [--out FILE]
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import track_d as D  # noqa: E402


def _v2_with(uc=None, graded=False, abstain_suff=None):
    def f(kind, n):
        v = D.outcome_value("v2", kind, n)
        if kind == "ungrounded_correct" and uc is not None:
            v = uc
        if kind == "abstain_suff" and abstain_suff is not None:
            v = abstain_suff
        if graded and kind in ("abstain_suff", "abstain_nec"):
            v = D.outcome_value("v3", kind, n)
        return v
    return f


VARIANTS = [
    ("v2 (as trained)", lambda k, n: D.outcome_value("v2", k, n)),
    ("v2 + ungrounded-correct 0.5", _v2_with(uc=0.5)),
    ("v2 + graded abstention", _v2_with(graded=True)),
    ("v2 + abstain_suff -0.5 (flat)", _v2_with(abstain_suff=-0.5)),
    ("v3 (graded + ungrounded-correct 0.5)", lambda k, n: D.outcome_value("v3", k, n)),
    ("v4 (v3 with abstain_suff -0.75 + 0.25 f)", lambda k, n: D.outcome_value("v4", k, n)),
]
BLOCKS = [(0, 15), (16, 31), (32, 47)]


def find_logs(paths):
    out = []
    for p in paths:
        if os.path.isfile(p):
            out.append(p)
        elif os.path.exists(os.path.join(p, "traj_log.jsonl")):
            out.append(os.path.join(p, "traj_log.jsonl"))
        else:
            out += sorted(glob.glob(os.path.join(p, "train_*", "traj_log.jsonl")))
    return out


def label(path):
    d = os.path.dirname(os.path.abspath(path))
    return os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d).replace("train_", "")


def advantages(rs):
    mu = sum(rs) / len(rs)
    sd = math.sqrt(sum((r - mu) ** 2 for r in rs) / len(rs))
    return [(r - mu) / sd if sd > 1e-6 else 0.0 for r in rs]


def score(rows, fn):
    """rows: traj_log records of one run -> metrics per (block, group type)."""
    groups = defaultdict(list)
    for x in rows:
        groups[(x["iter"], x["ds"], x["qid"], x["condition"])].append(x)
    acc = defaultdict(lambda: defaultdict(float))
    for (it, ds, q, c), g in groups.items():
        blk = next((f"{a}-{b}" for a, b in BLOCKS if a <= it <= b), "other")
        gt = "nec" if c == "nec" else "suff"
        A = advantages([fn(x["kind"], x.get("n_search", 0)) for x in g])
        for key in ((blk, gt), ("all", gt)):
            m = acc[key]
            m["groups"] += 1
            m["zero_var"] += all(a == 0.0 for a in A)
            m["abstain_push"] += sum(a for x, a in zip(g, A) if x["kind"] in ("abstain_suff", "abstain_nec"))
            m["answer_push"] += sum(a for x, a in zip(g, A) if x["kind"] in ("grounded_correct", "ungrounded_correct"))
            for x, a in zip(g, A):
                if x["kind"] in ("abstain_suff", "abstain_nec"):
                    hi = x.get("n_search", 0) >= 3
                    lo = x.get("n_search", 0) <= 1
                    m["ab_hi_A"] += a * hi
                    m["ab_hi_n"] += hi
                    m["ab_lo_A"] += a * lo
                    m["ab_lo_n"] += lo
    out = {}
    for key, m in acc.items():
        n = m["groups"]
        out["|".join(key)] = {
            "groups": int(n), "zero_var": m["zero_var"] / n, "abstain_push": m["abstain_push"] / n,
            "answer_push": m["answer_push"] / n,
            "search_effect": ((m["ab_hi_A"] / m["ab_hi_n"]) - (m["ab_lo_A"] / m["ab_lo_n"]))
            if m["ab_hi_n"] and m["ab_lo_n"] else None,
            "n_abstain_hi": int(m["ab_hi_n"]), "n_abstain_lo": int(m["ab_lo_n"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args()
    logs = find_logs(a.paths)
    assert logs, "no traj_log.jsonl found"
    res = {"variants": [v for v, _ in VARIANTS], "runs": {}, "v2_check": {}}
    L = ["# Off-policy reward re-scoring of logged rollouts (exploratory; gradient direction on fixed rollouts)", "",
         "abstain push / answer push = mean per group of the summed GRPO advantage of abstaining / matcher-correct "
         "trajectories (> 0 reinforces them); search effect = mean A of abstainers after >= 3 searches minus after "
         "<= 1 search.", ""]
    for p in logs:
        rows = [json.loads(l) for l in open(p)]
        lab = label(p)
        cfg = glob.glob(os.path.join(os.path.dirname(p), "config_*.json"))
        rew = json.load(open(cfg[0])).get("reward") if cfg else None
        if rew in ("v2", "v3", "v4"):  # reproduce the logged reward exactly
            bad = sum(abs(D.outcome_value(rew, x["kind"], x.get("n_search", 0)) - x["R"]) > 1e-9 for x in rows)
            res["v2_check"][lab] = {"rows": len(rows), "mismatch": bad}
        res["runs"][lab] = {v: score(rows, fn) for v, fn in VARIANTS}
        L += [f"## {lab} ({len(rows)} rollouts; trained with reward {rew})", "",
              "| Variant | block | groups (suff/nec) | zero-var suff | zero-var nec | abstain push suff | abstain push nec | "
              "answer push suff | search effect (suff) |", "|" + "---|" * 9]
        for v, _ in VARIANTS:
            sc_ = res["runs"][lab][v]
            for blk in [f"{x}-{y}" for x, y in BLOCKS] + ["all"]:
                s_, n_ = sc_.get(f"{blk}|suff"), sc_.get(f"{blk}|nec")
                if not s_ and not n_:
                    continue
                f = lambda d, k: "-" if not d or d[k] is None else f"{d[k]:+.2f}" if "push" in k or "effect" in k \
                    else f"{d[k]:.2f}"
                L.append(f"| {v} | {blk} | {s_['groups'] if s_ else 0}/{n_['groups'] if n_ else 0} | {f(s_, 'zero_var')} | "
                         f"{f(n_, 'zero_var')} | {f(s_, 'abstain_push')} | {f(n_, 'abstain_push')} | "
                         f"{f(s_, 'answer_push')} | {f(s_, 'search_effect')} |")
        L.append("")
    L.append("reproduction check (logged R vs recomputed reward of the version trained with): " +
             ", ".join(f"{k} {v['mismatch']}/{v['rows']}" for k, v in res["v2_check"].items()))
    print("\n".join(L))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
