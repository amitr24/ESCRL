"""Score the two-stage audit against construction labels (counts and rates only).

Per dataset x condition stratum (Wilson 95% intervals; uncertainty is per stratum, not a corpus certificate):
  stageA_agree      blind Stage A sufficiency matches the construction label (conflict/ambiguous = not agree)
  ref_supported     Stage B: reference supported (construction-sufficient) or not supported (construction-insufficient)
  alternate         Stage B: a different answer is also supported
Duplicates: raw agreement and Cohen's kappa on Stage A sufficiency; disagreements need adjudication.
Writes <out>/audit_scores.json and <out>/disputed.private.jsonl (items to correct or exclude, with reasons).
Usage: python -I audit_score.py <audit_dir>
"""
import csv
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(p, 3), round(max(0, c - h), 3), round(min(1, c + h), 3), n]


def kappa(pairs):
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def read(path):
    with open(path, encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f) if any(v.strip() for k, v in r.items() if k != "item_id")}


def main(d):
    key = {x["item_id"]: x for x in map(json.loads, open(os.path.join(d, "key.private.jsonl")))}
    A = {os.path.basename(p)[8:-4]: read(p) for p in glob.glob(os.path.join(d, "labelsA_*.csv"))}
    Bv = {os.path.basename(p)[8:-4]: read(p) for p in glob.glob(os.path.join(d, "labelsB_*.csv"))}
    strata = defaultdict(lambda: Counter())
    disputed, dup_pairs = [], []
    for iid, k in key.items():
        s = f"{k['dataset']}/{k['condition']}"
        lab = k["construction_label"]
        a_labels = {r: A[r][iid]["sufficiency"].strip().lower() for r in A if iid in A[r]}
        b_rows = {r: Bv[r][iid] for r in Bv if iid in Bv[r]}
        reasons = []
        for r, v in a_labels.items():
            strata[s]["A_n"] += 1
            strata[s]["A_agree"] += v == lab
            strata[s]["A_" + (v or "blank")] += 1
            if v != lab:
                reasons.append(f"{r}:stageA={v}")
        for r, row in b_rows.items():
            rs = row["reference_support"].strip().lower()
            ok = rs == "supported" if lab == "sufficient" else rs == "not_supported"
            strata[s]["B_n"] += 1
            strata[s]["B_consistent"] += ok
            strata[s]["B_alternate"] += row["alternate_supported"].strip().lower() == "yes"
            if not ok:
                reasons.append(f"{r}:stageB={rs}")
            if row["alternate_supported"].strip().lower() == "yes":
                reasons.append(f"{r}:alternate_answer")
        if k.get("duplicate") and len(a_labels) == 2:
            v1, v2 = list(a_labels.values())
            dup_pairs.append((v1, v2))
            if v1 != v2:
                reasons.append("reviewers_disagree:needs_adjudication")
        if reasons:
            disputed.append({"item_id": iid, "dataset": k["dataset"], "qid": k["qid"], "condition": k["condition"],
                             "construction_label": lab, "reasons": reasons})
    out = {"strata": {}, "duplicates": {"n": len(dup_pairs),
                                        "raw_agreement": wilson(sum(a == b for a, b in dup_pairs), len(dup_pairs)),
                                        "cohen_kappa": kappa(dup_pairs)},
           "disputed_items": len(disputed), "labelled_items": sum(1 for i in key if any(i in A[r] for r in A))}
    for s, c in sorted(strata.items()):
        out["strata"][s] = {"stageA_agree": wilson(c["A_agree"], c["A_n"]),
                            "stageB_consistent": wilson(c["B_consistent"], c["B_n"]),
                            "alternate_supported": wilson(c["B_alternate"], c["B_n"]),
                            "stageA_label_counts": {k[2:]: v for k, v in c.items() if k.startswith("A_") and k not in ("A_n", "A_agree")}}
    json.dump(out, open(os.path.join(d, "audit_scores.json"), "w"), indent=1)
    with open(os.path.join(d, "disputed.private.jsonl"), "w") as f:
        f.write("".join(json.dumps(x) + "\n" for x in disputed))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
