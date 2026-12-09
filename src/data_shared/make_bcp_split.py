"""Shared dataset, BCP part (local, IDs only): families whose every member is h1_train_reserved.

Excludes any family that also contains a bcp_eval or bcp_dev_pool question (and any family named in
families_report.eval_families_crossing_train), so no evaluation or development family leaks into training.
Splits whole families 85/15 into shared_train / shared_val, stratified by the number of gold documents.
Writes data_shared/shared_bcp_v1.json: {"questions": [...], "split": {qid: split}, "family": {qid: fid}, ...}.
Usage: python -I make_bcp_split.py
"""
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "..", "manifests")
SEED, VAL_FRAC = 20261206, 0.15

S = {r["query_id"]: r for r in map(json.loads, open(os.path.join(M, "split_manifest_v2.jsonl")))}
F = {r["query_id"]: r for r in map(json.loads, open(os.path.join(M, "families_v2.jsonl")))}
rep = json.load(open(os.path.join(M, "families_report.json")))
fam = defaultdict(list)
for q, r in F.items():
    fam[r["family_id"]].append(q)
crossing = set(rep["eval_families_crossing_train"])
keep, excluded = [], {}
for f, qs in sorted(fam.items()):
    roles = {S[q]["role_v2"] for q in qs}
    if "h1_train_reserved" not in roles:
        continue
    if roles != {"h1_train_reserved"} or f in crossing:
        excluded[f] = sorted(roles)
        continue
    keep.append(f)
bucket = lambda f: min(max(F[q]["n_gold"] for q in fam[f]), 4)
strata = defaultdict(list)
for f in keep:
    strata[bucket(f)].append(f)
split = {}
for b, fs in sorted(strata.items()):
    rng = random.Random(SEED + b)
    fs = sorted(fs, key=lambda x: int(x[1:]))
    rng.shuffle(fs)
    nv = round(len(fs) * VAL_FRAC)
    for k, f in enumerate(fs):
        for q in fam[f]:
            split[q] = "shared_val" if k < nv else "shared_train"
qs = sorted(split, key=int)
out = {"questions": qs, "split": split, "family": {q: F[q]["family_id"] for q in qs},
       "excluded_families_with_train_members": excluded, "seed": SEED,
       "counts": {"families": len(keep), "questions": len(qs), "split": dict(Counter(split.values())),
                  "gold_bucket_families": {str(b): len(v) for b, v in sorted(strata.items())},
                  "prior_exposure": dict(Counter(S[q]["prior_exposure"] for q in qs))},
       "source_sha256": {n: hashlib.sha256(open(os.path.join(M, n), "rb").read()).hexdigest()
                         for n in ("split_manifest_v2.jsonl", "families_v2.jsonl", "families_report.json")}}
assert not set(qs) & {q for q, r in S.items() if r["role_v2"] != "h1_train_reserved"}
json.dump(out, open(os.path.join(HERE, "shared_bcp_v1.json"), "w"), indent=1)
print(json.dumps(out["counts"], indent=1), "\nexcluded:", excluded)
