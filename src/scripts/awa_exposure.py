"""Exposure of the fresh MuSiQue evaluation pairs in AWA-RL's released validation set (IDs only, no text written).

Locked pairs are never replaced on the basis of observed outcomes. These lists define analysis sets:
  exact_text      question text identical to an AWA-RL musique-val-1k question  -> excluded in the clean intersection
  all_subids      every single-hop sub-question ID also occurs there             -> component sensitivity
  any_subid       at least one shared sub-question ID                             -> component sensitivity
Usage: python -I awa_exposure.py <musique-val-1k.parquet> <musique_full_v1.0_dev.jsonl> <musique_fresh_v2.jsonl> <out.json>
"""
import hashlib
import json
import re
import sys

import pyarrow.parquet as pq


def n(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split())


def main(parquet, dev, fresh, out):
    t = pq.read_table(parquet).to_pylist()
    awa_q = {n(r["question"]) for r in t}
    awa_sub = {str(d["id"]) for r in t for d in (r["extra_info"].get("question_decomposition") or []) if "id" in d}
    F = {json.loads(l)["pair_id"]: json.loads(l)["role"] for l in open(fresh)}
    devq = {}
    for line in open(dev, encoding="utf-8"):
        r = json.loads(line)
        if r["answerable"]:
            devq[r["id"]] = r
    res = {"source": {"repo": "zfj1998/AWA-RL@902741ffe9c702d18b86d958cb0c02247bbdd24d",
                      "file": "data/musique-val-1k.parquet",
                      "parquet_sha256": hashlib.sha256(open(parquet, "rb").read()).hexdigest()},
           "exact_text": {}, "all_subids": {}, "any_subid": {}}
    for role in ("primary", "reserve"):
        ids = sorted(p for p, ro in F.items() if ro == role)
        sub = {p: {str(d["id"]) for d in devq[p]["question_decomposition"]} for p in ids}
        res["exact_text"][role] = [p for p in ids if n(devq[p]["question"]) in awa_q]
        res["all_subids"][role] = [p for p in ids if sub[p] <= awa_sub]
        res["any_subid"][role] = [p for p in ids if sub[p] & awa_sub]
    res["counts"] = {k: {r: len(v) for r, v in res[k].items()} for k in ("exact_text", "all_subids", "any_subid")}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["counts"]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
