"""Automatic label screen (not human validation): is the REFERENCE answer supported by each context's passages?

Uses the common gold-blind support judge (gpt-oss-20b, bl_grade.support_prompt) with the reference as the proposed
answer. A context labelled sufficient whose reference the judge finds unsupported, or labelled insufficient whose
reference it finds supported, is a label conflict: make_train_data.py excludes it from training (counted). This is a
second automatic layer between construction labels and the blinded human audit; it is never reported as validation.
Writes <dir>/gold_support.jsonl (qid, condition, supported True/False/None) and prints counts.
Usage: python -I gold_support.py <dataset_dir> [--fake]
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
from bl_grade import FakeJudge, Judge, parse_final, support_prompt  # noqa: E402
from bl_run import load  # noqa: E402

CONDS = ["intact", "nec", "irr", "restored"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("d")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()
    rows, meta = load(a.d)
    jobs = [(q, c) for q in sorted(rows) if meta[q].get("eligible") for c in CONDS if c in meta[q]["eval_contexts"]]
    judge = FakeJudge() if a.fake else Judge()
    res = {}
    for i in range(0, len(jobs), a.batch):
        b = jobs[i:i + a.batch]
        users = [support_prompt([rows[q]["passages"][j] for j in meta[q]["eval_contexts"][c]], rows[q]["question"],
                                rows[q]["answer"]) for q, c in b]
        for k, o in zip(b, judge.ask(users, 2048)):
            res[k] = parse_final(o)
    with open(os.path.join(a.d, "gold_support.jsonl"), "x") as f:
        f.write("".join(json.dumps({"qid": q, "condition": c, "supported": v}) + "\n" for (q, c), v in res.items()))
    cnt = Counter(f"{c}:{v}" for (q, c), v in res.items())
    print(json.dumps(dict(sorted(cnt.items())), indent=1))


if __name__ == "__main__":
    main()
