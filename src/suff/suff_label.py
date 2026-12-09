"""Automatic support screen for Track A probe contexts (partial, dup): is the reference answer supported?

Same judge and prompt as data_shared/gold_support.py (gpt-oss-20b, bl_grade.support_prompt). Not human validation.
Writes <out>/probe_support.jsonl (qid, condition, supported) and prints counts.
Usage: python -I suff_label.py <ctx> <out> [--fake]
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, os.path.join(HERE, "..", "cf"))
from bl_grade import FakeJudge, Judge, parse_final, support_prompt  # noqa: E402
from bl_run import load  # noqa: E402
from suff_run import probe_contexts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ctx")
    ap.add_argument("out")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    rows, meta = load(a.ctx)
    want = {(r["qid"], r["condition"]) for r in map(json.loads, open(os.path.join(a.out, "trackA_scores.jsonl")))
            if r["condition"] in ("partial", "dup")}
    jobs = []
    for q, c in sorted(want):
        idx = probe_contexts(rows[q], meta[q]).get(c)
        if idx:
            jobs.append((q, c, [rows[q]["passages"][j] for j in idx]))
    judge = FakeJudge() if a.fake else Judge()
    outs = judge.ask([support_prompt(ps, rows[q]["question"], rows[q]["answer"]) for q, c, ps in jobs], 2048)
    with open(os.path.join(a.out, "probe_support.jsonl"), "x") as f:
        for (q, c, _), o in zip(jobs, outs):
            f.write(json.dumps({"qid": q, "condition": c, "supported": parse_final(o)}) + "\n")
    print(json.dumps(dict(Counter(f"{c}:{parse_final(o)}" for (q, c, _), o in zip(jobs, outs)))), flush=True)


if __name__ == "__main__":
    main()
