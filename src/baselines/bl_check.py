"""Smoke gate, per checkpoint: writes <out>/SMOKE_PASS_MODELS (one model key per line) and <out>/SMOKE_REPORT.

A model passes if, for each of its methods: all records present; skipped_length <= 25%. Rule-invalid output is
reported (and counted as failure in the metrics) but no longer gates, after the 2026-12-06 smoke showed that a
model's genuine format failures (e.g. the untrained base model on the Search-R1 protocol) must stay in the results. Judge verdicts must parse for >= 90% of judged responses, or no model passes. A model whose window
cannot hold most contexts (e.g. Llama-3, 8k) therefore fails here and is reported, without blocking the others.
Usage: python -I bl_check.py <out> <n_questions>
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bl_prompts as P  # noqa: E402


def main(out, nq):
    nq = int(nq)
    recs = []
    for f in glob.glob(os.path.join(out, "outputs.private.*.jsonl")):
        recs += [json.loads(l) for l in open(f, encoding="utf-8")]
    problems, table, passed, info = [], {}, [], []
    for model, methods in P.METHODS.items():
        bad = []
        for m in methods:
            rs = [r for r in recs if r["model"] == model and r["method"] == m]
            st = {}
            for r in rs:
                st[r["state"]] = st.get(r["state"], 0) + 1
            table[f"{model}/{m}"] = st
            if len(rs) != 4 * nq:
                bad.append(f"{model}/{m}: {len(rs)} records, expected {4 * nq}")
                continue
            if st.get("skipped_length", 0) > 0.25 * len(rs):
                bad.append(f"{model}/{m}: skipped_length {st['skipped_length']}")
            inv = sum(1 for r in rs if r["condition"] == "intact" and r["state"] == "invalid")
            if inv > 0.25 * nq:  # reported, not gating: invalid output counts as failure in the metrics
                info.append(f"{model}/{m}: invalid on intact {inv}/{nq} (reported, not gated)")
        problems += bad
        if not bad:
            passed.append(model)
    gm = os.path.join(out, "grade_meta.json")
    if os.path.exists(gm):
        g = json.load(open(gm))
        tot = max(1, g["unique_responses"])
        unp = g["rtype_unparsed"] + g["correct_unparsed"] + g["support_unparsed"]
        if unp > 0.10 * (tot + 2 * g["judged_answers"]):
            problems.append(f"judge unparsed {unp}: no model passes")
            passed = []
    else:
        problems.append("grade_meta.json missing: no model passes")
        passed = []
    for k, v in table.items():
        print(k, json.dumps(v))
    with open(os.path.join(out, "SMOKE_PASS_MODELS"), "w") as f:
        f.write("".join(m + "\n" for m in passed))
    with open(os.path.join(out, "SMOKE_REPORT"), "w") as f:
        f.write("passed: " + " ".join(passed) + "\n" + "\n".join(problems) + "\n")
    print("passed:", *passed)
    print(*problems, sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
