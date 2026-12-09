"""Reconcile BCP question exposure against the Harness-1 split (plan v2, Sec 3.1).

Reads every prior bcp_pilot result file, extracts BrowseComp-Plus query IDs, and
classifies each of the 830 questions by the strongest prior exposure:

  outcome   - a model answer/output for the question was produced and could be read
              (any raw.jsonl / grades / abstain-judge / robust file of our experiments)
  labeled   - condition extraction, support labels, context construction or
              eligibility screening touched it, but no outcome file did
  released  - only touched by grading the benchmark's released gpt5/o3 trajectories
              (results/coverage, Experiment 4), which covers all 830 questions
  none      - no file in bcp_pilot/results mentions it

The benchmark-released trajectories in bcp_pilot/runs/ (gpt5, o3) are reported
separately: they are third-party outputs over all 830 questions, and reading them is
recorded as 'released-run' exposure, not as our own outcome exposure.

Writes IDs only (no question text, answers or evidence).

Usage: python -I reconcile_splits.py <bcp_pilot dir> <harness1 split json> <out dir>
"""
import collections
import glob
import hashlib
import json
import os
import re
import sys

OUTCOME_NAMES = {"raw.jsonl", "robust_raw.jsonl", "grades.jsonl", "abstain_judge.jsonl",
                 "raw_ignore_CoreWeave_Cloudflare.jsonl", "raw_ignore_Tenstorrent.jsonl"}

QPAT = [re.compile(r"(?:^|:)q(\d+)_"), re.compile(r"^(\d+)(?:::|$)")]


def bcp_qid(rec):
    """Return the BCP query id of a record, or None for MuSiQue / unknown."""
    for key in ("query_id", "context_id"):
        v = rec.get(key)
        if v is None:
            continue
        v = str(v)
        if "hop" in v or v.startswith("musique"):
            return None
        if key == "query_id" and v.isdigit():
            return v
        for p in QPAT:
            m = p.search(v)
            if m:
                return m.group(1)
    return None


def scan(path):
    ids = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = bcp_qid(rec)
            if q:
                ids.add(q)
    return ids


def main(pilot, split_path, out):
    split = json.load(open(split_path, encoding="utf-8"))
    test = set(split["test_query_ids"])
    sft, rl = set(split["sft_query_ids"]), set(split["rl_query_ids"])
    allq = test | sft | rl
    assert len(allq) == 830 and not (test & (sft | rl)) and not (sft & rl)

    per_file = {}
    outcome, labeled, released_graded = set(), set(), set()
    for f in sorted(glob.glob(os.path.join(pilot, "results", "**", "*.jsonl"), recursive=True)):
        ids = scan(f)
        if not ids:
            continue
        rel = os.path.relpath(f, pilot).replace("\\", "/")
        if rel.startswith("results/coverage/"):
            kind = "released"
        else:
            kind = "outcome" if os.path.basename(f) in OUTCOME_NAMES else "labeled"
        per_file[rel] = {"kind": kind, "n": len(ids), "ids": sorted(ids, key=int)}
        {"outcome": outcome, "labeled": labeled, "released": released_graded}[kind].update(ids)
    # CSV audit sheets with query ids (labels only)
    for f in sorted(glob.glob(os.path.join(pilot, "results", "**", "*.csv"), recursive=True)):
        txt = open(f, encoding="utf-8", errors="ignore").read()
        ids = {m for m in re.findall(r"(?:^|[,:\s])q?(\d{1,4})(?=_(?:in)?sufficient)", txt)}
        if ids:
            rel = os.path.relpath(f, pilot).replace("\\", "/")
            per_file[rel] = {"kind": "labeled", "n": len(ids), "ids": sorted(ids, key=int)}
            labeled |= ids

    released = set()
    for f in glob.glob(os.path.join(pilot, "runs", "**", "*.jsonl"), recursive=True):
        released |= scan(f)

    unknown = (outcome | labeled) - allq
    labeled_only = labeled - outcome
    touched = outcome | labeled

    # earlier 150 = the pre-registered harness_v2 question file
    q150 = set()
    for l in open(os.path.join(pilot, "results", "harness_0fe6024b3b", "questions.jsonl"), encoding="utf-8"):
        q150.add(str(json.loads(l)["query_id"]))
    dev_pool = q150 - test

    def tier(q):
        return ("outcome" if q in outcome else "labeled" if q in labeled
                else "released" if q in released_graded else "none")

    rows = []
    for q in sorted(allq, key=int):
        rows.append({
            "query_id": q,
            "h1_split": "test" if q in test else "sft" if q in sft else "rl",
            "prior_exposure": tier(q),
            "in_earlier_150": q in q150,
            "role_v2": ("bcp_eval" if q in test else "bcp_dev_pool" if q in dev_pool
                        else "h1_train_reserved"),
        })

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "split_manifest_v2.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    digest = hashlib.sha256(open(os.path.join(out, "split_manifest_v2.jsonl"), "rb").read()).hexdigest()

    def cnt(s):
        return {"total": len(s), "test": len(s & test), "train": len(s & (sft | rl))}

    test_tiers = collections.Counter(tier(q) for q in test)
    report = {
        "split_source": split_path.replace("\\", "/"),
        "split_manifest_sha256": digest,
        "counts": {"all": len(allq), "test": len(test), "sft": len(sft), "rl": len(rl)},
        "touched_any": cnt(touched),
        "outcome_exposed": cnt(outcome),
        "labeled_only": cnt(labeled_only),
        "released_runs_cover": cnt(released),
        "released_graded_only": cnt(released_graded - touched),
        "ids_not_in_benchmark": sorted(unknown),
        "test_by_exposure": dict(test_tiers),
        "test_untouched_by_own_experiments": sorted(test - touched, key=int),
        "earlier_150": {"n": len(q150), "overlap_test": len(q150 & test), "dev_pool": len(dev_pool)},
        "per_file": {k: {"kind": v["kind"], "n": v["n"], "n_test": len(set(v["ids"]) & test)}
                     for k, v in per_file.items()},
    }
    json.dump(report, open(os.path.join(out, "exposure_report.json"), "w", encoding="utf-8"), indent=1)
    json.dump({k: v["ids"] for k, v in per_file.items()},
              open(os.path.join(out, "exposure_ids_by_file.json"), "w", encoding="utf-8"), indent=0)
    print(json.dumps({k: v for k, v in report.items() if k != "per_file"}, indent=1))
    print("\nper file (kind, n, n_test):")
    for k, v in report["per_file"].items():
        print(f"  {v['kind']:8s} {v['n']:4d} {v['n_test']:4d}  {k}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
