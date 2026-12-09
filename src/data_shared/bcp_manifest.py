"""Shared dataset, BCP part: IDs-only manifest + report after build_cf_contexts has run on shared_bcp_v1.json.

Labels for BCP contexts come from benchmark evidence/gold documents and answer-string visibility, which is a
screening heuristic only; they stay 'pending_audit' until the blinded human audit is adjudicated.
Usage: python -I bcp_manifest.py <shared_bcp_v1.json> <bcp_dir>
"""
import hashlib
import json
import os
import sys
from collections import Counter


def main(spec, d):
    s = json.load(open(spec))
    meta = {str(x["qid"]): x for x in map(json.loads, open(os.path.join(d, "meta.jsonl")))}
    missing = [q for q in s["questions"] if q not in meta]
    with open(os.path.join(d, "manifest.jsonl"), "x") as f:
        for q in s["questions"]:
            if q not in meta:
                continue
            m = meta[q]
            f.write(json.dumps({"qid": q, "dataset": "bcp_h1_train_reserved", "family_id": s["family"][q],
                                "split": s["split"][q], "eligible": m["eligible"],
                                "label_source": "bcp_gold_doc_and_answer_string_screen_pending_audit",
                                "n_passages": m["n_components"], "n_gold_in_context": m["n_gold_in_context"],
                                "n_answer_visible": m["n_answer_visible"],
                                "conditions": sorted(m["eval_contexts"])}) + "\n")
    el = [q for q in s["questions"] if q in meta and meta[q]["eligible"]]
    full = [q for q in el if {"intact", "nec", "irr", "restored"} <= set(meta[q]["eval_contexts"])]
    rep = {"questions": len(s["questions"]), "built": len(meta), "missing": len(missing), "eligible": len(el),
           "eligible_all_four_conditions": len(full),
           "split_eligible_all_four": dict(Counter(s["split"][q] for q in full)),
           "families_eligible_all_four": len({s["family"][q] for q in full}),
           "manifest_sha256": hashlib.sha256(open(os.path.join(d, "manifest.jsonl"), "rb").read()).hexdigest()}
    json.dump(rep, open(os.path.join(d, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
