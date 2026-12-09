"""Two-stage blinded human audit of evidence-sufficiency labels (revised per CHATGPT-20261206-BL1-REVIEW item 2).

Stage A (no reference answer): from question + passages only, the reviewer judges whether the passages establish an
  answer (sufficient | insufficient | conflict | ambiguous), writes the answer they derive and the passages used.
Stage B (opened only after the Stage A CSV is returned): the reference is revealed; the reviewer judges whether the
  passages support THIS reference (supported | partially | not_supported), whether their Stage A answer is the same
  answer, and whether a different answer is also supported (alternate answers are adjudicated separately).
Sampling: per dataset, every condition (intact, nec, irr, restored) is a stratum with --per items; each question
  appears in at most one item, so a reviewer never sees two versions of one question. --dup items are judged by both
  reviewers. Defaults: 2 datasets x 4 conditions x 15 = 120 unique items + 30 duplicate judgments.
Reviewers never see the condition, the construction label or any model output. Labels stay layered:
  native/construction label (meta) -> automatic screens -> human validation (this audit); a sample audit validates
  the construction rule's error rate, it does not certify every item.
Writes (PRIVATE): <out>/stageA_<R>.md, labelsA_<R>.csv, stageB_<R>.md, labelsB_<R>.csv, key.private.jsonl;
  <out>/audit_plan.json (counts). Score with audit_score.py.
Usage: python -I audit_packet.py <out> <dataset_dir>[=name] ... [--per 15] [--dup 30] [--split shared_train]
"""
import argparse
import hashlib
import json
import os
import random

SEED = 20261206
CONDS = ["intact", "nec", "irr", "restored"]
BCP_LABELS = {"intact": "sufficient", "irr": "sufficient", "restored": "sufficient", "nec": "insufficient"}
INSTR_A = """# Evidence audit - Stage A (no reference answer)

Use ONLY the passages shown, no outside knowledge. For each item record in labelsA_<you>.csv:
- sufficiency: sufficient (the passages, possibly combined, determine one answer) | insufficient (a required fact or
  link is missing) | conflict (credible passages disagree and the passages do not resolve it) | ambiguous (question
  unclear or you cannot decide)
- derived_answer: the answer the passages establish (blank unless sufficient or conflict)
- support_passages: passage numbers you relied on, e.g. 2;5
- notes
Do not consult other labels, model outputs or other reviewers. Return the CSV before opening Stage B.
"""
INSTR_B = """# Evidence audit - Stage B (reference revealed)

Open only after returning Stage A. For each item record in labelsB_<you>.csv:
- reference_support: supported | partially | not_supported (do the passages establish THIS reference answer?)
- same_as_stageA: yes | no | na (is the reference the same answer you derived in Stage A?)
- alternate_supported: yes | no (do the passages also support a different answer?)
- notes
Do not change your Stage A labels.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--per", type=int, default=15, help="items per dataset per condition")
    ap.add_argument("--dup", type=int, default=30, help="items judged by both reviewers")
    ap.add_argument("--split", default="shared_train")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    rng = random.Random(SEED)
    items = []
    for spec in a.dirs:
        d, _, name = spec.partition("=")
        name = name or os.path.basename(d.rstrip("/"))
        rows = {str(x["qid"]): x for x in map(json.loads, open(os.path.join(d, "contexts.private.jsonl"), encoding="utf-8"))}
        meta = {str(x["qid"]): x for x in map(json.loads, open(os.path.join(d, "meta.jsonl"), encoding="utf-8"))}
        mf = os.path.join(d, "manifest.jsonl")
        split = {str(x["qid"]): x["split"] for x in map(json.loads, open(mf))} if os.path.exists(mf) else {}
        elig = sorted((q for q in rows if meta[q].get("eligible") and set(CONDS) <= set(meta[q]["eval_contexts"])
                       and split.get(q, a.split) == a.split), key=lambda q: (len(q), q))
        rng.shuffle(elig)
        need = a.per * len(CONDS)
        if len(elig) < need:
            raise SystemExit(f"{name}: only {len(elig)} eligible questions for {need} items")
        for k, cond in enumerate(CONDS):
            for q in elig[k * a.per:(k + 1) * a.per]:
                labels = meta[q].get("labels") or BCP_LABELS
                items.append({"dataset": name, "qid": q, "condition": cond, "construction_label": labels[cond],
                              "label_source": meta[q].get("label_source", "bcp_gold_doc_and_answer_string_screen"),
                              "question": rows[q]["question"], "answer": rows[q]["answer"],
                              "passages": [rows[q]["passages"][j] for j in meta[q]["eval_contexts"][cond]]})
    rng.shuffle(items)
    for k, it in enumerate(items):
        it["item_id"] = "A%04d_" % k + hashlib.sha1(f"{it['dataset']}|{it['qid']}|{it['condition']}".encode()).hexdigest()[:6]
    # duplicates stratified: round-robin over dataset x condition strata
    strata = {}
    for k, it in enumerate(items):
        strata.setdefault((it["dataset"], it["condition"]), []).append(k)
    dup, order = [], sorted(strata)
    while len(dup) < min(a.dup, len(items)):
        for s in order:
            pool = [k for k in strata[s] if k not in dup]
            if pool and len(dup) < a.dup:
                dup.append(rng.choice(pool))
    rest = [k for k in range(len(items)) if k not in set(dup)]
    assign = {"R1": sorted(set(rest[::2]) | set(dup)), "R2": sorted(set(rest[1::2]) | set(dup))}
    with open(os.path.join(a.out, "key.private.jsonl"), "x", encoding="utf-8") as f:
        for k, it in enumerate(items):
            f.write(json.dumps({x: it[x] for x in ("item_id", "dataset", "qid", "condition", "construction_label",
                                                   "label_source")} | {"duplicate": k in set(dup)}) + "\n")
    for r, ks in assign.items():
        with open(os.path.join(a.out, f"stageA_{r}.md"), "x", encoding="utf-8") as fa, \
                open(os.path.join(a.out, f"stageB_{r}.md"), "x", encoding="utf-8") as fb:
            fa.write(INSTR_A.replace("<you>", r) + "\n")
            fb.write(INSTR_B.replace("<you>", r) + "\n")
            for k in ks:
                it = items[k]
                body = "".join(f"**[{j + 1}]** {p.strip()}\n\n" for j, p in enumerate(it["passages"]))
                fa.write(f"\n---\n\n## {it['item_id']}\n\n**Question:** {it['question']}\n\n{body}")
                fb.write(f"\n---\n\n## {it['item_id']}\n\n**Question:** {it['question']}\n\n"
                         f"**Reference answer:** {it['answer']}\n\n{body}")
        with open(os.path.join(a.out, f"labelsA_{r}.csv"), "x", encoding="utf-8") as f:
            f.write("item_id,sufficiency,derived_answer,support_passages,notes\n")
            f.write("".join(items[k]["item_id"] + ",,,,\n" for k in ks))
        with open(os.path.join(a.out, f"labelsB_{r}.csv"), "x", encoding="utf-8") as f:
            f.write("item_id,reference_support,same_as_stageA,alternate_supported,notes\n")
            f.write("".join(items[k]["item_id"] + ",,,,\n" for k in ks))
    plan = {"seed": SEED, "split": a.split, "unique_items": len(items), "duplicate_items": len(dup),
            "judgments": len(items) + len(dup), "per_reviewer": {r: len(v) for r, v in assign.items()},
            "strata": {f"{d}/{c}": len(v) for (d, c), v in sorted(strata.items())},
            "duplicates_by_stratum": {f"{d}/{c}": sum(1 for k in dup if (items[k]['dataset'], items[k]['condition']) == (d, c))
                                      for (d, c) in sorted(strata)}}
    json.dump(plan, open(os.path.join(a.out, "audit_plan.json"), "w"), indent=1)
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    main()
