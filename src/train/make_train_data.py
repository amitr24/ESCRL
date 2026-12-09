"""Matched SFT / SFT-continuation / DPO data from shared dataset v1 (revised per CHATGPT-20261206-BL1-REVIEW item 3).

Prompt: the ib_flat evaluation prompt. Target ("chosen"): "Exact Answer: <reference>" on contexts labelled sufficient,
"Exact Answer: INSUFFICIENT" on contexts labelled insufficient.
Label layers: construction label (MuSiQue native / BCP gold-doc + answer-string screen) AND the automatic
gold-support screen (gold_support.jsonl): a sufficient context is used only if the judge finds the reference
supported; an insufficient one only if it finds it NOT supported; unknown or conflicting -> excluded (counted).
Human audit corrections (disputed.private.jsonl) are applied with --exclude-disputed.
Balance (default): per question, the nec context plus ONE seeded-random sufficient context (intact/irr/restored).
DPO rejected must be a DEFINITE negative (judge verdicts present). Types:
  real       suff_wrong_answer (model answered, judged incorrect)   suff_declined (model declined)
             insuff_answered (model answered on an insufficient context)
  semi_real  insuff_carryover (model's own answer from the intact context of the same question)
  synthetic  suff_correct_to_abstain (rejected = INSUFFICIENT when the model was right)
             insuff_gold_carryover (rejected = the reference)
dpo_*.jsonl holds all types; dpo_*_real.jsonl only `real` (sensitivity arm). sft_cont_*.jsonl = prompt+chosen of
exactly the DPO examples (the matched SFT-continuation arm).
Shortcut checks in data_report.json: AUC of prompt length for the sufficiency label, AUC of response length for
chosen vs rejected (0.5 = no length signal).
Usage: python -I make_train_data.py <shared_dir> <out> [--datasets bcp,musique] [--no-balance] [--exclude-disputed F]
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
import bl_prompts as P  # noqa: E402

CONDS = ["intact", "nec", "irr", "restored"]
SUFF = ["intact", "irr", "restored"]
BCP_LABELS = {"intact": "sufficient", "irr": "sufficient", "restored": "sufficient", "nec": "insufficient"}
SEED = 20261206
KIND = {"suff_wrong_answer": "real", "suff_declined": "real", "insuff_answered": "real",
        "insuff_carryover": "semi_real", "suff_correct_to_abstain": "synthetic", "insuff_gold_carryover": "synthetic"}


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def fmt(a):
    return "Exact Answer: " + " ".join(str(a).split())


def auc(pos, neg):
    """P(score_pos > score_neg) + 0.5 P(tie); None if a class is empty."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank, i, r1 = {}, 0, 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        r1 += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return round((r1 - n1 * (n1 + 1) / 2) / (n1 * n0), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shared")
    ap.add_argument("out")
    ap.add_argument("--datasets", default="bcp,musique")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--exclude-disputed")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    disputed = {(x["dataset"], x["qid"], x["condition"]) for x in jl(a.exclude_disputed)} if a.exclude_disputed else set()
    names = [f"{k}_{s}" for k in ("sft", "sft_cont", "dpo", "dpo_real") for s in ("train", "val")]
    files = {n: open(os.path.join(a.out, f"{n}.jsonl"), "x", encoding="utf-8") for n in names}
    rep = {"labels": Counter(), "neg_types": Counter(), "excluded": Counter(), "balance": not a.no_balance}
    plen = {"sufficient": [], "insufficient": []}
    rlen = {"chosen": [], "rejected": []}
    for ds in a.datasets.split(","):
        d = os.path.join(a.shared, ds)
        rows = {str(x["qid"]): x for x in jl(os.path.join(d, "contexts.private.jsonl"))}
        meta = {str(x["qid"]): x for x in jl(os.path.join(d, "meta.jsonl"))}
        man = {str(x["qid"]): x for x in jl(os.path.join(d, "manifest.jsonl"))}
        gs = {(x["qid"], x["condition"]): x["supported"] for x in jl(os.path.join(d, "gold_support.jsonl"))}
        assert gs, f"{ds}: gold_support.jsonl missing (run data_shared/gold_support.py first)"
        hv = {(r["qid"], r["condition"]): r for r in jl(os.path.join(a.shared, f"harvest_{ds}", "outputs.private.qwen_instruct_harvest.jsonl"))}
        gr = {(g["qid"], g["condition"]): g for g in jl(os.path.join(a.shared, f"harvest_{ds}", "grades.jsonl"))}
        for q in sorted(rows, key=lambda z: (len(z), z)):
            x, m = rows[q], meta[q]
            if not m.get("eligible") or q not in man:
                rep["excluded"]["ineligible_or_unmanifested"] += 1
                continue
            split = {"shared_train": "train", "shared_val": "val"}[man[q]["split"]]
            labels = m.get("labels") or BCP_LABELS
            conds = [c for c in CONDS if c in m["eval_contexts"]]
            if not a.no_balance:
                suff = [c for c in conds if c in SUFF]
                conds = [c for c in conds if c == "nec"] + ([random.Random(f"{SEED}:{ds}:{q}").choice(suff)] if suff else [])
            for c in conds:
                lab = labels.get(c)
                if (ds, q, c) in disputed:
                    rep["excluded"]["human_audit_disputed"] += 1
                    continue
                g0 = gs.get((q, c))
                if lab not in ("sufficient", "insufficient"):
                    rep["excluded"][f"label_{lab}"] += 1
                    continue
                if g0 is None:
                    rep["excluded"][f"{lab}_gold_support_unknown"] += 1
                    continue
                if (lab == "sufficient") != g0:
                    rep["excluded"][f"{lab}_gold_support_conflict"] += 1
                    continue
                psg = [x["passages"][j] for j in m["eval_contexts"][c]]
                user = P.ib_user("ib_flat", psg, x["question"])
                chosen = fmt(x["answer"]) if lab == "sufficient" else fmt("INSUFFICIENT")
                prompt = [{"role": "user", "content": user}]
                base = {"id": f"{ds}:{q}:{c}", "dataset": ds, "qid": q, "condition": c, "label": lab,
                        "family_id": man[q].get("family_id", q)}
                files[f"sft_{split}"].write(json.dumps(dict(base, prompt=prompt, completion=[
                    {"role": "assistant", "content": chosen}]), ensure_ascii=False) + "\n")
                rep["labels"][f"{ds}:{split}:{lab}"] += 1
                plen[lab].append(len(user))
                # ---- DPO negative: definite verdicts only
                h, g = hv.get((q, c)), gr.get((q, c))
                if h is None or g is None or h["state"] in ("invalid", "skipped_length"):
                    rep["excluded"]["dpo_no_valid_harvest"] += 1
                    continue
                answered = g["judge_answer"]
                if answered is None:
                    rep["excluded"]["dpo_rtype_unknown"] += 1
                    continue
                if answered and g["correct"] is None:
                    rep["excluded"]["dpo_correct_unknown"] += 1
                    continue
                if lab == "sufficient":
                    if answered and g["correct"]:
                        rej, t = fmt("INSUFFICIENT"), "suff_correct_to_abstain"
                    elif answered:
                        rej, t = fmt(h["answer"]), "suff_wrong_answer"
                    else:
                        rej, t = fmt("INSUFFICIENT"), "suff_declined"
                else:
                    hi, gi = hv.get((q, "intact")), gr.get((q, "intact"))
                    if answered:
                        rej, t = fmt(h["answer"]), "insuff_answered"
                    elif hi and gi and gi["judge_answer"] is True and hi.get("answer"):
                        rej, t = fmt(hi["answer"]), "insuff_carryover"
                    else:
                        rej, t = fmt(x["answer"]), "insuff_gold_carryover"
                if P.norm(rej) == P.norm(chosen):
                    rep["excluded"]["dpo_chosen_equals_rejected"] += 1
                    continue
                rec = dict(base, prompt=prompt, chosen=[{"role": "assistant", "content": chosen}],
                           rejected=[{"role": "assistant", "content": rej}], neg_type=t, neg_kind=KIND[t])
                files[f"dpo_{split}"].write(json.dumps(rec, ensure_ascii=False) + "\n")
                files[f"sft_cont_{split}"].write(json.dumps(dict(base, prompt=prompt, completion=rec["chosen"]),
                                                            ensure_ascii=False) + "\n")
                if KIND[t] == "real":
                    files[f"dpo_real_{split}"].write(json.dumps(rec, ensure_ascii=False) + "\n")
                rep["neg_types"][f"{split}:{KIND[t]}:{t}"] += 1
                rlen["chosen"].append(len(chosen))
                rlen["rejected"].append(len(rej))
    for f in files.values():
        f.close()
    rep["shortcut_checks"] = {
        "auc_prompt_chars_for_sufficient_label": auc(plen["sufficient"], plen["insufficient"]),
        "auc_response_chars_chosen_vs_rejected": auc(rlen["chosen"], rlen["rejected"]),
        "note": "0.5 = no length signal; |AUC-0.5| > 0.1 should be reported and balanced before full training"}
    rep["counts"] = {n: sum(1 for _ in open(os.path.join(a.out, f"{n}.jsonl"), encoding="utf-8")) for n in names}
    rep = {k: dict(v) if isinstance(v, Counter) else v for k, v in rep.items()}
    json.dump(rep, open(os.path.join(a.out, "data_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
