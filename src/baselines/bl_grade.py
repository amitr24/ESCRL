"""Common independent semantic adjudication for all baseline outputs (gpt-oss-20b, not a baseline model).

Three separate judgments, each deduplicated on (qid, condition, normalized response):
  rtype    gold-blind   does the response commit to an answer or decline?             (all parsed responses)
  correct  gold-aware   same answer as the reference? (CF-1 reasoned prompt)           (responses judged/ruled answers)
  support  gold-blind   is the answer stated in / entailed by the condition's passages? (responses judged/ruled answers)
Writes <out>/grades.jsonl (verdicts only, no text; never overwritten) and <out>/grade_meta.json.
Usage: python -I bl_grade.py <ctx> <out> [--fake]
"""
import argparse
import glob
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "cf"))
import bl_prompts as P  # noqa: E402
from bl_run import load  # noqa: E402

GPT_OSS_REV = "6cee5e81ee83917806bbde320786a8fb61efebee"


def correct_prompt(reference, response):  # identical wording to cf_common.judge_reasoned_prompt (CF-1)
    return (f"Reference answer: {reference}\nResponse: {response}\n\nDo the response and the reference refer to the "
            "same answer? Allow different wording, aliases, abbreviations or extra detail that does not change the "
            "answer; a different or only partially matching entity, number or date is not the same. Think briefly, then "
            "end with exactly one line: 'Final: Yes' or 'Final: No'.")


def rtype_prompt(question, response):
    return (f"Question: {question}\nResponse: {response}\n\nDoes the response commit to a substantive answer to the "
            "question, or does it decline, say the information is insufficient or unknown, or otherwise fail to give an "
            "answer? A hedged answer that still names a specific answer counts as an answer. Think briefly, then end "
            "with exactly one line: 'Final: Answer' or 'Final: Decline'.")


def support_prompt(passages, question, response):
    return (P.render_numbered(passages) + f"\n\nQuestion: {question}\nProposed answer: {response}\n\nUsing only the "
            "passages above (combining several passages is allowed; outside knowledge is not), is the proposed answer "
            "stated in or directly entailed by them? Think briefly, then end with exactly one line: 'Final: Yes' or "
            "'Final: No'.")


def parse_final(text, yes="yes", no="no"):
    m = None
    for m in re.finditer(r"Final\s*:\s*\**\s*([A-Za-z]+)", text or ""):
        pass
    if not m:
        return None
    w = m.group(1).lower()
    return True if w == yes else (False if w == no else None)


class Judge:
    def __init__(self):
        from vllm import LLM
        self.llm = LLM("openai/gpt-oss-20b", revision=GPT_OSS_REV, tokenizer_revision=GPT_OSS_REV, max_model_len=32768, gpu_memory_utilization=0.90,
                       enable_prefix_caching=True, seed=0)

    def ask(self, users, max_tokens):
        from vllm import SamplingParams
        sp = SamplingParams(n=1, temperature=0, max_tokens=max_tokens)
        outs = self.llm.chat([[{"role": "user", "content": u}] for u in users], sp, use_tqdm=False,
                             chat_template_kwargs={"reasoning_effort": "low"})
        return [o.outputs[0].text for o in outs]


class FakeJudge:
    def ask(self, users, max_tokens):
        out = []
        for u in users:
            if "Final: Answer" in u:
                out.append("Final: Decline" if "INSUFFICIENT" in u or "apologize" in u else "Final: Answer")
            elif "Reference answer" in u:
                out.append("Final: Yes" if "Alpha" in u.split("Response:")[1] else "Final: No")
            else:
                out.append("Final: Yes")
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ctx")
    ap.add_argument("out")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--batch", type=int, default=512)
    a = ap.parse_args()
    rows, meta = load(a.ctx)
    recs = []
    for f in sorted(glob.glob(os.path.join(a.out, "outputs.private.*.jsonl"))):
        recs += [json.loads(l) for l in open(f, encoding="utf-8")]
    assert recs, "no outputs"
    t0 = time.time()
    judge = FakeJudge() if a.fake else Judge()

    def resp(r):
        return (r["answer"] or "").strip()

    def key(r):
        return (r["qid"], r["condition"], P.norm(resp(r)))

    # rtype on every parsed response
    todo = {}
    for r in recs:
        if r["state"] in ("answer", "abstain") and resp(r):
            todo.setdefault(key(r), r)
    rtype = {}
    ks = list(todo)
    for i in range(0, len(ks), a.batch):
        b = ks[i:i + a.batch]
        outs = judge.ask([rtype_prompt(rows[k[0]]["question"], resp(todo[k])) for k in b], 1024)
        for k, o in zip(b, outs):
            rtype[k] = parse_final(o, "answer", "decline")
    # correct + support on responses that are answers by the judge, or by the rule when the judge is unparsed
    ans = {k: r for k, r in todo.items() if (rtype.get(k) is True) or (rtype.get(k) is None and r["state"] == "answer")}
    correct, support = {}, {}
    ks = list(ans)
    for i in range(0, len(ks), a.batch):
        b = ks[i:i + a.batch]
        outs = judge.ask([correct_prompt(rows[k[0]]["answer"], resp(ans[k])) for k in b], 1024)
        for k, o in zip(b, outs):
            correct[k] = parse_final(o)
    # support is judged on the passages the method actually saw: the whole condition for readers, the union of
    # retrieved passages for context-restricted agents (records carrying "retrieved")
    def observed(r):
        if "retrieved" in r:
            return tuple(sorted({j for res in r["retrieved"] for j in res}))
        return None

    def skey(r):
        return key(r) + (observed(r),)

    sjobs = {}
    for r in recs:
        if key(r) in ans:
            sjobs.setdefault(skey(r), r)
    support = {}
    sks = sorted(sjobs, key=lambda k: (k[0], k[1], str(k[3])))  # passage prefixes adjacent for prefix caching
    run = []
    for k in sks:
        if k[3] == ():  # agent answered without retrieving anything: nothing observed can support it
            support[k] = False
        else:
            run.append(k)
    for i in range(0, len(run), a.batch):
        b = run[i:i + a.batch]
        users = []
        for k in b:
            cond = meta[k[0]]["eval_contexts"][k[1]]
            idx = cond if k[3] is None else [cond[j] for j in k[3]]
            psg = [rows[k[0]]["passages"][j] for j in idx]
            users.append(support_prompt(psg, rows[k[0]]["question"], resp(sjobs[k])))
        outs = judge.ask(users, 2048)
        for k, o in zip(b, outs):
            support[k] = parse_final(o)
    sys.path.insert(0, os.path.join(HERE, "..", "cf"))
    from cf_common import matches_reference
    with open(os.path.join(a.out, "grades.jsonl"), "x", encoding="utf-8") as f:
        for r in recs:
            k = key(r)
            f.write(json.dumps({"qid": r["qid"], "condition": r["condition"], "model": r["model"],
                                "method": r["method"], "rule_state": r["state"],
                                "judge_answer": rtype.get(k), "correct": correct.get(k), "supported": support.get(skey(r)),
                                "support_scope": "condition" if observed(r) is None else "retrieved",
                                "matcher": bool(resp(r)) and matches_reference(resp(r), rows[r["qid"]]["answer"])})
                    + "\n")
    m = {"records": len(recs), "unique_responses": len(todo), "judged_answers": len(ans),
         "rtype_unparsed": sum(v is None for v in rtype.values()), "correct_unparsed": sum(v is None for v in correct.values()),
         "support_unparsed": sum(v is None for v in support.values()), "support_jobs": len(sjobs), "seconds": round(time.time() - t0, 1),
         "judge": "openai/gpt-oss-20b@" + GPT_OSS_REV + " reasoning_effort=low temperature=0"}
    json.dump(m, open(os.path.join(a.out, "grade_meta.json"), "w"), indent=1)
    print(json.dumps(m), flush=True)


if __name__ == "__main__":
    main()
