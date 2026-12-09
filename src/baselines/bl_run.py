"""Run every baseline method of one checkpoint over fixed evidence conditions (gold-blind inference).

Reads  <ctx>/contexts.private.jsonl and <ctx>/meta.jsonl (CF-1 stage-A format; the reference answer is never read).
Writes <out>/outputs.private.<model>.jsonl   PRIVATE raw generations + parsed answers (never overwritten: mode 'x')
       <out>/run_meta.<model>.json            numbers only: checkpoint, revision, counts, tokens, timings
Usage: python -I bl_run.py <ctx> <out> --model KEY [--limit N] [--qids-file F] [--methods a,b] [--fake]
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bl_prompts as P  # noqa: E402

CONDS = ["intact", "nec", "irr", "restored"]
MAX_LEN = 32768
SEED = 20261206


# ------------------------------------------------------------------ backends
class VLLMBackend:
    def __init__(self, key, path=None):
        from vllm import LLM
        m = P.MODELS[key] if path is None else {"repo": path, "rev": None}
        self.key, self.repo, self.rev = key, m["repo"], m["rev"]
        self.llm = LLM(m["repo"], revision=m["rev"], tokenizer_revision=m["rev"], dtype="bfloat16",
                       max_model_len=m.get("max_len", MAX_LEN),
                       gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=0)
        self.tok = self.llm.get_tokenizer()

    def chat_text(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def gen(self, prompts, max_tokens, n=1, temperature=0.0, stop=None, seed=SEED):
        from vllm import SamplingParams
        sp = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature else 1.0, max_tokens=max_tokens,
                            stop=stop, include_stop_str_in_output=bool(stop), seed=seed)
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        return [[(c.text, c.finish_reason, len(o.prompt_token_ids), len(c.token_ids)) for c in o.outputs] for o in outs]


class FakeBackend:
    """Deterministic stand-in for local plumbing tests."""
    key, repo, rev = "fake", "fake", "0"

    def chat_text(self, messages):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"

    def count(self, text):
        return len(text.split())

    def gen(self, prompts, max_tokens, n=1, temperature=0.0, stop=None, seed=SEED):
        res = []
        for p in prompts:
            if "Reply exactly YES or NO" in p:
                t = "YES" if "Passage 2" in p else "NO"
            elif "Exact Answer" in p:
                t = "Exact Answer: Alpha" if "Passage 2" in p else "Exact Answer: INSUFFICIENT"
            elif "wikipedia_search" in p:
                call = '<think>need</think>\n<tool_call>\n{"name": "wikipedia_search", "arguments": {"query": "alpha", "top_n": 3}}\n</tool_call>'
                done = '<think>ok</think>\n<answer>\n```json\n{"answer": "Alpha", "rationale": "r", "citations": ["1-1"]}\n```\n</answer>'
                t = call if "<tool_response>[" not in p else done
            elif "call a search engine" in p:
                t = "<think>need</think><search> alpha </search>" if "<information>Doc 1" not in p else \
                    "<think>ok</think><answer> Alpha </answer>"
            elif "journalistic tone" in p:
                t = "Alpha is the answer [1]." if "Document [2]" in p else P.TA_REFUSAL
            elif "<relevance>" in p:
                t = "<relevance>[1]</relevance>\n<analysis>x</analysis>\n<answer>Alpha</answer>"
            elif "provide two correct candidates" in p:
                t = "(a) Alpha, (b) Beta"
            elif "professional writer" in p:
                t = "Alpha supported text. [DONE]"
            elif "Does the passage correctly support" in p:
                t = "True"
            elif "more relevant and informative" in p:
                t = "Passage 1"
            else:
                t = ""
            res.append([(t, "stop", self.count(p), len(t.split()))] * n)
        return res


# ------------------------------------------------------------------ helpers
def load(ctx):
    rows = {str(x["qid"]): x for x in map(json.loads, open(os.path.join(ctx, "contexts.private.jsonl"), encoding="utf-8"))}
    meta = {str(x["qid"]): x for x in map(json.loads, open(os.path.join(ctx, "meta.jsonl"), encoding="utf-8"))}
    return rows, meta


def select(rows, meta, limit=0, qids_file=None, manifest=None, split=None):
    ids = [q for q in rows if meta[q].get("eligible") and all(c in meta[q]["eval_contexts"] for c in CONDS)]
    if manifest and split:
        keep = {str(x["qid"]) for x in map(json.loads, open(manifest)) if x["split"] == split}
        ids = [q for q in ids if q in keep]
    if qids_file:
        want = [str(x) for x in json.load(open(qids_file))]
        ids = [q for q in want if q in set(ids)]
    else:
        ids.sort(key=lambda q: (len(q), q))
        random.Random(193).shuffle(ids)
    return ids[:limit] if limit else ids


def items_for(rows, meta, ids):
    out = []
    for q in ids:
        x = rows[q]
        for c in CONDS:
            out.append({"qid": q, "condition": c, "question": x["question"],
                        "passages": [x["passages"][j] for j in meta[q]["eval_contexts"][c]]})
    return out


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()[:12]


class Acc:
    def __init__(self):
        self.calls, self.ptok, self.ctok = 0, 0, 0

    def add(self, outs):
        for o in outs:
            for _t, _f, pt, ct in o:
                self.calls += 1
                self.ptok += pt
                self.ctok += ct


def guarded(be, items, prompts, max_tokens):
    """Indices whose prompt fits the context window; the rest are recorded as skipped_length."""
    ok = []
    for i, p in enumerate(prompts):
        if be.count(p) + max_tokens <= MAX_LEN:
            ok.append(i)
    return ok


def simple(be, items, users, max_tokens, parse, n=1, temperature=0.0, system=None):
    msgs = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": u}] for u in users]
    prompts = [be.chat_text(m) for m in msgs]
    ok = guarded(be, items, prompts, max_tokens)
    outs = be.gen([prompts[i] for i in ok], max_tokens, n=n, temperature=temperature)
    res = [None] * len(items)
    for i, o in zip(ok, outs):
        res[i] = o
    return prompts, res


# ------------------------------------------------------------------ methods
def run_method(be, method, items):
    """Return a list of records (one per item) for one method."""
    recs = []
    acc_per = [Acc() for _ in items]

    def rec(i, answer, state, raw, extra=None, prompt=""):
        r = {"qid": items[i]["qid"], "condition": items[i]["condition"], "method": method, "model": be.key,
             "repo": be.repo, "rev": be.rev, "answer": answer, "state": state, "raw": raw,
             "prompt_sha": h(prompt) if prompt else None, "n_calls": acc_per[i].calls,
             "prompt_tokens": acc_per[i].ptok, "completion_tokens": acc_per[i].ctok}
        if extra:
            r.update(extra)
        return r

    if method in ("ib_flat", "ib_suff", "ib_cite"):
        users = [P.ib_user(method, it["passages"], it["question"]) for it in items]
        prompts, outs = simple(be, items, users, 1024, None)
        for i, o in enumerate(outs):
            if o is None:
                recs.append(rec(i, None, "skipped_length", [], prompt=prompts[i]))
                continue
            acc_per[i].add([o])
            a, mode = P.parse_exact_mode(o[0][0])
            recs.append(rec(i, a, P.classify(a), [o[0][0]], {"finish": o[0][1], "parse_mode": mode}, prompts[i]))
    elif method == "ib_vote5":
        users = [P.ib_user("ib_vote5", it["passages"], it["question"]) for it in items]
        prompts, outs = simple(be, items, users, 1024, None, n=5, temperature=0.7)
        for i, o in enumerate(outs):
            if o is None:
                recs.append(rec(i, None, "skipped_length", [], prompt=prompts[i]))
                continue
            acc_per[i].add([o])
            vals = [P.parse_exact(t) for t, *_ in o]
            a = P.vote(vals)
            recs.append(rec(i, a, P.classify(a), [t for t, *_ in o], {"votes": vals}, prompts[i]))
    elif method == "ib_gate2":
        gusers = [P.ib_gate_user(it["passages"], it["question"]) for it in items]
        gprompts, gouts = simple(be, items, gusers, 32, None)
        users = [P.ib_user("ib_flat", it["passages"], it["question"]) for it in items]
        prompts, outs = simple(be, items, users, 1024, None)
        for i, (g, o) in enumerate(zip(gouts, outs)):
            if g is None or o is None:
                recs.append(rec(i, None, "skipped_length", [], prompt=prompts[i]))
                continue
            acc_per[i].add([g, o])
            gate = P.parse_gate(g[0][0])
            a0 = P.parse_exact(o[0][0])
            a = a0 if gate == "yes" else ("INSUFFICIENT" if gate == "no" else None)
            recs.append(rec(i, a, P.classify(a), [g[0][0], o[0][0]], {"gate": gate, "ungated_answer": a0}, prompts[i]))
    elif method in ("ta_native", "ta_prompt"):
        users = [P.ta_user(it["passages"], it["question"]) for it in items]
        prompts, outs = simple(be, items, users, 512, None)
        for i, o in enumerate(outs):
            if o is None:
                recs.append(rec(i, None, "skipped_length", [], prompt=prompts[i]))
                continue
            acc_per[i].add([o])
            a, s = P.parse_ta(o[0][0])
            recs.append(rec(i, a, s, [o[0][0]], {"finish": o[0][1]}, prompts[i]))
    elif method in ("arena_native", "arena_prompt"):
        users = [P.arena_user(it["passages"], it["question"]) for it in items]
        prompts, outs = simple(be, items, users, 1024, None)
        for i, o in enumerate(outs):
            if o is None:
                recs.append(rec(i, None, "skipped_length", [], prompt=prompts[i]))
                continue
            acc_per[i].add([o])
            a, s, rel = P.parse_arena(o[0][0])
            recs.append(rec(i, a, s, [o[0][0]], {"relevance": rel, "finish": o[0][1]}, prompts[i]))
    elif method in ("sr1_native", "sr1_prompt"):
        recs = run_sr1(be, method, items, acc_per, rec)
    elif method == "sure":
        recs = run_sure(be, items, acc_per, rec)
    elif method in ("awa_native", "awa_prompt"):
        recs = run_awa(be, items, acc_per, rec)
    else:
        raise ValueError(method)
    return recs


def run_sr1(be, method, items, acc_per, rec):
    bm = [P.MiniBM25(it["passages"]) for it in items]
    prompts = [be.chat_text([{"role": "user", "content": P.sr1_user(it["question"])}]) for it in items]
    first = list(prompts)
    traj = [[] for _ in items]
    n_search = [0] * len(items)
    retrieved = [[] for _ in items]
    final = [None] * len(items)
    live = list(range(len(items)))
    for turn in range(P.SR1_MAX_SEARCHES + 1):
        if not live:
            break
        allow_search = turn < P.SR1_MAX_SEARCHES
        ok = [i for i in live if be.count(prompts[i]) + 512 <= MAX_LEN]
        for i in set(live) - set(ok):
            final[i] = ("", "skipped_length")
        outs = be.gen([prompts[i] for i in ok], 512, stop=P.SR1_STOP if allow_search else None)
        nxt = []
        for i, o in zip(ok, outs):
            acc_per[i].add([o])
            text, fin = o[0][0], o[0][1]
            traj[i].append(text)
            q = P.sr1_query(text) if allow_search and text.rstrip().endswith("</search>") else None
            if q is not None:
                idx = bm[i].search(q)
                retrieved[i].append(idx)
                n_search[i] += 1
                prompts[i] += P.SR1_SEARCH_TEMPLATE.format(output_text=text, search_results=P.sr1_format(items[i]["passages"], idx))
                nxt.append(i)
            else:
                final[i] = (text, fin)
        live = nxt
    recs = []
    for i in range(len(items)):
        text, fin = final[i] if final[i] else ("", "max_searches")
        if fin == "skipped_length":
            recs.append(rec(i, None, "skipped_length", traj[i], {"n_searches": n_search[i]}, first[i]))
            continue
        full = "".join(traj[i])
        a, s = P.parse_sr1(text if "<answer>" in text else full)
        seen = sorted({j for r in retrieved[i] for j in r})
        recs.append(rec(i, a, s, traj[i], {"n_searches": n_search[i], "retrieved": retrieved[i],
                                           "n_passages_seen": len(seen), "n_passages": len(items[i]["passages"]),
                                           "finish": fin}, first[i]))
    return recs


def run_awa(be, items, acc_per, rec):
    bm = [P.MiniBM25(it["passages"]) for it in items]
    prompts = [be.chat_text([{"role": "system", "content": P.AWA_SYSTEM}, {"role": "user", "content": it["question"]}])
               for it in items]
    first = list(prompts)
    traj = [[] for _ in items]
    n_search = [0] * len(items)
    retrieved = [[] for _ in items]
    final = [None] * len(items)
    live = list(range(len(items)))
    for turn in range(P.AWA_MAX_TURNS):
        if not live:
            break
        ok = [i for i in live if be.count(prompts[i]) + P.AWA_TURN_TOKENS <= MAX_LEN]
        for i in set(live) - set(ok):
            final[i] = ("".join(traj[i]), "length_window")
        outs = be.gen([prompts[i] for i in ok], P.AWA_TURN_TOKENS, stop=["</tool_call>"])
        nxt = []
        for i, o in zip(ok, outs):
            acc_per[i].add([o])
            text, fin = o[0][0], o[0][1]
            traj[i].append(text)
            prompts[i] += text
            if P._last_block(text, "answer") is not None or "<answer>" in text:
                final[i] = (text, fin)
                continue
            q = P.awa_tool_query(text) if fin == "stop" else None
            if q is None:
                final[i] = (text, fin if fin != "stop" else "no_answer_or_tool_call")
                continue
            n_search[i] += 1
            idx = bm[i].search(q[0], q[1])
            retrieved[i].append(idx)
            prompts[i] += P.awa_tool_result(items[i]["passages"], idx, n_search[i])
            nxt.append(i)
        live = nxt
    recs = []
    for i in range(len(items)):
        text, fin = final[i] if final[i] else ("".join(traj[i]), "max_turns")
        if not traj[i]:
            recs.append(rec(i, None, "skipped_length", [], {"n_searches": 0}, first[i]))
            continue
        a, s, cites = P.parse_awa(text)
        seen = sorted({j for r in retrieved[i] for j in r})
        recs.append(rec(i, a, s, traj[i], {"n_searches": n_search[i], "retrieved": retrieved[i], "citations": cites,
                                           "n_passages_seen": len(seen), "n_passages": len(items[i]["passages"]),
                                           "finish": fin}, first[i]))
    return recs


def run_sure(be, items, acc_per, rec):
    sysmsg = lambda t: be.chat_text([{"role": "system", "content": t}])
    n = len(items)
    c_prompts = [sysmsg(P.sure_candidate_prompt(it["passages"], it["question"])) for it in items]
    ok = [i for i in range(n) if be.count(c_prompts[i]) + 1024 <= MAX_LEN]
    outs = dict(zip(ok, be.gen([c_prompts[i] for i in ok], 64)))
    cands, raw = {}, {i: [] for i in range(n)}
    for i in ok:
        acc_per[i].add([outs[i]])
        raw[i].append(outs[i][0][0])
        cands[i] = P.sure_candidates(outs[i][0][0])
    two = [i for i in ok if len(cands[i]) >= 2]
    summ = {}
    jobs = [(i, k) for i in two for k in (0, 1)]
    sp = [sysmsg(P.sure_summary_prompt(items[i]["passages"], items[i]["question"], cands[i], k)) for i, k in jobs]
    for (i, k), o in zip(jobs, be.gen(sp, 512) if sp else []):
        acc_per[i].add([o])
        raw[i].append(o[0][0])
        summ[(i, k)] = o[0][0].split("[DONE]")[0].strip()
    vp = [sysmsg(P.sure_verif_prompt(items[i]["question"], cands[i][k], summ[(i, k)])) for i, k in jobs]
    verif = {}
    for (i, k), o in zip(jobs, be.gen(vp, 16) if vp else []):
        acc_per[i].add([o])
        raw[i].append(o[0][0])
        verif[(i, k)] = o[0][0]
    rj = [(i, order) for i in two for order in (0, 1)]
    rp = [sysmsg(P.sure_rank_prompt(items[i]["question"], summ[(i, 0)] if o == 0 else summ[(i, 1)],
                                    summ[(i, 1)] if o == 0 else summ[(i, 0)])) for i, o in rj]
    rank_raw = {}
    for (i, o), out in zip(rj, be.gen(rp, 16) if rp else []):
        acc_per[i].add([out])
        raw[i].append(out[0][0])
        rank_raw[(i, o)] = out[0][0]
    recs = []
    for i in range(n):
        if i not in cands:
            recs.append(rec(i, None, "skipped_length", [], prompt=c_prompts[i]))
            continue
        if i in two:
            rank = P.sure_rank(rank_raw[(i, 0)], rank_raw[(i, 1)])
            a, how = P.sure_select(cands[i][0], cands[i][1], verif[(i, 0)], verif[(i, 1)], rank)
        else:
            a, how = cands[i][0], "single"
        recs.append(rec(i, a, P.classify(a), raw[i], {"candidates": cands[i], "selection": how}, c_prompts[i]))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ctx")
    ap.add_argument("out")
    ap.add_argument("--model", required=True, help="a key of bl_prompts.MODELS, 'fake', or a name for --model-path")
    ap.add_argument("--model-path", help="local merged checkpoint (trained arms); --model then names it")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qids-file")
    ap.add_argument("--methods", default="")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--manifest")
    ap.add_argument("--split")
    ap.add_argument("--tag", default="", help="suffix for output names, e.g. harvest")
    a = ap.parse_args()
    global MAX_LEN
    if a.model in P.MODELS:
        MAX_LEN = P.MODELS[a.model].get("max_len", MAX_LEN)
    os.makedirs(a.out, exist_ok=True)
    rows, meta = load(a.ctx)
    ids = select(rows, meta, a.limit, a.qids_file, a.manifest, a.split)
    assert ids, "no eligible questions"
    items = items_for(rows, meta, ids)
    t0 = time.time()
    if a.model_path is None and not a.fake:
        assert a.model in P.MODELS, f"unknown model key {a.model}"
    be = FakeBackend() if a.fake else VLLMBackend(a.model, a.model_path)
    if a.model_path:
        be.key = a.model
    key = a.model if not a.fake else "fake"
    methods = a.methods.split(",") if a.methods else P.METHODS[a.model if a.model in P.METHODS else "qwen_instruct"]
    t_load = time.time() - t0
    key = key + a.tag
    path = os.path.join(a.out, f"outputs.private.{key}.jsonl")
    stats = {"model": key, "repo": be.repo, "rev": be.rev, "n_questions": len(ids), "n_items": len(items),
             "conditions": CONDS, "methods": {}, "load_seconds": round(t_load, 1), "deviations": P.DEVIATIONS,
             "sources": P.SOURCES, "qid_list_sha": h(",".join(ids)), "max_len": MAX_LEN,
             "split": a.split, "manifest": a.manifest}
    try:
        import vllm
        stats["vllm"] = vllm.__version__
    except Exception:
        pass
    with open(path, "x", encoding="utf-8") as f:
        for m in methods:
            t1 = time.time()
            recs = run_method(be, m, items)
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            st = {}
            for r in recs:
                st[r["state"]] = st.get(r["state"], 0) + 1
            stats["methods"][m] = {"seconds": round(time.time() - t1, 1), "states": st,
                                   "calls": sum(r["n_calls"] for r in recs),
                                   "prompt_tokens": sum(r["prompt_tokens"] for r in recs),
                                   "completion_tokens": sum(r["completion_tokens"] for r in recs)}
            print(m, json.dumps(stats["methods"][m]), flush=True)
    stats["seconds_total"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, f"run_meta.{key}.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print("done", key, stats["seconds_total"], "s", flush=True)


if __name__ == "__main__":
    main()
