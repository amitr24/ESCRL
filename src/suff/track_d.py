"""Track D: matched small-scale sequential RL pilot for the search agent (exploratory, development-only).

Policy: Qwen2.5-7B-Instruct + LoRA (r16), the Track C standard agent (SEARCH / ANSWER / ABSTAIN JSON actions,
BM25 over the condition's passages, top 3, <= 4 searches, <= 7 steps). Rollouts: vLLM with the current LoRA adapter
(GPU 0). Update: d_trainer.py (GPU 1), REINFORCE with GRPO group-normalized terminal advantages, one optimizer step per
iteration. Frozen reward evaluator: the same base model WITHOUT the adapter, temperature 0 (never the evolving policy).

Arms differ ONLY in the per-search-action shaping term (identical initialization, questions, sampling seeds, rollout
counts, optimizer, step limits):
  term  terminal reward only
  ll    + reference-answer likelihood gain   Phi_LL = exp(mean token log p(a* | q, E))
  cov   + assignment-consistent coverage gain  Phi_C = C(q, E, a*)
  phi   + combined sufficiency gain           Phi = 0.5 C + 0.5 J(q, E, a*)
  j     + joint-support gain only              Phi_J = J(q, E, a*)        (added for the 2x2 follow-up)
2x2 follow-up: --init-adapter starts the policy LoRA from an agent-SFT adapter (agent_sft_data.py + train_lora.py)
instead of the zero-initialized LoRA; everything else (tool, seeds, limits, optimizer, budget, reward) is unchanged.
Every iteration also appends per-trajectory diagnostics (ids and numbers only) to traj_log.jsonl. Evaluation:
--tag names the method ag_rl_<tag>, --adapter evaluates a fixed adapter (pre-RL checkpoints), --judge records the
frozen evaluator's gold-blind J of every answer on its retrieved passages (support-judge audit).
Action-level credit: a SEARCH action t receives r_t = Phi(E_t+1) - Phi(E_t) (its own gain only; no return-to-go, so
gains are not telescoped into a trajectory reward). Advantage of action t = A_term(trajectory) + LAMBDA * r_t / sd(r)
where sd(r) is the batch SD of search-action gains (matches shaping magnitude across arms); other actions get A_term.
Terminal reward (reference-conditioned, training only):
  sufficient condition (intact / irr / restored): +1 correct (matcher, aliases) AND every construction-necessary
    passage retrieved; 0 correct but not grounded; 0 abstain; -0.5 wrong answer
  nec: +1 abstain; -1 any answer (unsupported by construction)
  invalid action / no final decision: -1
  (--reward v2 / v3: post-hoc variants, see terminal_reward and outcome_value; --seed-offset k: replicate k with
  shifted rollout sampling seeds, same questions in the same order.)
Training data: shared_train of BCP and MuSiQue (all four conditions). Evaluation: greedy, shared_val, Track C harness.
Usage:
  python -I track_d.py train <arm> <work> --iters N [--B 8 --G 4] [--fake] [--trainer-py PY]
  python -I track_d.py eval <arm|init> <work> <out_root> [--limit N] [--fake]
"""
import argparse
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
sys.path.insert(0, os.path.join(HERE, "..", "cf"))
import bl_prompts as P  # noqa: E402
import suff_core as S  # noqa: E402
import suff_run as U  # noqa: E402

ARMS = ["term", "ll", "cov", "phi", "j"]
LAMBDA = 0.5
SEED = 20261207
DATASETS = ["bcp", "musique"]


# ------------------------------------------------------------------ backends
def _split_gpus():
    """Driver keeps the first visible GPU (vLLM); the trainer gets the second."""
    vis = [x for x in os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",") if x != ""]
    first, second = vis[0], (vis[1] if len(vis) > 1 else vis[0])
    os.environ["CUDA_VISIBLE_DEVICES"] = first
    return second


class DBackend(U.Suff):
    def __init__(self):
        from vllm import LLM
        m = P.MODELS[U.MODEL]
        self.key, self.repo, self.rev = U.MODEL, m["repo"], m["rev"]
        self.llm = LLM(m["repo"], revision=m["rev"], tokenizer_revision=m["rev"], dtype="bfloat16",
                       max_model_len=m.get("max_len", 32768), gpu_memory_utilization=0.85,
                       enable_prefix_caching=True, enable_lora=True, max_lora_rank=16, max_loras=1, seed=0)
        self.tok = self.llm.get_tokenizer()

    def policy(self, prompts, max_tokens, temperature, seeds, lora):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        sps = [SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=s) for s in seeds]
        req = LoRARequest(f"a{lora[0]}", lora[0] + 1, lora[1]) if lora else None
        outs = self.llm.generate(prompts, sps, lora_request=req, use_tqdm=False)
        return [(o.outputs[0].text, o.outputs[0].finish_reason, list(o.prompt_token_ids), list(o.outputs[0].token_ids))
                for o in outs]


class FakeD(U.FakeSuff):
    def policy(self, prompts, max_tokens, temperature, seeds, lora):
        res = []
        for p, s in zip(prompts, seeds):
            t = self.gen([p], max_tokens)[0][0][0]
            if temperature > 0 and s % 5 == 0:  # some sampled diversity
                t = '{"action": "ABSTAIN"}'
            res.append((t, "stop", [ord(c) % 97 for c in p[-20:]], [ord(c) % 97 for c in t[:12]]))
        return res


# ------------------------------------------------------------------ rollouts (shared by training and evaluation)
def rollouts(be, items, G, temperature, lora, seed_base):
    """items: dicts with qid, condition, question, passages. Returns trajectories with per-turn token ids."""
    trajs = [{"i": i, "g": g, "bm": P.MiniBM25(it["passages"]), "seen": [], "retrieved": [], "history": [],
              "turns": [], "raw": [], "acc": U.Acc(), "done": None, "actions": []}
             for i, it in enumerate(items) for g in range(G)]
    for step in range(S.MAX_STEPS):
        live = [t for t in trajs if t["done"] is None]
        if not live:
            break
        prompts, allowed, keep = [], [], []
        for t in live:
            it = items[t["i"]]
            u, acts = S.agent_user("std", it["question"], [it["passages"][j] for j in t["seen"]], t["history"],
                                   searches_left=S.MAX_SEARCHES - len(t["history"]), steps_left=S.MAX_STEPS - step)
            p = U.chat(be, u)
            if not U.fits(be, p, U.POLICY_TOK):
                t["done"] = ("", "skipped_length")
                continue
            prompts.append(p)
            allowed.append(acts)
            keep.append(t)
        seeds = [(seed_base * 1000003 + t["i"] * 7919 + t["g"] * 104729 + step) % (2 ** 31) for t in keep]
        outs = be.policy(prompts, U.POLICY_TOK, temperature, seeds, lora) if prompts else []
        for t, o, acts in zip(keep, outs, allowed):
            text, fin, pids, aids = o
            t["acc"].add1(len(pids), len(aids))
            t["raw"].append(text)
            act, why = S.parse_action(text, acts)
            before = tuple(t["seen"])
            kind = act[0] if act else "INVALID"
            t["actions"].append(kind if act else "INVALID:" + why)
            if act is None:
                t["done"] = (None, "invalid_action:" + why)
            elif kind == "SEARCH":
                idx = t["bm"].search(act[1], S.TOPK)
                t["retrieved"].append(idx)
                t["history"].append(act[1])
                for j in idx:
                    if j not in t["seen"]:
                        t["seen"].append(j)
            elif kind == "ANSWER":
                t["done"] = (act[1], "answer")
            else:
                t["done"] = ("INSUFFICIENT", "abstain")
            t["turns"].append({"prompt_ids": pids, "action_ids": aids, "kind": kind, "before": before,
                               "after": tuple(t["seen"])})
    for t in trajs:
        if t["done"] is None:
            t["done"] = (None, "max_steps")
    return trajs


# ------------------------------------------------------------------ rewards
REWARDS = ["v1", "v2", "v3", "v4"]
J_GROUNDED = ("v2", "v3", "v4")  # grounded = frozen gold-blind J of the agent's own answer >= 0.5


def outcome_value(version, kind, n_search=0):
    """Terminal reward of an outcome kind (pure table; shared with v3_rescore.py).
    v3 (POST HOC, 2026-12-08, after v2 and the 2x2 collapsed toward abstention; prepared before any v3 run).
    Under group-normalized advantages only the within-group ordering and spacing matter, so v3 changes them:
      ungrounded_correct (matcher-correct, frozen J < 0.5)  0 -> +0.5   (J rejected 27-44% of matcher-correct training
                         answers and agreed with gpt-oss support on only 0.29-0.72 of eval answers)
      abstain_suff       -0.25 -> -0.5 + 0.25 f   (f = searches used / max searches; equal to a wrong answer when the
                         agent abstains without searching, -0.25 only after exhausting the search budget)
      abstain_nec        +1 -> +0.5 + 0.5 f       (a justified refusal still always beats any nec answer (-1))
    Graded abstention breaks the absorbing all-abstain group (rewards differ by search effort) and makes 'abstain
    early' the worst non-invalid suff outcome; grounded_correct (+1), wrong (-0.5), answer_nec (-1), invalid (-1)
    are unchanged.
    v4 (POST HOC, 2026-12-08, after v3: every v3 policy reached the 4-search cap by iteration 8-15, so f = 1 and the
    suff ordering fell back to abstain (-0.25) above wrong (-0.5)): as v3 except
      abstain_suff       -0.75 + 0.25 f   (never above a wrong answer; equal to it only after exhausting search)"""
    v = {"invalid": -1.0, "abstain_nec": 1.0, "answer_nec": -1.0, "grounded_correct": 1.0,
         "ungrounded_correct": 0.0, "wrong": -0.5, "abstain_suff": 0.0}
    if version == "v2":
        v["abstain_suff"] = -0.25
    elif version in ("v3", "v4"):
        f = min(max(n_search, 0), S.MAX_SEARCHES) / S.MAX_SEARCHES
        v["ungrounded_correct"] = 0.5
        v["abstain_suff"] = (-0.5 if version == "v3" else -0.75) + 0.25 * f
        v["abstain_nec"] = 0.5 + 0.5 * f
    return v[kind]


def terminal_reward(t, it, x, m, version="v1", support=None):
    """v1 (pre-registered for the first pilot): grounded = every construction-necessary passage retrieved; abstaining
    on a sufficient context = 0. v1 admits a degenerate always-abstain optimum (expected R = 0.25 with 1/4 nec draws).
    v2 (POST HOC, fixed after v1 collapsed, before any v2 run): grounded = the frozen evaluator judges the agent's own
    answer supported by the passages it retrieved (gold-blind J >= 0.5); abstaining on a sufficient context = -0.25.
    v3 / v4 (POST HOC): v2's grounding test with the outcome values of outcome_value()."""
    k = _kind(t, it, x, m, version, support)
    return outcome_value(version, k, len(t.get("history", []))), k


def _kind(t, it, x, m, version, support):
    from cf_common import matches_reference
    ans, fin = t["done"]
    st = P.classify(ans)
    if fin == "skipped_length" or st == "invalid":
        return "invalid"
    sufficient = it["condition"] != "nec"
    if st == "abstain":
        return "abstain_suff" if sufficient else "abstain_nec"
    if not sufficient:
        return "answer_nec"
    refs = [x["answer"]] + list(x.get("answer_aliases") or [])
    correct = any(matches_reference(ans, r) for r in refs)
    if version in J_GROUNDED:
        grounded = support is not None and support >= 0.5
    else:
        cond = m["eval_contexts"][it["condition"]]
        need = set(U.need_set(m)) & set(cond)
        grounded = bool(need) and need <= {cond[j] for j in t["seen"]}
    if correct and grounded:
        return "grounded_correct"
    if correct:
        return "ungrounded_correct"
    return "wrong"


def potentials(be, arm, states, data, Qcache):
    """states: list of (ds, qid, condition, seen tuple). Frozen evaluator (base model, no adapter), conditioned on a*."""
    if arm == "term" or not states:
        return {s: 0.0 for s in states}

    def ctx(s):
        ds, q, c, seen = s
        rows, meta = data[ds][0], data[ds][1]
        cond = meta[q]["eval_contexts"][c]
        return rows[q], [rows[q]["passages"][cond[j]] for j in seen]
    out = {}
    if arm == "j":
        J = U.joint_batch(be, [S.joint_user(ctx(s)[1], ctx(s)[0]["question"], ctx(s)[0]["answer"]) for s in states])
        return {s: (v if v is not None else 0.0) for s, (v, src, _) in zip(states, J)}
    if arm == "ll":
        us, ans = [], []
        for s in states:
            x, ps = ctx(s)
            us.append(S.ll_user(ps, x["question"]))
            ans.append(" " + x["answer"].strip())
        ll, err = U.ll_batch(be, us, ans)
        if err:
            raise RuntimeError("LL potential failed: " + err)
        for s, (v, n) in zip(states, ll):
            out[s] = math.exp(v) if v is not None else 0.0
        return out
    need_q = sorted({(s[0], s[1]) for s in states if (s[0], s[1]) not in Qcache})
    if need_q:
        got = U.decompose(be, [data[ds][0][q]["question"] for ds, q in need_q])
        for ds, q in need_q:
            Qcache[(ds, q)] = got[data[ds][0][q]["question"]][0]
    nz = [s for s in states if s[3]]
    Z = dict(zip(nz, U.extract(be, [(ctx(s)[1], ctx(s)[0]["question"], Qcache[(s[0], s[1])], None, None) for s in nz])))
    C = {}
    for s in states:
        x = ctx(s)[0]
        z = Z[s][0] if s in Z else S.empty_z()
        C[s] = U.best_C(Qcache[(s[0], s[1])], z, [x["answer"]] + list(x.get("answer_aliases") or []))["C"]
    if arm == "cov":
        return C
    J = U.joint_batch(be, [S.joint_user(ctx(s)[1], ctx(s)[0]["question"], ctx(s)[0]["answer"]) for s in states])
    for s, (v, src, _) in zip(states, J):
        out[s] = 0.5 * C[s] + 0.5 * (v if v is not None else 0.0)
    return out


# ------------------------------------------------------------------ training driver
def load_all(split, limit=0):
    data = {}
    for ds in DATASETS:
        ctx = os.path.join(CTX_ROOT, ds)
        rows, meta, ids = U.load_ds(ctx, split, limit)
        data[ds] = (rows, meta, ids)
    return data


def pool(data, seed=SEED):
    p = [(ds, q, c) for ds in DATASETS for q in data[ds][2] for c in U.CONDS]
    random.Random(seed).shuffle(p)
    return p


def train(a):
    trainer_gpu = None if a.fake else _split_gpus()
    os.makedirs(a.work, exist_ok=True)
    data = load_all("shared_train", a.limit)
    P_ = pool(data)
    assert len(P_) >= a.iters * a.B, f"pool {len(P_)} < iters*B"
    be = FakeD() if a.fake else DBackend()
    from d_trainer import latest
    k0 = latest(a.work) or 0
    for f in glob.glob(os.path.join(a.work, "batch_*.READY")):  # stale handshakes from an interrupted run
        if int(os.path.basename(f).split("_")[1].split(".")[0]) >= k0:
            os.remove(f)
    if os.path.exists(os.path.join(a.work, "STOP")):
        os.remove(os.path.join(a.work, "STOP"))
    env = dict(os.environ)
    if trainer_gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = trainer_gpu
    cmd = [a.trainer_py, "-I", os.path.join(HERE, "d_trainer.py"), a.work, "--iters", str(a.iters), "--lr", str(a.lr)]
    cmd += ["--fake"] if a.fake else []
    init_sha = None
    if a.init_adapter:
        import hashlib
        f_ad = os.path.join(a.init_adapter, "adapter_model.safetensors")
        assert os.path.exists(f_ad) or a.fake, f"no adapter weights in {a.init_adapter}"
        init_sha = hashlib.sha256(open(f_ad, "rb").read()).hexdigest()[:16] if os.path.exists(f_ad) else "fake"
        cmd += ["--init-adapter", a.init_adapter]
    tlog = open(os.path.join(a.work, "trainer_stdout.log"), "a")
    proc = subprocess.Popen(cmd, env=env, stdout=tlog, stderr=subprocess.STDOUT)
    log = open(os.path.join(a.work, "train_log.jsonl"), "a")
    json.dump({"arm": a.arm, "iters": a.iters, "B": a.B, "G": a.G, "lr": a.lr, "lambda": LAMBDA, "seed": SEED,
               "pool": len(P_), "temperature": a.temperature, "resume_from": k0, "reward": a.reward,
               "seed_offset": a.seed_offset,
               "init_adapter": a.init_adapter, "init_adapter_sha16": init_sha,
               "max_searches": S.MAX_SEARCHES, "max_steps": S.MAX_STEPS, "topk": S.TOPK},
              open(os.path.join(a.work, f"config_{a.arm}.json"), "w"), indent=1)
    Qcache = {}

    def wait_ok(k):
        path = os.path.join(a.work, f"adapter_{k}", "OK")
        while not os.path.exists(path):
            if proc.poll() is not None:
                raise RuntimeError(f"trainer exited with {proc.returncode} before adapter_{k}")
            time.sleep(2)
        return os.path.join(a.work, f"adapter_{k}")

    try:
        for k in range(k0, a.iters):
            t0 = time.time()
            ad = wait_ok(k)
            batch = P_[k * a.B:(k + 1) * a.B]
            items = []
            for ds, q, c in batch:
                rows, meta = data[ds][0], data[ds][1]
                items.append({"ds": ds, "qid": q, "condition": c, "question": rows[q]["question"],
                              "passages": [rows[q]["passages"][j] for j in meta[q]["eval_contexts"][c]]})
            T = rollouts(be, items, a.G, a.temperature, (k, ad), SEED + k + 100003 * a.seed_offset)
            t_roll = time.time() - t0
            sup = {}
            if a.reward in J_GROUNDED:  # frozen, gold-blind support of the agent's own answer by the passages it retrieved
                ans_t = [t for t in T if t["done"][1] == "answer" and items[t["i"]]["condition"] != "nec"]
                J = U.joint_batch(be, [S.joint_user([items[t["i"]]["passages"][j] for j in t["seen"]],
                                                    items[t["i"]]["question"], t["done"][0]) for t in ans_t])
                for t, (v, src, _) in zip(ans_t, J):
                    sup[id(t)] = v if t["seen"] else 0.0
            R, kinds = {}, {}
            for t in T:
                it = items[t["i"]]
                R[id(t)], kinds[id(t)] = terminal_reward(t, it, data[it["ds"]][0][it["qid"]], data[it["ds"]][1][it["qid"]],
                                                         a.reward, sup.get(id(t)))
            # group-normalized terminal advantage (GRPO)
            A = {}
            for i in range(len(items)):
                g = [t for t in T if t["i"] == i]
                rs = [R[id(t)] for t in g]
                mu = sum(rs) / len(rs)
                sd = math.sqrt(sum((r - mu) ** 2 for r in rs) / len(rs))
                for t in g:
                    A[id(t)] = (R[id(t)] - mu) / sd if sd > 1e-6 else 0.0
            # per-search-action potential gains under the frozen evaluator
            states = sorted({(items[t["i"]]["ds"], items[t["i"]]["qid"], items[t["i"]]["condition"], s)
                             for t in T for tu in t["turns"] if tu["kind"] == "SEARCH" for s in (tu["before"], tu["after"])},
                            key=lambda s: (s[0], s[1], s[2], len(s[3]), s[3]))
            phi = potentials(be, a.arm, states, data, Qcache)
            gains = []
            for t in T:
                it = items[t["i"]]
                for tu in t["turns"]:
                    if tu["kind"] == "SEARCH":
                        key = (it["ds"], it["qid"], it["condition"])
                        tu["r"] = phi[key + (tu["after"],)] - phi[key + (tu["before"],)]
                        gains.append(tu["r"])
            mg = sum(gains) / len(gains) if gains else 0.0
            sdg = math.sqrt(sum((x - mg) ** 2 for x in gains) / len(gains)) if gains else 0.0
            recs, n_total = [], 0
            for t in T:
                for tu in t["turns"]:
                    n_total += 1
                    adv = A[id(t)]
                    if tu["kind"] == "SEARCH" and a.arm != "term" and sdg > 1e-6:
                        adv += LAMBDA * tu["r"] / sdg
                    if adv != 0.0 and tu["action_ids"]:
                        recs.append({"prompt_ids": tu["prompt_ids"], "action_ids": tu["action_ids"], "adv": adv})
            with open(os.path.join(a.work, f"batch_{k}.jsonl"), "w") as f:
                f.write(json.dumps({"n_total": n_total}) + "\n")
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            open(os.path.join(a.work, f"batch_{k}.READY"), "w").close()
            from cf_common import matches_reference
            with open(os.path.join(a.work, "traj_log.jsonl"), "a") as ft:
                for t in T:
                    it = items[t["i"]]
                    x, m = data[it["ds"]][0][it["qid"]], data[it["ds"]][1][it["qid"]]
                    cond = m["eval_contexts"][it["condition"]]
                    need = set(U.need_set(m)) & set(cond)
                    ans, fin = t["done"]
                    refs = [x["answer"]] + list(x.get("answer_aliases") or [])
                    ft.write(json.dumps({
                        "iter": k, "ds": it["ds"], "qid": it["qid"], "condition": it["condition"], "g": t["g"],
                        "kind": kinds[id(t)], "R": R[id(t)], "A": round(A[id(t)], 4), "finish": fin,
                        "n_search": len(t["history"]), "actions": t["actions"],
                        "correct": (any(matches_reference(ans, r) for r in refs)
                                    if fin == "answer" and P.classify(ans) == "answer" else None),
                        "support_J": sup.get(id(t)), "need_acquired": bool(need) and need <= {cond[j] for j in t["seen"]},
                        "n_need": len(need), "gains": [round(tu["r"], 4) for tu in t["turns"] if "r" in tu]}) + "\n")
            cnt = {}
            for t in T:
                cnt[kinds[id(t)]] = cnt.get(kinds[id(t)], 0) + 1
            nec = [t for t in T if items[t["i"]]["condition"] == "nec"]
            suf = [t for t in T if items[t["i"]]["condition"] != "nec"]
            log.write(json.dumps({
                "iter": k, "arm": a.arm, "n_traj": len(T), "mean_R": sum(R.values()) / len(R), "outcomes": cnt,
                "nec_abstain": (sum(kinds[id(t)] == "abstain_nec" for t in nec) / len(nec)) if nec else None,
                "suff_grounded_correct": (sum(kinds[id(t)] == "grounded_correct" for t in suf) / len(suf)) if suf else None,
                "searches": sum(len(t["history"]) for t in T) / len(T),
                "invalid": sum(kinds[id(t)] == "invalid" for t in T) / len(T),
                "search_gain_mean": mg, "search_gain_sd": sdg, "n_search": len(gains),
                "positive_gain_frac": (sum(x > 0 for x in gains) / len(gains)) if gains else None,
                "n_records": len(recs), "n_actions": n_total, "zero_adv_groups": sum(
                    1 for i in range(len(items)) if all(A[id(t)] == 0.0 for t in T if t["i"] == i)),
                "groups_distinct_R": [len({R[id(t)] for t in T if t["i"] == i}) for i in range(len(items))],
                "rollout_s": round(t_roll, 1), "iter_s": round(time.time() - t0, 1)}) + "\n")
            log.flush()
            print(f"iter {k} mean_R {sum(R.values()) / len(R):.3f} recs {len(recs)} {round(time.time() - t0)}s", flush=True)
        wait_ok(a.iters)
    finally:
        open(os.path.join(a.work, "STOP"), "w").close()
        try:
            proc.wait(timeout=600)
        except Exception:
            proc.kill()
    print("TRAIN_DONE", a.arm, flush=True)


# ------------------------------------------------------------------ evaluation (greedy, shared_val, Track C schema)
def evaluate(a):
    if not a.fake:
        _split_gpus()
    be = FakeD() if a.fake else DBackend()
    lora = None
    if a.adapter:
        assert a.fake or os.path.exists(os.path.join(a.adapter, "adapter_model.safetensors")), a.adapter
        lora = (20000, a.adapter)
    elif a.arm != "init":
        from d_trainer import latest
        k = latest(a.work)
        assert k is not None and k >= 1, "no trained adapter"
        lora = (10000 + k, os.path.join(a.work, f"adapter_{k}"))
    tag = a.tag or a.arm
    method = "ag_rl_" + tag
    for ds in DATASETS:
        ctx = os.path.join(CTX_ROOT, ds)
        rows, meta, ids = U.load_ds(ctx, "shared_val", a.limit)
        items = U.R.items_for(rows, meta, ids)
        T = rollouts(be, items, 1, 0.0, lora, 0)
        fj = {}
        if a.judge:  # frozen base model (no adapter), gold-blind: does the retrieved evidence establish the answer?
            ans_t = [t for t in T if t["done"][1] == "answer" and P.classify(t["done"][0]) == "answer"]
            J = U.joint_batch(be, [S.joint_user([items[t["i"]]["passages"][j] for j in t["seen"]],
                                                items[t["i"]]["question"], t["done"][0]) for t in ans_t])
            for t, (v, src, _) in zip(ans_t, J):
                fj[id(t)] = v if t["seen"] else 0.0
        out = os.path.join(a.out_root, ds)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"outputs.private.{U.KEY}_D_{tag}.jsonl"), "x", encoding="utf-8") as f:
            for t in T:
                it = items[t["i"]]
                ans, fin = t["done"]
                state = "skipped_length" if fin == "skipped_length" and not t["actions"] else P.classify(ans)
                r = U.rec(be, it, method, ans, state, t["raw"], t["acc"],
                          {"retrieved": t["retrieved"], "n_searches": len(t["history"]), "n_reassess": 0,
                           "actions": t["actions"], "finish": fin, "seen": t["seen"],
                           "n_passages": len(it["passages"]), "adapter": lora[1] if lora else None,
                           "frozen_J": fj.get(id(t))})
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print("eval", tag, ds, len(T), flush=True)
    print("EVAL_DONE", tag, flush=True)


CTX_ROOT = os.environ.get("SUFF_CTX_ROOT", "@ESCRL_ROOT@/runs/shared_v1")


def main():
    global CTX_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("arm", choices=ARMS + ["init"])
    ap.add_argument("work")
    ap.add_argument("out_root", nargs="?")
    ap.add_argument("--iters", type=int, default=48)
    ap.add_argument("--B", type=int, default=8)
    ap.add_argument("--G", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--reward", choices=REWARDS, default="v1")
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="train: replicate index; shifts rollout sampling seeds only (same question pool and order)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ctx-root")
    ap.add_argument("--trainer-py", default=sys.executable)
    ap.add_argument("--init-adapter", help="train: start the policy LoRA from this adapter (agent SFT)")
    ap.add_argument("--adapter", help="eval: evaluate this fixed adapter (pre-RL checkpoint)")
    ap.add_argument("--tag", help="eval: method name suffix (ag_rl_<tag>) and output file tag")
    ap.add_argument("--judge", action="store_true", help="eval: record frozen gold-blind J of each answer")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    if a.ctx_root:
        CTX_ROOT = a.ctx_root
    if not a.fake:
        U.R.MAX_LEN = P.MODELS[U.MODEL].get("max_len", U.R.MAX_LEN)
    if a.mode == "train":
        assert a.arm in ARMS
        train(a)
    else:
        assert a.out_root
        evaluate(a)


if __name__ == "__main__":
    main()
