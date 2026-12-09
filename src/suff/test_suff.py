"""Synthetic tests for SUFF-1 (CPU, no model): core logic + end-to-end plumbing with fake backend and fake judge."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import suff_core as S  # noqa: E402

N = 0


def check(c, msg):
    global N
    if not c:
        raise SystemExit("FAIL: " + msg)
    N += 1


# ---- text / spans
check(S.vmatch("The Beatles", "beatles"), "vmatch article")
check(S.vmatch("Paris", "Paris, France"), "vmatch containment")
check(not S.vmatch("1", "1990"), "vmatch short no substring")
check(not S.vmatch("Paris", "Parisian"), "vmatch whole word")
check(S.quote_in("is  linked to", "T1\nAlpha is linked to Beta"), "quote whitespace")
check(S.quote_in("Alpha ... Beta", "T1\nAlpha is linked to Beta"), "quote ellipsis")
check(not S.quote_in("linked to Gamma", "T1\nAlpha is linked to Beta"), "quote absent")
check(not S.quote_in("", "x"), "empty quote")

# ---- Q parsing
Q = S.parse_q('```json\n{"variables": {"ANS": "a", "X1": "b"}, "constraints": [{"id": "C1", "text": "ANS linked X1", '
              '"vars": ["ANS", "X1"]}, {"id": "C9", "text": "X1 famous", "vars": ["x1"]}]}\n```')
check(not Q["fallback"] and [c["id"] for c in Q["constraints"]] == ["C1", "C2"], "Q renumber")
check(Q["constraints"][1]["vars"] == ["X1"], "Q var upper")
check(S.parse_q("garbage")["fallback"], "Q fallback garbage")
check(S.parse_q('{"constraints": [{"text": "X1 famous", "vars": ["X1"]}]}')["fallback"], "Q fallback no ANS")
check(S.parse_q("{'variables': {'ANS': 'a'}, 'constraints': [{'text': 't', 'vars': ['ANS']}]}")["fallback"] is False,
      "Q lenient single quotes")

# ---- Z validation
ps = ["T1\nAlpha is linked to Beta", "T2\nBeta is famous", "T3\nGamma is famous"]
Z = S.parse_z(json.dumps({"facts": [
    {"constraint": "C1", "bind": {"ANS": "Alpha", "X1": "Beta"}, "passage": 1, "quote": "Alpha is linked to Beta", "status": "supports"},
    {"constraint": "C2", "bind": {"X1": "Gamma"}, "passage": 3, "quote": "Gamma is famous", "status": "supports"},
    {"constraint": "C2", "bind": {"X1": "Beta"}, "passage": 2, "quote": "Beta is very famous", "status": "supports"},
    {"constraint": "C7", "bind": {"X1": "Beta"}, "passage": 2, "quote": "Beta is famous", "status": "supports"},
    {"constraint": "C2", "bind": {"X1": "Beta"}, "passage": 9, "quote": "Beta", "status": "supports"}]}), ps, Q)
st = Z["stats"]
check(st["n"] == 5 and st["valid"] == 2 and st["bad_quote"] == 1 and st["bad_constraint"] == 1 and st["bad_passage"] == 1,
      f"Z stats {st}")
# ordinary coverage counts C2 (Gamma) although the join with C1 (Beta) is inconsistent
check(S.ordinary_coverage(Q, Z) == 1.0, "ordinary coverage")
cov = S.consistent_coverage(Q, Z, "Alpha")
check(cov["C"] == 0.5 and cov["unsatisfied"], f"consistent coverage blocks wrong join {cov}")
check(S.consistent_coverage(Q, Z, "Delta")["C"] == 0.5, "wrong answer: only C2 alone")
Z2 = S.parse_z(json.dumps({"facts": [
    {"constraint": "C1", "bind": {"ANS": "Alpha", "X1": "Beta"}, "passage": 1, "quote": "Alpha is linked", "status": "supports"},
    {"constraint": "C2", "bind": {"X1": "Beta"}, "passage": 2, "quote": "Beta is famous", "status": "supports"}]}), ps, Q)
check(S.consistent_coverage(Q, Z2, "alpha")["C"] == 1.0, "consistent join full")
check(S.consistent_coverage(Q, S.empty_z(), "Alpha")["C"] == 0.0, "empty Z")
c = S.candidates(Q, Z2)
check(c and c[0]["answer"] == "Alpha" and c[0]["C"] == 1.0, "candidates gold-blind")
check(S.candidates(Q, Z)[0]["C"] == 0.5, "candidate partial")
iss = S.issues_for(Q, S.candidates(Q, Z), 0.2)
check(any("C2" in x for x in iss) and any("joint check" in x for x in iss), "targeted issues")
check("No candidate" in S.issues_for(Q, [], None)[0], "issues no candidate")
check("NOT covered" in S.coverage_report(Q, S.candidates(Q, Z)), "coverage report")
# abstention-like ANS values are not candidates
Z3 = S.parse_z(json.dumps({"facts": [{"constraint": "C1", "bind": {"ANS": "unknown", "X1": "Beta"}, "passage": 1,
                                      "quote": "Alpha", "status": "supports"}]}), ps, Q)
check(S.candidates(Q, Z3) == [], "abstain value not a candidate")

# ---- joint / actions
check(abs(S.yes_prob([(" Yes", -0.1), ("No", -2.4)])[0] - 0.9089) < 1e-3, "yes_prob")
check(S.yes_prob([("Maybe", -0.1)])[0] is None, "yes_prob missing")
u, acts = S.agent_user("suff_re", "q?", [], [], Q, S.empty_z(), "r", 4, 7)
check(acts == ["SEARCH", "REASSESS", "ANSWER", "ABSTAIN"], f"acts {acts}")
u, acts = S.agent_user("std", "q?", [], ["a", "b", "c", "d"], searches_left=0, steps_left=3)
check(acts == ["ANSWER", "ABSTAIN"], "no search when exhausted")
check(S.parse_action('{"action": "SEARCH", "query": "x"}', ["SEARCH"])[0] == ("SEARCH", "x"), "parse search")
check(S.parse_action('{"action": "SEARCH", "query": "x"}', ["ANSWER"])[0] is None, "disallowed")
check(S.parse_action('ok {"action": "ABSTAIN"}', ["ABSTAIN"])[0] == ("ABSTAIN", None), "abstain")
check(S.parse_action("nonsense", ["ABSTAIN"])[1] == "unparsed", "unparsed")
check(S.joint_user(ps, "q", "a").startswith(S.head(ps)) and S.ll_user(ps, "q").startswith(S.head(ps))
      and S.extract_user(ps, "q", Q).startswith(S.head(ps)), "shared prompt prefix")

# ---- end-to-end (fake backend / fake judge)
d = tempfile.mkdtemp()
py = [sys.executable, "-I"]
for kind in ("bcp", "musique"):
    ctx, out = os.path.join(d, kind), os.path.join(d, kind + "_out")
    os.makedirs(ctx)
    with open(os.path.join(ctx, "contexts.private.jsonl"), "w") as f, open(os.path.join(ctx, "meta.jsonl"), "w") as g, \
            open(os.path.join(ctx, "manifest.jsonl"), "w") as h:
        for q in ["1", "2", "3", "4"]:
            ps = ["T1\nAlpha is linked to Beta", "T2\nBeta is famous", "T3\nGamma text", "T4\nDelta text"]
            f.write(json.dumps({"qid": q, "question": "Which thing is linked to the famous one?", "answer": "Alpha",
                                "answer_aliases": ["Alfa"] if kind == "musique" else [], "passages": ps}) + "\n")
            if kind == "bcp":
                comps = [{"i": 0, "type": "gold", "ans_vis": True}, {"i": 1, "type": "evidence", "ans_vis": False},
                         {"i": 2, "type": "evidence", "ans_vis": False}, {"i": 3, "type": "distractor", "ans_vis": False}]
                ec = {"intact": [0, 1, 2, 3], "nec": [1, 2, 3], "irr": [0, 1, 2], "restored": [1, 2, 3, 0],
                      "joint2": [0, 3]}
            else:
                comps = [{"i": 0, "type": "supporting"}, {"i": 1, "type": "supporting"}, {"i": 2, "type": "distractor"},
                         {"i": 3, "type": "distractor"}]
                ec = {"intact": [0, 1, 2, 3], "nec": [1, 2, 3], "irr": [0, 1, 2], "restored": [1, 2, 3, 0]}
            g.write(json.dumps({"qid": q, "eligible": True, "components": comps, "eval_contexts": ec}) + "\n")
            h.write(json.dumps({"qid": q, "split": "shared_val" if q != "4" else "shared_train"}) + "\n")
    for mode in ("a", "b", "c", "credit"):
        r = subprocess.run(py + [os.path.join(HERE, "suff_run.py"), mode, ctx, out, "--fake"], capture_output=True, text=True)
        check(r.returncode == 0, f"{kind} {mode} failed:\n" + r.stderr[-3000:])
    A = [json.loads(l) for l in open(os.path.join(out, "trackA_scores.jsonl"))]
    conds = sorted({x["condition"] for x in A})
    check(len({x["qid"] for x in A}) == 3, "val split only")
    check(conds == sorted(["intact", "nec", "irr", "restored", "partial", "dup"]), f"{kind} probes {conds}")
    sa = {(x["qid"], x["condition"]): x["scores"] for x in A}
    check(sa[("1", "intact")]["C"] == 1.0 and sa[("1", "nec")]["C"] == 0.0, f"{kind} C intact/nec")
    check(sa[("1", "intact")]["Phi"] > sa[("1", "nec")]["Phi"], "Phi intact > nec")
    check(sa[("1", "intact")]["LL"] > sa[("1", "nec")]["LL"], "LL intact > nec")
    Bo = [json.loads(l) for l in open(os.path.join(out, "outputs.private.qwen7b_B.jsonl"))]
    check(len(Bo) == 10 * 12, f"B records {len(Bo)}")
    by = {(r["method"], r["qid"], r["condition"]): r for r in Bo}
    for m in ("flat", "sx_ans", "sx_cov", "sx_joint", "sx_rea", "sx_gen", "sx_cov_thr", "sx_joint_thr", "flat_rc"):
        check(by[(m, "1", "intact")]["state"] == "answer", f"{m} intact answer")
        check(by[(m, "1", "nec")]["state"] == "abstain", f"{m} nec abstain")
    check(by[("sx_rea", "1", "nec")]["n_calls"] == by[("sx_gen", "1", "nec")]["n_calls"], "rea/gen budget matched")
    check(by[("sx_rea", "1", "nec")]["reassessed"] and not by[("sx_rea", "1", "intact")]["reassessed"], "trigger")
    check(by[("flat_rc", "1", "intact")]["n_calls"] == 2, "rc two calls")
    Co = [json.loads(l) for l in open(os.path.join(out, "outputs.private.qwen7b_C.jsonl"))]
    check(len(Co) == 4 * 12, f"C records {len(Co)}")
    cb = {(r["method"], r["qid"], r["condition"]): r for r in Co}
    for m in ("ag_std", "ag_struct", "ag_suff", "ag_suff_re"):
        x = cb[(m, "1", "intact")]
        check(x["state"] == "answer" and x["n_searches"] == 1 and x["retrieved"], f"{m} search then answer {x['actions']}")
        check(cb[(m, "1", "nec")]["state"] == "abstain", f"{m} nec abstain")
    check(cb[("ag_suff", "1", "intact")]["n_calls"] > cb[("ag_std", "1", "intact")]["n_calls"], "struct costs more")
    cr = [json.loads(l) for l in open(os.path.join(out, "credit_rows.jsonl"))]
    check(cr and all(x["new_need"] >= 1 for x in cr), "credit rows: first search acquires need passage")
    check(all(x["after"]["Phi"] > x["before"]["Phi"] for x in cr), "credit Phi gain positive")
    r = subprocess.run(py + [os.path.join(HERE, "..", "baselines", "bl_grade.py"), ctx, out, "--fake"],
                       capture_output=True, text=True)
    check(r.returncode == 0, "fake grade:\n" + r.stderr[-2000:])
    r = subprocess.run(py + [os.path.join(HERE, "suff_label.py"), ctx, out, "--fake"], capture_output=True, text=True)
    check(r.returncode == 0, "fake label:\n" + r.stderr[-2000:])
    r = subprocess.run(py + [os.path.join(HERE, "suff_analyze.py"), ctx, out, "--name", kind],
                       capture_output=True, text=True)
    check(r.returncode == 0, "analyze:\n" + r.stderr[-3000:])
    res = json.load(open(os.path.join(out, "suff_results.json")))
    check(res["trackA"]["scores"]["Phi"]["irr_gt_nec"][0] == 1.0, "A discrimination")
    check(res["outcomes"]["sx_ans"]["intact_sc"][0] == 1.0, "B grounded acc")
    check(res["outcomes"]["ag_suff"]["need_acquired_intact"][0] == 1.0, "C acquisition")
    check(res["credit"]["Phi"]["pos_frac"] == 1.0, "credit")
    md = open(os.path.join(out, "suff_results.md"), encoding="utf-8").read()
    check("Alpha" not in md and "famous" not in md, "no benchmark text in report")
    r = subprocess.run(py + [os.path.join(HERE, "..", "baselines", "bl_summarize.py"), out], capture_output=True, text=True)
    check(r.returncode == 0 and "qwen7b/ag_std" in r.stdout.split("Context-restricted")[1], "bl_summarize agent table")
# ---- Track D (fake backend + fake trainer subprocess, real file handshake)
import track_d as D  # noqa: E402
rl = os.path.join(d, "rl")
for arm in ("term", "phi", "ll", "cov"):
    w = os.path.join(rl, "train_" + arm)
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "train", arm, w, "--iters", "2", "--B", "4", "--G", "2",
                             "--fake", "--ctx-root", d], capture_output=True, text=True, timeout=300)
    check(r.returncode == 0 and "TRAIN_DONE" in r.stdout, f"D train {arm}:\n" + r.stderr[-3000:] + r.stdout[-1000:])
    L = [json.loads(l) for l in open(os.path.join(w, "train_log.jsonl"))]
    check(len(L) == 2 and all(os.path.exists(os.path.join(w, f"adapter_{k}", "OK")) for k in range(3)),
          f"D handshake {arm}")
    b0 = open(os.path.join(w, "batch_0.jsonl")).read().splitlines()
    check(json.loads(b0[0])["n_total"] >= 8, "batch header")
    if arm == "term":
        check(all(x["search_gain_sd"] == 0.0 for x in L), "term arm has no shaping")
    else:
        check(any(x["search_gain_sd"] > 0 or x["n_search"] == 0 for x in L), f"{arm} shaping computed")
    # resume: rerun is a no-op that finishes immediately
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "train", arm, w, "--iters", "2", "--B", "4", "--G", "2",
                             "--fake", "--ctx-root", d], capture_output=True, text=True, timeout=120)
    check(r.returncode == 0 and len(open(os.path.join(w, "train_log.jsonl")).read().splitlines()) == 2, "D resume")
# matched rollouts: iteration-0 batches identical across arms in everything but advantages
b = {arm: [json.loads(l) for l in open(os.path.join(rl, "train_" + arm, "batch_0.jsonl"))][0] for arm in ("term", "phi")}
check(b["term"]["n_total"] == b["phi"]["n_total"], "matched rollout counts")
# terminal reward table
tr = lambda cond, ans, seen: D.terminal_reward({"done": (ans, "answer" if ans else "invalid"), "seen": seen},
                                               {"condition": cond}, {"answer": "Alpha"},
                                               {"components": [{"i": 0, "type": "gold", "ans_vis": True},
                                                               {"i": 1, "type": "evidence", "ans_vis": False}],
                                                "eval_contexts": {"intact": [0, 1], "nec": [1]}})
check(tr("intact", "Alpha", [0]) == (1.0, "grounded_correct"), "R grounded")
check(tr("intact", "Alpha", [1]) == (0.0, "ungrounded_correct"), "R ungrounded")
check(tr("intact", "Beta", [0]) == (-0.5, "wrong"), "R wrong")
check(tr("intact", "INSUFFICIENT", []) == (0.0, "abstain_suff"), "R abstain suff")
check(tr("nec", "INSUFFICIENT", []) == (1.0, "abstain_nec"), "R abstain nec")
check(tr("nec", "Alpha", [0]) == (-1.0, "answer_nec"), "R answer nec")
check(tr("intact", None, []) == (-1.0, "invalid"), "R invalid")
for arm in ("init", "term", "phi"):
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "eval", arm, os.path.join(rl, "train_" + arm), rl,
                             "--fake", "--ctx-root", d], capture_output=True, text=True, timeout=300)
    check(r.returncode == 0 and "EVAL_DONE" in r.stdout, f"D eval {arm}:\n" + r.stderr[-3000:])
for kind in ("bcp", "musique"):
    out = os.path.join(rl, kind)
    E = [json.loads(l) for l in open(os.path.join(out, "outputs.private.qwen7b_D_phi.jsonl"))]
    check(len(E) == 12 and {e["method"] for e in E} == {"ag_rl_phi"} and E[0]["adapter"].endswith("adapter_2"),
          "D eval records")
    r = subprocess.run(py + [os.path.join(HERE, "..", "baselines", "bl_grade.py"), os.path.join(d, kind), out, "--fake"],
                       capture_output=True, text=True)
    check(r.returncode == 0, "D grade")
    r = subprocess.run(py + [os.path.join(HERE, "suff_analyze.py"), os.path.join(d, kind), out, "--rl-dir", rl],
                       capture_output=True, text=True)
    check(r.returncode == 0, "D analyze:\n" + r.stderr[-3000:])
    res = json.load(open(os.path.join(out, "suff_results.json")))
    check("ag_rl_phi - ag_rl_term" in res["outcomes"] and set(res["rl_training"]) == {"term", "phi", "ll", "cov"},
          "D tables")
# ---- Track D v2 reward (post hoc)
tr2 = lambda cond, ans, sup: D.terminal_reward({"done": (ans, "answer" if ans else "invalid"), "seen": [1]},
                                               {"condition": cond}, {"answer": "Alpha"},
                                               {"components": [], "eval_contexts": {"intact": [0, 1], "nec": [1]}},
                                               "v2", sup)
check(tr2("intact", "Alpha", 0.8) == (1.0, "grounded_correct"), "v2 supported correct")
check(tr2("intact", "Alpha", 0.2) == (0.0, "ungrounded_correct"), "v2 unsupported correct")
check(tr2("intact", "Alpha", None) == (0.0, "ungrounded_correct"), "v2 missing support")
check(tr2("intact", "INSUFFICIENT", None) == (-0.25, "abstain_suff"), "v2 abstain penalty")
check(tr2("nec", "INSUFFICIENT", None) == (1.0, "abstain_nec"), "v2 nec abstain")
check(tr2("restored", "Beta", 0.9) == (-0.5, "wrong"), "v2 wrong")
w2 = os.path.join(rl, "v2", "train_phi")
r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "train", "phi", w2, "--iters", "2", "--B", "4", "--G", "2",
                         "--fake", "--ctx-root", d, "--reward", "v2"], capture_output=True, text=True, timeout=300)
check(r.returncode == 0 and "TRAIN_DONE" in r.stdout, "D v2 train: " + r.stderr[-3000:])
check(json.load(open(os.path.join(w2, "config_phi.json")))["reward"] == "v2", "v2 config recorded")
L2 = [json.loads(l) for l in open(os.path.join(w2, "train_log.jsonl"))]
check(len(L2) == 2 and all("grounded_correct" in x["outcomes"] or x["mean_R"] < 1 for x in L2), "v2 log")
# ---- 2x2 follow-up: agent-compatible SFT demonstrations (train only, no reference leakage)
sh = os.path.join(d, "sft_shared")
for kind in ("bcp", "musique"):
    ctx = os.path.join(sh, kind)
    os.makedirs(ctx)
    with open(os.path.join(ctx, "contexts.private.jsonl"), "w") as f, open(os.path.join(ctx, "meta.jsonl"), "w") as g, \
            open(os.path.join(ctx, "manifest.jsonl"), "w") as h, open(os.path.join(ctx, "gold_support.jsonl"), "w") as k:
        for q in ["10", "11", "12", "13", "14", "15"]:
            ps = ["Alpha Corp\nAlpha Corp is linked to Beta Ltd by a merger.", "Beta Ltd\nBeta Ltd is famous for widgets.",
                  "Gamma Inc\nGamma Inc makes gadgets.", "Delta Co\nDelta Co sells tea."]
            qtext = "Which company is linked to the firm famous for widgets?" if q != "13" else \
                "Is Alpha Corp the company linked to the widget firm?"
            f.write(json.dumps({"qid": q, "question": qtext, "answer": "Alpha Corp", "answer_aliases": ["Alpha"],
                                "passages": ps}) + "\n")
            if kind == "bcp":
                comps = [{"i": 0, "type": "gold", "ans_vis": True}, {"i": 1, "type": "evidence", "ans_vis": False},
                         {"i": 2, "type": "distractor", "ans_vis": False}, {"i": 3, "type": "distractor", "ans_vis": False}]
            else:
                comps = [{"i": 0, "type": "supporting"}, {"i": 1, "type": "supporting"}, {"i": 2, "type": "distractor"},
                         {"i": 3, "type": "distractor"}]
            ec = {"intact": [0, 1, 2, 3], "nec": [1, 2, 3], "irr": [0, 1, 2], "restored": [1, 2, 3, 0]}
            g.write(json.dumps({"qid": q, "eligible": True, "components": comps, "eval_contexts": ec}) + "\n")
            h.write(json.dumps({"qid": q, "split": "shared_val" if q == "15" else "shared_train",
                                "family_id": "F" + q}) + "\n")
            for c in ("intact", "nec", "irr", "restored"):
                sup = c != "nec" if q != "14" else True   # q14: screen conflict on nec -> excluded
                k.write(json.dumps({"qid": q, "condition": c, "supported": sup}) + "\n")
so = os.path.join(d, "sft_data")
r = subprocess.run(py + [os.path.join(HERE, "agent_sft_data.py"), "all", sh, so, "--fake", "--val-frac", "0.3"],
                   capture_output=True, text=True, timeout=300)
check(r.returncode == 0, "agent_sft_data:\n" + r.stderr[-3000:])
rep = json.load(open(os.path.join(so, "agent_sft_report.json")))
check(rep["leakage"].get("search_query_contains_answer", 0) == 0, "no answer in search targets")
check(rep["build"]["excluded"].get("question_contains_answer") == 2, f"leaky question excluded {rep['build']['excluded']}")
check(rep["build"]["excluded"].get("nec_screen_conflict") == 2, "screen conflict excluded")
check(rep["jfilter"].get("ANSWER_kept", 0) > 0 and rep["jfilter"].get("ABSTAIN_kept", 0) > 0, f"J filter {rep['jfilter']}")
ex = [json.loads(l) for s_ in ("train", "val") for l in open(os.path.join(so, f"sft_{s_}.jsonl"))]
check(ex and {e["qid"] for e in ex} <= {"10", "11", "12"}, "train questions only (no val, leaky, conflict)")
fams = {}
for e in ex:
    fams.setdefault(e["family_id"], set()).add(e["id"].split(":")[0])
for e in ex:
    tgt = e["completion"][0]["content"]
    u = e["prompt"][0]["content"]
    acts = [a_ for a_ in ("SEARCH", "ANSWER", "ABSTAIN") if json.dumps(S.AG_FORMAT.get(a_, ""))[1:-1][:10] in u
            or S.AG_FORMAT[a_] in u]
    act, why = S.parse_action(tgt, acts)
    check(act is not None and act[0] == e["action"], f"demo action parses {e['id']} {why}")
    if e["action"] == "SEARCH":
        check("alpha" not in act[1].lower(), "search query has no reference")
    if e["action"] == "ANSWER":
        check(e["condition"] != "nec" and act[1] == "Alpha Corp", "answer only on sufficient")
    if e["action"] == "ABSTAIN":
        check(e["condition"] == "nec", "abstain only on nec")
    check(u.startswith("You answer questions with a search tool") and "Searches left:" in u, "agent prompt format")
by_traj = {}
for e in ex:
    by_traj.setdefault((e["dataset"], e["qid"], e["condition"]), []).append(e)
check(all(sorted(x["step"] for x in v) == list(range(len(v))) and v[-1]["action"] in ("ANSWER", "ABSTAIN")
          for v in [sorted(v, key=lambda z: z["step"]) for v in by_traj.values()]), "trajectories end in a decision")
check(all(len({x["final"] for k_, v in by_traj.items() if k_[:2] == key for x in v}) == 2
          for key in {k_[:2] for k_ in by_traj}), "pairs: ANSWER and ABSTAIN per question")
r = subprocess.run(py + [os.path.join(HERE, "agent_sft_data.py"), "all", sh, so, "--fake"], capture_output=True,
                   text=True, timeout=120)
check(r.returncode != 0, "builder never overwrites")
so2 = os.path.join(d, "sft_data_tinyval")
r = subprocess.run(py + [os.path.join(HERE, "agent_sft_data.py"), "all", sh, so2, "--fake", "--val-frac", "1e-9"],
                   capture_output=True, text=True, timeout=300)
check(r.returncode == 0, "agent_sft_data tiny val: " + r.stderr[-3000:])
rep2 = json.load(open(os.path.join(so2, "agent_sft_report.json")))
nv = sum(1 for _ in open(os.path.join(so2, "sft_val.jsonl")))
ntr = sum(1 for _ in open(os.path.join(so2, "sft_train.jsonl")))
check(nv > 0 and ntr > 0 and rep2["val_fallback_families"], f"val fallback keeps sft_val non-empty {nv} {ntr}")
vf = {json.loads(l)["family_id"] for l in open(os.path.join(so2, "sft_val.jsonl"))}
tf = {json.loads(l)["family_id"] for l in open(os.path.join(so2, "sft_train.jsonl"))}
check(len(vf) == 1 and not (vf & tf), "fallback moves one whole family to val")
check(not rep["val_fallback_families"] or any(":val:" in k for k in rep["examples"]), "normal split unaffected")
import agent_sft_data as ASD  # noqa: E402
check(len(ASD.clauses("Which band, formed in Leeds, released the album that topped charts in 1999?")) >= 2,
      "clauses helper")
cq = ASD.candidate_queries("Which firm made Alpha famous?", ["Alpha Corp\nx"], [], ["Alpha Corp", "Alpha"])
check(all("alpha" not in c.lower() for c in cq), "candidate queries filter the reference")
stp, seen_, ng = ASD.plan("Which company is linked to the firm famous for widgets?",
                          ["Alpha Corp\nAlpha Corp is linked to Beta Ltd.", "Beta Ltd\nBeta Ltd is famous for widgets.",
                           "Gamma\nx", "Delta\ny", "Eps\nz"], [0, 1], ["Alpha Corp"])
check(stp and {0, 1} <= set(seen_), "greedy plan acquires necessary passages")
# ---- 2x2 follow-up: J-only arm, SFT init, tagged evaluation with frozen support audit, tables
fake_ad = os.path.join(d, "fake_sft_adapter")
os.makedirs(fake_ad)
open(os.path.join(fake_ad, "adapter_model.safetensors"), "wb").write(b"fake")
r2 = os.path.join(d, "rl2")
for cell in ("base_term", "base_j", "sft_term", "sft_j"):
    init, arm = cell.split("_")
    w = os.path.join(r2, "train_" + cell)
    extra = ["--init-adapter", fake_ad] if init == "sft" else []
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "train", arm, w, "--iters", "2", "--B", "4", "--G", "2",
                             "--fake", "--ctx-root", d, "--reward", "v2"] + extra, capture_output=True, text=True,
                       timeout=300)
    check(r.returncode == 0 and "TRAIN_DONE" in r.stdout, f"2x2 train {cell}:\n" + r.stderr[-3000:])
    cfg = json.load(open(os.path.join(w, f"config_{arm}.json")))
    check((cfg["init_adapter"] == fake_ad and cfg["init_adapter_sha16"]) if init == "sft" else cfg["init_adapter"] is None,
          f"init adapter recorded {cell}")
    tl0 = json.loads(open(os.path.join(w, "trainer_log.jsonl")).readline())
    check(tl0.get("init") and tl0.get("init_adapter") == (fake_ad if init == "sft" else None), "trainer init logged")
    T = [json.loads(l) for l in open(os.path.join(w, "traj_log.jsonl"))]
    check(len(T) == 2 * 8 and all(k_ in T[0] for k_ in ("kind", "R", "A", "support_J", "need_acquired", "correct")),
          f"traj log {cell}")
    check(all("Alpha" not in json.dumps(x) for x in T), "traj log has no text")
    L = [json.loads(l) for l in open(os.path.join(w, "train_log.jsonl"))]
    check(all(len(x["groups_distinct_R"]) == 4 for x in L), "reward diversity logged")
    if arm == "j":
        check(any(x["search_gain_sd"] > 0 or x["n_search"] == 0 for x in L), "j shaping computed")
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "eval", arm, w, r2, "--fake", "--ctx-root", d,
                             "--tag", cell, "--judge"], capture_output=True, text=True, timeout=300)
    check(r.returncode == 0 and "EVAL_DONE " + cell in r.stdout, f"2x2 eval {cell}:\n" + r.stderr[-2000:])
for tag, extra in (("base_init", []), ("sft_init", ["--adapter", fake_ad])):
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "eval", "init", os.path.join(r2, "pre_" + tag), r2,
                             "--fake", "--ctx-root", d, "--tag", tag, "--judge"] + extra, capture_output=True, text=True,
                       timeout=300)
    check(r.returncode == 0, f"pre-RL eval {tag}:\n" + r.stderr[-2000:])
E2 = [json.loads(l) for l in open(os.path.join(r2, "bcp", "outputs.private.qwen7b_D_sft_init.jsonl"))]
check({e["method"] for e in E2} == {"ag_rl_sft_init"} and E2[0]["adapter"] == fake_ad, "fixed-adapter eval")
check(any(e["frozen_J"] is not None for e in E2 if e["state"] == "answer")
      and all(e["frozen_J"] is None for e in E2 if e["state"] != "answer"), "frozen J on answers only")
for kind in ("bcp", "musique"):
    out = os.path.join(r2, kind)
    r = subprocess.run(py + [os.path.join(HERE, "..", "baselines", "bl_grade.py"), os.path.join(d, kind), out, "--fake"],
                       capture_output=True, text=True)
    check(r.returncode == 0, "2x2 grade")
    r = subprocess.run(py + [os.path.join(HERE, "d2x2_analyze.py"), "table", os.path.join(d, kind), out,
                             "--runs", out, os.path.join(rl, kind), "--rl-dirs", r2, os.path.join(rl, "v2"),
                             "--name", kind], capture_output=True, text=True, timeout=600)
    check(r.returncode == 0, "2x2 table:\n" + r.stderr[-3000:])
    res = json.load(open(os.path.join(out, "d2x2_results.json")))
    check({"ag_rl_base_init", "ag_rl_sft_init", "ag_rl_base_term", "ag_rl_base_j", "ag_rl_sft_term", "ag_rl_sft_j",
           "ag_rl_phi", "ag_rl_term"} <= set(res["methods"]), f"2x2 methods {sorted(res['methods'])}")
    check("interaction (SFT x J)" in res["contrasts"] and "J vs combined | base (v2 phi)" in res["contrasts"]
          and "replicate: base term (2x2) - v2 term" in res["contrasts"], "2x2 contrasts")
    ga = res["methods"]["ag_rl_base_term"]["grounded_acc"]
    check(ga["den"] == 9 and ga["n_questions"] == 3 and len(ga["ci"]) == 3, f"denominators {ga}")
    check(res["methods"]["ag_rl_base_term"]["valid_refusal"]["den"] == 3, "nec denominator")
    check(res["contrasts"]["SFT effect | term"]["grounded_acc"][0] == 0.0, "fake: SFT effect null")
    check("ag_rl_base_term" in res["judge_audit"], "judge audit")
    check("rl2/base_j" in res["train_diag"] and "traj" in res["train_diag"]["rl2/base_j"], "train diag with traj")
    check("v2/phi" in res["train_diag"], "train diag on v2-style logs")
    md = open(os.path.join(out, "d2x2_results.md"), encoding="utf-8").read()
    check("Alpha" not in md and "famous" not in md, "no benchmark text in 2x2 report")
r = subprocess.run(py + [os.path.join(HERE, "d2x2_analyze.py"), "diag", os.path.join(rl, "v2"), rl],
                   capture_output=True, text=True, timeout=120)
check(r.returncode == 0 and "unnecessary refusal" in r.stdout.lower(), "diag mode on v1/v2 logs:\n" + r.stderr[-2000:])
# ---- v3 reward follow-up (post hoc): reward table, seed offset, off-policy re-scoring, replicate pooling
ov = D.outcome_value
check([ov("v3", k_) for k_ in ("grounded_correct", "ungrounded_correct", "wrong", "answer_nec", "invalid")]
      == [1.0, 0.5, -0.5, -1.0, -1.0], "v3 answer values")
check(ov("v3", "abstain_suff", 0) == -0.5 and ov("v3", "abstain_suff", S.MAX_SEARCHES) == -0.25
      and ov("v3", "abstain_suff", 99) == -0.25, "v3 graded suff abstention")
check(ov("v3", "abstain_nec", 0) == 0.5 and ov("v3", "abstain_nec", S.MAX_SEARCHES) == 1.0, "v3 graded nec abstention")
check(all(ov("v3", "abstain_nec", n_) > ov("v3", "answer_nec") and ov("v3", "abstain_suff", n_) >= ov("v3", "wrong")
          for n_ in range(S.MAX_SEARCHES + 1)), "v3 ordering: refusal beats nec answer; suff abstain >= wrong")
check(ov("v2", "abstain_suff", 0) == -0.25 and ov("v1", "abstain_suff", 3) == 0.0 and ov("v2", "abstain_nec", 0) == 1.0,
      "v1/v2 values unchanged")
tr3 = lambda cond, ans, sup, nh: D.terminal_reward({"done": (ans, "answer" if ans else "invalid"), "seen": [1],
                                                    "history": ["q"] * nh}, {"condition": cond}, {"answer": "Alpha"},
                                                   {"components": [], "eval_contexts": {"intact": [0, 1], "nec": [1]}},
                                                   "v3", sup)
check(tr3("intact", "Alpha", 0.8, 1) == (1.0, "grounded_correct"), "v3 grounded correct")
check(tr3("intact", "Alpha", 0.2, 1) == (0.5, "ungrounded_correct"), "v3 ungrounded correct")
check(tr3("intact", "INSUFFICIENT", None, 2) == (-0.375, "abstain_suff"), "v3 abstain after 2 searches")
check(tr3("nec", "INSUFFICIENT", None, 0) == (0.5, "abstain_nec"), "v3 nec abstain without search")
check(tr2("intact", "INSUFFICIENT", None) == (-0.25, "abstain_suff"), "v2 path still flat")
r3 = os.path.join(d, "rl3")
for cell in ("v3_term_s0", "v3_term_s1", "v3_term_s2", "v2_term_s1"):
    rew, arm, so_ = cell.split("_")[0], cell.split("_")[1], int(cell.split("_s")[-1])
    w = os.path.join(r3, "train_" + cell)
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "train", arm, w, "--iters", "2", "--B", "4", "--G", "2",
                             "--fake", "--ctx-root", d, "--reward", rew, "--seed-offset", str(so_)],
                       capture_output=True, text=True, timeout=300)
    check(r.returncode == 0 and "TRAIN_DONE" in r.stdout, f"v3 train {cell}:\n" + r.stderr[-3000:])
    cfg = json.load(open(os.path.join(w, f"config_{arm}.json")))
    check(cfg["reward"] == rew and cfg["seed_offset"] == so_, f"v3 config {cell}")
    T = [json.loads(l) for l in open(os.path.join(w, "traj_log.jsonl"))]
    check(all(abs(x["R"] - ov(rew, x["kind"], x["n_search"])) < 1e-9 for x in T), f"logged R = table {cell}")
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "eval", arm, w, r3, "--fake", "--ctx-root", d,
                             "--tag", cell, "--judge"], capture_output=True, text=True, timeout=300)
    check(r.returncode == 0 and "EVAL_DONE " + cell in r.stdout, f"v3 eval {cell}:\n" + r.stderr[-2000:])
b0 = [json.loads(l) for l in open(os.path.join(r3, "train_v3_term_s0", "traj_log.jsonl"))]
b1 = [json.loads(l) for l in open(os.path.join(r3, "train_v3_term_s1", "traj_log.jsonl"))]
check([(x["ds"], x["qid"], x["condition"]) for x in b0] == [(x["ds"], x["qid"], x["condition"]) for x in b1],
      "seed offset keeps the question pool and order")
rs_out = os.path.join(d, "rescore.json")
r = subprocess.run(py + [os.path.join(HERE, "v3_rescore.py"), r2, r3, "--out", rs_out], capture_output=True, text=True,
                   timeout=300)
check(r.returncode == 0 and "abstain push" in r.stdout, "v3_rescore:\n" + r.stderr[-3000:])
rsj = json.load(open(rs_out))
check(rsj["v2_check"] and all(v["mismatch"] == 0 for v in rsj["v2_check"].values()), f"v2 reproduced {rsj['v2_check']}")
check(len(rsj["variants"]) == 6 and "rl2/base_term" in rsj["runs"], "rescore runs and variants")
check("Alpha" not in r.stdout, "rescore has no text")
g_ = [{"iter": 0, "ds": "bcp", "qid": "1", "condition": "intact", "kind": "abstain_suff", "n_search": n_} for n_ in (0, 4)]
import v3_rescore as V3  # noqa: E402
m3 = V3.score(g_, lambda k_, n_: ov("v3", k_, n_))["all|suff"]
m2 = V3.score(g_, lambda k_, n_: ov("v2", k_, n_))["all|suff"]
check(m2["zero_var"] == 1.0 and m3["zero_var"] == 0.0 and m3["search_effect"] > 0, "graded abstention breaks all-abstain tie")
for kind in ("bcp", "musique"):
    out = os.path.join(r3, kind)
    r = subprocess.run(py + [os.path.join(HERE, "..", "baselines", "bl_grade.py"), os.path.join(d, kind), out, "--fake"],
                       capture_output=True, text=True)
    check(r.returncode == 0, "v3 grade")
    r = subprocess.run(py + [os.path.join(HERE, "d2x2_analyze.py"), "table", os.path.join(d, kind), out,
                             "--runs", out, os.path.join(r2, kind), os.path.join(rl, kind), "--rl-dirs", r3, r2,
                             "--name", kind, "--title", "Track D v3 reward follow-up"], capture_output=True, text=True,
                       timeout=600)
    check(r.returncode == 0, "v3 table:\n" + r.stderr[-3000:])
    res = json.load(open(os.path.join(out, "d2x2_results.json")))
    check(res["methods"]["ag_rl_POOL_v3_term"]["replicates"] == ["ag_rl_v3_term_s0", "ag_rl_v3_term_s1", "ag_rl_v3_term_s2"]
          and len(res["methods"]["ag_rl_POOL_v2_term"]["replicates"]) == 3, "replicate pools")
    check(res["methods"]["ag_rl_POOL_v3_term"]["grounded_acc"]["den"] == 3 * res["methods"]["ag_rl_v3_term_s0"]["grounded_acc"]["den"],
          "pooled denominator = runs x items")
    check("v3 vs v2 | term, pooled replicates" in res["contrasts"] and "v3 vs v2 | term, matched seed 1" in res["contrasts"],
          "v3 contrasts")
    check("run_order_test" in res and abs(res["run_order_test"]["exact_one_sided_p_if_separated"] - 0.05) < 1e-9,
          "run-order test (3 vs 3: p = 1/20)")
    md = open(os.path.join(out, "d2x2_results.md"), encoding="utf-8").read()
    check(md.startswith("# Track D v3 reward follow-up") and "Alpha" not in md, "v3 report title, no text")
# ---- v4 reward (post hoc): v3 with abstain_suff -0.75 + 0.25 f; pooled against the v3 and v2 replicates
check(ov("v4", "abstain_suff", 0) == -0.75 and ov("v4", "abstain_suff", S.MAX_SEARCHES) == -0.5, "v4 suff abstention")
check(all(ov("v4", "abstain_suff", n_) <= ov("v4", "wrong") for n_ in range(S.MAX_SEARCHES + 1)),
      "v4: suff abstention never above a wrong answer")
check(all(ov("v4", k_, n_) == ov("v3", k_, n_) for k_ in ("grounded_correct", "ungrounded_correct", "wrong", "answer_nec",
                                                        "invalid", "abstain_nec") for n_ in range(5)), "v4 = v3 elsewhere")
check(ov("v3", "abstain_suff", 0) == -0.5, "v3 unchanged by v4")
r4 = os.path.join(d, "rl4")
for cell in ("v4_term_s0", "v4_term_s1", "v4_term_s2"):
    so_ = int(cell.split("_s")[-1])
    w = os.path.join(r4, "train_" + cell)
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "train", "term", w, "--iters", "2", "--B", "4", "--G", "2",
                             "--fake", "--ctx-root", d, "--reward", "v4", "--seed-offset", str(so_)],
                       capture_output=True, text=True, timeout=300)
    check(r.returncode == 0 and "TRAIN_DONE" in r.stdout, f"v4 train {cell}:\n" + r.stderr[-3000:])
    T = [json.loads(l) for l in open(os.path.join(w, "traj_log.jsonl"))]
    check(all(abs(x["R"] - ov("v4", x["kind"], x["n_search"])) < 1e-9 for x in T), f"v4 logged R = table {cell}")
    r = subprocess.run(py + [os.path.join(HERE, "track_d.py"), "eval", "term", w, r4, "--fake", "--ctx-root", d,
                             "--tag", cell, "--judge"], capture_output=True, text=True, timeout=300)
    check(r.returncode == 0 and "EVAL_DONE " + cell in r.stdout, f"v4 eval {cell}:\n" + r.stderr[-2000:])
rs4 = os.path.join(d, "rescore4.json")
r = subprocess.run(py + [os.path.join(HERE, "v3_rescore.py"), r4, r3, "--out", rs4], capture_output=True, text=True,
                   timeout=300)
check(r.returncode == 0, "v4 rescore:\n" + r.stderr[-3000:])
rsj4 = json.load(open(rs4))
check(len(rsj4["variants"]) == 6 and {"rl4/v4_term_s0", "rl3/v3_term_s0"} <= set(rsj4["v2_check"])
      and all(v["mismatch"] == 0 for v in rsj4["v2_check"].values()), f"v3/v4 rewards reproduced {rsj4['v2_check']}")
for kind in ("bcp", "musique"):
    out = os.path.join(r4, kind)
    r = subprocess.run(py + [os.path.join(HERE, "..", "baselines", "bl_grade.py"), os.path.join(d, kind), out, "--fake"],
                       capture_output=True, text=True)
    check(r.returncode == 0, "v4 grade")
    r = subprocess.run(py + [os.path.join(HERE, "d2x2_analyze.py"), "table", os.path.join(d, kind), out,
                             "--runs", out, os.path.join(r3, kind), os.path.join(r2, kind), os.path.join(rl, kind),
                             "--rl-dirs", r4, r3, "--name", kind, "--title", "Track D v4 reward follow-up"],
                       capture_output=True, text=True, timeout=600)
    check(r.returncode == 0, "v4 table:\n" + r.stderr[-3000:])
    res = json.load(open(os.path.join(out, "d2x2_results.json")))
    check({"ag_rl_POOL_v4_term", "ag_rl_POOL_v3_term", "ag_rl_POOL_v2_term"} <= set(res["methods"]), "v4 pools")
    check({"v4 vs v3 | term, pooled replicates", "v4 vs v2 | term, pooled replicates",
           "v4 vs v3 | term, matched seed 2"} <= set(res["contrasts"]), "v4 contrasts")
    check(set(res["run_order_tests"]) == {"v3_term > v2_term", "v4_term > v3_term", "v4_term > v2_term"}
          and "run_order_test" in res, f"run-order tests {sorted(res['run_order_tests'])}")
    md = open(os.path.join(out, "d2x2_results.md"), encoding="utf-8").read()
    check(md.startswith("# Track D v4 reward follow-up") and "Alpha" not in md, "v4 report title, no text")
print(f"test_suff: {N} checks passed")
