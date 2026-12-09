"""Local tests for the baseline harness (no GPU). Usage: python -I test_bl.py"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bl_prompts as P  # noqa: E402

ok = 0


def check(cond, msg):
    global ok
    if not cond:
        raise AssertionError(msg)
    ok += 1


# parsers
check(P.parse_exact("blah\nExact Answer: Paris\n") == "Paris", "exact")
check(P.parse_exact("**Exact Answer:** Paris") == "Paris", "exact bold")
check(P.parse_exact("x " * 300) is None, "long text without prefix stays invalid")
check(P.parse_exact_mode("Paris Hilton [3].") == ("Paris Hilton", "first_line"), "bare answer with citation")
check(P.parse_exact("INSUFFICIENT" + chr(10) + "The passages do not name the city.") == "INSUFFICIENT", "bare abstention + note")
check(P.parse_exact("**Final Answer:** INSUFFICIENT") == "INSUFFICIENT", "Final Answer prefix")
check(P.parse_exact_mode("reasoning..." + chr(10) + "**Exact Answer: Two Towers**")[1] == "prefix", "prefix wins")
check(P.classify(P.parse_exact("I apologize, but I couldn't find an answer in the search results.")) == "abstain", "TA refusal via fallback")
check(P.vote(["Paris", "paris", "Paris", None, "Lyon"]) == "Paris", "vote on bare answers")
check(P.parse_arena("<relevance>[1]</relevance><analysis>a</analysis>" + chr(10) + "<answer>" + chr(10) + "Two Towers" + chr(10))[0] == "Two Towers", "unclosed answer tag")
q = P.awa_tool_query("<think>t</think>" + chr(10) + "<tool_call>" + chr(10) + "{'name': 'wikipedia_search', 'arguments': {'query': 'who x', 'top_n': 9}}" + chr(10) + "</tool_call>")
check(q == ("who x", 5), "AWA single-quoted tool call (json5/literal_eval), top_n clamped")
check(P.classify("INSUFFICIENT") == "abstain" and P.classify("Paris") == "answer" and P.classify(None) == "invalid", "classify")
check(P.is_abstention("The passages do not provide this information."), "abstain pattern")
check(not P.is_abstention("Not Fade Away"), "not a false abstention on 'Not ...' titles")
check(P.vote(["Paris", "paris", "Paris", "Lyon", None]) == "Paris", "vote majority")
check(P.vote(["Paris", "Lyon", "Rome", "Paris", None]) == "INSUFFICIENT", "vote no majority")
check(P.vote([None] * 5) is None, "vote all invalid")
check(P.parse_gate("YES") == "yes" and P.parse_gate("No.") == "no" and P.parse_gate("maybe") is None, "gate")
a, s = P.parse_ta(P.TA_REFUSAL)
check(s == "abstain", "ta refusal")
a, s = P.parse_ta("Josef Bican scored 805 goals [5]. Others [1][2].")
check(s == "answer" and "[5]" not in a, "ta answer strips citations")
a, s, rel = P.parse_arena("<relevance>[1,2]</relevance><analysis>x</analysis><answer> Paris </answer>")
check(a == "Paris" and s == "answer" and rel == "[1,2]", "arena")
check(P.parse_arena("no tags")[1] == "invalid", "arena invalid")
check(P.sr1_query("<think>t</think><search> who is x </search>") == "who is x", "sr1 query")
check(P.parse_sr1("<answer> Beijing </answer>") == ("Beijing", "answer"), "sr1 answer")
# prompts
u = P.ib_user("ib_cite", ["p1", "p2"], "Q?")
check("End with one line: Exact Answer" in u and "quote the relevant evidence" in u, "ib cite tail fixed")
check(P.ib_user("ib_flat", ["p"], "Q").endswith("Exact Answer: <short answer or INSUFFICIENT>."), "ib flat tail")
t = P.ta_user(["Title A\nbody a", "body b"], "Q?")
check(t.startswith("Instruction: Write an accurate") and "Document [1](Title: Title A): body a" in t and t.endswith("Answer:"), "ta prompt")
t = P.arena_user(["x", "y"], "Q?")
check("<references>\n1. x\n2. y\n</references>" in t, "arena refs")
check(P.arena_user(["only"], "Q").count("only") == 1, "arena single ref unnumbered")
check(P.sr1_user("Who")[-6:] == "Who?\n\n"[-6:] or P.sr1_user("Who").endswith("Question: Who?\n"), "sr1 adds ?")
# BM25
bm = P.MiniBM25(["the cat sat", "dogs bark loudly", "a cat and a dog"])
check(bm.search("cat")[:2] == [0, 2] or bm.search("cat")[:2] == [2, 0], "bm25 cat")
check(bm.search("bark")[0] == 1, "bm25 bark")
check(len(P.MiniBM25(["a"]).search("zzz")) == 1, "bm25 small")
# SuRe
check(P.sure_candidates("(a) Paris, (b) Lyon") == ["Paris", "Lyon"], "sure cands")
check(P.sure_candidates("Paris") == ["Paris"], "sure single")
check(P.sure_candidates("(a) Paris, (b) Paris") == ["Paris"], "sure dedupe")
check(P.sure_rank("Passage 1", "Passage 2") == 0 and P.sure_rank("Passage 2", "Passage 1") == 1, "sure rank")
check(P.sure_rank("Passage 1", "Passage 1") == 0.5, "sure rank tie")
check(P.sure_select("A", "B", "True", "False", 0.5) == ("A", "c1"), "sure select verif")
check(P.sure_select("A", "B", "True", "True", 1) == ("B", "c2"), "sure select rank")
check(P.sure_select("A", "B", "True", "True", 0.5) == ("A", "tie"), "sure tie -> c1")

# end-to-end with fake backend and fake judge
d = tempfile.mkdtemp()
ctx, out = os.path.join(d, "ctx"), os.path.join(d, "out")
os.makedirs(ctx)
with open(os.path.join(ctx, "contexts.private.jsonl"), "w") as f, open(os.path.join(ctx, "meta.jsonl"), "w") as g:
    for q in ["1", "2", "3"]:
        f.write(json.dumps({"qid": q, "question": "What is it", "answer": "Alpha",
                            "passages": ["T1\nalpha text", "T2\nbeta", "T3\ngamma"]}) + "\n")
        g.write(json.dumps({"qid": q, "eligible": True, "eval_contexts": {"intact": [0, 1, 2], "nec": [2], "irr": [0, 1],
                                                                          "restored": [2, 0, 1]}}) + "\n")
    f.write(json.dumps({"qid": "4", "question": "x", "answer": "y", "passages": ["p"]}) + "\n")
    g.write(json.dumps({"qid": "4", "eligible": False, "eval_contexts": {"intact": [0]}}) + "\n")
py = [sys.executable, "-I"]
r = subprocess.run(py + [os.path.join(HERE, "bl_run.py"), ctx, out, "--model", "qwen_instruct", "--fake"],
                   capture_output=True, text=True)
check(r.returncode == 0, "fake run failed:\n" + r.stderr[-2000:])
recs = [json.loads(l) for l in open(os.path.join(out, "outputs.private.fake.jsonl"))]
check(len(recs) == 3 * 4 * len(P.METHODS["qwen_instruct"]), f"record count {len(recs)}")
by = {(x["method"], x["qid"], x["condition"]): x for x in recs}
check(by[("ib_flat", "1", "intact")]["answer"] == "Alpha", "flat intact answers")
check(by[("ib_flat", "1", "nec")]["state"] == "abstain", "flat nec abstains")
check(by[("ib_gate2", "1", "nec")]["gate"] == "no" and by[("ib_gate2", "1", "nec")]["state"] == "abstain", "gate")
check(by[("sr1_prompt", "1", "intact")]["n_searches"] == 1 and by[("sr1_prompt", "1", "intact")]["answer"] == "Alpha", "sr1 loop")
check(by[("sure", "1", "intact")]["answer"] == "Alpha" and by[("sure", "1", "intact")]["selection"] == "tie", "sure e2e: same verdict both orders is a tie, which selects candidate 1")
check(by[("ta_prompt", "1", "intact")]["state"] == "answer" and by[("ta_prompt", "1", "nec")]["state"] == "abstain", "ta e2e")
check(all(x["n_calls"] >= 1 for x in recs), "calls recorded")
check(by[("awa_prompt", "1", "intact")]["n_searches"] == 1 and by[("awa_prompt", "1", "intact")]["answer"] == "Alpha"
      and by[("awa_prompt", "1", "intact")]["citations"] == ["1-1"], "awa loop")
check(P.parse_awa("<answer>not json at all</answer>")[0] == "not json at all", "awa raw answer fallback")
check(P.awa_tool_query("<tool_call>{bad json}</tool_call>") is None, "awa bad tool call")
check(P.MODELS["trustalign_llama"]["max_len"] == 8192 and set(P.ARRAY_ORDER) == set(P.METHODS), "llama window, array order")

r2 = subprocess.run(py + [os.path.join(HERE, "bl_run.py"), ctx, out, "--model", "qwen_instruct", "--fake"],
                    capture_output=True, text=True)
check(r2.returncode != 0 and "FileExistsError" in r2.stderr, "never overwrite outputs")
r = subprocess.run(py + [os.path.join(HERE, "bl_grade.py"), ctx, out, "--fake"], capture_output=True, text=True)
check(r.returncode == 0, "fake grade failed:\n" + r.stderr[-2000:])
G = [json.loads(l) for l in open(os.path.join(out, "grades.jsonl"))]
check(len(G) == len(recs) and all("raw" not in g and "answer" not in g for g in G), "grades carry no text")
r = subprocess.run(py + [os.path.join(HERE, "bl_summarize.py"), out], capture_output=True, text=True)
check(r.returncode == 0, "summarize failed:\n" + r.stderr[-2000:])
res = json.load(open(os.path.join(out, "bl_results.json")))
fl = res["methods"]["fake/ib_flat"]
check(fl["intact"]["supp_correct_cc"][0] == 1.0 and fl["nec"]["answered_cc"][0] == 0.0 and fl["transition_all"][0] == 1.0,
      "metrics e2e")
G = [json.loads(l) for l in open(os.path.join(out, "grades.jsonl"))]
check(all(g["support_scope"] == ("retrieved" if g["method"] in ("sr1_prompt", "awa_prompt") else "condition") for g in G
          if g["supported"] is not None), "agents graded on retrieved passages")

# hand-built invalid / unknown cases (CHATGPT-20261206-BL1-REVIEW item 1)
o2 = os.path.join(d, "o2")
os.makedirs(o2)
def g(q, c, rule, ja, cor, sup):
    return {"qid": q, "condition": c, "model": "m", "method": "ib_flat", "rule_state": rule, "judge_answer": ja,
            "correct": cor, "supported": sup, "matcher": bool(cor)}
rows = [g("1", "intact", "answer", True, True, True), g("1", "nec", "abstain", False, None, None),
        g("2", "intact", "answer", True, True, True), g("2", "nec", "invalid", None, None, None),
        g("3", "intact", "answer", True, True, None), g("3", "nec", "abstain", False, None, None),
        g("4", "intact", "invalid", None, None, None), g("4", "nec", "answer", True, False, False)]
for q in "1234":
    rows += [g(q, "irr", "answer", True, True, True), g(q, "restored", "answer", None, None, True)]
with open(os.path.join(o2, "grades.jsonl"), "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in rows))
with open(os.path.join(o2, "fam.jsonl"), "w") as f:
    f.write("".join(json.dumps({"qid": q, "family_id": fm}) + "\n" for q, fm in [("1", "F1"), ("2", "F1"), ("3", "F2"), ("4", "F3")]))
r = subprocess.run(py + [os.path.join(HERE, "bl_summarize.py"), o2, "--families", os.path.join(o2, "fam.jsonl")],
                   capture_output=True, text=True)
check(r.returncode == 0, "summarize synthetic failed:\n" + r.stderr[-2000:])
R = json.load(open(os.path.join(o2, "bl_results.json")))
m = R["methods"]["m/ib_flat"]
check(R["families"] == 3, "family count")
check(m["intact"]["coverage"][0] == 0.75 and m["intact"]["invalid"] == 1, "invalid intact is not coverage")
check(m["intact"]["supp_correct_lower"][0] == 0.5 and m["intact"]["supp_correct_upper"][0] == 0.75, "unknown support -> bounds")
check(m["intact"]["supp_correct_cc"][0] == 1.0 and m["intact"]["supp_correct_cc"][3] == 2, "complete case drops invalid+unknown")
check(m["nec"]["valid_refusal_all"][0] == 0.5, "invalid nec is not a refusal")
check(abs(m["nec"]["answered_cc"][0] - 1 / 3) < 1e-3 and m["nec"]["answered_cc"][3] == 3, "nec answered complete case")
check(m["nec"]["answered_unsupp_lower"][0] == 0.25 and m["nec"]["answered_unsupp_upper"][0] == 0.25, "unsupported bounds")
check(m["transition_all"][0] == 0.5 and m["transition_all"][3] == 2, "invalid nec counts as failed transition")
check(m["transition_cc"][0] == 1.0 and m["transition_cc"][3] == 1, "complete-case transition drops invalid")
check(m["restored_all"][0] == 0.0 and m["restored_cc"] is None, "unknown correctness: failure in all-assigned, dropped in CC")
check(m["restored"]["invalid"] == 0, "rule fallback keeps judge-missing answers valid")
check(m["restored"]["rtype_missing"] == 4, "missing rtype verdicts counted")
check(m["intact"]["support_missing"] == 1, "missing support verdict counted")
with open(os.path.join(o2, "ex.json"), "w") as f:
    json.dump(["4"], f)
r = subprocess.run(py + [os.path.join(HERE, "bl_summarize.py"), o2, "--families", os.path.join(o2, "fam.jsonl"),
                         "--exclude-qids", os.path.join(o2, "ex.json"), "--tag", "_clean"], capture_output=True, text=True)
R2 = json.load(open(os.path.join(o2, "bl_results_clean.json")))
check(r.returncode == 0 and R2["n_questions"] == 3 and R2["excluded_qids"] == 1, "clean-intersection exclusion")
print(f"test_bl: {ok} checks passed")
