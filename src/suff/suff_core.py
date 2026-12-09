"""Sufficiency-aware evidence state (SUFF-1, exploratory): prompts, parsing, mechanical validation and scores.

Objects (plain JSON, no graph DB):
  Q  requirements: {"variables": {"ANS": desc, "X1": desc}, "constraints": [{"id": "C1", "text": ..., "vars": [...]}]}
  E  raw evidence: the list of passages the method has seen (positions are its source identities)
  Z  structured evidence: {"facts": [{"constraint", "bind": {var: value}, "passage", "quote", "status", "valid"}]}

Scores (none is a calibrated probability; components are logged separately):
  C_ord(q,E)    ordinary coverage: fraction of constraints with >= 1 valid supporting fact (any values)
  C(q,E,a)      assignment-consistent coverage: max over one assignment of shared variables, with ANS = a, of the
                fraction of constraints satisfied by a valid supporting fact whose bindings agree with the assignment
  J(q,E,a)      direct joint support: P(Yes) / (P(Yes) + P(No)) of the backbone asked whether the passages, taken
                together, establish a (first-token log-probabilities)
  Phi           0.5 C + 0.5 J
Candidates at inference come only from ANS bindings observed in Z (never from a reference answer).
"""
import itertools
import json
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
import bl_prompts as P  # noqa: E402

MAX_CONSTRAINTS = 8
MAX_ASSIGN = 20000
QUOTE_MAX_WORDS = 60


# ------------------------------------------------------------------ text
def norm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def vmatch(a, b):
    """Same entity value: normalized equality or whole-word containment of the shorter (>= 3 chars) in the longer."""
    x, y = norm(a), norm(b)
    if not x or not y:
        return False
    if x == y:
        return True
    s, l = (x, y) if len(x) <= len(y) else (y, x)
    return len(s) >= 3 and f" {s} " in f" {l} "


def _ws(s):
    return " ".join(str(s or "").lower().split())


def quote_in(quote, passage):
    """Mechanical span check: every '...'-separated segment of the quote occurs verbatim (case/whitespace-insensitive)."""
    q = str(quote or "").strip().strip('"').strip("'")
    if not q:
        return False
    segs = [s.strip() for s in re.split(r"\.\.\.|…", q) if s.strip()]
    pw = _ws(passage)
    return bool(segs) and all(_ws(s) in pw for s in segs)


def render(passages, label="Passage"):
    return "\n\n".join(f"[{label} {i + 1}]\n{t.strip()}" for i, t in enumerate(passages)) if passages else "(none)"


def head(passages):
    """Common prompt prefix (prefix caching across extraction / joint / likelihood prompts on the same evidence)."""
    return "Passages:\n" + render(passages) + "\n\n"


# ------------------------------------------------------------------ Q: requirements
def decomp_user(question):
    return ("Decompose the question into the requirements that its answer must satisfy.\n"
            "Use the variable ANS for the answer and X1, X2, ... for intermediate entities that link requirements; "
            "a variable shared by two requirements must denote the same entity in both.\n"
            f"Each requirement is one checkable fact about one or more variables. Use at most {MAX_CONSTRAINTS}.\n"
            'Return only JSON: {"variables": {"ANS": "<what the answer is>", "X1": "<description>"}, '
            '"constraints": [{"id": "C1", "text": "<requirement>", "vars": ["ANS", "X1"]}]}\n\n'
            f"Question: {question}")


def fallback_q():
    return {"variables": {"ANS": "the answer"}, "constraints": [{"id": "C1", "text": "ANS answers the question",
                                                                   "vars": ["ANS"]}], "fallback": True}


def parse_q(text):
    d = P._json_md(text)
    try:
        vs = d.get("variables") or {}
        vs = {str(k).strip().upper(): str(v) for k, v in (vs.items() if isinstance(vs, dict) else [])}
        cs = []
        for k, c in enumerate(d.get("constraints") or []):
            vars_ = [str(v).strip().upper() for v in (c.get("vars") or []) if str(v).strip()]
            t = str(c.get("text") or "").strip()
            if not t or not vars_:
                continue
            for v in vars_:
                vs.setdefault(v, "")
            cs.append({"id": f"C{len(cs) + 1}", "text": t, "vars": sorted(set(vars_), key=vars_.index)})
            if len(cs) == MAX_CONSTRAINTS:
                break
        if not cs or not any("ANS" in c["vars"] for c in cs):
            return fallback_q()
        vs.setdefault("ANS", "the answer")
        return {"variables": vs, "constraints": cs, "fallback": False}
    except Exception:
        return fallback_q()


def q_text(Q):
    return "\n".join(f"{c['id']} [{', '.join(c['vars'])}]: {c['text']}" for c in Q["constraints"])


# ------------------------------------------------------------------ Z: structured evidence
EXTRACT_TASK = (
    "Requirements (variables: ANS = the answer; X1, X2, ... = linking entities):\n{req}\n\n"
    "Question: {question}\n\n"
    "For each requirement, list the facts that the passages above state about it. For every fact give the values the "
    "passage assigns to the requirement's variables, the passage number, an exact quote copied verbatim from that "
    f"passage (at most {QUOTE_MAX_WORDS // 2} words), and a status: \"supports\" (the passage states that the requirement holds "
    "for these values), \"partial\" (relevant but not conclusive) or \"contradicts\".\n"
    "Use one consistent value for a variable whenever passages refer to the same entity. Never fill a value the "
    "passages do not state.\n"
    'Return only JSON: {{"facts": [{{"constraint": "C1", "bind": {{"ANS": "...", "X1": "..."}}, "passage": 1, '
    '"quote": "...", "status": "supports"}}]}}. Return {{"facts": []}} if nothing is relevant.')


def extract_user(passages, question, Q):
    return head(passages) + EXTRACT_TASK.format(req=q_text(Q), question=question)


REASSESS_TARGETED = (
    "\n\nYour previous structured evidence was:\n{prev}\n\nA check found problems:\n{issues}\n"
    "Re-examine the passages for exactly these problems: correct wrong or inconsistent variable values, add facts "
    "you missed, and remove facts the passages do not state. Return the complete corrected JSON in the same format.")
REASSESS_GENERIC = (
    "\n\nYour previous structured evidence was:\n{prev}\n\n"
    "Re-examine the passages and your structured evidence. Correct any errors, add facts you missed, and remove "
    "facts the passages do not state. Return the complete corrected JSON in the same format.")


def z_compact(Z, valid_only=True, limit=40):
    out = []
    for f in Z["facts"]:
        if valid_only and not f["valid"]:
            continue
        out.append({"constraint": f["constraint"], "bind": f["bind"], "passage": f["passage"], "quote": f["quote"],
                    "status": f["status"]})
        if len(out) == limit:
            break
    return json.dumps({"facts": out}, ensure_ascii=False)


def reassess_user(passages, question, Q, Z, issues=None):
    base = extract_user(passages, question, Q)
    if issues is None:
        return base + REASSESS_GENERIC.format(prev=z_compact(Z, valid_only=False))
    return base + REASSESS_TARGETED.format(prev=z_compact(Z, valid_only=False), issues="\n".join(issues))


def parse_z(text, passages, Q):
    """Mechanical validation: constraint id known, passage id in range, quote found verbatim in that passage."""
    d = P._json_md(text)
    ids = {c["id"] for c in Q["constraints"]}
    st = {"parse_ok": isinstance(d, dict) and isinstance(d.get("facts"), list), "n": 0, "valid": 0,
          "bad_constraint": 0, "bad_passage": 0, "bad_quote": 0}
    facts = []
    for f in (d.get("facts") if st["parse_ok"] else []) or []:
        if not isinstance(f, dict):
            continue
        st["n"] += 1
        c = str(f.get("constraint") or "").strip().upper()
        bind = f.get("bind") if isinstance(f.get("bind"), dict) else {}
        bind = {str(k).strip().upper(): str(v).strip() for k, v in bind.items() if v is not None and str(v).strip()}
        try:
            pi = int(str(f.get("passage")).strip().strip("[]").split()[-1])
        except Exception:
            pi = -1
        status = str(f.get("status") or "").strip().lower()
        status = status if status in ("supports", "partial", "contradicts") else "partial"
        quote = str(f.get("quote") or "")
        ok_c, ok_p = c in ids, 1 <= pi <= len(passages)
        ok_q = ok_p and quote_in(quote, passages[pi - 1]) and len(quote.split()) <= QUOTE_MAX_WORDS
        st["bad_constraint"] += not ok_c
        st["bad_passage"] += not ok_p
        st["bad_quote"] += ok_p and not ok_q
        valid = ok_c and ok_p and ok_q
        st["valid"] += valid
        facts.append({"constraint": c, "bind": bind, "passage": pi, "quote": quote[:400], "status": status,
                      "valid": valid})
    return {"facts": facts, "stats": st}


def empty_z():
    return {"facts": [], "stats": {"parse_ok": True, "n": 0, "valid": 0, "bad_constraint": 0, "bad_passage": 0,
                                   "bad_quote": 0}}


# ------------------------------------------------------------------ coverage
def _supporting(Z, cid):
    return [f for f in Z["facts"] if f["valid"] and f["status"] == "supports" and f["constraint"] == cid]


def ordinary_coverage(Q, Z):
    cs = Q["constraints"]
    return sum(bool(_supporting(Z, c["id"])) for c in cs) / len(cs)


def _clusters(values):
    reps = []
    for v in values:
        if not any(vmatch(v, r) for r in reps):
            reps.append(v)
    return reps


def consistent_coverage(Q, Z, ans):
    """Max over assignments sigma (ANS fixed to `ans`; other variables from observed values or unassigned) of the
    fraction of constraints with a valid supporting fact binding every constraint variable to agreeing values."""
    cs = Q["constraints"]
    others = sorted({v for c in cs for v in c["vars"] if v != "ANS"})
    dom = {}
    for v in others:
        vals = [f["bind"][v] for f in Z["facts"] if f["valid"] and f["status"] == "supports" and v in f["bind"]]
        dom[v] = _clusters(vals) + [None]
    n_comb = 1
    for v in others:
        n_comb *= len(dom[v])
    if n_comb > MAX_ASSIGN:  # cap: keep the most frequent observed values per variable
        for v in others:
            vals = [f["bind"][v] for f in Z["facts"] if f["valid"] and f["status"] == "supports" and v in f["bind"]]
            cnt = sorted(_clusters(vals), key=lambda r: -sum(vmatch(r, x) for x in vals))
            dom[v] = cnt[:3] + [None]
    sup = {c["id"]: _supporting(Z, c["id"]) for c in cs}

    def sat(c, sig):
        for f in sup[c["id"]]:
            if all(v in f["bind"] and sig.get(v) is not None and vmatch(f["bind"][v], sig[v]) for v in c["vars"]):
                return True
        return False

    best, best_sig, best_unsat = -1.0, {}, [c["id"] for c in cs]
    for combo in itertools.product(*[dom[v] for v in others]) if others else [()]:
        sig = dict(zip(others, combo))
        sig["ANS"] = ans
        ok = [c["id"] for c in cs if sat(c, sig)]
        s = len(ok) / len(cs)
        if s > best:
            best, best_sig, best_unsat = s, {k: v for k, v in sig.items() if v is not None}, \
                [c["id"] for c in cs if c["id"] not in ok]
            if s == 1.0:
                break
    return {"C": max(best, 0.0), "assignment": best_sig, "unsatisfied": best_unsat}


def candidates(Q, Z, k=3):
    """Gold-blind candidate answers: ANS values observed in valid supports/partial facts, ranked by consistent
    coverage then by number of facts mentioning them."""
    vals = [f["bind"]["ANS"] for f in Z["facts"] if f["valid"] and f["status"] in ("supports", "partial")
            and "ANS" in f["bind"] and not P.is_abstention(f["bind"]["ANS"])]
    reps = _clusters(vals)
    scored = []
    for r in reps:
        cov = consistent_coverage(Q, Z, r)
        scored.append({"answer": r, "C": cov["C"], "unsatisfied": cov["unsatisfied"], "assignment": cov["assignment"],
                       "n_facts": sum(vmatch(r, v) for v in vals)})
    scored.sort(key=lambda x: (-x["C"], -x["n_facts"], norm(x["answer"])))
    return scored[:k]


def issues_for(Q, cands, joint=None):
    """Targeted reassessment notes (gold-blind): unresolved requirements of the best candidate, failed joint check."""
    text = {c["id"]: c["text"] for c in Q["constraints"]}
    if not cands:
        return ["No candidate answer is bound by any valid supporting fact. Requirements: "
                + "; ".join(f"{k}: {v}" for k, v in text.items())]
    top = cands[0]
    out = [f"{u} is not covered by a valid supporting fact consistent with ANS = {top['answer']}"
           + (f" and {', '.join(f'{k} = {v}' for k, v in top['assignment'].items() if k != 'ANS')}" if len(top['assignment']) > 1 else "")
           + f" ({text[u]})" for u in top["unsatisfied"]]
    if joint is not None and joint < 0.5:
        out.append(f"The passages taken together were judged not to establish ANS = {top['answer']} (joint check "
                   f"{joint:.2f}): look for inconsistent entities, unsupported links, or a better candidate.")
    return out or ["No problems found; confirm the facts and values."]


# ------------------------------------------------------------------ J: direct joint support
JOINT_TASK = ("Question: {question}\nProposed answer: {answer}\n\n"
              "Taken together, do the passages above establish that the proposed answer is correct? Every condition "
              "in the question must be supported, facts combined across passages must refer to the same entities, "
              "and nothing may remain ambiguous or contradicted. A passage that merely mentions the proposed answer "
              "is not enough.\nReply Yes or No.")


def joint_user(passages, question, answer):
    return head(passages) + JOINT_TASK.format(question=question, answer=answer)


def yes_prob(top):
    """top: list of (token_text, logprob) for the first generated token. Returns (P(yes)/(P(yes)+P(no)), source)."""
    import math
    py = pn = 0.0
    for t, lp in top:
        w = str(t).strip().lower()
        if w in ("yes", "y"):
            py += math.exp(lp)
        elif w in ("no", "n"):
            pn += math.exp(lp)
    if py + pn > 0:
        return py / (py + pn), "logprob"
    return None, "missing"


# ------------------------------------------------------------------ LL: reference-answer likelihood
LL_TASK = "Question: {question}\nAnswer with a short answer only."


def ll_user(passages, question):
    return head(passages) + LL_TASK.format(question=question)


# ------------------------------------------------------------------ answer generation (Track B)
ANSWER_TAIL = ("\nUse only the passages. If they do not establish the answer, say INSUFFICIENT.\n"
               "End with one line: Exact Answer: <short answer or INSUFFICIENT>.")


def answer_user(passages, question, Q, Z, report=None):
    u = (head(passages) + "Requirements:\n" + q_text(Q) + "\n\nStructured evidence extracted from the passages "
         "(validated quotes):\n" + z_compact(Z) + "\n\n")
    if report:
        u += "Evidence check:\n" + report + "\n\n"
    return u + "Question: " + question + ANSWER_TAIL


def coverage_report(Q, cands):
    if not cands:
        return "No candidate answer is bound by a valid supporting fact."
    lines = []
    for c in cands:
        cov = "; ".join(f"{x['id']} {'covered' if x['id'] not in c['unsatisfied'] else 'NOT covered'}"
                        for x in Q["constraints"])
        lines.append(f"Candidate '{c['answer']}': consistent coverage {c['C']:.2f} ({cov})")
    return "\n".join(lines)


def joint_report(cands, J):
    if not cands:
        return "No candidate answer is bound by a valid supporting fact."
    return "\n".join(f"Candidate '{c['answer']}': joint support check "
                     f"{'passed' if (J.get(i) or 0) >= 0.5 else 'failed'} ({(J.get(i) or 0):.2f})"
                     for i, c in enumerate(cands) if i in J)


# ------------------------------------------------------------------ agents (Track C)
AG_ACTIONS = {
    "std": "SEARCH, ANSWER or ABSTAIN",
    "struct": "SEARCH, ANSWER or ABSTAIN",
    "suff": "SEARCH, ANSWER or ABSTAIN",
    "suff_re": "SEARCH, REASSESS, ANSWER or ABSTAIN",
}
AG_GUIDE = {
    "std": "",
    "struct": "Use the requirements and the structured evidence to decide what is still missing.\n",
    "suff": ("Answer only when every requirement is covered consistently and the joint support check passes; "
             "otherwise search for what is missing. Abstain if the evidence cannot be completed.\n"),
    "suff_re": ("Answer only when every requirement is covered consistently and the joint support check passes; "
                "otherwise search for what is missing, or REASSESS if the evidence you already have may have been "
                "misread. Abstain if the evidence cannot be completed.\n"),
}
AG_FORMAT = {
    "SEARCH": '{"action": "SEARCH", "query": "<search query>"}',
    "REASSESS": '{"action": "REASSESS"}',
    "ANSWER": '{"action": "ANSWER", "answer": "<short answer>"}',
    "ABSTAIN": '{"action": "ABSTAIN"}',
}
MAX_SEARCHES, MAX_STEPS, TOPK = 4, 7, 3


def agent_user(arm, question, seen, history, Q=None, Z=None, report=None, searches_left=MAX_SEARCHES,
               steps_left=MAX_STEPS):
    acts = [a.strip() for a in AG_ACTIONS[arm].replace(" or ", ", ").split(",")]
    if searches_left <= 0:
        acts = [a for a in acts if a != "SEARCH"]
    if steps_left <= 1:
        acts = ["ANSWER", "ABSTAIN"]
    u = ("You answer questions with a search tool over a fixed document collection. Each SEARCH returns the top "
         f"{TOPK} passages for your query.\n\nRetrieved passages:\n" + render(seen, "Doc") + "\n\n")
    if history:
        u += "Your searches so far: " + "; ".join(f'"{q}"' for q in history) + "\n\n"
    if Q is not None:
        u += "Requirements:\n" + q_text(Q) + "\n\nStructured evidence (validated quotes; Doc numbers as above):\n" + \
             z_compact(Z) + "\n\n"
    if report:
        u += "Evidence check:\n" + report + "\n\n"
    u += (f"Question: {question}\n\n" + AG_GUIDE[arm] +
          f"Searches left: {max(searches_left, 0)}. Steps left: {steps_left}.\n"
          "Choose one action and reply with only one JSON object, one of:\n" + "\n".join(AG_FORMAT[a] for a in acts))
    return u, acts


def parse_action(text, allowed):
    d = P._json_md(text)
    if not isinstance(d, dict):
        return None, "unparsed"
    a = str(d.get("action") or "").strip().upper()
    if a not in allowed:
        return None, "disallowed:" + a[:20]
    if a == "SEARCH":
        q = str(d.get("query") or "").strip()
        return (("SEARCH", q), "ok") if q else (None, "empty_query")
    if a == "ANSWER":
        ans = str(d.get("answer") or "").strip()
        return (("ANSWER", ans), "ok") if ans else (None, "empty_answer")
    return (a, None), "ok"
