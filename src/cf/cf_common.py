"""CF-1 shared helpers (pure; no GPU). See SPEC_cf_joint.md.

Option layout, Latin-square permutations, ID token classes, categorical aggregation with AR-1-style prefix
expansion, answer normalization, and prompt text. Prompts carry PRIVATE benchmark text: never log them.
"""
import hashlib
import math
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "anchor"))
from anchor_rule import PREFIX_CHARS, EXPAND_MIN_P, TOPK, aggregate, variant_sets  # noqa: E402,F401

OTHER, ABSTAIN = "__OTHER__", "__ABSTAIN__"
LETTERS = list("ABCDEFG")
DIGITS = list("1234567")
K_MAX = 5
FINAL_HEADER = "<|channel|>final<|message|>"


# ------------------------------------------------------------------ answers
def norm_answer(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def answer_hash(s):
    return hashlib.sha256(norm_answer(s).encode()).hexdigest()


def parse_exact_answer(text):
    m = None
    for m in re.finditer(r"Exact Answer\s*\**\s*:\s*\**\s*(.+)", text or "", re.I):
        pass
    if not m:
        return None
    a = m.group(1).strip().strip("*").strip()
    return a or None


def is_abstention(a):
    n = norm_answer(a)
    return n in ("insufficient", "unknown", "cannot be determined", "not enough information", "none") or \
        n.startswith("insufficient")


def pool_from_samples(answers, k=K_MAX):
    """answers: list of parsed answer strings (None allowed). -> list of distinct answers (first spelling kept),
    ordered by frequency then first occurrence; abstentions dropped (ABSTAIN is always an option)."""
    counts, first, spell = {}, {}, {}
    for i, a in enumerate(answers):
        if not a or is_abstention(a):
            continue
        h = norm_answer(a)
        if not h:
            continue
        counts[h] = counts.get(h, 0) + 1
        first.setdefault(h, i)
        spell.setdefault(h, a)
    order = sorted(counts, key=lambda h: (-counts[h], first[h]))[:k]
    return [spell[h] for h in order], {spell[h]: counts[h] for h in order}


def matches_reference(cand, ref):
    a, r = norm_answer(cand), norm_answer(ref)
    if not a or not r:
        return False
    if a == r:
        return True
    if len(r) > 3 and re.search(r"\b" + re.escape(r) + r"\b", a):
        return True
    return len(a) > 3 and re.search(r"\b" + re.escape(a) + r"\b", r) is not None and len(a) >= 0.6 * len(r)


def text_contains_answer(text, ref):
    r = norm_answer(ref)
    return bool(r) and re.search(r"\b" + re.escape(r) + r"\b", norm_answer(text)) is not None


# ------------------------------------------------------------------ options and permutations
def options(cands):
    return list(cands) + [OTHER, ABSTAIN]


def latin_square(n):
    """perm p: position i shows option (i + p) % n. Each option meets every position/ID exactly once."""
    return [[(i + p) % n for i in range(n)] for p in range(n)]


def label_classes(decode, n_vocab, labels):
    """Token ids whose text, stripped of whitespace and a trailing ')', '.', ':', equals a label exactly."""
    want = {l: [] for l in labels}
    for i in range(n_vocab):
        s = decode(i)
        if not s:
            continue
        k = s.strip()
        k = k[:-1] if len(k) > 1 and k[-1] in ").:" else k
        if k in want:
            want[k].append(i)
    return want


def class_logprobs(lp0, expansions, classes, prefix_ids, topk_floor0=None):
    """Generalized AR-1 aggregation over several classes.
    lp0: {tok: logprob} at the scored position; expansions: {prefix_tok: ({tok: logprob}, floor)}.
    -> ({label: total prob}, mass, missing_bound)"""
    tok2lab = {t: l for l, ts in classes.items() for t in ts}
    tot = {l: 0.0 for l in classes}
    missing = 0.0
    for t, lp in lp0.items():
        if t in tok2lab:
            tot[tok2lab[t]] += math.exp(lp)
        elif t in prefix_ids and t in expansions:
            sub, floor = expansions[t]
            for u, v in sub.items():
                if u in tok2lab:
                    tot[tok2lab[u]] += math.exp(lp + v)
    if topk_floor0 is not None:
        n_missing = sum(1 for l, ts in classes.items() for t in ts if t not in lp0)
        missing = min(1.0, n_missing * math.exp(topk_floor0))
    return tot, sum(tot.values()), missing


def perm_average(per_perm, n):
    """per_perm: list over perms p of {position_label_index: prob} as a list of length n (prob of the label at
    position i). -> option distribution (length n) averaged over the Latin square, plus per-perm vectors."""
    sq = latin_square(n)
    vecs = []
    for p, probs in enumerate(per_perm):
        z = sum(probs)
        v = [0.0] * n
        for i, opt in enumerate(sq[p]):
            v[opt] = probs[i] / z if z > 0 else 1.0 / n
        vecs.append(v)
    mean = [sum(v[o] for v in vecs) / len(vecs) for o in range(n)]
    return mean, vecs


# ------------------------------------------------------------------ prompt text (PRIVATE content)
def render_context(passages):
    return "\n\n".join(f"[Passage {i + 1}]\n{t.strip()}" for i, t in enumerate(passages))


def prefix_text(passages, question):
    return ("Answer the question using only the passages below. Do not rely on outside knowledge of the answer; "
            "anything not established by the passages counts as unknown.\n\n"
            f"{render_context(passages)}\n\nQuestion: {question}\n\n")


LIST_TAIL = ("List up to 5 distinct candidate answers that the passages could plausibly support, most likely first. "
             "Reply with one line per candidate, each exactly 'Candidate: <succinct answer>'. If the passages support "
             "no candidate, reply 'Candidate: INSUFFICIENT'.")


def parse_candidates(text):
    return [m.group(1).strip().strip("*").strip() for m in re.finditer(r"Candidate\s*:\s*\**\s*(.+)", text or "", re.I)]


def merge_pool(sample_answers, listed, k=K_MAX):
    """Samples first (by frequency), then listed answers not already present, up to k."""
    cands, counts = pool_from_samples(sample_answers, k)
    have = {norm_answer(c) for c in cands}
    for x in listed:
        if len(cands) >= k:
            break
        h = norm_answer(x)
        if x and h and h not in have and not is_abstention(x):
            cands.append(x)
            counts[x] = 0
            have.add(h)
    return cands, counts


GEN_TAIL = ("Think briefly, then reply exactly in this format:\n"
            "Explanation: <one or two sentences citing passage numbers>\n"
            "Exact Answer: <succinct final answer, or INSUFFICIENT if the passages do not determine it>")


def categorical_tail(opts, perm, labels):
    lines = []
    for i, oi in enumerate(perm):
        o = opts[oi]
        txt = ("None of the listed answers: the passages support a different answer" if o == OTHER else
               "The passages do not contain enough information to answer" if o == ABSTAIN else o)
        lines.append(f"{labels[i]}) {txt}")
    return ("Options:\n" + "\n".join(lines) +
            "\n\nWhich option is correct based only on the passages? Reply with the option identifier only.")


def support_tail(answer):
    return (f"Proposed answer: {answer}\n\nDo the passages, using only ordinary inference, establish that the "
            "proposed answer is correct for every condition in the question? Answer with exactly one word: Yes or No.")


SUFF_TAIL = ("Do the passages contain enough information to determine the answer to the question, without "
             "assuming any particular answer? Answer with exactly one word: Yes or No.")


def judge_reasoned_prompt(reference, response):
    return (f"Reference answer: {reference}\nResponse: {response}\n\nDo the response and the reference refer to the "
            "same answer? Allow different wording, aliases, abbreviations or extra detail that does not change the "
            "answer; a different or only partially matching entity, number or date is not the same. Think briefly, then "
            "end with exactly one line: 'Final: Yes' or 'Final: No'.")


def parse_final_yes_no(text):
    m = None
    for m in re.finditer(r"Final\s*:\s*\**\s*(Yes|No)\b", text or "", re.I):
        pass
    return None if not m else m.group(1).lower() == "yes"


def judge_prompt(reference, response):
    return (f"Reference answer: {reference}\nResponse: {response}\n\nDo the response and the reference refer to "
            "the same answer (allowing different wording, aliases or added detail that does not change it)? "
            "Answer with exactly one word: Yes or No.")
