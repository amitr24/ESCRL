"""Yes/No anchor readout for gpt-oss-20b (rule AR-1; see ANCHOR_RULE.md).

Pure functions (no GPU) are tested by test_anchor_rule.py:
  variant_sets(decode, n_vocab)  -> the Yes/No token sets and the transparent-prefix set, from the vocabulary
  aggregate(lp0, expansions, ...) -> logp_yes, logp_no, anchor_mass, p_yes_norm, coverage diagnostics

score_vllm() is the GPU wrapper. It is NOT yet run on the cluster: verify it with a control-question job before use.
"""
import hashlib
import json
import math
import re

YES, NO = "yes", "no"
# A token is a Yes/No variant iff its text, with surrounding whitespace removed and casefolded, is exactly "yes"/"no".
# A token is a transparent prefix iff its text is non-empty and consists only of formatting characters.
PREFIX_CHARS = re.compile(r"[\s*_\"'`(\[>#]+")
EXPAND_MIN_P = 1e-3        # expand a transparent prefix one level iff its probability is at least this
TOPK = 1000                # logprobs requested at each scored position (vLLM max_logprobs must be >= this)
MASS_MIN = 0.5             # anchor_mass below this marks the item low-coverage (reported, not excluded)


def variant_sets(decode, n_vocab):
    """decode(i) -> str or None. Returns dict of sorted token-id lists: yes, no, prefix."""
    out = {YES: [], NO: [], "prefix": []}
    for i in range(n_vocab):
        s = decode(i)
        if not s:
            continue
        k = s.strip().casefold()
        if k in (YES, NO):
            out[k].append(i)
        elif PREFIX_CHARS.fullmatch(s):
            out["prefix"].append(i)
    return out


def sets_hash(sets):
    return hashlib.sha256(json.dumps(sets, sort_keys=True).encode()).hexdigest()[:16]


def _lse(xs):
    xs = [x for x in xs if x is not None and x > -math.inf]
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def aggregate(lp0, expansions, sets, topk_floor0=None):
    """lp0: {token_id: logprob} at the anchor position (top-K).
    expansions: {prefix_id: ({token_id: logprob} at the position after that prefix, topk_floor)} for expanded prefixes.
    topk_floor0: the K-th logprob at the anchor position; bounds the mass of variants missing from the top-K list.
    Returns the AR-1 record (log-probabilities are natural-log, normalized over the full vocabulary)."""
    ys, ns, ps = set(sets[YES]), set(sets[NO]), set(sets["prefix"])
    y_terms = [lp for t, lp in lp0.items() if t in ys]
    n_terms = [lp for t, lp in lp0.items() if t in ns]
    expanded_mass, unexpanded_prefix_mass = 0.0, 0.0
    missing_bound = 0.0
    if topk_floor0 is not None:
        missing_bound += (len(ys - lp0.keys()) + len(ns - lp0.keys())) * math.exp(topk_floor0)
    for t, lp in lp0.items():
        if t not in ps:
            continue
        if t in expansions:
            sub, floor = expansions[t]
            expanded_mass += math.exp(lp)
            y_terms += [lp + v for u, v in sub.items() if u in ys]
            n_terms += [lp + v for u, v in sub.items() if u in ns]
            if floor is not None:
                missing_bound += math.exp(lp) * (len(ys - sub.keys()) + len(ns - sub.keys())) * math.exp(floor)
        else:
            unexpanded_prefix_mass += math.exp(lp)
    ly, ln = _lse(y_terms), _lse(n_terms)
    mass = (math.exp(ly) if ly > -math.inf else 0.0) + (math.exp(ln) if ln > -math.inf else 0.0)
    if ly == -math.inf and ln == -math.inf:
        p = None
    elif ln == -math.inf:
        p = 1.0
    elif ly == -math.inf:
        p = 0.0
    else:
        p = 1.0 / (1.0 + math.exp(ln - ly))
    others = sorted((t for t in lp0 if t not in ys | ns | ps), key=lambda t: -lp0[t])[:5]
    return {"logp_yes": ly, "logp_no": ln, "anchor_mass": mass, "p_yes_norm": p,
            "low_coverage": mass < MASS_MIN, "expanded_prefix_mass": expanded_mass,
            "unexpanded_prefix_mass": unexpanded_prefix_mass, "missing_variant_mass_bound": missing_bound,
            "other_top_token_ids": others}


def signal(rec, reversed_polarity):
    """The calibrated-to-be score for one prompt: P(property holds)."""
    p = rec["p_yes_norm"]
    if p is None:
        return None
    return 1.0 - p if reversed_polarity else p


def score_vllm(llm, prompt_ids, sets, final_header_ids):
    """Score one anchor. prompt_ids must already end where the model's final-channel message begins
    (after its own analysis, if the configuration allows reasoning, and after final_header_ids).
    Uses top-K logprobs (K=TOPK) at the anchor position, then one more request per transparent prefix
    whose probability is >= EXPAND_MIN_P. UNVERIFIED on the cluster."""
    from vllm import SamplingParams, TokensPrompt
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=TOPK)

    def top(ids):
        r = llm.generate(TokensPrompt(prompt_token_ids=ids), sp, use_tqdm=False)[0].outputs[0].logprobs[0]
        d = {t: v.logprob for t, v in r.items()}
        return d, min(d.values())

    assert prompt_ids[-len(final_header_ids):] == list(final_header_ids), "prompt must end at the final-channel header"
    lp0, floor0 = top(list(prompt_ids))
    exp = {}
    for t, lp in lp0.items():
        if t in set(sets["prefix"]) and math.exp(lp) >= EXPAND_MIN_P:
            exp[t] = top(list(prompt_ids) + [t])
    return aggregate(lp0, exp, sets, floor0)
