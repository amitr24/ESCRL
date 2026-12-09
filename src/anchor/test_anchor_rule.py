"""Tests for AR-1 (anchor_rule.py) on synthetic log-probabilities, plus the variant sets from the real
gpt-oss vocabulary (o200k_harmony via tiktoken). Writes anchor_tokens.json next to this file.

Usage: python -I test_anchor_rule.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from anchor_rule import (EXPAND_MIN_P, MASS_MIN, aggregate, sets_hash, signal,  # noqa: E402
                         variant_sets)

L = math.log
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


# ---- real vocabulary
import tiktoken  # noqa: E402

enc = tiktoken.get_encoding("o200k_harmony")


def dec(i):
    try:
        return enc.decode_single_token_bytes(i).decode("utf-8")
    except Exception:
        return None


S = variant_sets(dec, enc.n_vocab)
names = {k: sorted(dec(i) for i in S[k]) for k in ("yes", "no")}
check("yes set is the 6 casing/space variants",
      names["yes"] == sorted(["yes", " Yes", "Yes", " yes", "YES", " YES"]))
check("no set is the 7 casing/space/tab variants",
      names["no"] == sorted([" no", "no", " No", "No", " NO", "NO", "\tno"]))
check("'**' is a transparent prefix", enc.encode("**")[0] in S["prefix"])
check("Not/None/Nope-start/Y/N are excluded",
      all(enc.encode(w)[0] not in S["yes"] + S["no"] for w in ["Not", " Not", "None", " N", "Y", " Yeah"]))
json.dump({"tokenizer": "o200k_harmony (tiktoken)", "n_vocab": enc.n_vocab, "sets_hash": sets_hash(S),
           "yes": S["yes"], "no": S["no"], "n_prefix": len(S["prefix"]),
           "yes_text": [dec(i) for i in S["yes"]], "no_text": [dec(i) for i in S["no"]], "prefix": S["prefix"]},
          open(os.path.join(HERE, "anchor_tokens.json"), "w"), indent=1)

# ---- synthetic aggregation (ids from the real sets)
Y1, Y2 = enc.encode("Yes")[0], enc.encode(" Yes")[0]
N1, N2 = enc.encode("No")[0], enc.encode(" no")[0]
STAR = enc.encode("**")[0]
OTHER = enc.encode("Maybe")[0]

r = aggregate({Y1: L(.3), Y2: L(.2), N1: L(.4), OTHER: L(.1)}, {}, S)
check("variants are summed, not maxed: p = .5/.9", abs(r["p_yes_norm"] - .5 / .9) < 1e-12)
check("anchor mass = .9", abs(r["anchor_mass"] - .9) < 1e-12)
check("other tokens logged", r["other_top_token_ids"] == [OTHER])

r = aggregate({STAR: L(.5), N1: L(.3), OTHER: L(.2)}, {STAR: ({Y1: L(.8), N2: L(.1)}, None)}, S)
check("one-level prefix expansion: yes .4, no .35", abs(r["p_yes_norm"] - .4 / .75) < 1e-12
      and abs(r["anchor_mass"] - .75) < 1e-12 and abs(r["expanded_prefix_mass"] - .5) < 1e-12)

r = aggregate({STAR: L(5e-4), Y1: L(.6), N1: L(.3)}, {}, S)
check("unexpanded prefix mass recorded", abs(r["unexpanded_prefix_mass"] - 5e-4) < 1e-12 and 5e-4 < EXPAND_MIN_P)

r = aggregate({OTHER: L(.9), Y1: L(.05)}, {}, S, topk_floor0=L(1e-6))
check("missing No variants -> p_yes_norm 1.0, bound 7e-6, low coverage",
      r["p_yes_norm"] == 1.0 and abs(r["missing_variant_mass_bound"] - 5 * 1e-6 - 7 * 1e-6) < 1e-15
      and r["low_coverage"] and r["anchor_mass"] < MASS_MIN)

r = aggregate({OTHER: L(.99)}, {}, S)
check("no anchor tokens -> p None, signal None", r["p_yes_norm"] is None and signal(r, False) is None)

r = aggregate({Y1: L(.2), N1: L(.6)}, {}, S)
check("reversed polarity: signal = 1 - p", abs(signal(r, True) - .75) < 1e-12 and abs(signal(r, False) - .25) < 1e-12)

r = aggregate({N1: -6e-5, Y1: -11.1}, {}, S)  # smoke job 183166, false control question
check("smoke-test magnitudes: p_yes ~ 1.5e-5", 1e-5 < r["p_yes_norm"] < 2e-5)

print("ALL ANCHOR TESTS PASSED" if ok else "ANCHOR TESTS FAILED")
sys.exit(0 if ok else 1)
