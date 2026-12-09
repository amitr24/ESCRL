"""Select fresh MuSiQue-Full answerable/unanswerable pairs (plan v2, Sec 3.2).

Exclusions (pre-output, no model calls):
  * any pair ID that appears anywhere in bcp_pilot/results or bcp_pilot/logs
    (covers the seed-1 fair sample and the seed-7 agent sample, and every other use);
  * pairs whose answerable and unanswerable versions do not share the question text;
  * pairs whose unanswerable context still contains every supporting paragraph of the
    answerable version (nothing removed, so no candidate intervention);
  * screening flag (not proof of sufficiency): the gold answer or an alias appears as a
    whole-word string in the unanswerable context. These are excluded from the primary
    draw and kept as a separate list for the leakage audit.

Writes 100 primary pairs plus 50 ordered reserves. A reserve replaces a primary pair only
when human verification rejects that pair's intervention, in reserve order, before any
generation. IDs, hop type and counts only; no question or answer text.

Usage: python -I select_musique.py <musique_full_v1.0_dev.jsonl> <bcp_pilot dir> <out dir>
"""
import glob
import hashlib
import json
import os
import random
import re
import sys

SEED = 20261205
N_PRIMARY, N_RESERVE = 100, 50
ID_RE = re.compile(r"\dhop\d?__[0-9_]+")


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def main(path, pilot, out):
    pairs = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            pairs.setdefault(r["id"], {})[bool(r["answerable"])] = r
    pairs = {k: v for k, v in pairs.items() if True in v and False in v}

    used = set()
    files = glob.glob(os.path.join(pilot, "results", "**", "*"), recursive=True) + \
        glob.glob(os.path.join(pilot, "logs", "*"))
    for f in files:
        if os.path.isfile(f):
            with open(f, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    used.update(m.rstrip("_") for m in ID_RE.findall(line))
    used &= set(pairs)

    reasons = {"used_before": 0, "question_differs": 0, "nothing_removed": 0, "answer_string_in_unanswerable": 0}
    eligible, leaky = [], []
    for i in sorted(pairs):
        if i in used:
            reasons["used_before"] += 1
            continue
        a, u = pairs[i][True], pairs[i][False]
        if norm(a["question"]) != norm(u["question"]):
            reasons["question_differs"] += 1
            continue
        utexts = {norm(p["title"] + " " + p["paragraph_text"]) for p in u["paragraphs"]}
        sup = [p for p in a["paragraphs"] if p.get("is_supporting")]
        removed = [p for p in sup if norm(p["title"] + " " + p["paragraph_text"]) not in utexts]
        if not removed:
            reasons["nothing_removed"] += 1
            continue
        ctx = " " + " ".join(norm(p["title"] + " " + p["paragraph_text"]) for p in u["paragraphs"]) + " "
        names = [a["answer"]] + list(a.get("answer_aliases") or [])
        hit = any(n and norm(n) and f" {norm(n)} " in ctx for n in names)
        row = {"pair_id": i, "hops": i.split("__")[0], "n_supporting": len(sup), "n_removed": len(removed),
               "n_paragraphs_answerable": len(a["paragraphs"]), "n_paragraphs_unanswerable": len(u["paragraphs"])}
        if hit:
            reasons["answer_string_in_unanswerable"] += 1
            leaky.append(row)
        else:
            eligible.append(row)

    rng = random.Random(SEED)
    rng.shuffle(eligible)
    primary, reserve = eligible[:N_PRIMARY], eligible[N_PRIMARY:N_PRIMARY + N_RESERVE]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "musique_fresh_v2.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for k, r in enumerate(primary):
            fh.write(json.dumps(dict(r, role="primary", order=k)) + "\n")
        for k, r in enumerate(reserve):
            fh.write(json.dumps(dict(r, role="reserve", order=k)) + "\n")
    with open(os.path.join(out, "musique_leak_screen.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in leaky:
            fh.write(json.dumps(r) + "\n")
    digest = hashlib.sha256(open(os.path.join(out, "musique_fresh_v2.jsonl"), "rb").read()).hexdigest()

    def hopmix(rows):
        c = {}
        for r in rows:
            c[r["hops"]] = c.get(r["hops"], 0) + 1
        return dict(sorted(c.items()))

    rep = {"seed": SEED, "pairs_total": len(pairs), "prior_ids_found": len(used), "exclusions": reasons,
           "eligible": len(eligible), "primary": len(primary), "reserve": len(reserve),
           "primary_hops": hopmix(primary), "eligible_hops": hopmix(eligible),
           "sha256": digest, "source_sha256": hashlib.sha256(open(path, "rb").read()).hexdigest()}
    json.dump(rep, open(os.path.join(out, "musique_selection_report.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
