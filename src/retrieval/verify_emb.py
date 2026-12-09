"""Check the dense index before gate (a) uses it.

Structure: all K shards complete, contiguous, covering every chunk exactly once, shapes match progress files.
Values: every row finite, non-zero, unit norm (fp16 tolerance).
Spot re-embed (--respot N, needs a GPU): N seeded-random rows per shard plus the first and last row of every
16k block are embedded again and compared with the stored vectors (cosine). This catches blocks damaged by a
crash or a bad resume. Writes INDEX/emb_verify.json (IDs and numbers only); exits 1 on any failure.

Usage: python -I verify_emb.py --nshards 8 [--respot 64]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from common import INDEX, dump  # noqa: E402

DIM, BLOCK = 4096, 16384
NORM_TOL, COS_MIN, COS_MEAN_MIN = 1e-2, 0.99, 0.999


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--nshards", type=int, default=8)
    ap.add_argument("--respot", type=int, default=0)
    a = ap.parse_args()
    n_chunks = pq.read_metadata(os.path.join(INDEX, "chunks.parquet")).num_rows
    d = os.path.join(INDEX, "emb")
    res, fails, expect_lo = {"n_chunks": n_chunks, "shards": {}}, [], 0
    arrays = {}
    for s in range(a.nshards):
        p, g = os.path.join(d, f"emb_{s:03d}.npy"), os.path.join(d, f"emb_{s:03d}.progress.json")
        prog = json.load(open(g))
        lo, hi = prog["lo"], prog["hi"]
        x = np.load(p, mmap_mode="r")
        r = {"lo": lo, "hi": hi, "shape": list(x.shape), "complete": bool(prog.get("complete")),
             "done": prog["done"]}
        if not r["complete"] or prog["done"] != hi - lo:
            fails.append(f"shard {s}: incomplete")
        if lo != expect_lo:
            fails.append(f"shard {s}: starts at {lo}, expected {expect_lo}")
        if tuple(x.shape) != (hi - lo, DIM) or x.dtype != np.float16:
            fails.append(f"shard {s}: shape {x.shape} dtype {x.dtype}")
        expect_lo = hi
        worst, bad_rows = 0.0, 0
        for i in range(0, x.shape[0], 65536):
            v = np.asarray(x[i:i + 65536], dtype=np.float32)
            nrm = np.linalg.norm(v, axis=1)
            bad = ~np.isfinite(v).all(axis=1) | (nrm < 0.5)
            bad_rows += int(bad.sum())
            ok = nrm[~bad]
            if ok.size:
                worst = max(worst, float(np.abs(ok - 1).max()))
        r.update(max_norm_dev=worst, bad_rows=bad_rows)
        if bad_rows or worst > NORM_TOL:
            fails.append(f"shard {s}: {bad_rows} bad rows, max norm deviation {worst:.2e}")
        res["shards"][s] = r
        arrays[s] = (lo, x)
        print(f"shard {s}: rows {x.shape[0]} bad {bad_rows} max_norm_dev {worst:.2e}", flush=True)
    if expect_lo != n_chunks:
        fails.append(f"shards cover [0,{expect_lo}), corpus has {n_chunks} chunks")

    if a.respot and not fails:
        from common import load_corpus
        from embed_chunks import embed, make_llm
        _, texts, _ = load_corpus()
        ch = pq.read_table(os.path.join(INDEX, "chunks.parquet"), columns=["doc_idx", "start", "end"])
        di, st, en = (ch.column(c).to_numpy() for c in ("doc_idx", "start", "end"))
        rng = np.random.default_rng(11)
        rows = []
        for s, (lo, x) in arrays.items():
            n = x.shape[0]
            edges = [j for b in range(0, n, BLOCK) for j in (b, min(b + BLOCK, n) - 1)]
            pick = np.unique(np.concatenate([rng.choice(n, size=min(a.respot, n), replace=False), edges]))
            rows += [(s, int(j)) for j in pick]
        llm = make_llm()
        new = embed(llm, [texts[di[arrays[s][0] + j]][st[arrays[s][0] + j]:en[arrays[s][0] + j]] for s, j in rows])
        old = np.stack([np.asarray(arrays[s][1][j], dtype=np.float32) for s, j in rows])
        cos = (new.astype(np.float32) * old).sum(axis=1)
        per = {}
        for (s, j), c in zip(rows, cos):
            per.setdefault(s, []).append(float(c))
        for s, cs in per.items():
            res["shards"][s].update(respot_n=len(cs), respot_min_cos=min(cs), respot_mean_cos=float(np.mean(cs)))
            if min(cs) < COS_MIN or np.mean(cs) < COS_MEAN_MIN:
                fails.append(f"shard {s}: re-embed cosine min {min(cs):.4f} mean {np.mean(cs):.4f}")
            print(f"shard {s}: respot n={len(cs)} min_cos {min(cs):.5f} mean_cos {np.mean(cs):.5f}", flush=True)

    res.update(fails=fails, ok=not fails, thresholds={"norm_tol": NORM_TOL, "cos_min": COS_MIN,
                                                      "cos_mean_min": COS_MEAN_MIN})
    dump(res, os.path.join(INDEX, "emb_verify.json"))
    print("VERIFY", "PASS" if not fails else "FAIL", *fails, sep="\n", flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
