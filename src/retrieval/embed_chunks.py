"""Embed chunk passages with Qwen3-Embedding-8B (vLLM pooling runner), L2-normalized, float16.

Shard mode: chunks are split into --nshards contiguous shards; shard s writes INDEX/emb/emb_{s:03d}.npy
(rows = that shard's chunk ids in order) and resumes from INDEX/emb/emb_{s:03d}.progress.json.
Probe mode (--probe N): embeds N seeded-random chunks, writes INDEX/embed_probe.json with throughput
and an estimate of total A6000-hours; no index files are written.

Usage: python -I embed_chunks.py --shard S --nshards K
       python -I embed_chunks.py --probe 20000
"""
import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

from common import INDEX, REVS, dump, load_corpus, snap  # noqa: E402

DIM = 4096
BLOCK = 16384


def make_llm(mem=0.9):
    from vllm import LLM
    kw = dict(model=snap("embedder"), max_model_len=2048, gpu_memory_utilization=mem, dtype="bfloat16",
              enforce_eager=False)
    try:
        return LLM(runner="pooling", **kw)
    except TypeError:
        return LLM(task="embed", **kw)


def embed(llm, texts):
    out = llm.embed(texts, use_tqdm=False)
    v = np.asarray([o.outputs.embedding for o in out], dtype=np.float32)
    assert v.shape[1] == DIM, v.shape
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v.astype(np.float16)


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int)
    ap.add_argument("--nshards", type=int)
    ap.add_argument("--probe", type=int, default=0)
    a = ap.parse_args()
    _, texts, _ = load_corpus()
    ch = pq.read_table(os.path.join(INDEX, "chunks.parquet"), columns=["doc_idx", "start", "end", "n_tok"])
    di, st, en, nt = (ch.column(c).to_numpy() for c in ("doc_idx", "start", "end", "n_tok"))
    text = lambda i: texts[di[i]][st[i]:en[i]]
    if not a.probe:
        lo, hi = (int(x) for x in np.array_split(np.arange(len(di)), a.nshards)[a.shard][[0, -1]])
        hi += 1   # plain ints: a numpy-int shape is written into the .npy header as np.int64(...), unreadable on resume
        d = os.path.join(INDEX, "emb")
        os.makedirs(d, exist_ok=True)
        path, prog = os.path.join(d, f"emb_{a.shard:03d}.npy"), os.path.join(d, f"emb_{a.shard:03d}.progress.json")
        state = json.load(open(prog)) if os.path.exists(prog) else {}
        if state.get("complete") and state.get("done") == hi - lo:
            print(f"shard {a.shard}/{a.nshards}: already complete ({hi - lo} chunks)", flush=True)
            return
    t0 = time.time()
    llm = make_llm()
    load_s = time.time() - t0
    # Shards 2 and 6 of job 183286 segfaulted inside the cyclic GC (gc_collect_main/visit_decref) mid-run.
    # Freeze everything allocated during model load so the collector no longer traverses it.
    gc.collect()
    gc.freeze()

    if a.probe:
        ids = np.sort(np.random.default_rng(7).choice(len(di), size=min(a.probe, len(di)), replace=False))
        embed(llm, [text(i) for i in ids[:256]])            # warm-up (compile/cuda graphs)
        t = time.time()
        v = embed(llm, [text(i) for i in ids])
        dt = time.time() - t
        tok = int(nt[ids].sum())
        tps = tok / dt
        total = int(nt.sum())
        # sanity: a passage is closer to itself than to other passages
        sims = v[:200].astype(np.float32) @ v[:200].astype(np.float32).T
        res = {"embedder_revision": REVS["embedder"][1], "probe_chunks": int(len(ids)), "probe_tokens": tok,
               "seconds": round(dt, 1), "tokens_per_s": round(tps), "chunks_per_s": round(len(ids) / dt, 1),
               "load_s": round(load_s, 1), "total_chunk_tokens": total,
               "est_gpu_hours_total": round(total / tps / 3600, 2),
               "norm_check": float(np.abs(np.linalg.norm(v.astype(np.float32), axis=1) - 1).max()),
               "offdiag_sim_mean": float((sims.sum() - np.trace(sims)) / (200 * 199))}
        dump(res, os.path.join(INDEX, "embed_probe.json"))
        print(json.dumps(res, indent=1), flush=True)
        return

    done = state.get("done", 0)
    mm = np.lib.format.open_memmap(path, mode="r+" if done else "w+", dtype=np.float16, shape=(hi - lo, DIM))
    print(f"shard {a.shard}/{a.nshards}: chunks [{lo},{hi}), resuming at {done}", flush=True)
    while done < hi - lo:
        b = min(done + BLOCK, hi - lo)
        t = time.time()
        mm[done:b] = embed(llm, [text(i) for i in range(lo + done, lo + b)])
        mm.flush()
        rate = (b - done) / max(time.time() - t, 1e-9)
        done = b
        dump({"done": int(done), "lo": int(lo), "hi": int(hi)}, prog)
        print(f"{done}/{hi - lo} ({rate:.0f} chunks/s)", flush=True)
    del mm
    dump({"done": int(done), "lo": int(lo), "hi": int(hi), "complete": True}, prog)
    print(f"shard {a.shard}/{a.nshards}: complete", flush=True)


if __name__ == "__main__":
    main()
    # vLLM's engine teardown at interpreter exit can segfault after all work is saved;
    # every output is flushed and closed by now, so exit without running that teardown.
    sys.stdout.flush()
    os._exit(0)
