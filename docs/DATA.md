# Data: sources, construction and what is (not) in this repository

## Not included

No benchmark questions, answers, passages, constructed contexts, model outputs, grades, trajectories or indexes are
in this repository. BrowseComp-Plus asks that its answers not be published; its queries are distributed encrypted and
are decrypted in memory only (`src/retrieval/common.py`). Everything below is rebuilt from the authorized sources.
`src/manifests/`, `src/data_shared/shared_bcp_v1.json` and `src/external/` contain IDs, family assignments and counts
only. `provenance/shared_v1_sha256.txt` lists the sha256 of every file of the original `shared_v1` build, so a rebuild
can be compared without distributing the files.

## Sources (pinned)

| Source | Revision | Used for |
|---|---|---|
| `Tevatron/browsecomp-plus` (queries, gold / evidence documents) | `144cff8e35b5eaef7e526346aa60774a9deb941f` | BCP questions and evidence labels |
| `Tevatron/browsecomp-plus-corpus` | `b27b02bc3e45511b8b82a13e6f90ce761df726f6` | chunk corpus, BM25 distractor pool |
| Harness-1 split (`pat-jj/harness-1`, `datagen/splits/browsecompplus_splits.json`) | commit `8ac4012167858f6478fb2a8fd840e4550e2af161` | train / reserved / eval roles (`src/external/`) |
| `voidful/MuSiQue` (MuSiQue-Full v1.0 train + dev) | `a7d9f9adf6191604fc67cde318ee1a86fcf7babc` | MuSiQue pairs (train only); dev read only to protect the fresh evaluation pairs |

## Pipeline

1. **Stage-1 manifests** (local, CPU; already included): `src/scripts/reconcile_splits.py` classifies prior exposure
   of every BCP question and joins the Harness-1 split → `manifests/split_manifest_v2.jsonl`;
   `families_and_allocation.py` groups questions into families (shared evidence or near-duplicate text) →
   `families_v2.jsonl`, `families_report.json`, `dev_allocation_v2.json`; `select_musique.py` selects the protected
   fresh MuSiQue evaluation pairs → `musique_fresh_v2.jsonl`. The exposure inputs are private earlier-pilot files.
2. **Chunk corpus and BM25 index** (`src/retrieval/`, CPU, job `build_cpu.sbatch`): 512-token windows with stride 448
   (Qwen3 tokenizer) → `$P/index/chunks_v1/chunks.parquet`; Lucene-style BM25 (k1 = 0.9, b = 0.4) →
   `bm25_csc.npz`. The dense index (`embed_array.sbatch`, Qwen3-Embedding-8B) and the blocking gate
   (`dense_gate.sbatch`, `test_blocking.py`) are Stage-1 infrastructure checks; results in
   `results/RESULTS_stage1.md`.
3. **BCP split** (`src/data_shared/make_bcp_split.py`, local): families whose every member is `h1_train_reserved`,
   excluding any family that touches an evaluation or development question; whole families split 85 / 15 into
   `shared_train` / `shared_val`, stratified by number of gold documents, seed 20261206 →
   `data_shared/shared_bcp_v1.json`.
4. **Shared dataset v1** (`src/data_shared/ds_build.sbatch`, CPU):
   * MuSiQue (`build_musique_shared.py --n 700`): train pairs whose answerable / unanswerable versions differ in at
     least one supporting paragraph; excluded if they share a sub-question ID or supporting paragraph with any
     protected evaluation pair or leak the answer into the unanswerable context; greedy de-duplication so every pair is
     its own family; 15 % to `shared_val`. Conditions: intact = answerable paragraphs; nec = the unanswerable version;
     irr = intact minus k length-matched non-supporting paragraphs; restored = nec + the removed supporting paragraphs.
   * BCP (`cf/build_cf_contexts.py --alloc data_shared/shared_bcp_v1.json`): up to 8 evidence passages plus 3
     distractors from the top-300 BM25 pool; the same four conditions built from the benchmark's evidence / gold
     documents and answer-string visibility (`cf/cf_common.text_contains_answer`).
   * `bcp_manifest.py` writes an IDs-only manifest; `audit_packet.py` writes blinded human-audit packets (the audit was
     not carried out for the reported results).
5. **Automatic label screen** (`gold_support.sbatch`): gpt-oss-20b judges whether the reference is supported by each
   context; disagreements with the construction label are excluded from training data (counted), never reported as
   validation.

Sizes: BCP `shared_train` 416 / `shared_val` 75 questions (72 families); MuSiQue 595 / 105. Track D draws
(question, condition) pairs from `shared_train` of both datasets (pool of 4044).

## Locked evaluation data

The project's locked evaluation cohorts (BCP `bcp_eval`, the 40 / 41 / 40 development allocation, and the fresh
MuSiQue pairs) were **not** used by any experiment in this repository; the MuSiQue builder reads the fresh pair IDs only
to exclude overlaps. Their ID manifests are included unchanged because the dataset construction depends on them.
