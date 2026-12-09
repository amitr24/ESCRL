# Reproducing the experiments

These steps re-create the cluster layout used for the reported runs. They start GPU jobs; nothing in this repository
launches anything by itself. Budget (actual A6000 GPU-hours of the original runs, including smoke tests and failures):
Stage-1 dense index ≈ 23 by Slurm accounting (`results/RESULTS_stage1.md` reports ≈ 37 including lost work), BL-1 chain (incl. label screen and SFT/DPO controls) ≈ 21, SUFF-1 Tracks A–C ≈ 6.1, Track D v1 ≈ 7.9, v2 ≈ 10.7, 2x2 8.2,
v3 9.8, v4 8.0.

## 1. Layout

```
$ESCRL_ROOT/                    (= $P in every script)
├── bcp.env                     from env/bcp.env.example
├── env/venv/                   rollout / inference environment (vLLM)
├── venv_train/                 training environment
├── hf_cache/                   Hugging Face cache (models and datasets by pinned revision)
├── code/<snapshot>/            written by tools/rebuild_snapshot.py
├── runs/                       outputs (private: contain benchmark text)
└── logs/                       Slurm logs
```

```bash
export ESCRL_ROOT=/path/to/escrl_root
mkdir -p "$ESCRL_ROOT"/{code,runs,logs,env}
cp env/bcp.env.example "$ESCRL_ROOT/bcp.env"   # set P=$ESCRL_ROOT in the first line
for s in anchor retrieval cf2 bl1 suff1 suff1_2x2 suff1_v3 suff1_v4; do
  python tools/rebuild_snapshot.py $s --root "$ESCRL_ROOT" --out "$ESCRL_ROOT/code/$s"
done
```

Snapshots reference each other through fixed paths: `bl1` is used by the shared-data build and by the 2x2 agent SFT
(`code/bl1/train/train_lora.py`), `cf2` + `retrieval` + `anchor` by the BCP intervention builder. `cf2` is rebuilt
without the CF-1 study files, which are not part of this repository and are not needed by any job below.

## 2. Environments

See [env/README.md](../env/README.md) for the package lists and creation commands. Both environments use Python
3.12.16. The training environment is created by `launch_bl1.sh` (`uv venv` + pinned `transformers`, `trl`, `peft`,
`accelerate`, with the same torch version as the rollout environment).

## 3. Models and data (authorized sources, pinned revisions)

```bash
source "$ESCRL_ROOT/bcp.env"
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28
hf download openai/gpt-oss-20b --revision 6cee5e81ee83917806bbde320786a8fb61efebee
hf download Tevatron/browsecomp-plus --repo-type dataset --revision 144cff8e35b5eaef7e526346aa60774a9deb941f
hf download Tevatron/browsecomp-plus-corpus --repo-type dataset --revision b27b02bc3e45511b8b82a13e6f90ce761df726f6
hf download voidful/MuSiQue musique_full_v1.0_train.jsonl musique_full_v1.0_dev.jsonl --repo-type dataset \
    --revision a7d9f9adf6191604fc67cde318ee1a86fcf7babc
# Stage-1 dense index only:
hf download Qwen/Qwen3-Embedding-8B --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af
```

The BL-1 released checkpoints are downloaded (by revision) inside `launch_bl1.sh`. Then build the retrieval index and
the shared dataset as described in [DATA.md](DATA.md).

## 4. Runs (in the original order)

```bash
cd "$ESCRL_ROOT"
nohup bash code/bl1/launch_bl1.sh            > logs/bl1_launch.log 2>&1 &    # shared_v1, label screen, BL-1, SFT/DPO controls
nohup bash code/suff1/suff/launch_suff1.sh   > logs/suff1_launch.log 2>&1 &  # SUFF-1 Tracks A–C, credit, Track D v1
nohup bash code/suff1/suff/launch_d2.sh      > logs/suff1_d2_launch.log 2>&1 &   # Track D v2
bash code/suff1_2x2/suff/launch_2x2.sh smoke; bash code/suff1_2x2/suff/launch_2x2.sh full   # 2x2
RV=v3 AUTO=1 nohup bash code/suff1_v3/suff/launch_v3.sh smoke > logs/d_v3_smoke_launch.log 2>&1 &   # not ESCRL
RV=v4 AUTO=1 nohup bash code/suff1_v4/suff/launch_v3.sh smoke > logs/d_v4_smoke_launch.log 2>&1 &   # not ESCRL
```

**Track D v1 uses the v1 code.** The `suff1` snapshot holds the v1 Track D files under `suff_v1_backup/` and the v2
versions under `suff/`; `launch_suff1.sh` was run *before* the v2 patch replaced the files in `suff/`. To re-run v1
exactly, copy `suff_v1_backup/{track_d.py,d_trainer.py,suff_d.sbatch,test_suff.py,README_suff1.md}` over
`suff/` in a separate copy of the snapshot before launching. The later code's `--reward v1` (the default) implements
the same reward; the differences are additional logging, new arms and options (see PROVENANCE.md).

Each launcher runs the unit tests, refuses to overwrite an existing run root, submits a small smoke test, and makes
the full runs depend on it. The v3/v4 launcher's `AUTO=1` submits a CPU gate job that starts the full run only if all
smoke jobs completed and their outputs exist.

## 5. Checking a reproduction

Compare `runs/<root>/<ds>/*_results.md` with the files under `experiments/cluster_runs/<root>/` and the summaries in
`results/RESULTS_suff1.md`. Expect differences of the size of the measured run-to-run variance (grounded accuracy
±0.08–0.11 for single runs): rollouts are not bit-reproducible across runs.

## Known gaps

* **Run-to-run nondeterminism.** vLLM sampling with fixed per-request seeds was not reproducible across runs: two runs
  of the identical v2 `term` configuration already differed in first-iteration mean reward (+0.11 vs +0.05) and in
  final grounded accuracy (−0.11 BCP, −0.08 MuSiQue). The grader (gpt-oss, temperature 0) is not batch-invariant.
* **Exposure manifests.** `scripts/reconcile_splits.py` reads the project's earlier private pilot results to classify
  prior exposure; those inputs are not distributable. Its outputs (`src/manifests/`) are included and are what every
  later step reads.
* **Two native segfaults** (2x2 `sft_term`, v4 seed 2) occurred at start-up of the rollout process and were rerun
  unchanged; no cause was found.
* **Gated / licensed inputs.** BrowseComp-Plus and the BL-1 Llama checkpoints require accepting their terms on Hugging
  Face. BL-1 Llama runs were conditional on that download.
* **Retrieval index.** The dense index (`chunks_v1/emb`, Qwen3-Embedding-8B) is the most expensive step; it is needed only for the Stage-1 blocking gate, not for any ESCRL run (Tracks C/D search with BM25 over
  each condition's passages; BCP distractor pools use the BM25 index).
* **Rollout environment package list.** See env/README.md for its status.
