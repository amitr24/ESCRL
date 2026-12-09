# Code provenance: cluster snapshots vs this repository

## How the code was captured

On 2026-12-09 a read-only export of the cluster project directory recorded the sha256 of every file under
`$ESCRL_ROOT/code/` (`provenance/cluster_code_sha256.txt`, 239 files) and archived the files themselves. The
repository was staged from that archive, not from the local working copy. `provenance/snapshots/<snapshot>.sha256`
lists each snapshot; `provenance/snapshot_report.json` records, per file, whether it is identical to `src/`, identical
up to line endings, stored as a historical override, or excluded.

Two mechanical transformations were applied, and both are reversed by `tools/rebuild_snapshot.py`:

1. The cluster root `/mnt/nlpgpu-io1/data/amitr24/bcp_gpu_v2` was replaced by `@ESCRL_ROOT@` (Slurm `-o` paths,
   `source …/bcp.env` lines, two default paths in `suff/track_d.py` and `retrieval/common.py`).
2. Line endings were normalized to LF. On the cluster, up to 9 files per snapshot still had CRLF (they had been copied
   from Windows without conversion; Python and bash read them identically). The report lists them under `crlf`.

`python tools/rebuild_snapshot.py --check-all` rebuilds every included snapshot with the original root and CRLF
restored and compares all files with the recorded hashes:

```
anchor 1/1, bl1 31/31, cf2 3/3 (7 excluded), retrieval 15/15, suff1 34/34, suff1_2x2 33/33, suff1_v3 37/37,
suff1_v4 37/37 files match the cluster sha256
```

## Snapshots

| Snapshot | Used by | Relation to `src/` |
|---|---|---|
| `suff1_v4` | Track D v4 (final code) | `src/suff`, `src/baselines` `*.py`, `src/cf/cf_common.py`, `src/anchor/anchor_rule.py` are this snapshot; only the three `*.pre_fix*` backups are stored as overrides |
| `suff1_v3` | Track D v3 | differs in `track_d.py`, `d2x2_analyze.py`, `v3_rescore.py`, `test_suff.py`, `launch_v3.sh`, `v3_rl.sbatch`, `v3_grade.sbatch` (v4 added the v4 reward, analysis pools and the `RV` parameter) |
| `suff1_2x2` | Track D 2x2 | differs in `track_d.py` (no v3/v4 rewards, no `--seed-offset`), `d2x2_analyze.py`, `test_suff.py`; no v3 files |
| `suff1` | SUFF-1 Tracks A–C, Track D v1 (`suff_v1_backup/`), Track D v2 (`suff/`) | `suff/` = v2 versions of `track_d.py`, `d_trainer.py`, `test_suff.py`, `README_suff1.md`; `suff_v1_backup/` = the v1 versions plus `suff_d.sbatch` (v1 had no `REWARD` variable) |
| `bl1` | shared dataset v1, label screen, BL-1, SFT/DPO controls, agent-SFT trainer | identical except `baselines/bl_summarize.py` (later versions also treat `ag_*` methods as agents) |
| `cf2` | BCP intervention builder (`build_cf_contexts.py`, `cf_common.py`, `cf_build.sbatch`) | identical; the 7 CF-1 study files are excluded |
| `retrieval`, `anchor` | index, blocking gate; anchor helpers | identical |
| `bl1_v4`, `cf` | not used by any reported result | excluded (pre-smoke BL-1 backup; CF-1 v1 study) |

## Discrepancies between the local working copy and the cluster

The local working copy (`gpu_v2/` in the original project folder) was compared with every snapshot after normalizing
line endings:

* **Final code:** all local `suff/`, `baselines/`, `cf/cf_common.py`, `anchor/anchor_rule.py`, `train/`, `data_shared/`,
  `retrieval/` files are identical to the latest cluster snapshots (`suff1_v4`, `bl1`, `cf2`, `retrieval`). No
  local-only code change affects any run.
* **Cluster-only history** (not present locally): the v1 Track D files (`suff1/suff_v1_backup/`), the 2x2 and v3
  versions of `track_d.py` / `d2x2_analyze.py` / `test_suff.py`, and three pre-patch backups created when patches were
  applied on the cluster during the 2x2 smoke tests (`d2x2_analyze.py.pre_fix1`, `agent_sft_data.py.pre_fix2`,
  `test_suff.py.pre_fix2`). All are preserved under `provenance/overrides/`.
* **Older baseline version on the cluster:** `bl1_v4/` holds a pre-smoke BL-1 version (stricter answer parser, invalid
  output gated rather than reported); the reported BL-1 results come from `bl1`.
* **Slurm scripts:** local `cf/*.sbatch` point at `code/cf`; the cluster `cf2` copies (used for the shared-data build)
  point at `code/cf2`. The repository uses the cluster versions.
* **Local-only files** added to the repository: documentation (`baselines/README.md`, `anchor/ANCHOR_RULE.md`),
  the anchor unit test and its token fixture, and the Stage-1 scripts and manifests (run locally, not on the cluster).

## Behavioural differences between code versions (Track D)

All later versions are supersets of the earlier ones: they add arms (`j`), rewards (`v2`–`v4`), options
(`--init-adapter`, `--adapter`, `--tag`, `--judge`, `--seed-offset` with default 0) and logging (`traj_log.jsonl`,
`groups_distinct_R`, extra config keys). The defaults reproduce the earlier behaviour: `--reward v1` is the default;
`--seed-offset 0` leaves the rollout seeds unchanged; the v2 reward values are unchanged in the v3/v4 code
(`v3_rescore.py` recomputes the logged v2/v3/v4 rewards of every logged rollout with 0 mismatches). The trainer
(`d_trainer.py`) changed only to add `--init-adapter`. For exact re-runs, use the snapshot of the experiment.

## Excluded from the repository (kept in private storage)

Model weights, adapters and checkpoints; `hf_cache`; the retrieval indexes; all `runs/*` outputs with benchmark text
(`contexts.private.jsonl`, `outputs.private.*`, `grades.jsonl`, `traj_log.jsonl`, `batch_*.jsonl`, Track A raw
extractions); Slurm logs; the project's internal communication log and planning documents; the CF-1 study code and
results; earlier pilot projects. The export archive and its checksum are kept outside the repository.
