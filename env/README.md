# Environment

Recorded from the cluster on 2026-12-09 (`provenance/`, `env/cluster_*.txt`). Credentials are never stored here;
authenticate to Hugging Face interactively (`hf auth login`) where gated models or datasets require it.

## Hardware and OS

* GPUs: NVIDIA RTX A6000, 48 GB (Ampere GA102GL); nodes with 64 CPU cores and 512 GB–1 TB RAM (`cluster_nodes.txt`).
* OS: openSUSE Leap 16.0, Linux 6.12 (`cluster_system.txt`); Slurm; `uv` 0.13.13.
* Per job: Track D 2 GPUs / 16 CPUs / 128 GB; Tracks A–C, evaluation and grading 1 GPU / 8 CPUs / 64 GB; shared-data
  build CPU only (8 CPUs / 96 GB). GPU 0 of a Track D job runs vLLM (policy rollouts + frozen evaluator), GPU 1 the
  LoRA trainer (16–18 GB peak).

## Python environments

Both use CPython 3.12.16 (uv-managed).

| Environment | Path | Purpose | Package list |
|---|---|---|---|
| rollout / inference | `$ESCRL_ROOT/env/venv` | vLLM inference for every model role, extraction, J / LL scoring, gpt-oss grading, analysis | `requirements-rollout.txt` |
| training | `$ESCRL_ROOT/venv_train` | LoRA SFT / DPO (`train/train_lora.py`), Track D trainer (`suff/d_trainer.py`) | `requirements-train.txt` |

The training environment was created by `src/launch_bl1.sh`:

```bash
uv venv --python 3.12 $P/venv_train
uv pip install --python $P/venv_train/bin/python "torch==<rollout torch version>" transformers==5.20.2 trl==1.14.2 \
    peft==0.21.3 accelerate==1.15.0 datasets
```

Recorded in both environments: torch 2.14.0+cu130 (CUDA 13.0, cuDNN 9.24.0). Key packages:

| Package | rollout (`env/venv`) | training (`venv_train`) |
|---|---|---|
| vllm | 0.34.0 | – |
| transformers | 5.22.2 | 5.20.2 |
| trl / peft / accelerate | – | 1.14.2 / 0.21.3 / 1.15.0 |
| numpy | 2.3.5 | 2.5.5 |
| tiktoken / PyStemmer / scipy / pyarrow | 0.14.0 / 3.1.0 / 1.18.1 / 26.0.1 | – / – / – / 26.0.1 |

The two environments pin different `transformers` and `numpy` versions; keep them separate. The NVIDIA driver
version was not recorded in the job logs (`nvidia-smi` was never logged), so it is not pinned here; any driver that
supports CUDA 13.0 should load these wheels. Model and dataset revisions present in the cluster cache:
`provenance/hf_snapshots.txt`.

To recreate either environment exactly: `uv venv --python 3.12.16 <path> && uv pip install --python <path>/bin/python
-r env/requirements-<name>.txt` (CUDA 13 wheels; use the PyTorch / vLLM wheel index matching your driver).

The CPU unit tests were also run locally with Python 3.10. They need `numpy`, `scipy`, `pyarrow` and `PyStemmer` for
the retrieval tests and `tiktoken` for the anchor test. `json5` is optional: the AWA tool-call parser falls back to
`ast.literal_eval` without it, and it is not installed in either cluster environment.
