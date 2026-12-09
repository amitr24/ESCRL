#!/bin/bash
#SBATCH -J d2x2_sft
#SBATCH -p p_nlp
#SBATCH --constraint=48GBgpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -o @ESCRL_ROOT@/logs/d2x2_sft_%j.out
# Track D 2x2: agent-compatible SFT initialization. Train-only demonstrations (agent_sft_data.py: CPU plan, then the
# frozen-evaluator J filter in the vLLM env), then LoRA SFT with the unchanged BL-1 trainer (venv_train, 1 epoch,
# lr 1e-4, r16/alpha32). --export: ROOT, DLIMIT (train questions per dataset, 0 = all), SFT_STEPS (-1 = 1 epoch),
# SFT_LIMIT (examples, 0 = all).
set -eo pipefail
umask 077
source @ESCRL_ROOT@/bcp.env
export HF_HUB_OFFLINE=1
cd "$P/code/suff1_2x2/suff"
SH=$P/runs/shared_v1; D=$ROOT/agent_sft_data; TL=$P/code/bl1/train/train_lora.py
python -I agent_sft_data.py all "$SH" "$D" --limit "${DLIMIT:-0}"
$P/venv_train/bin/python -I "$TL" --mode lengths --data "$D" --out "$D"
$P/venv_train/bin/python -I "$TL" --mode sft --stem sft --data "$D" --keep-ids "$D/keep_ids.json" --epochs 1   --max-steps "${SFT_STEPS:--1}" --limit "${SFT_LIMIT:-0}" --seed 20261207 --out "$ROOT/agent_sft"
sha256sum "$TL" "$ROOT/agent_sft/adapter/adapter_model.safetensors"
echo D2X2_SFT_DONE
