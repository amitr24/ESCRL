"""Matched LoRA training (revised per CHATGPT-20261206-BL1-REVIEW item 4).

Arms (all Qwen2.5-7B-Instruct, LoRA r=16/alpha=32/dropout 0.05 on all linear projections, same seed, batch geometry,
max_length; the same example IDs, fixed beforehand by `--mode lengths`):
  SFT           --mode sft  --stem sft                     from the base model
  SFT+SFT-cont  --mode sft  --stem sft_cont --init SFT     same examples, steps and lr as the DPO stage
  SFT+DPO       --mode dpo  --stem dpo      --init SFT     reference = merged SFT (adapter disabled)
  SFT+DPO-real  --mode dpo  --stem dpo_real --init SFT     real negatives only (sensitivity)
`--mode lengths` writes keep_ids.json: SFT ids whose prompt+target fit max_length and DPO ids whose prompt+chosen and
prompt+rejected both fit; every arm trains on those lists (never truncated), so exclusions are identical across arms.
For DPO the run records a reference audit: no separate ref model, a PEFT policy, and a base-weight checksum equal to
the --init checkpoint's.
Writes <out>/adapter, optional <out>/merged, <out>/train_meta.json.
"""
import argparse
import hashlib
import json
import os
import time

QWEN = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
PROBE = "model.layers.0.mlp.down_proj.weight"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lengths", "sft", "dpo"], required=True)
    ap.add_argument("--stem", help="data file stem: sft | sft_cont | dpo | dpo_real")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-ids", help="keep_ids.json from --mode lengths")
    ap.add_argument("--base", default=QWEN[0])
    ap.add_argument("--rev", default=QWEN[1])
    ap.add_argument("--init", help="merged SFT model directory (continuation / DPO start and DPO reference)")
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--save-merged", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N kept examples only (smoke)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.base, revision=a.rev)

    def count(msgs):
        return len(tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)["input_ids"])

    def jl(p):
        return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

    if a.mode == "lengths":
        os.makedirs(a.out, exist_ok=True)
        keep, rep = {}, {}
        for s in ("train", "val"):
            sft = jl(os.path.join(a.data, f"sft_{s}.jsonl"))
            dpo = jl(os.path.join(a.data, f"dpo_{s}.jsonl"))
            ks = [x["id"] for x in sft if count(x["prompt"] + x["completion"]) <= a.max_length]
            kd = [x["id"] for x in dpo if max(count(x["prompt"] + x["chosen"]), count(x["prompt"] + x["rejected"]))
                  <= a.max_length]
            keep[f"sft_{s}"], keep[f"dpo_{s}"] = ks, kd
            rep[s] = {"sft": [len(sft), len(ks)], "dpo": [len(dpo), len(kd)]}
        with open(os.path.join(a.out, "keep_ids.json"), "x") as f:
            json.dump({"max_length": a.max_length, "ids": keep, "counts_before_after": rep}, f)
        print(json.dumps(rep))
        return

    import torch
    import transformers
    import trl
    import peft
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM

    os.makedirs(a.out, exist_ok=False)
    cuda = torch.cuda.is_available()
    src, rev = (a.init, None) if a.init else (a.base, a.rev)
    model = AutoModelForCausalLM.from_pretrained(src, revision=rev, dtype=torch.bfloat16 if cuda else torch.float32,
                                                 attn_implementation="sdpa")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    keep = json.load(open(a.keep_ids))["ids"] if a.keep_ids else None
    group = "sft" if a.stem == "sft" else "dpo"   # sft_cont / dpo / dpo_real share the DPO id list
    data, kept = {}, {}
    for s in ("train", "val"):
        rows = jl(os.path.join(a.data, f"{a.stem}_{s}.jsonl"))
        n0 = len(rows)
        if keep is not None:
            ok = set(keep[f"{group}_{s}"])
            rows = [x for x in rows if x["id"] in ok]
        if a.limit:
            rows = rows[:a.limit]
        cols = ["prompt", "completion"] if a.mode == "sft" else ["prompt", "chosen", "rejected"]
        kept[s] = {"in_file": n0, "used": len(rows),
                   "ids_sha": hashlib.sha256(",".join(x["id"] for x in rows).encode()).hexdigest()[:12]}
        data[s] = Dataset.from_list([{c: x[c] for c in cols} for x in rows])
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    common = dict(output_dir=os.path.join(a.out, "trainer"), per_device_train_batch_size=1,
                  per_device_eval_batch_size=1, gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs,
                  max_steps=a.max_steps, lr_scheduler_type="cosine", warmup_steps=0.03, logging_steps=5,
                  save_strategy="no", eval_strategy="no", bf16=cuda, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, seed=a.seed, data_seed=a.seed,
                  report_to=[], max_length=a.max_length, use_cpu=not cuda)
    audit = {}
    if a.mode == "sft":
        cfg = trl.SFTConfig(learning_rate=a.lr or 1e-4, completion_only_loss=True, **common)
        tr = trl.SFTTrainer(model=model, args=cfg, train_dataset=data["train"], eval_dataset=data["val"],
                            processing_class=tok, peft_config=lora)
    else:
        assert a.init, "DPO must start from the merged SFT checkpoint (--init)"
        cfg = trl.DPOConfig(learning_rate=a.lr or 5e-6, beta=a.beta, loss_type="sigmoid", **common)
        tr = trl.DPOTrainer(model=model, ref_model=None, args=cfg, train_dataset=data["train"], eval_dataset=data["val"],
                            processing_class=tok, peft_config=lora)
        import glob as _g
        from safetensors import safe_open
        ref_sum = None
        for fpath in _g.glob(os.path.join(a.init, "*.safetensors")):
            with safe_open(fpath, framework="pt") as f:
                if PROBE in f.keys():
                    ref_sum = float(f.get_tensor(PROBE).float().sum())
        cur = [p for n, p in tr.model.named_parameters() if n.endswith("layers.0.mlp.down_proj.base_layer.weight")]
        cur_sum = float(cur[0].detach().float().sum()) if cur else None
        audit = {"ref_model_is_none": getattr(tr, "ref_model", None) is None,
                 "policy_is_peft": isinstance(tr.model, peft.PeftModel), "probe": PROBE,
                 "init_checksum": ref_sum, "policy_base_checksum": cur_sum,
                 "reference_equals_init": ref_sum is not None and cur_sum is not None
                 and abs(ref_sum - cur_sum) <= 1e-3 * max(1.0, abs(ref_sum))}
        assert audit["reference_equals_init"] and audit["ref_model_is_none"] and audit["policy_is_peft"], audit
    res = tr.train()
    ev = tr.evaluate() if len(data["val"]) else {}
    tr.model.save_pretrained(os.path.join(a.out, "adapter"))
    meta = {"mode": a.mode, "stem": a.stem, "base": a.base, "rev": a.rev, "init": a.init, "max_length": a.max_length,
            "epochs": a.epochs, "max_steps": a.max_steps, "lr": cfg.learning_rate,
            "beta": a.beta if a.mode == "dpo" else None, "grad_accum": a.grad_accum, "seed": a.seed,
            "lora": {"r": 16, "alpha": 32, "dropout": 0.05}, "keep_ids": a.keep_ids, "data": kept,
            "reference_audit": audit, "train": {k: float(v) for k, v in res.metrics.items()},
            "eval": {k: float(v) for k, v in ev.items() if isinstance(v, (int, float))},
            "global_steps": int(tr.state.global_step), "log_history_tail": tr.state.log_history[-5:],
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "trl": trl.__version__,
                         "peft": peft.__version__},
            "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
            "max_memory_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else None}
    if a.save_merged:
        merged = tr.model.merge_and_unload()
        merged.save_pretrained(os.path.join(a.out, "merged"), safe_serialization=True)
        tok.save_pretrained(os.path.join(a.out, "merged"))
        meta["merged"] = os.path.join(a.out, "merged")
    meta["seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(os.path.join(a.out, "train_meta.json"), "w"), indent=1, default=str)
    print(json.dumps({k: meta[k] for k in ("mode", "stem", "data", "reference_audit", "train", "eval", "global_steps",
                                           "seconds", "max_memory_gb")}, default=str), flush=True)


if __name__ == "__main__":
    main()
