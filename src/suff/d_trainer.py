"""Track D LoRA policy-gradient worker (runs in venv_train on its own GPU; the rollout driver runs vLLM on another).

File handshake in <work>:
  adapter_k/OK            written by this worker after saving the LoRA adapter used for rollout iteration k
  batch_k.jsonl + .READY  written by the driver: one JSON header {"n_total": N} then records
                          {"prompt_ids": [...], "action_ids": [...], "adv": float} (one per policy action, adv != 0)
  STOP                    written by the driver when training is over
Update (one optimizer step per iteration, on-policy): loss = - sum_actions adv * mean_token_logp(action) / n_total,
i.e. REINFORCE with group-normalized terminal advantages plus per-search-action shaping (computed by the driver).
Resumable: restarts from the newest adapter_k/OK and opt_latest.pt.
--init-adapter DIR (2x2 follow-up): adapter_0 = that LoRA (agent SFT; must be r16/alpha32 on the same modules) instead
of the zero-initialized LoRA. The optimizer starts fresh either way; the load is verified and logged.
Usage: <venv_train python> -I d_trainer.py <work> --iters N [--lr 3e-5] [--init-adapter DIR] [--fake]
"""
import argparse
import glob
import json
import os
import time

BASE, REV = "Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def latest(work):
    ks = [int(os.path.basename(os.path.dirname(p)).split("_")[1]) for p in glob.glob(os.path.join(work, "adapter_*", "OK"))]
    return max(ks) if ks else None


def wait(path, work, poll=2.0):
    while not os.path.exists(path):
        if os.path.exists(os.path.join(work, "STOP")):
            return False
        time.sleep(poll)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--iters", type=int, required=True)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--rev", default=REV)
    ap.add_argument("--init-adapter")
    a = ap.parse_args()
    log = open(os.path.join(a.work, "trainer_log.jsonl"), "a")
    k0 = latest(a.work)
    if a.fake:
        k = 0 if k0 is None else k0
        if k0 is None:
            os.makedirs(os.path.join(a.work, "adapter_0"), exist_ok=True)
            log.write(json.dumps({"init": True, "init_adapter": a.init_adapter, "fake": True}) + "\n")
            open(os.path.join(a.work, "adapter_0", "OK"), "w").close()
        while k < a.iters:
            if not wait(os.path.join(a.work, f"batch_{k}.READY"), a.work):
                break
            lines = open(os.path.join(a.work, f"batch_{k}.jsonl")).read().splitlines()
            d = os.path.join(a.work, f"adapter_{k + 1}")
            os.makedirs(d, exist_ok=True)
            log.write(json.dumps({"iter": k, "n_records": len(lines) - 1, "fake": True}) + "\n")
            log.flush()
            open(os.path.join(d, "OK"), "w").close()
            k += 1
        return
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(a.base, revision=a.rev,
                                                 dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32).to(dev)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=TARGETS))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
    if k0 is None:
        k = 0
        init = {"init": True, "init_adapter": a.init_adapter}
        if a.init_adapter:
            cfg = json.load(open(os.path.join(a.init_adapter, "adapter_config.json")))
            assert cfg.get("r") == 16 and cfg.get("lora_alpha") == 32 and                 set(cfg.get("target_modules") or []) == set(TARGETS), f"incompatible init adapter config {cfg}"
            sd = load_file(os.path.join(a.init_adapter, "adapter_model.safetensors"))
            res = set_peft_model_state_dict(model, sd)
            unexpected = list(getattr(res, "unexpected_keys", []) or [])
            missing_lora = [x for x in (getattr(res, "missing_keys", []) or []) if "lora_" in x]
            assert not unexpected and not missing_lora, f"init adapter load: {unexpected[:3]} {missing_lora[:3]}"
            bs = [p.detach().float().abs().mean().item() for n, p in model.named_parameters() if "lora_B" in n]
            init.update({"n_tensors": len(sd), "lora_B_absmean": sum(bs) / max(1, len(bs)),
                         "base_rank": cfg.get("r"), "alpha": cfg.get("lora_alpha")})
            assert init["lora_B_absmean"] > 0, "init adapter has zero lora_B (not trained?)"
        log.write(json.dumps(init) + "\n")
        log.flush()
        model.save_pretrained(os.path.join(a.work, "adapter_0"))
        open(os.path.join(a.work, "adapter_0", "OK"), "w").close()
    else:
        k = k0
        set_peft_model_state_dict(model, load_file(os.path.join(a.work, f"adapter_{k}", "adapter_model.safetensors")))
        op = os.path.join(a.work, "opt_latest.pt")
        if os.path.exists(op):
            st = torch.load(op, map_location=dev)
            if st.get("iter") == k:
                opt.load_state_dict(st["opt"])
        print("resumed at", k, flush=True)
    while k < a.iters:
        if not wait(os.path.join(a.work, f"batch_{k}.READY"), a.work):
            break
        t0 = time.time()
        lines = open(os.path.join(a.work, f"batch_{k}.jsonl")).read().splitlines()
        hdr = json.loads(lines[0])
        recs = [json.loads(l) for l in lines[1:]]
        n_total = max(1, hdr["n_total"])
        model.train()
        opt.zero_grad(set_to_none=True)
        tot, mlp, ntok = 0.0, 0.0, 0
        for r in recs:
            ids = r["prompt_ids"] + r["action_ids"]
            n = len(r["action_ids"])
            if n == 0:
                continue
            x = torch.tensor([ids], device=dev)
            out = model(input_ids=x, logits_to_keep=n + 1)
            lg = out.logits[0, :n].float()
            tgt = torch.tensor(r["action_ids"], device=dev)
            lp = torch.log_softmax(lg, -1).gather(1, tgt[:, None]).squeeze(1)
            loss = -float(r["adv"]) * lp.mean() / n_total
            loss.backward()
            tot += float(loss)
            mlp += float(lp.sum())
            ntok += n
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip)) if recs else 0.0
        opt.step()
        d = os.path.join(a.work, f"adapter_{k + 1}")
        model.save_pretrained(d)
        torch.save({"iter": k + 1, "opt": opt.state_dict()}, os.path.join(a.work, "opt_latest.pt"))
        open(os.path.join(d, "OK"), "w").close()
        log.write(json.dumps({"iter": k, "n_records": len(recs), "n_total": n_total, "loss": tot, "grad_norm": gn,
                              "mean_action_logp": mlp / max(1, ntok), "action_tokens": ntok,
                              "seconds": round(time.time() - t0, 1),
                              "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
                              if dev.type == "cuda" else 0.0}) + "\n")
        log.flush()
        k += 1
    print("trainer done", k, flush=True)


if __name__ == "__main__":
    main()
