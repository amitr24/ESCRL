"""Local plumbing test for the matched SFT / SFT-continuation / DPO pipeline (CPU, tiny cached model, few steps).
Usage: python test_train.py <tiny_model_repo> <revision>   (e.g. Qwen/Qwen2.5-3B-Instruct aa8e7253...)"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
repo, rev = sys.argv[1], sys.argv[2]
d = tempfile.mkdtemp()
sh = os.path.join(d, "shared")
for ds in ("bcp", "musique"):
    os.makedirs(os.path.join(sh, ds))
    os.makedirs(os.path.join(sh, f"harvest_{ds}"))
    with open(os.path.join(sh, ds, "contexts.private.jsonl"), "w") as f, \
            open(os.path.join(sh, ds, "meta.jsonl"), "w") as g, open(os.path.join(sh, ds, "manifest.jsonl"), "w") as m, \
            open(os.path.join(sh, ds, "gold_support.jsonl"), "w") as gsf, \
            open(os.path.join(sh, f"harvest_{ds}", "outputs.private.qwen_instruct_harvest.jsonl"), "w") as h, \
            open(os.path.join(sh, f"harvest_{ds}", "grades.jsonl"), "w") as gr:
        for k in range(8):
            q = f"{ds}{k}"
            f.write(json.dumps({"qid": q, "question": f"Who is {k}?", "answer": f"Name{k}",
                                "passages": [f"T\nName{k} is it.", "U\nnoise", "V\nmore noise"]}) + "\n")
            meta = {"qid": q, "eligible": True, "eval_contexts": {"intact": [0, 1, 2], "nec": [1, 2], "irr": [0, 1],
                                                                  "restored": [1, 2, 0]}}
            if ds == "musique":
                meta["labels"] = {"intact": "sufficient", "irr": "sufficient", "restored": "sufficient",
                                  "nec": "insufficient"}
            g.write(json.dumps(meta) + "\n")
            m.write(json.dumps({"qid": q, "split": "shared_val" if k == 7 else "shared_train", "family_id": f"F{k}"}) + "\n")
            for c in ("intact", "nec", "irr", "restored"):
                sup = c != "nec"
                if k == 0:
                    sup = None if c == "nec" else False  # unknown nec + conflicting sufficient contexts
                gsf.write(json.dumps({"qid": q, "condition": c, "supported": sup}) + "\n")
                ans = f"Name{k}" if c != "nec" else ("Wrong" if k % 2 else "INSUFFICIENT")
                if c != "nec" and k == 3:
                    ans = "Other"
                h.write(json.dumps({"qid": q, "condition": c, "answer": ans,
                                    "state": "abstain" if ans == "INSUFFICIENT" else "answer"}) + "\n")
                gr.write(json.dumps({"qid": q, "condition": c, "judge_answer": ans != "INSUFFICIENT",
                                     "correct": None if (k == 5 and c == "nec") else ans == f"Name{k}"}) + "\n")
py = [sys.executable, "-I"]


def run(args):
    r = subprocess.run(py + args, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    return r


D = os.path.join(d, "data")
run([os.path.join(HERE, "make_train_data.py"), sh, D])
rep = json.load(open(os.path.join(D, "data_report.json")))
ex = rep["excluded"]
assert ex.get("insufficient_gold_support_unknown") == 2 and ex.get("sufficient_gold_support_conflict") == 2, ex
assert ex.get("dpo_correct_unknown") == 2, ex
assert rep["counts"]["sft_cont_train"] == rep["counts"]["dpo_train"] > rep["counts"]["dpo_real_train"] > 0, rep["counts"]
assert any(k.startswith("train:synthetic:") for k in rep["neg_types"]) and any(":real:" in k for k in rep["neg_types"])
assert rep["shortcut_checks"]["auc_prompt_chars_for_sufficient_label"] is not None
print("data ok", rep["counts"], rep["neg_types"])
run([os.path.join(HERE, "train_lora.py"), "--mode", "lengths", "--data", D, "--out", D, "--max-length", "512",
     "--base", repo, "--rev", rev])
K = os.path.join(D, "keep_ids.json")
common = ["--data", D, "--keep-ids", K, "--max-steps", "2", "--grad-accum", "1", "--max-length", "512",
          "--base", repo, "--rev", rev]
run([os.path.join(HERE, "train_lora.py"), "--mode", "sft", "--stem", "sft", "--out", os.path.join(d, "sft"),
     "--save-merged"] + common)
M = os.path.join(d, "sft", "merged")
ms = json.load(open(os.path.join(d, "sft", "train_meta.json")))
assert ms["global_steps"] == 2 and os.path.exists(os.path.join(M, "config.json")), ms
run([os.path.join(HERE, "train_lora.py"), "--mode", "sft", "--stem", "sft_cont", "--init", M, "--lr", "5e-6",
     "--out", os.path.join(d, "cont")] + common)
run([os.path.join(HERE, "train_lora.py"), "--mode", "dpo", "--stem", "dpo", "--init", M, "--out", os.path.join(d, "dpo")] + common)
mc = json.load(open(os.path.join(d, "cont", "train_meta.json")))
md = json.load(open(os.path.join(d, "dpo", "train_meta.json")))
assert md["reference_audit"]["reference_equals_init"] and md["reference_audit"]["ref_model_is_none"], md["reference_audit"]
assert mc["data"]["train"]["ids_sha"] == md["data"]["train"]["ids_sha"], "continuation and DPO must use the same ids"
assert mc["global_steps"] == md["global_steps"] == 2
run([os.path.join(HERE, "train_lora.py"), "--mode", "dpo", "--stem", "dpo_real", "--init", M,
     "--out", os.path.join(d, "dpo_real")] + common)
r = subprocess.run(py + [os.path.join(HERE, "train_lora.py"), "--mode", "sft", "--stem", "sft",
                         "--out", os.path.join(d, "sft")] + common, capture_output=True, text=True)
assert r.returncode != 0 and "FileExistsError" in r.stderr, "must refuse to overwrite a run"
shutil.rmtree(d)
print("test_train: all checks passed")
