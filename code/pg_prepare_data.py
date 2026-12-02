"""Part 2, data: training tokens for the students, the distillation probe, and held-out evaluation sets.

Writes into --out (default /workspace/pg/data):
  train_shard.bin            first shard of EleutherAI/pile-standard-pythia-preshuffled (uint16, 2049-token rows)
  target_probe_1024x512.npy  1,024 sequences x 512 tokens, from rows far beyond any student's training range
                             (Steindl's probe is 2*d_S = 1,024 examples from the training distribution)
  eval_pileval_1024x256.npy  the Pile-validation probe (A3 file, copied); never used for training or targets
  eval_wikitext.npy          WikiText-103 test, tokenised (1-D)
  eval_gsm8k.npy             GSM8K test questions + answers, tokenised (1-D): a shifted domain
  blimp.json                 BLiMP minimal pairs, tokenised (all 67 paradigms)
  data_report.json           sizes and a decoded sample, to check the shard reads as text

  python pg_prepare_data.py --pileval probe_tokens_pile-val_1024x256.npy
  python pg_prepare_data.py --offline-test --out /tmp/pg_data
"""
import argparse
import json
import os
import shutil

import numpy as np

SEQ = 2049
PROBE_ROW = 3_000_000          # target-probe rows start here (students train on rows < 300k)


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")


def get_shard(out):
    from huggingface_hub import HfApi, hf_hub_download
    repo = "EleutherAI/pile-standard-pythia-preshuffled"
    files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".bin")]
    first = sorted(files)[0]
    print(f"downloading {repo}/{first} (about 29 GB) ...", flush=True)
    path = hf_hub_download(repo, first, repo_type="dataset", local_dir=os.path.join(out, "hf"))
    target = os.path.join(out, "train_shard.bin")
    if not os.path.exists(target):
        os.symlink(path, target)
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/pg/data")
    ap.add_argument("--pileval", default="probe_tokens_pile-val_1024x256.npy")
    ap.add_argument("--offline-test", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {}

    if a.offline_test:
        rng = np.random.default_rng(0)
        rows = PROBE_ROW // 1000 + 2048
        shard = os.path.join(a.out, "train_shard.bin")
        rng.integers(0, 50000, size=rows * SEQ, dtype=np.uint16).tofile(shard)
        np.save(os.path.join(a.out, "eval_pileval_1024x256.npy"), rng.integers(0, 50000, (64, 256)))
        np.save(os.path.join(a.out, "eval_wikitext.npy"), rng.integers(0, 50000, 20000))
        np.save(os.path.join(a.out, "eval_gsm8k.npy"), rng.integers(0, 50000, 8000))
        pairs = [{"paradigm": f"p{k}", "good": rng.integers(0, 50000, 8).tolist(), "bad": rng.integers(0, 50000, 8).tolist()} for k in range(40)]
        json.dump(pairs, open(os.path.join(a.out, "blimp.json"), "w"))
        probe_row = PROBE_ROW // 1000
    else:
        shard = get_shard(a.out)
        shutil.copy(a.pileval, os.path.join(a.out, "eval_pileval_1024x256.npy"))
        probe_row = PROBE_ROW
        tok = tokenizer()
        from datasets import load_dataset
        wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
        ids = tok("".join(wt["text"]))["input_ids"]
        np.save(os.path.join(a.out, "eval_wikitext.npy"), np.array(ids, dtype=np.int32))
        gs = load_dataset("openai/gsm8k", "main", split="test")
        text = "\n\n".join(q + "\n" + s for q, s in zip(gs["question"], gs["answer"]))
        np.save(os.path.join(a.out, "eval_gsm8k.npy"), np.array(tok(text)["input_ids"], dtype=np.int32))
        from datasets import get_dataset_config_names
        pairs = []
        for cfg in get_dataset_config_names("nyu-mll/blimp"):
            for ex in load_dataset("nyu-mll/blimp", cfg, split="train"):
                pairs.append({"paradigm": cfg, "good": tok(ex["sentence_good"])["input_ids"],
                              "bad": tok(ex["sentence_bad"])["input_ids"]})
        json.dump(pairs, open(os.path.join(a.out, "blimp.json"), "w"))
        report["wikitext_tokens"], report["gsm8k_tokens"], report["blimp_pairs"] = len(ids), int(len(tok(text)["input_ids"])), len(pairs)

    data = np.memmap(shard, dtype=np.uint16, mode="r")
    n_rows = data.shape[0] // SEQ
    rows = np.asarray(data[: n_rows * SEQ]).reshape(n_rows, SEQ) if a.offline_test else np.memmap(shard, dtype=np.uint16, mode="r", shape=(n_rows, SEQ))
    report["shard_rows"] = int(n_rows)
    report["max_token_first_10k_rows"] = int(np.asarray(rows[:10000]).max())
    if probe_row + 1024 > n_rows:
        raise SystemExit(f"shard has only {n_rows} rows; lower PROBE_ROW")
    probe = np.asarray(rows[probe_row:probe_row + 1024, :512]).astype(np.int64)
    np.save(os.path.join(a.out, "target_probe_1024x512.npy"), probe)
    if not a.offline_test:
        tok = tokenizer()
        report["decoded_row0"] = tok.decode(np.asarray(rows[0, :120]).tolist())
        report["decoded_probe0"] = tok.decode(probe[0, :120].tolist())
        print("row 0 decodes as:\n", report["decoded_row0"][:400], "\n(if this is not readable text, the shard layout is wrong: stop)")
    json.dump(report, open(os.path.join(a.out, "data_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("decoded")}, indent=1))


if __name__ == "__main__":
    main()
