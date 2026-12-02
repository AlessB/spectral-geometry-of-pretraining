"""Part 2, evaluation of one trained student (or a reference model): held-out language modelling,
BLiMP, and the student's features on the evaluation probe (saved for the geometry comparisons).

Endpoints (never the training loss alone; Park et al. saw relational KD trade other domains away):
  loss_pileval   mean next-token loss on the Pile-validation probe (1,024 x 256), never trained on
  loss_wikitext  WikiText-103 test, 2,048-token windows
  loss_gsm8k     GSM8K test text (a shifted domain: maths word problems)
  blimp          accuracy on BLiMP minimal pairs (all paradigms), plus per paradigm
  eval_feats.npz penultimate-block features on the evaluation probe: 'mean' and 'tok' views

  python pg_eval.py --run /workspace/pg/runs/gram_tok_joint_s0_lam1
  python pg_eval.py --hf EleutherAI/pythia-410m --name teacher410m      # reference rows
  python pg_eval.py --all                                                # every finished run without eval.json
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as Fn

from pg_common import load_model, probe_views


@torch.no_grad()
def lm_loss_windows(model, ids, device, window=2048, max_windows=300, batch=8):
    ids = np.asarray(ids, dtype=np.int64)
    n = (len(ids) - 1) // window
    starts = [i * window for i in range(min(n, max_windows))]
    if not starts:
        return float("nan")
    tot, cnt = 0.0, 0
    for s in range(0, len(starts), batch):
        x = torch.as_tensor(np.stack([ids[st:st + window + 1] for st in starts[s:s + batch]]), device=device)
        logits = model(x[:, :-1]).logits.float()
        nll = Fn.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
        tot += nll.item(); cnt += x[:, 1:].numel()
    return tot / cnt


@torch.no_grad()
def lm_loss_rows(model, rows, device, batch=32):
    tot, cnt = 0.0, 0
    for s in range(0, len(rows), batch):
        x = torch.as_tensor(rows[s:s + batch], dtype=torch.long, device=device)
        logits = model(x[:, :-1]).logits.float()
        tot += Fn.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        cnt += x[:, 1:].numel()
    return tot / cnt


@torch.no_grad()
def blimp(model, pairs, device, eos=0, batch=64):
    """Sum of token log-probabilities of each sentence (after an end-of-text token); good > bad counts."""
    def scores(seqs):
        out = []
        for s in range(0, len(seqs), batch):
            chunk = [[eos] + q for q in seqs[s:s + batch]]
            T = max(len(q) for q in chunk)
            x = torch.full((len(chunk), T), eos, dtype=torch.long)
            mask = torch.zeros((len(chunk), T - 1))
            for i, q in enumerate(chunk):
                x[i, :len(q)] = torch.as_tensor(q)
                mask[i, :len(q) - 1] = 1
            x, mask = x.to(device), mask.to(device)
            logp = torch.log_softmax(model(x[:, :-1]).logits.float(), -1).gather(-1, x[:, 1:, None])[..., 0]
            out += (logp * mask).sum(1).tolist()
        return np.array(out)
    good = scores([p["good"] for p in pairs]); bad = scores([p["bad"] for p in pairs])
    correct = good > bad
    per = {}
    for p, c in zip(pairs, correct):
        per.setdefault(p["paradigm"], []).append(c)
    return float(correct.mean()), {k: float(np.mean(v)) for k, v in per.items()}


@torch.no_grad()
def eval_features(model, tokens, views, device, batch=32):
    L = model.config.num_hidden_layers
    mean_rows, tok_rows = [], np.zeros((len(views["doc"]), model.config.hidden_size), np.float32)
    want = {}
    for i, (d, p) in enumerate(zip(views["doc"], views["pos"])):
        want.setdefault(int(d), []).append((i, int(p)))
    for s in range(0, len(tokens), batch):
        x = torch.as_tensor(tokens[s:s + batch], dtype=torch.long, device=device)
        h = model(x, output_hidden_states=True).hidden_states[L - 1].float()
        mean_rows.append(h[:, 1:].mean(1).cpu().numpy())
        for b in range(x.shape[0]):
            for i, p in want.get(s + b, []):
                tok_rows[i] = h[b, p].cpu().numpy()
    return np.concatenate(mean_rows), tok_rows


def evaluate(model, out_dir, data, device, offline=False):
    evalp = np.load(os.path.join(data, "eval_pileval_1024x256.npy"))
    if offline:
        evalp = evalp[:48, :160]
    res = {"loss_pileval": lm_loss_rows(model, evalp, device),
           "loss_wikitext": lm_loss_windows(model, np.load(os.path.join(data, "eval_wikitext.npy")), device, window=128 if offline else 2048),
           "loss_gsm8k": lm_loss_windows(model, np.load(os.path.join(data, "eval_gsm8k.npy")), device, window=128 if offline else 1024)}
    pairs = json.load(open(os.path.join(data, "blimp.json")))
    res["blimp"], res["blimp_by_paradigm"] = blimp(model, pairs, device)
    views = probe_views(evalp, seed=0)
    m, t = eval_features(model, evalp, views, device)
    np.savez(os.path.join(out_dir, "eval_feats.npz"), mean=m, tok=t)
    json.dump(res, open(os.path.join(out_dir, "eval.json"), "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--hf", default=None, help="evaluate a Hugging Face model instead (reference row)")
    ap.add_argument("--revision", default="step143000")
    ap.add_argument("--name", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--runs", default="/workspace/pg/runs")
    ap.add_argument("--data", default="/workspace/pg/data")
    ap.add_argument("--offline-test", action="store_true")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    todo = []
    if a.all:
        todo = [d for d in sorted(glob.glob(os.path.join(a.runs, "*"))) if os.path.exists(os.path.join(d, "run.json"))
                and not os.path.exists(os.path.join(d, "eval.json"))]
    elif a.run:
        todo = [a.run]
    for d in todo:
        model = load_model(os.path.join(d, "model"), device, dtype)
        r = evaluate(model, d, a.data, device, a.offline_test)
        print(os.path.basename(d), {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
    if a.hf:
        from transformers import AutoModelForCausalLM
        out = os.path.join(a.runs, "_ref_" + (a.name or a.hf.split("/")[-1]))
        os.makedirs(out, exist_ok=True)
        if a.offline_test:
            from pg_common import tiny_offline_model
            model = load_model(tiny_offline_model(a.hf, 1000, "/tmp/pg_models", hidden=48, layers=4), device)
        else:
            model = AutoModelForCausalLM.from_pretrained(a.hf, revision=a.revision, torch_dtype=dtype).to(device).eval()
        r = evaluate(model, out, a.data, device, a.offline_test)
        print(out, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
