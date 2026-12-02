"""v8 step B, throughput test only. Nothing is trained for real and nothing is saved except one small json.

  python pg_zoom_bench.py --out /workspace/pg/zoom_bench            # on the pod, about 10 minutes
  python pg_zoom_bench.py --tiny --out /tmp/zoom_bench              # offline check of the script itself

What it times, with the published Pythia-70M settings (models/70M/pythia-70m.yml in EleutherAI/pythia):
  sequence length 2048, 1,024 sequences per optimizer step (32 per GPU on 32 GPUs there; here micro-batches with
  gradient accumulation), Adam betas (0.9, 0.95), eps 1e-8, peak learning rate 0.001, 1% warm-up, cosine decay to
  0.0001, gradient clipping 1.0, weight decay 0.1, half precision.

Questions it answers:
  1. seconds per optimizer step of 1,024 sequences, for micro-batches of 16, 32 and 64 sequences
  2. seconds for one in-loop measurement (pg_parts.collect_parts on the 2,048 probe tokens)
  3. hours and dollars for 1,500 steps with a measurement every 8 steps
  4. whether the released step-0 weights load (they would be the starting point of the re-run)
  5. file names and sizes of the pre-shuffled training data (listing only, no download)

A step is 1,024 x 2,048 tokens. 1,500 steps read the first 1,500 x 1,024 x 2,049 tokens = 6.3 GB at 2 bytes each.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

SEQ, STEP_SEQS = 2048, 1024
LR, MIN_LR, WARMUP, TOTAL = 1e-3, 1e-4, 0.01, 143000


def lr_at(step):
    """Published schedule: linear warm-up over 1% of the steps, then cosine decay to min_lr."""
    w = WARMUP * TOTAL
    if step < w:
        return LR * step / w
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * (step - w) / (TOTAL - w)))


def build(tiny, device):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    note = "config only (random initial weights)"
    model = None
    if not tiny:
        try:
            model = GPTNeoXForCausalLM.from_pretrained("EleutherAI/pythia-70m", revision="step0")
            note = "released step-0 weights of EleutherAI/pythia-70m loaded"
        except Exception as e:  # the timing does not depend on the weights
            note = f"step-0 weights NOT loaded ({type(e).__name__}: {str(e)[:120]}); using the published shape with random weights"
    if model is None:
        cfg = (GPTNeoXConfig(vocab_size=2000, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=256,
                             max_position_embeddings=256, rotary_pct=0.25, use_parallel_residual=True, tie_word_embeddings=False)
               if tiny else
               GPTNeoXConfig(vocab_size=50304, hidden_size=512, num_hidden_layers=6, num_attention_heads=8, intermediate_size=2048,
                             max_position_embeddings=2048, rotary_pct=0.25, use_parallel_residual=True, tie_word_embeddings=False))
        model = GPTNeoXForCausalLM(cfg)
    return model.float().to(device), note   # the released weights are stored in half precision; training keeps full-precision weights


def time_steps(model, device, micro, seq, vocab, n_micro, half):
    """Seconds per micro-batch (forward, backward) and for the optimizer update, on random tokens."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    scaler = torch.amp.GradScaler(device, enabled=half)
    g = torch.Generator().manual_seed(0)
    model.train()
    times = []
    for i in range(n_micro + 2):
        ids = torch.randint(0, vocab, (micro, seq + 1), generator=g).to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        with torch.autocast(device, dtype=torch.float16, enabled=half):
            loss = model(ids[:, :-1], labels=ids[:, :-1]).loss
        scaler.scale(loss / 32).backward()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= 2:                      # the first two calls include warm-up of the libraries
            times.append(time.time() - t)
    t = time.time()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for gr in opt.param_groups:
        gr["lr"] = lr_at(1)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    if device == "cuda":
        torch.cuda.synchronize()
    return float(np.median(times)), time.time() - t, float(loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--price", type=float, default=0.58, help="dollars per hour of this pod")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--probe", default="probe_tokens_pile-val_1024x256.npy")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = device == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    res = dict(device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu", torch=torch.__version__)
    model, res["init"] = build(a.tiny, device)
    print(res["init"], flush=True)
    vocab = model.config.vocab_size
    seq = 64 if a.tiny else SEQ
    step_seqs = 32 if a.tiny else STEP_SEQS
    res["micro"] = {}
    if device == "cuda":
        print(f"{res['device']}: {torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.1f} GB total, "
              f"{torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GB free", flush=True)
    for micro in ((4, 8) if a.tiny else (2, 4, 8, 16, 32)):
        try:
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            per_micro, upd, loss = time_steps(model, device, micro, seq, vocab, 3 if a.tiny else 12, half)
            per_step = per_micro * step_seqs / micro + upd
            res["micro"][micro] = dict(sec_per_micro=round(per_micro, 4), sec_per_step=round(per_step, 2),
                                       tokens_per_sec=round(micro * seq / per_micro),
                                       peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1) if device == "cuda" else None,
                                       loss=round(loss, 3))
            print(f"micro-batch {micro:3d}: {per_micro:.3f} s each -> {per_step:.1f} s per step of {step_seqs} sequences, "
                  f"{res['micro'][micro]['tokens_per_sec']:,} tokens/s, peak {res['micro'][micro]['peak_gb']} GB", flush=True)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(f"micro-batch {micro:3d}: out of memory ({str(e).splitlines()[0][:110]}); larger sizes not tried", flush=True)
            del e
            model.zero_grad(set_to_none=True)
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            break
    if not res["micro"]:
        raise SystemExit("no micro-batch size fits on this card: paste the lines above")
    model.zero_grad(set_to_none=True)
    best = min(res["micro"], key=lambda m: res["micro"][m]["sec_per_step"])
    step_s = res["micro"][best]["sec_per_step"]
    # one in-loop measurement
    from pg_common import probe_views
    from pg_parts import collect_parts
    if a.tiny or not os.path.exists(a.probe):
        tokens = np.random.default_rng(0).integers(0, vocab, size=(16 if a.tiny else 1024, 100 if a.tiny else 256))
        res["probe"] = "random tokens (timing only)"
    else:
        tokens = np.load(a.probe)[:1024, :256].astype(np.int64)
        res["probe"] = a.probe
    views = probe_views(tokens, min_pos=32) if a.tiny else probe_views(tokens)
    model.eval()
    collect_parts(model, tokens, views, device, batch=8 if a.tiny else 32)
    t = time.time()
    collect_parts(model, tokens, views, device, batch=8 if a.tiny else 32)
    meas_s = time.time() - t
    n_meas = a.steps // a.every + 12
    hours = (a.steps * step_s + n_meas * meas_s) / 3600
    res.update(best_micro=best, sec_per_step=step_s, sec_per_measurement=round(meas_s, 2), steps=a.steps, every=a.every,
               measurements=n_meas, hours_per_seed=round(hours, 2), price_per_hour=a.price,
               dollars_per_seed=round(hours * a.price, 2), dollars_three_seeds=round(3 * hours * a.price, 2),
               data_gb_needed=round(a.steps * STEP_SEQS * (SEQ + 1) * 2 / 1e9, 1))
    # listing of the training data (no download)
    if not a.tiny:
        try:
            from huggingface_hub import HfApi
            info = HfApi().dataset_info("EleutherAI/pile-standard-pythia-preshuffled", files_metadata=True)
            files = sorted((s.rfilename, s.size or 0) for s in info.siblings)
            res["data_files"] = len(files)
            res["data_first"] = [(f, round(sz / 1e9, 2)) for f, sz in files[:4]]
            res["data_total_gb"] = round(sum(sz for _, sz in files) / 1e9, 1)
            print(f"training data: {len(files)} files, {res['data_total_gb']} GB in all; first: {res['data_first']}", flush=True)
        except Exception as e:
            res["data_error"] = f"{type(e).__name__}: {str(e)[:200]}"
            print("training data listing FAILED:", res["data_error"], flush=True)
    json.dump(res, open(os.path.join(a.out, "zoom_bench.json"), "w"), indent=1)
    print(f"\nbest micro-batch {best}: {step_s:.1f} s per step; one measurement {meas_s:.1f} s")
    print(f"{a.steps} steps with a measurement every {a.every} steps: {hours:.1f} h per seed "
          f"= ${hours * a.price:.2f} per seed, ${3 * hours * a.price:.2f} for three seeds at ${a.price}/h")
    print(f"training data needed for {a.steps} steps: {res['data_gb_needed']} GB (the first part of the first file)")
    print("BENCH OK")


if __name__ == "__main__":
    main()
