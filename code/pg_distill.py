"""Part 2, students: train a Pythia-70M-shaped student from scratch under one distillation condition.

Every condition uses the same data stream, schedule and budget; only the extra loss differs.
The student's matched layer is the output of its penultimate block (hidden_states[-2]).

Conditions (name -> what it isolates):
  task                 next-token loss only (the control C; same init and data order as the students)
  task_other           task-only from a different init seed and data order (C'): how alike two controls are
  kd                   + logit KD from the 410M teacher (tau = 2), online on part of each batch
  phate_mean_staged    Steindl replication: fixed PHATE target, mean-pooled, staged 10/75/15
  phate_mean_joint     ... joint instead of staged                      (protocol)
  phate_tok_joint      ... token positions instead of mean pooling     (pooling)
  diffmap_tok_joint    ... diffusion map t = 1 instead of PHATE        (low-pass filter)
  gram_tok_joint       Gram of centred unit-norm features, fixed probe (the toy-optimal recipe)
  gram_tok_input       same, target = teacher's layer-0 (input) geometry       (input control)
  gram_tok_random      same, target = random Gaussian features                 (non-informative control)
  gram_tok_seed1       same, target = 410M seed 1                              (other-seed control)
  gram_tok_self70m     same, target = 70M seed 0 (equal size)                   (optimisation ceiling)
  online_gram          Gram on the current training batch, teacher run online   (adaptive target)
  online_procrustes_kd CE + KL + Procrustes on the training batch (Bhattarai et al. recipe; positive control)
  band_B0_B1           kernel alignment to one teacher band (only after gate G1)
With --init-from repo@revision the student starts from a pre-trained checkpoint (run names get the suffix _ft): the
regime in which Bhattarai et al. report gains. Fixed-target runs also record how close the student is to its target at
the start, after 10%, after 85% and at the end ("fit" in run.json): did it ever fit the target, and was it forgotten?

  python pg_distill.py --condition gram_tok_joint --seed 0
  python pg_distill.py --condition task --seed 0 --offline-test --out /tmp/pg_runs
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as Fn

SEQ = 2049

CONDITIONS = {
    "task": {},
    "task_other": {"other": True},
    "kd": {"kd": True},
    "phate_mean_staged": {"target": "phate", "view": "mean", "protocol": "staged"},
    "phate_mean_joint": {"target": "phate", "view": "mean"},
    "phate_tok_joint": {"target": "phate", "view": "tok"},
    "diffmap_tok_joint": {"target": "diffmap", "view": "tok"},
    "gram_tok_joint": {"target": "gram", "feat": "teacher", "view": "tok"},
    "gram_tok_input": {"target": "gram", "feat": "input", "view": "tok"},
    "gram_tok_random": {"target": "gram", "feat": "random", "view": "tok"},
    "gram_tok_seed1": {"target": "gram", "feat": "teacher_seed1", "view": "tok"},
    "gram_tok_self70m": {"target": "gram", "feat": "self70m", "view": "tok"},
    "online_gram": {"online": "gram"},
    "online_procrustes_kd": {"online": "procrustes", "kd": True},
}


def condition_spec(name):
    if name.startswith("band_"):
        _, b0, b1 = name.split("_")
        return {"target": "band", "view": "tok", "band": (int(b0), int(b1))}
    return dict(CONDITIONS[name])


def student_config(offline):
    from transformers import GPTNeoXConfig
    if offline:
        return GPTNeoXConfig(vocab_size=50304, hidden_size=32, num_hidden_layers=3, num_attention_heads=2,
                             intermediate_size=64, max_position_embeddings=2048, rotary_pct=0.25)
    # Pythia-70M shape: 6 layers, d = 512, 8 heads, rotary on 25% of head dims, untied embeddings
    return GPTNeoXConfig(vocab_size=50304, hidden_size=512, num_hidden_layers=6, num_attention_heads=8,
                         intermediate_size=2048, max_position_embeddings=2048, rotary_pct=0.25,
                         use_parallel_residual=True, tie_word_embeddings=False, layer_norm_eps=1e-5)


def unit_rows(X):
    X = X - X.mean(0, keepdim=True)
    return X / X.norm(dim=1, keepdim=True).clamp_min(1e-6)


def gram_loss(S, T):
    """||K_S - K_T||_F^2 / n^2 on centred unit-norm rows (Bhattarai et al.'s feature-Gram distance)."""
    with torch.autocast(device_type=S.device.type, enabled=False):   # keep the kernel in float32
        S, T = unit_rows(S.float()), unit_rows(T.float())
        n = S.shape[0]
        return ((S @ S.T - T @ T.T) ** 2).sum() / (n * n)


def procrustes_loss(S, T):
    """Squared Procrustes distance in kernel form: tr K_S + tr K_T - 2 ||S^T T||_* (Harvey et al.)."""
    with torch.autocast(device_type=S.device.type, enabled=False):
        S, T = unit_rows(S.float()), unit_rows(T.float())
        n = S.shape[0]
        return (2 * n - 2 * torch.linalg.svdvals(S.T @ T).sum()) / n


def band_loss(S, U):
    """1 - cosine between the student's centred Gram and the projector onto the teacher band."""
    with torch.autocast(device_type=S.device.type, enabled=False):
        S = unit_rows(S.float())
        Ks = S @ S.T
        Ub = U.float() - U.float().mean(0, keepdim=True)
        Q, _ = torch.linalg.qr(Ub)
        P = Q @ Q.T
        return 1 - (Ks * P).sum() / (Ks.norm() * P.norm() + 1e-8)


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def pooled(h, view, rows_pos=None):
    if view == "mean":
        return h[:, 1:].mean(1)
    seq_idx, pos = rows_pos
    return h[seq_idx, pos]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="/workspace/pg/data")
    ap.add_argument("--targets", default="/workspace/pg/targets")
    ap.add_argument("--out", default="/workspace/pg/runs")
    ap.add_argument("--tokens", type=float, default=3e8, help="training tokens (0.3B by default)")
    ap.add_argument("--batch", type=int, default=64, help="sequences of 2,048 tokens per step")
    ap.add_argument("--micro", type=int, default=16, help="micro-batch for gradient accumulation")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--align-weight", type=float, default=1.0)
    ap.add_argument("--probe-batch", type=int, default=64, help="probe sequences per step (fixed targets)")
    ap.add_argument("--teacher-seqs", type=int, default=8, help="training sequences per step the teacher sees")
    ap.add_argument("--online-positions", type=int, default=256)
    ap.add_argument("--kd-tau", type=float, default=2.0)
    ap.add_argument("--kd-alpha", type=float, default=0.5)
    ap.add_argument("--teacher", default="EleutherAI/pythia-410m")
    ap.add_argument("--init-from", default=None, help="repo@revision of a pre-trained student, e.g. EleutherAI/pythia-70m-seed1@step143000")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--offline-test", action="store_true")
    a = ap.parse_args()
    spec = condition_spec(a.condition)
    name = f"{a.condition}_s{a.seed}" + (f"_lam{a.align_weight:g}" if spec.get("target") or spec.get("online") else "") + ("_ft" if a.init_from else "")
    out = os.path.join(a.out, name)
    if os.path.exists(os.path.join(out, "run.json")):
        print("already done:", out); return
    os.makedirs(out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    seq = SEQ
    if a.offline_test:
        a.batch, a.micro, a.probe_batch, a.teacher_seqs, a.online_positions, a.warmup = 4, 2, 8, 2, 16, 3
        a.tokens = 30 * a.batch * 128
        seq = 129

    # ---------------- model (init seed differs for task_other) ----------------
    from transformers import GPTNeoXForCausalLM
    init_seed = a.seed + (1000 if spec.get("other") else 0)
    torch.manual_seed(init_seed)
    cfg = student_config(a.offline_test)
    cfg._attn_implementation = "sdpa"
    if a.init_from:     # Bhattarai et al.'s regime: the student is already pre-trained, then distilled briefly
        repo, rev = a.init_from.split("@")
        if a.offline_test:
            from pg_common import tiny_offline_model
            model = GPTNeoXForCausalLM.from_pretrained(tiny_offline_model(repo, 1000, "/tmp/pg_models", hidden=32, layers=3)).to(device)
        else:
            model = GPTNeoXForCausalLM.from_pretrained(repo, revision=rev).to(device)
        cfg = model.config
    else:
        model = GPTNeoXForCausalLM(cfg).to(device)
    L = cfg.num_hidden_layers
    match_layer = L - 1
    if a.compile:
        model = torch.compile(model)

    # ---------------- data ----------------
    shard = np.memmap(os.path.join(a.data, "train_shard.bin"), dtype=np.uint16, mode="r")
    rows = shard[: (shard.shape[0] // SEQ) * SEQ].reshape(-1, SEQ)
    steps = int(a.tokens // (a.batch * (seq - 1)))
    n_rows = steps * a.batch
    pool = max(n_rows, min(2 * n_rows, 2_900_000 if not a.offline_test else 2000))   # rows < 3M; probe rows start at 3M
    order = np.random.default_rng(10_000 + init_seed).permutation(pool)[:n_rows]

    # ---------------- targets ----------------
    probe = target = None
    view = spec.get("view")
    if spec.get("target"):
        probe = np.load(os.path.join(a.data, "target_probe_1024x512.npy"))
        pp = np.load(os.path.join(a.targets, "probe_positions.npz"))
        if a.offline_test:
            probe = probe[:96, :160]
        if spec["target"] in ("phate", "diffmap"):
            target = torch.as_tensor(np.load(os.path.join(a.targets, f"{spec['target']}_{view}.npy")), device=device)
        elif spec["target"] == "gram":
            target = torch.as_tensor(np.load(os.path.join(a.targets, f"feat_{view}_{spec['feat']}.npy")), device=device)
        elif spec["target"] == "band":
            b0, b1 = spec["band"]
            target = torch.as_tensor(np.load(os.path.join(a.targets, f"band_{view}_{b0}_{b1}.npy")), device=device)
        tok_rows = {}                               # probe sequence -> list of target rows (token view)
        for r, (d, p) in enumerate(zip(pp["doc"], pp["pos"])):
            tok_rows.setdefault(int(d), []).append((r, int(p)))
    teacher = None
    if spec.get("kd") or spec.get("online"):
        if a.offline_test:
            from pg_common import load_model, tiny_offline_model
            teacher = load_model(tiny_offline_model(a.teacher, 1000, "/tmp/pg_models", hidden=48, layers=4), device)
        else:
            from transformers import AutoModelForCausalLM
            teacher = AutoModelForCausalLM.from_pretrained(a.teacher, revision="step143000", torch_dtype=torch.bfloat16).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    prng = np.random.default_rng(20_000 + a.seed)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    staged = spec.get("protocol") == "staged"
    phase_end = (int(0.10 * steps), int(0.85 * steps))
    frozen = ["gpt_neox.embed_in"] + [f"gpt_neox.layers.{i}." for i in range(match_layer)]

    def probe_feats(pick):
        """Student features at the matched layer for probe sequences `pick`, and the target rows they map to."""
        px = torch.as_tensor(probe[pick], dtype=torch.long, device=device)
        h = model(px, output_hidden_states=True).hidden_states[match_layer]
        if view == "mean":
            return h[:, 1:].mean(1), torch.as_tensor(pick, device=device)
        pairs = [(k, p) for k, d in enumerate(pick) for (_, p) in tok_rows[int(d)]]
        rr = [r for d in pick for (r, _) in tok_rows[int(d)]]
        return (h[torch.as_tensor([k for k, _ in pairs], device=device), torch.as_tensor([p for _, p in pairs], device=device)],
                torch.as_tensor(rr, device=device))

    fit = []

    def probe_fit(step, tag):
        """Fit-then-forget record: how close the student is to its fixed target at this moment (first 256 probe
        sequences). Steindl et al. report the student far from its own target at the end, but not after Phase 1."""
        if target is None or spec["target"] == "band":
            return
        model.eval()
        S_, R_ = [], []
        with torch.no_grad(), amp:
            for s0 in range(0, min(len(probe), 256), 32):
                hs_, rows_ = probe_feats(np.arange(s0, min(s0 + 32, len(probe), 256)))
                S_.append(hs_.float()); R_.append(rows_)
        S_, T_ = torch.cat(S_), target[torch.cat(R_)].float()
        loss_ = Fn.mse_loss(S_, T_).item() if spec["target"] in ("phate", "diffmap") else gram_loss(S_, T_).item()
        Sc, Tc = S_ - S_.mean(0), T_ - T_.mean(0)
        cka = ((Sc.T @ Tc).norm() ** 2 / ((Sc.T @ Sc).norm() * (Tc.T @ Tc).norm() + 1e-12)).item()
        fit.append({"step": int(step), "at": tag, "loss": loss_, "cka_to_target": cka})
        print(f"{name} fit at {tag}: loss {loss_:.4f}, CKA to target {cka:.3f}", flush=True)
        model.train()

    log = open(os.path.join(out, "log.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["step", "phase", "ce", "align", "kd", "lr", "tokens_per_s"])
    t0, tokens_seen = time.time(), 0
    for step in range(steps):
        phase = 0 if not staged else (1 if step < phase_end[0] else 2 if step < phase_end[1] else 3)
        if staged:
            for n_, p_ in model.named_parameters():
                p_.requires_grad_(not (phase == 2 and any(n_.startswith(f) or n_.startswith("_orig_mod." + f) for f in frozen)))
        lr = lr_at(step, steps, a.lr, a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        idx = order[step * a.batch:(step + 1) * a.batch]
        batch = torch.as_tensor(np.asarray(rows[np.sort(idx)][:, :seq]).astype(np.int64), device=device)
        ce_val = al_val = kd_val = 0.0
        use_task = phase != 1
        n_micro = a.batch // a.micro if use_task else 0     # staged phase 1: alignment only
        for m in range(n_micro):
            x = batch[m * a.micro:(m + 1) * a.micro]
            need_h = spec.get("online") is not None and m == 0
            with amp:
                out_s = model(x[:, :-1], output_hidden_states=need_h)
                loss = torch.zeros((), device=device)
                if use_task:
                    ce = Fn.cross_entropy(out_s.logits.float().reshape(-1, out_s.logits.shape[-1]), x[:, 1:].reshape(-1))
                    loss = loss + ce
                    ce_val += ce.item() / n_micro
                if teacher is not None and m == 0 and use_task:
                    ts = x[:a.teacher_seqs]
                    with torch.no_grad():
                        out_t = teacher(ts[:, :-1], output_hidden_states=spec.get("online") is not None)
                    if spec.get("kd"):
                        tau = a.kd_tau
                        kl = Fn.kl_div(Fn.log_softmax(out_s.logits[:a.teacher_seqs].float() / tau, -1),
                                       Fn.log_softmax(out_t.logits.float() / tau, -1), log_target=True, reduction="batchmean") * tau * tau / ts.shape[1]
                        loss = loss + a.kd_alpha * kl
                        kd_val = kl.item()
                    if spec.get("online"):
                        T_ = ts.shape[1] - 1
                        sel = torch.as_tensor(prng.choice(a.teacher_seqs * (T_ - 1), size=min(a.online_positions, a.teacher_seqs * (T_ - 1)), replace=False) , device=device)
                        si, pi = sel // (T_ - 1), sel % (T_ - 1) + 1
                        hs = out_s.hidden_states[match_layer][:a.teacher_seqs][si, pi]
                        ht = out_t.hidden_states[teacher.config.num_hidden_layers - 1][si, pi]
                        al = gram_loss(hs, ht) if spec["online"] == "gram" else procrustes_loss(hs, ht)
                        loss = loss + a.align_weight * al
                        al_val = al.item()
            (loss / n_micro).backward()
        if spec.get("target") and phase in (0, 1):
            pick = prng.choice(len(probe), size=a.probe_batch, replace=False)
            with amp:
                hs, rows_t = probe_feats(pick)
                tgt = target[rows_t]
                if spec["target"] in ("phate", "diffmap"):
                    al = Fn.mse_loss(hs.float(), tgt)
                elif spec["target"] == "gram":
                    al = gram_loss(hs, tgt)
                else:
                    al = band_loss(hs, tgt)
                w_ = 1.0 if phase == 1 else a.align_weight
            (w_ * al).backward()
            al_val = al.item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step == 0:
            probe_fit(step, "start")
        elif step == phase_end[0] - 1:
            probe_fit(step, "end_of_10pct")       # staged: end of the alignment-only phase
        elif step == phase_end[1] - 1:
            probe_fit(step, "end_of_85pct")       # staged: end of the frozen-lower phase
        elif step == steps - 1:
            probe_fit(step, "final")
        tokens_seen += a.batch * (seq - 1)
        if step % 50 == 0 or step == steps - 1:
            rate = tokens_seen / (time.time() - t0)
            writer.writerow([step, phase, round(ce_val, 4), round(al_val, 6), round(kd_val, 4), f"{lr:.2e}", int(rate)])
            log.flush()
            print(f"{name} step {step}/{steps} phase {phase} ce {ce_val:.3f} align {al_val:.4f} kd {kd_val:.3f} "
                  f"{rate / 1e3:.0f}k tok/s, about {(steps - step) * a.batch * (seq - 1) / rate / 60:.0f} min left", flush=True)
    log.close()
    final = model._orig_mod if hasattr(model, "_orig_mod") else model
    final.save_pretrained(os.path.join(out, "model"))
    json.dump({"condition": a.condition, "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
               "seed": a.seed, "init_seed": init_seed, "steps": steps, "tokens": tokens_seen, "align_weight": a.align_weight,
               "minutes": (time.time() - t0) / 60, "fit": fit, "init_from": a.init_from, "args": vars(a)}, open(os.path.join(out, "run.json"), "w"), indent=1)
    print("done:", out)


if __name__ == "__main__":
    main()
