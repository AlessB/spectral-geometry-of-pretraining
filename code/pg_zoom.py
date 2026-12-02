"""v8 step B: a dense re-run of the first steps of Pythia-70M, measured every 8 steps.

  python pg_zoom.py ref    --out $Z            # released checkpoints of seed 0 measured the same way (reference)
  python pg_zoom.py data   --out $Z            # the first part of the published training data (partial download)
  python pg_zoom.py train  --out $Z            # the run itself; resumes where it stopped
  python pg_zoom.py status --out $Z

Training follows models/70M/pythia-70m.yml and the GPT-NeoX code (read 24 Nov 2026):
  start: released step-0 weights of EleutherAI/pythia-70m (stored in half precision; cast to full precision)
  data:  batch of step i = rows [1024 i, 1024 (i + 1)) of the pre-shuffled Pile, 2,049 tokens per row (utils/batch_viewer.py)
  loss:  next-token cross-entropy on 2,048 positions per row, mean over the 1,024 rows (micro-batches, accumulated)
  optimizer: Adam with decoupled weight decay 0.1 on matrices only (FusedAdam, adam_w_mode; biases and layer norms 0),
             betas (0.9, 0.95), eps 1e-8, gradient clipping 1.0, half-precision autocast with dynamic loss scaling
  learning rate of update k (k = 1, 2, ...): 0.001 * max(1, k - 1) / 1430 during warm-up (AnnealingLR)
What cannot be matched: the released weights are rounded to half precision, the loss scaler and the kernels differ.
So the run is a close replica of seed 0, not a copy. `ref` and the gates in `train` measure how close.

Measurements, at steps 0, 1, 2, 4 and every 8 steps:
  <step>.parts.npz   pg_parts.collect_parts on the usual 2,048 probe tokens, plus the raw vectors (float16)
  <step>.perm.npz    the permutation probe (below)
Permutation probe. 64 fixed token types; each of 32 sequences is a random order of the 64 types, shown twice
(128 tokens). At a position p of the second copy the next token is known from the first copy; at a position of the
first copy it is not. For each component (stream after each block, attention write, MLP write) and each of the two
position sets, two numbers say how much the component's diffusion geometry on those positions is organised by a
labelling of the positions (next token, current token, previous token), both chance-corrected (0 = chance):
  C_k: share of the label subspace captured by the top k diffusion modes (k = 64, 140). Primary: C_140.
  E_t: share of the energy of P^t that lies in the label subspace (t = 2, 8, 32).
  C(next, second copy) is the quantity of interest: the component carries which token comes next.
  C(next, first copy) is the control: it must stay at chance (the next token cannot be known).
  C(current, embedding) is the positive control: it must be 1.
The loss side of the same probe: gap = loss on the first copy minus loss on the second copy.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from pg_common import modes, probe_views
from pg_parts import agreement, collect_parts

REPO, DATA_REPO, DATA_FILE = "EleutherAI/pythia-70m", "EleutherAI/pile-standard-pythia-preshuffled", "document-00000-of-00020.bin"
OTHER = "EleutherAI/pythia-70m-seed1"
SEQ, STEP_SEQS, ROW = 2048, 1024, 2049
LR, WARMUP_ITERS = 1e-3, 1430.0
REF_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 143000]
GATE_STEPS = [16, 64, 256, 512, 1000]
T_SCALES = (2, 8, 32)
LABELS = ("next", "current", "previous")
SETS = ("second", "first")


def measure_steps(last, every=8):
    return sorted(set([0, 1, 2, 4] + list(range(every, last + 1, every))))


def lr_of_update(k):
    """Learning rate used by the k-th update (k >= 1). AnnealingLR: num_iters = k - 1 when the update is applied."""
    n = k - 1
    if n <= WARMUP_ITERS:
        return LR * max(1, n) / WARMUP_ITERS
    raise ValueError("this script only covers the warm-up (steps <= 1431)")


# ---------------------------------------------------------------- permutation probe
def perm_tokens(vocab, seed=13, n_seq=32, n_types=64):
    rng = np.random.default_rng(seed)
    types = rng.choice(np.arange(1000, min(vocab, 30000)), size=n_types, replace=False)
    half = np.stack([rng.permutation(types) for _ in range(n_seq)])
    return np.concatenate([half, half], 1)


def perm_sets(ids):
    """Positions and labels. second: positions H..2H-2 (63 per sequence); first: positions 1..H-2 (62 per sequence)."""
    n_seq, T = ids.shape
    H = T // 2
    out = {}
    for name, ps in (("second", np.arange(H, 2 * H - 1)), ("first", np.arange(1, H - 1))):
        s, p = np.meshgrid(np.arange(n_seq), ps, indexing="ij")
        s, p = s.reshape(-1), p.reshape(-1)
        out[name] = dict(seq=s, pos=p, next=ids[s, p + 1], current=ids[s, p], previous=ids[s, p - 1])
    return out


def target_modes(labels):
    """Modes of the operator that averages within classes: trivial mode, then C - 1 modes of eigenvalue 1."""
    labels = np.asarray(labels)
    n = len(labels)
    classes = np.unique(labels)
    Z = (labels[:, None] == classes[None, :]).astype(np.float64)
    Zc = Z - Z.mean(0)
    Q, R = np.linalg.qr(Zc)
    keep = np.abs(np.diag(R)) > 1e-8 * max(1.0, np.abs(np.diag(R)).max())
    Q = Q[:, keep]
    U = np.concatenate([np.full((n, 1), 1 / np.sqrt(n)), Q], 1)
    w = np.zeros(n)
    w[:U.shape[1]] = 1.0
    return w, U


CAPTURE_K = (64, 140)


def alignment(X, labels, device, k=140, ts=T_SCALES):
    """How much the geometry of the vectors X [n, d] is organised by each labelling. Two chance-corrected numbers:
    E_t: share of the energy of P^t (trivial mode removed) that lies in the label subspace (class indicators);
    C_k: share of the label subspace captured by the top k non-trivial diffusion modes (no weighting by eigenvalue).
    1 = the labelling is the geometry / is fully readable from the top modes; 0 = chance."""
    w, U = modes(X, bw=1.0, prep="center_unit", device=device, k=min(k + 1, len(X) - 1), full_w=True)
    lam, V = np.clip(np.asarray(w, np.float64)[1:], 0, None), np.asarray(U, np.float64)[:, 1:]
    n, kk = len(X), V.shape[1]
    E, C = [], []
    for lab in labels:
        Q = target_modes(lab)[1][:, 1:]
        c = Q.shape[1]
        o = ((Q.T @ V) ** 2).sum(0)                                   # overlap of each stored mode with the label subspace
        ch = c / (n - 1)
        E.append([(float((lam[:kk] ** (2 * t) * o).sum() / max((lam ** (2 * t)).sum(), 1e-300)) - ch) / (1 - ch) for t in ts])
        row = []
        for k_ in CAPTURE_K:
            k2 = min(k_, kk)
            ck = k2 / (n - 1)
            row.append((float(o[:k2].sum() / c) - ck) / (1 - ck))
        C.append(row)
    return np.array(E, np.float32), np.array(C, np.float32)


@torch.no_grad()
def perm_measure(model, device, ids=None):
    layers = model.gpt_neox.layers
    L = len(layers)
    if ids is None:
        ids = perm_tokens(model.get_input_embeddings().weight.shape[0])
    grab, hooks = {}, []
    for l, layer in enumerate(layers):
        hooks.append(layer.attention.register_forward_hook(
            lambda m, a, out, l=l: grab.__setitem__(("attn", l), out[0] if isinstance(out, tuple) else out)))
        hooks.append(layer.mlp.register_forward_hook(
            lambda m, a, out, l=l: grab.__setitem__(("mlp", l), out[0] if isinstance(out, tuple) else out)))
    try:
        t_ids = torch.as_tensor(ids, dtype=torch.long, device=device)
        out = model(t_ids, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    logp = torch.log_softmax(out.logits[:, :-1].float(), -1)
    nll = -logp.gather(-1, t_ids[:, 1:, None])[..., 0].cpu().numpy()          # [n_seq, T - 1]; column p predicts p + 1
    H = ids.shape[1] // 2
    first, second = float(nll[:, :H - 1].mean()), float(nll[:, H:].mean())
    comps = [("stream", l) for l in range(L + 1)] + [("attn", l) for l in range(L)] + [("mlp", l) for l in range(L)]
    sets = perm_sets(ids)
    E = np.zeros((len(SETS), len(LABELS), len(comps), len(T_SCALES)), np.float32)
    C = np.zeros((len(SETS), len(LABELS), len(comps), len(CAPTURE_K)), np.float32)
    for si, sname in enumerate(SETS):
        st = sets[sname]
        b, p = torch.as_tensor(st["seq"], device=device), torch.as_tensor(st["pos"], device=device)
        for ci, (comp, l) in enumerate(comps):
            X = (out.hidden_states[l] if comp == "stream" else grab[(comp, l)])[b, p].float()
            X = X if device == "cuda" else X.cpu().numpy()
            E[si, :, ci, :], C[si, :, ci, :] = alignment(X, [st[lab] for lab in LABELS], device)
    return dict(E=E, C=C, capture_k=np.array(CAPTURE_K), comps=np.array([f"{c}{l}" for c, l in comps]), sets=np.array(SETS), labels=np.array(LABELS),
                ts=np.array(T_SCALES), nll=nll.astype(np.float32), loss_first=first, loss_second=second, gap=first - second)


# ---------------------------------------------------------------- one measurement
def measure(model, step, folder, probe, device, batch=32):
    os.makedirs(folder, exist_ok=True)
    pa, pe = os.path.join(folder, f"step{step:06d}.parts.npz"), os.path.join(folder, f"step{step:06d}.perm.npz")
    if os.path.exists(pa) and os.path.exists(pe):
        return None
    was = model.training
    model.eval()
    tokens, views = probe
    z = collect_parts(model, tokens, views, device, batch=batch, raw=True)
    q = perm_measure(model, device)
    for path, d in ((pa, z), (pe, q)):
        tmp = path + ".tmp.npz"
        np.savez(tmp, **d)
        os.replace(tmp, path)
    model.train(was)
    return dict(step=step, probe_loss=float(np.nanmean(z["tok_loss"])), gap=q["gap"], pr_last=float(z["pr_stream"][-1]))


def load_probe(path, tiny=False, vocab=None):
    if tiny:
        tokens = np.random.default_rng(0).integers(0, vocab, size=(16, 100))
        return tokens, probe_views(tokens, min_pos=32)
    tokens = np.load(path)[:1024, :256].astype(np.int64)
    return tokens, probe_views(tokens)


# ---------------------------------------------------------------- models
def tiny_model(seed=0):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(seed)
    return GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=2000, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                                            intermediate_size=256, max_position_embeddings=256, rotary_pct=0.25,
                                            use_parallel_residual=True, tie_word_embeddings=False))


def released(step, repo=REPO, tiny=False):
    if tiny:
        return tiny_model(0).float()
    from transformers import GPTNeoXForCausalLM
    return GPTNeoXForCausalLM.from_pretrained(repo, revision=f"step{step}").float()


def flat(model):
    return torch.cat([p.detach().float().reshape(-1).cpu() for p in model.parameters()])


def direction_match(theta, theta0, ref, ref0):
    """Cosine between two displacements from their starting weights, and the ratio of their lengths."""
    a, b = theta - theta0, ref - ref0
    na, nb = float(a.norm()), float(b.norm())
    return (float(a @ b) / (na * nb) if na > 0 and nb > 0 else float("nan")), (na / nb if nb > 0 else float("nan"))


# ---------------------------------------------------------------- ref
def cmd_ref(a, device):
    probe = load_probe(a.probe, a.tiny, 2000)
    folder = os.path.join(a.out, "ref")
    theta0 = None
    rows = []
    for s in ([0, 1] if a.tiny else REF_STEPS):
        m = released(s, tiny=a.tiny).to(device)
        if s == 0:
            theta0 = flat(m)
        r = measure(m, s, folder, probe, device, batch=8 if a.tiny else 32)
        if r:
            rows.append(r)
            print(f"ref step {s}: probe loss {r['probe_loss']:.3f}, induction gap {r['gap']:+.3f}", flush=True)
        del m
    # how alike are two DIFFERENT released runs in the direction they move? (the level a wrong data order would reach)
    levels = {}
    if not a.tiny:
        try:
            o0 = flat(released(0, OTHER))
            for s in (64, 512):
                c, ratio = direction_match(flat(released(s, OTHER)), o0, flat(released(s)), theta0)
                levels[str(s)] = dict(cos_other_seed=round(c, 4), length_ratio=round(ratio, 3))
                print(f"different released seeds, step {s}: cosine of displacements {c:.3f}", flush=True)
        except Exception as e:
            levels["error"] = f"{type(e).__name__}: {str(e)[:160]}"
            print("other-seed level not available:", levels["error"], flush=True)
    json.dump(levels, open(os.path.join(a.out, "ref_levels.json"), "w"), indent=1)
    print("REF OK")


# ---------------------------------------------------------------- data
def data_path(a):
    return os.path.join(a.data_dir, "pile_first_rows.bin")


def cmd_data(a, device):
    os.makedirs(a.data_dir, exist_ok=True)
    path, need = data_path(a), a.steps * STEP_SEQS * ROW * 2
    if a.tiny:
        rng = np.random.default_rng(1)
        rng.integers(0, 2000, size=(a.steps * a.step_seqs, a.row), dtype=np.uint16).tofile(path)
        print("tiny data written")
        return
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    url = hf_hub_url(DATA_REPO, DATA_FILE, repo_type="dataset")
    have = os.path.getsize(path) if os.path.exists(path) else 0
    t0 = time.time()
    with open(path, "ab") as f:
        while have < need:
            end = min(have + 256 * 2 ** 20, need) - 1
            for attempt in range(6):
                try:
                    r = requests.get(url, headers={**build_hf_headers(), "Range": f"bytes={have}-{end}"}, timeout=120)
                    if r.status_code != 206 or len(r.content) != end - have + 1:
                        raise IOError(f"status {r.status_code}, {len(r.content)} bytes for {end - have + 1}")
                    break
                except Exception as e:
                    print(f"  retry {attempt + 1}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                    time.sleep(5 * (attempt + 1))
            else:
                raise SystemExit("download failed; run the same command again to continue")
            f.write(r.content)
            have = end + 1
            print(f"  {have / 1e9:.2f} of {need / 1e9:.2f} GB ({have / max(time.time() - t0, 1) / 1e6:.0f} MB/s)", flush=True)
    d = np.memmap(path, dtype=np.uint16, mode="r").reshape(-1, ROW)
    head = np.asarray(d[:2048])
    print(f"rows {d.shape[0]:,} (need {a.steps * STEP_SEQS:,}); largest token id in the first 2,048 rows {int(head.max())} (vocabulary 50,304)")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(REPO)
        for i in (0, 1):
            print(f"row {i} starts: {tok.decode(head[i, :40].astype(int).tolist())!r}")
    except Exception as e:
        print("tokenizer not available:", type(e).__name__)
    ok = d.shape[0] >= a.steps * STEP_SEQS and int(head.max()) < 50304
    print("DATA OK" if ok else "DATA PROBLEM")


# ---------------------------------------------------------------- train
def make_optimizer(model):
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=no_decay, weight_decay=0.0)],
                             lr=LR, betas=(0.9, 0.95), eps=1e-8)


def train_step(model, opt, scaler, rows, k, micro, device, half):
    """One update on `rows` [n, row]: accumulate the mean loss over micro-batches, clip, set the rate, step."""
    model.train()
    n, total = len(rows), 0.0
    for i in range(0, n, micro):
        ids = torch.as_tensor(rows[i:i + micro].astype(np.int64), device=device)
        with torch.autocast(device, dtype=torch.float16, enabled=half):
            logits = model(ids[:, :-1]).logits
        loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
        scaler.scale(loss * (len(ids) / n)).backward()
        total += float(loss.detach()) * len(ids) / n
    scaler.unscale_(opt)
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    for g in opt.param_groups:
        g["lr"] = lr_of_update(k)
    scale_before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return total, gnorm, scaler.get_scale() < scale_before


def cmd_train(a, device):
    half = device == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    probe = load_probe(a.probe, a.tiny, 2000)
    run = os.path.join(a.out, "run")
    os.makedirs(run, exist_ok=True)
    ck = os.path.join(a.out, "ckpt_latest.pt")
    model = released(0, tiny=a.tiny).to(device)
    theta0 = flat(model)
    opt = make_optimizer(model)
    scaler = torch.amp.GradScaler(device, enabled=half)
    step = 0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        step = s["step"]
        print(f"resumed at step {step}", flush=True)
    data = np.memmap(data_path(a), dtype=np.uint16, mode="r").reshape(-1, a.row)
    assert data.shape[0] >= a.steps * a.step_seqs, "not enough training data: run the data step first"
    todo = set(measure_steps(a.steps, a.every))
    gates = {} if not os.path.exists(os.path.join(a.out, "gates.json")) else json.load(open(os.path.join(a.out, "gates.json")))
    log = open(os.path.join(a.out, "train_log.csv"), "a")
    if step == 0 and log.tell() == 0:
        log.write("step,train_loss,grad_norm,lr,skipped,probe_loss,gap,seconds\n")
    if step in todo:
        measure(model, step, run, probe, device, batch=8 if a.tiny else 32)
    t0 = time.time()
    while step < a.steps:
        t = time.time()
        k = step + 1
        rows = np.asarray(data[step * a.step_seqs:(step + 1) * a.step_seqs])
        loss, gnorm, skipped = train_step(model, opt, scaler, rows, k, a.micro, device, half)
        step = k
        m = measure(model, step, run, probe, device, batch=8 if a.tiny else 32) if step in todo else None
        log.write(f"{step},{loss:.5f},{gnorm:.4f},{lr_of_update(k):.3e},{int(skipped)},"
                  f"{m['probe_loss'] if m else ''},{m['gap'] if m else ''},{time.time() - t:.1f}\n")
        log.flush()
        if m:
            print(f"[{step}/{a.steps}] train loss {loss:.3f}  probe loss {m['probe_loss']:.3f}  induction gap {m['gap']:+.3f}  "
                  f"PR(last) {m['pr_last']:.0f}  {time.time() - t:.0f}s/step", flush=True)
        if step in GATE_STEPS and not a.tiny and str(step) not in gates:
            try:
                c, ratio = direction_match(flat(model), theta0, flat(released(step)), theta0)
                gates[str(step)] = dict(cos_released=round(c, 4), length_ratio=round(ratio, 3))
                json.dump(gates, open(os.path.join(a.out, "gates.json"), "w"), indent=1)
                lv = json.load(open(os.path.join(a.out, "ref_levels.json"))) if os.path.exists(os.path.join(a.out, "ref_levels.json")) else {}
                other = lv.get(str(step), {}).get("cos_other_seed")
                print(f"GATE step {step}: cosine with the released run {c:.3f}, length ratio {ratio:.2f}"
                      + (f" (two different released seeds: {other:.3f})" if other is not None else ""), flush=True)
                if step == 64 and other is not None and c <= other + 0.1:
                    print("GATE FAILED: this run is no closer to released seed 0 than another seed is. Stopping.", flush=True)
                    return
            except Exception as e:
                print(f"gate at step {step} not computed: {type(e).__name__}: {str(e)[:120]}", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            tmp = ck + ".tmp"
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step), tmp)
            os.replace(tmp, ck)
    print("TRAIN DONE", flush=True)


def cmd_status(a, device):
    run = os.path.join(a.out, "run")
    n = len(glob.glob(os.path.join(run, "*.perm.npz")))
    print(f"measurements saved: {n} of {len(measure_steps(a.steps, a.every))}")
    p = os.path.join(a.out, "train_log.csv")
    if os.path.exists(p):
        lines = open(p).read().strip().splitlines()
        print("last step logged:", lines[-1].split(",")[0] if len(lines) > 1 else "none")
    if os.path.exists(os.path.join(a.out, "gates.json")):
        print("gates:", json.load(open(os.path.join(a.out, "gates.json"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ref", "data", "train", "status"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", default="/root/zoom_data")
    ap.add_argument("--probe", default="probe_tokens_pile-val_1024x256.npy")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=48)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    a.step_seqs, a.row = (8, 65) if a.tiny else (STEP_SEQS, ROW)
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dict(ref=cmd_ref, data=cmd_data, train=cmd_train, status=cmd_status)[a.cmd](a, device)


if __name__ == "__main__":
    main()
