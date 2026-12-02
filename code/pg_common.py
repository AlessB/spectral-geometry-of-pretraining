"""Shared pieces for the RunPod study: which runs, which checkpoints, probes, geometry primitives.

Geometry conventions (same as the toys, the toy models):
  kernel K_ij = exp(-||h_i - h_j||^2 / (bw * median ||h_i - h_j||^2)) on prepared activations
  diffusion operator A = D^-1/2 K D^-1/2 (symmetric form of the random walk K D^-1)
  modes = eigenvectors of A, sorted by eigenvalue from 1 down; mode 0 is the trivial one
  overlap(U, V) = ||U^T V||_F^2 / dim(U); chance = dim(V) / N; reported chance-corrected
"""
import os
import time

import numpy as np
import torch

VOCABULARY = 50304
ALL_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512] + list(range(1000, 143001, 1000))
# Dense where geometry changes (warm-up ends near step 1.4k; PolyPythias' initial phase 1e3-1e4,
# critical phase 1e4-1e5; Li et al.'s entropy -> compression transition), sparse afterwards.
ATLAS_STEPS = [0, 64, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 13000, 23000, 33000, 53000, 83000, 113000, 143000]
SIZES = ["70m", "160m", "410m"]
# Stage B (plan v5) adds 14M and 31M (PolyPythias seeds 1-9 exist) and 1B / 1.4B (single run: no seed repos).
# Layers and widths from the Pythia model cards and the GitHub table (checked 19 Nov 2026).
ALL_SIZES = ["14m", "31m", "70m", "160m", "410m", "1b", "1.4b"]
LAYERS = {"14m": 6, "31m": 6, "70m": 6, "160m": 12, "410m": 24, "1b": 16, "1.4b": 24}
WIDTH = {"14m": 128, "31m": 256, "70m": 512, "160m": 768, "410m": 1024, "1b": 2048, "1.4b": 2048}
SINGLE_RUN_SIZES = {"1b", "1.4b"}
# Batch per forward(+backward) pass when the observer gradients are collected (activation memory on a 24 GB card).
OBS_BATCH = {"14m": 32, "31m": 32, "70m": 32, "160m": 32, "410m": 16, "1b": 8, "1.4b": 8}
# Stage B checkpoint lists (plan v5 + addendum of 19 Nov): M1/M2 410M late window; M3 and M7 70M/160M; M4 sizes.
STAGE_B = {
    # 53k-73k added 19 Nov: in Part 1, layer-23 O already fell 0.66 -> 0.57 between 53k and 83k while R barely moved,
    # so B1 (O falls before R, per seed) needs the steps before 83k.
    "410m": [8000, 53000, 63000, 73000, 83000, 88000, 93000, 98000, 103000, 108000, 113000, 143000],
    "160m": [8000, 83000, 143000],
    "70m": [8000, 83000, 143000],
    "31m": [8000, 143000],
    "14m": [8000, 143000],
    "1b": [8000, 143000],
    "1.4b": [8000, 143000],
}
# Optional add-on (--lr-timing): does the late restructuring come later in smaller models, which have a higher peak LR?
STAGE_B_LR_TIMING = {"70m": [98000, 113000, 128000], "160m": [98000, 113000, 128000]}
# PolyPythias facts checked 15 Nov 2026 (paper + Hugging Face model cards):
#  - seed 0 is the original run; seeds 1-9 are EleutherAI/pythia-{size}-seed{N}
#  - 410M seeds 3 and 4 are outliers (loss spikes, forks): flagged, kept out of main averages
#  - the original pythia-160m-weight-seed1..3 "should not be used as weight-initialization ablations";
#    use the -corrected weight seeds 1 and 2 (no corrected seed 3 listed)
OUTLIER_RUNS = {("410m", "seed3"), ("410m", "seed4")}


def runs_for_size(size, decoupled=True):
    runs = [("seed0", f"EleutherAI/pythia-{size}")]
    if size in SINGLE_RUN_SIZES:
        return runs
    runs += [(f"seed{s}", f"EleutherAI/pythia-{size}-seed{s}") for s in range(1, 10)]
    if size == "160m" and decoupled:
        runs += [(f"data-seed{s}", f"EleutherAI/pythia-160m-data-seed{s}") for s in (1, 2, 3)]
        runs += [(f"weight-seed{s}c", f"EleutherAI/pythia-160m-weight-seed{s}-corrected") for s in (1, 2)]
    return runs


def is_main_seed(size, label):
    return label.startswith("seed") and (size, label) not in OUTLIER_RUNS


# ---------------------------------------------------------------- downloads
def download_checkpoint(repository, step, scratch, retries=6):
    from huggingface_hub import snapshot_download
    target = os.path.join(scratch, repository.replace("/", "__") + f"__step{step}")
    last = None
    for attempt in range(retries):
        try:
            snapshot_download(repository, revision=f"step{step}", local_dir=target,
                              allow_patterns=["config.json", "model.safetensors"])
            if not os.path.exists(os.path.join(target, "model.safetensors")):
                snapshot_download(repository, revision=f"step{step}", local_dir=target,
                                  allow_patterns=["config.json", "pytorch_model.bin"])
            return target
        except Exception as error:  # network hiccups: back off and retry
            last = error
            if "NotFound" in type(error).__name__ or "RevisionNotFound" in type(error).__name__:
                break
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{repository} step{step}: {type(last).__name__}: {str(last)[:200]}")


def tiny_offline_model(repository, step, scratch, hidden=32, layers=2):
    """A tiny random GPT-NeoX whose weights depend on the run and drift with the step (pipeline tests)."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(sum(ord(c) for c in repository))
    cfg = GPTNeoXConfig(vocab_size=VOCABULARY, hidden_size=hidden, num_hidden_layers=layers,
                        num_attention_heads=2, intermediate_size=2 * hidden, max_position_embeddings=2048)
    model = GPTNeoXForCausalLM(cfg)
    torch.manual_seed(1234)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * np.log1p(step) * torch.randn_like(p))
    target = os.path.join(scratch, repository.replace("/", "__") + f"__step{step}")
    model.save_pretrained(target)
    return target


def load_model(path, device, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    return model.to(device).eval()


# ---------------------------------------------------------------- probes
def probe_views(tokens, seed=0, per_doc=2, min_pos=128):
    """Three views of one probe set of documents [n_docs, T]:
    token positions (per_doc per document, position >= min_pos so there is context),
    mean over positions 1..T-1 (position 0 excluded: Pythia's first token carries massive activations),
    and the last token (Li et al.'s object)."""
    n_docs, T = tokens.shape
    rng = np.random.default_rng(seed)
    lo = min(min_pos, T - 2)
    pos = np.stack([rng.choice(np.arange(lo, T), size=per_doc, replace=False) for _ in range(n_docs)])
    return {"doc": np.repeat(np.arange(n_docs), per_doc), "pos": pos.reshape(-1)}


@torch.no_grad()
def hidden_views(model, tokens, views, device, batch=32, dtype=torch.float16):
    """Returns dict of arrays [L+1, N, d] for 'tok', 'mean', 'last', plus mean next-token loss per doc."""
    n_docs, T = tokens.shape
    want = {d: [] for d in range(n_docs)}
    for i, (d, p) in enumerate(zip(views["doc"], views["pos"])):
        want[d].append((i, p))
    tok_out, mean_out, last_out, losses = None, None, None, np.zeros(n_docs)
    S2, S1, n_all = None, None, 0     # second and first moments over ALL token positions (Li et al. need ~10k samples)
    for start in range(0, n_docs, batch):
        ids = torch.as_tensor(tokens[start:start + batch], dtype=torch.long, device=device)
        out = model(ids, output_hidden_states=True)
        hs = torch.stack(out.hidden_states)                     # [L+1, B, T, d]
        if tok_out is None:
            Lp1, _, _, dim = hs.shape
            tok_out = np.zeros((Lp1, len(views["doc"]), dim), dtype=np.float16)
            mean_out = np.zeros((Lp1, n_docs, dim), dtype=np.float16)
            last_out = np.zeros((Lp1, n_docs, dim), dtype=np.float16)
            S2 = torch.zeros((Lp1, dim, dim), dtype=torch.float64, device=device)
            S1 = torch.zeros((Lp1, dim), dtype=torch.float64, device=device)
        flat = hs[:, :, 1:].float().reshape(hs.shape[0], -1, hs.shape[-1])     # [L+1, B*(T-1), d]
        S2 += torch.bmm(flat.transpose(1, 2), flat).double()
        S1 += flat.sum(1).double()
        n_all += flat.shape[1]
        mean_out[:, start:start + ids.shape[0]] = hs[:, :, 1:].float().mean(2).to(dtype).cpu().numpy()
        last_out[:, start:start + ids.shape[0]] = hs[:, :, -1].to(dtype).cpu().numpy()
        for b in range(ids.shape[0]):
            for i, p in want[start + b]:
                tok_out[:, i] = hs[:, b, p].to(dtype).cpu().numpy()
        logp = torch.log_softmax(out.logits[:, :-1].float(), -1)
        nll = -logp.gather(-1, ids[:, 1:, None])[..., 0]
        losses[start:start + ids.shape[0]] = nll.mean(1).cpu().numpy()
    mu = S1 / n_all
    cov = S2 / n_all - mu[:, :, None] * mu[:, None, :]
    cov_eigs = torch.linalg.eigvalsh(cov.cpu()).flip(1).clamp_min(0).numpy().astype(np.float32)   # [L+1, d], descending
    return {"tok": tok_out, "mean": mean_out, "last": last_out, "cov_eigs": cov_eigs, "n_all": n_all}, losses


def _final_norm_and_unembed(model):
    base = getattr(model, "base_model", model)
    norm = getattr(base, "final_layer_norm", None) or getattr(base, "norm", None) or getattr(base, "ln_f", None)
    return norm, model.get_output_embeddings()


def hidden_views_v5(model, tokens, views, device, batch=32, dtype=torch.float16, lens=True, observer=True,
                    obs_rank=128, save_obs_tok=False):
    """Stage B collector pass. Same views as hidden_views (tok / mean / last / cov_eigs / doc loss; identical numbers),
    plus, per layer l = 0..L:
      lens_loss [L+1, n_docs]  logit lens (M6): final LayerNorm + unembedding applied to layer l, mean next-token loss
                               per document over positions 1..T-1 (same positions as the model's own loss).
                               Whether the last saved hidden state is already normalised is DETECTED: the raw unembedding
                               of the last state is compared with the model's own loss (flag last_post_ln).
      obs_eigs [L+1, d]        observer spectrum: eigenvalues (descending) of E[g g^T], g = d(summed next-token loss)/d h_l
                               at a token position, over ALL positions 1..T-2 (about 260k samples; position 0 left out as
                               in cov_eigs, position T-1 feeds no loss). It says how many
                               directions of layer l the loss actually uses (participation ratio = d_obs; the LM analogue
                               of W1 run A's observer Gram, with the loss gradient in place of the logit Jacobian).
      obs_vecs [L+1, d, r]     the top r eigenvectors (columns), float16, for the observed / unobserved split.
      obs_tok [L+1, N, d]      (optional) the gradients at the sampled token positions.
    Gradients are taken w.r.t. activations only (weights frozen), in the model's dtype, with the loss summed in float32.
    A batch whose gradients are not finite is left out of the observer sums and counted in obs_skipped."""
    n_docs, T = tokens.shape
    want = {d: [] for d in range(n_docs)}
    for i, (d, p) in enumerate(zip(views["doc"], views["pos"])):
        want[d].append((i, p))
    norm, unembed = _final_norm_and_unembed(model)
    for p in model.parameters():
        p.requires_grad_(False)
    tok_out = mean_out = last_out = obs_tok = None
    losses = np.zeros(n_docs)
    lens_out, raw_last = None, np.zeros(n_docs)
    S2 = S1 = G2 = None
    n_all, n_obs, skipped = 0, 0, 0
    for start in range(0, n_docs, batch):
        ids = torch.as_tensor(tokens[start:start + batch], dtype=torch.long, device=device)
        B = ids.shape[0]
        if observer:
            emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            out = model(inputs_embeds=emb, output_hidden_states=True)
        else:
            with torch.no_grad():
                out = model(ids, output_hidden_states=True)
        hs_list = list(out.hidden_states)
        logp = torch.log_softmax(out.logits[:, :-1].float(), -1)
        nll = -logp.gather(-1, ids[:, 1:, None])[..., 0]                     # [B, T-1]
        losses[start:start + B] = nll.detach().mean(1).cpu().numpy()
        grads = None
        if observer:
            grads = torch.autograd.grad(nll.sum(), hs_list, allow_unused=True)
            del logp
        with torch.no_grad():
            hs = torch.stack([h.detach() for h in hs_list])                 # [L+1, B, T, d]
            Lp1, _, _, dim = hs.shape
            if tok_out is None:
                tok_out = np.zeros((Lp1, len(views["doc"]), dim), dtype=np.float16)
                mean_out = np.zeros((Lp1, n_docs, dim), dtype=np.float16)
                last_out = np.zeros((Lp1, n_docs, dim), dtype=np.float16)
                S2 = torch.zeros((Lp1, dim, dim), dtype=torch.float64, device=device)
                S1 = torch.zeros((Lp1, dim), dtype=torch.float64, device=device)
                if observer:
                    G2 = torch.zeros((Lp1, dim, dim), dtype=torch.float64, device=device)
                    if save_obs_tok:
                        obs_tok = np.zeros((Lp1, len(views["doc"]), dim), dtype=np.float16)
                if lens:
                    lens_out = np.zeros((Lp1, n_docs), dtype=np.float32)
            flat = hs[:, :, 1:].float().reshape(Lp1, -1, dim)
            S2 += torch.bmm(flat.transpose(1, 2), flat).double()
            S1 += flat.sum(1).double()
            n_all += flat.shape[1]
            mean_out[:, start:start + B] = hs[:, :, 1:].float().mean(2).to(dtype).cpu().numpy()
            last_out[:, start:start + B] = hs[:, :, -1].to(dtype).cpu().numpy()
            for b in range(B):
                for i, p in want[start + b]:
                    tok_out[:, i] = hs[:, b, p].to(dtype).cpu().numpy()
            if observer:
                g = torch.stack([torch.zeros_like(hs_list[0]) if x is None else x for x in grads])   # [L+1, B, T, d]
                gflat = g[:, :, 1:-1].float().reshape(Lp1, -1, dim)      # positions 1..T-2 (0: massive activations; T-1 feeds no loss)
                if torch.isfinite(gflat).all():
                    G2 += torch.bmm(gflat.transpose(1, 2), gflat).double()
                    n_obs += gflat.shape[1]
                    if save_obs_tok:
                        for b in range(B):
                            for i, p in want[start + b]:
                                obs_tok[:, i] = g[:, b, p].to(dtype).cpu().numpy()
                else:
                    skipped += 1
                del g, gflat
            if lens:
                target = ids[:, 1:, None]
                for l in range(Lp1):
                    h = hs[l, :, :-1]
                    lg = unembed(norm(h)) if norm is not None else unembed(h)
                    lp = torch.log_softmax(lg.float(), -1)
                    lens_out[l, start:start + B] = (-lp.gather(-1, target)[..., 0]).mean(1).cpu().numpy()
                lg = unembed(hs[-1, :, :-1])
                lp = torch.log_softmax(lg.float(), -1)
                raw_last[start:start + B] = (-lp.gather(-1, target)[..., 0]).mean(1).cpu().numpy()
                del lg, lp
        del out, hs, hs_list, grads, nll
    res = {"tok": tok_out, "mean": mean_out, "last": last_out, "n_all": n_all}
    mu = S1 / n_all
    cov = S2 / n_all - mu[:, :, None] * mu[:, None, :]
    res["cov_eigs"] = torch.linalg.eigvalsh(cov.cpu()).flip(1).clamp_min(0).numpy().astype(np.float32)
    if lens:
        post_ln = bool(np.max(np.abs(raw_last - losses)) < 1e-2)    # last state already normalised -> no second LayerNorm
        if post_ln:
            lens_out[-1] = raw_last
        res["lens_loss"], res["last_post_ln"] = lens_out, post_ln
        res["lens_check"] = float(np.max(np.abs(lens_out[-1] - losses)))   # must be ~0 (fp16 rounding) either way
    if observer:
        r = min(obs_rank, G2.shape[-1])
        if n_obs:
            w, V = torch.linalg.eigh((G2 / n_obs).cpu())
            w, V = w.flip(-1).clamp_min(0), V.flip(-1)
        else:
            w = torch.full(G2.shape[:2], float("nan"), dtype=torch.float64); V = torch.zeros_like(G2.cpu())
        res["obs_eigs"] = w.numpy().astype(np.float32)
        res["obs_vecs"] = V[:, :, :r].numpy().astype(np.float16)
        res["obs_n"], res["obs_skipped"] = n_obs, skipped
        if save_obs_tok:
            res["obs_tok"] = obs_tok
    return res, losses


# ---------------------------------------------------------------- geometry
def prepare(H, mode="center_unit"):
    """Activation hygiene before any kernel (Mehrer: mean-centring matters; Pythia has outlier dims)."""
    H = torch.as_tensor(H, dtype=torch.float64)
    H = H - H.mean(0, keepdim=True)
    if mode == "center":
        return H
    if mode == "center_unit":
        return H / H.norm(dim=1, keepdim=True).clamp_min(1e-12)
    if mode == "zscore":
        return H / H.std(0, keepdim=True).clamp_min(1e-12)
    raise ValueError(mode)


def diffusion_operator(H, bw=1.0):
    sq = (H * H).sum(1)
    D2 = (sq[:, None] + sq[None, :] - 2 * H @ H.T).clamp_min(0)
    off = D2[~torch.eye(D2.shape[0], dtype=torch.bool, device=D2.device)]
    med = off[off > 0].median() if (off > 0).any() else torch.tensor(1.0, dtype=H.dtype, device=H.device)
    K = torch.exp(-D2 / (bw * med))
    d = K.sum(1)
    return K / torch.sqrt(d[:, None] * d[None, :])


def modes(H, bw=1.0, prep="center_unit", device="cpu", k=None, full_w=False):
    """Eigenvalues (descending) and eigenvectors of the diffusion operator; mode 0 = trivial.
    full_w=True (v6, for M10): the eigenvalues are returned in full (all N) and only the eigenvectors are cut to k."""
    Hp = prepare(H, prep).to(device=device, dtype=torch.float32 if device == "cuda" else torch.float64)
    w, U = torch.linalg.eigh(diffusion_operator(Hp, bw))   # float32 on GPU (consumer GPUs are slow in float64)
    w, U = w.flip(0), U.flip(1)
    if k is not None:
        w, U = (w if full_w else w[:k]), U[:, :k]
    return w.cpu().numpy(), U.cpu().numpy()


def overlap(Ua, Ub):
    """||Ua^T Ub||_F^2 / dim(Ua); 1 means span(Ua) lies inside span(Ub)."""
    return float(np.sum((Ua.T @ Ub) ** 2) / max(Ua.shape[1], 1))


def chance_corrected(x, chance):
    return (x - chance) / (1 - chance) if chance < 1 else 0.0


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y) ** 2
    return float(hsic / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))


def mutual_knn(X, Y, k=10):
    def knn(Z):
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        S = Z @ Z.T
        np.fill_diagonal(S, -np.inf)
        return np.argsort(-S, axis=1)[:, :k]
    a, b = knn(X), knn(Y)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def rdm_consistency(X, Y):
    """Mehrer et al.: r^2 between upper triangles of correlation-distance RDMs."""
    def rdm(Z):
        Z = Z - Z.mean(1, keepdims=True)
        Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)
        return 1 - Z @ Z.T
    iu = np.triu_indices(X.shape[0], 1)
    r = np.corrcoef(rdm(X)[iu], rdm(Y)[iu])[0, 1]
    return float(r * r)


def rankme_alpha(H, fit_lo=5, fit_hi=512):
    """Li et al.: RankMe = exp(entropy of covariance eigenvalues); alpha-ReQ = power-law decay rate."""
    H = np.asarray(H, np.float64)
    H = H - H.mean(0)
    s = np.linalg.svd(H, compute_uv=False) ** 2
    s = s[s > 1e-12 * s[0]]
    p = s / s.sum()
    rankme = float(np.exp(-(p * np.log(p)).sum()))
    hi = min(fit_hi, len(s) // 2)
    if hi <= fit_lo + 3:
        return rankme, float("nan")
    i = np.arange(fit_lo, hi)
    alpha = float(-np.polyfit(np.log(i + 1), np.log(s[i]), 1)[0])
    return rankme, alpha


def rankme_alpha_from_eigs(s, fit_lo=5, fit_hi=512):
    """Same two numbers from covariance eigenvalues (descending), e.g. the all-token spectrum saved at collection."""
    s = np.asarray(s, np.float64)
    s = s[s > 1e-12 * s[0]]
    p = s / s.sum()
    rankme = float(np.exp(-(p * np.log(p)).sum()))
    hi = min(fit_hi, len(s) // 2)
    if hi <= fit_lo + 3:
        return rankme, float("nan")
    i = np.arange(fit_lo, hi)
    return rankme, float(-np.polyfit(np.log(i + 1), np.log(s[i]), 1)[0])


def input_descriptors(tokens, views, dim=256, context=8, seed=7):
    """Model-free descriptions of each probe row, built from token ids only (no network):
      'ident'  a fixed random vector per token id (equal tokens coincide, as at layer 0 of a rotary model)
               plus half-weight mean of the vectors of the previous `context` tokens (local context bag)
      'freq'   log frequency of the token in the probe (Li et al.: frequent tokens are learned first)
      'bag'    mean of the token vectors over the document (for the mean-pooled view; the toy's bag-of-characters)
    Returns {view: {name: array [N, k]}} for views tok / last / mean."""
    tokens = np.asarray(tokens)
    n_docs, T = tokens.shape
    ids, inv = np.unique(tokens, return_inverse=True)
    inv = inv.reshape(tokens.shape)
    E = np.random.default_rng(seed).standard_normal((len(ids), dim)).astype(np.float32) / np.sqrt(dim)
    counts = np.bincount(inv.reshape(-1), minlength=len(ids)).astype(np.float64)
    logf = np.log(counts / counts.sum())

    def at(doc, pos):
        cur = E[inv[doc, pos]]
        ctx = np.zeros_like(cur)
        for j in range(1, context + 1):
            ok = pos - j >= 0
            ctx[ok] += E[inv[doc[ok], pos[ok] - j]]
        ident = np.concatenate([cur, 0.5 * ctx / context ** 0.5], 1)
        return {"ident": ident, "freq": logf[inv[doc, pos]][:, None]}

    out = {"tok": at(np.asarray(views["doc"]), np.asarray(views["pos"])),
           "last": at(np.arange(n_docs), np.full(n_docs, T - 1))}
    bag = np.stack([E[inv[d, 1:]].mean(0) for d in range(n_docs)])
    out["mean"] = {"ident": bag, "freq": logf[inv[:, 1:]].mean(1)[:, None]}
    return out


def eigengap_bands(w, n_max, start=1, min_size=4):
    """Band edges cut at the largest eigengap inside roughly octave-wide windows of the spectrum
    (window [lo, max(2 lo, lo + 2 min_size)]). Returns half-open (start, end) index ranges; mode 0 excluded."""
    edges, lo = [start], start
    n_max = min(n_max, len(w) - 1)
    while lo < n_max:
        hi = min(max(2 * lo, lo + 2 * min_size), n_max)
        if hi - lo < min_size:
            break
        cand = np.arange(lo + min_size, hi + 1)
        gaps = w[cand - 1] - w[cand]
        cut = int(cand[int(np.argmax(gaps))])
        edges.append(cut)
        lo = cut
    return [(a, b) for a, b in zip(edges[:-1], edges[1:])]


FIXED_BANDS = [(1, 9), (9, 17), (17, 25), (33, 41), (65, 73), (129, 137), (257, 265), (513, 521)]
