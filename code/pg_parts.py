"""Stage B v7 (21 Nov 2026): the LLM by component, per checkpoint. Inference only.

collect_parts(model, tokens, views, device) returns, for the N probe token positions of `views`:
  U_stream [L+1, N, k], w_stream [L+1, N]   diffusion modes (top k, float16) and the FULL spectrum of the residual stream
                                             (layer 0 = token embedding, layer l = stream after block l)
  U_attn, w_attn [L, ...]                    same for what the attention sublayer of block l+1 writes
  U_mlp, w_mlp   [L, ...]                    same for what the MLP sublayer writes
  U_logit [N, k], w_logit [N]                same for the logit vectors (output boundary)
  norm_attn, norm_mlp [L]                    mean write norm / mean norm of the stream entering the block ("strength")
  cos_attn, cos_mlp [L]                      mean cosine between the write and the stream entering the block
  pr_stream [L+1], pr_attn [L], pr_mlp [L]   participation ratio of the covariance spectrum over the N tokens
  tok_loss [N], tok_id [N], tok_next [N]     next-token loss at each probe position (NaN at the last position)
  induction, ind_first, ind_second           loss on the 2nd minus the 1st copy of a repeated random sequence
  parallel                                   config.use_parallel_residual (True: both sublayers read the block input)
The geometry of a component is the diffusion operator P = D^-1/2 K D^-1/2 on the probe tokens (pg_common.modes: centred,
unit rows, Gaussian kernel at the median bandwidth). Storing its modes instead of the vectors keeps a checkpoint at
about 0.6 MB per component.

agreement(wa, Ua, wb, Ub, t) is the comparison measure A_t (kernel agreement at diffusion time t, chance-corrected)."""
import numpy as np
import torch

from pg_common import modes

K_MODES = 140
T_SCALES = (2, 8, 32)      # t = 1 is left out: with 140 stored modes the cross term of A_1 is truncated (flat spectrum)


def _layers(model):
    return model.gpt_neox.layers


def _pr(X):
    """Participation ratio (sum w)^2 / sum w^2 of the covariance eigenvalues of X [N, d] (torch, float32)."""
    X = X - X.mean(0)
    w = torch.linalg.svdvals(X) ** 2
    return float(w.sum() ** 2 / (w ** 2).sum().clamp_min(1e-30))


def _modes(X, device, k):
    w, U = modes(X.float().cpu().numpy() if device == "cpu" else X.float(), bw=1.0, prep="center_unit", device=device,
                 k=k, full_w=True)
    return w.astype(np.float32), U.astype(np.float16)


@torch.no_grad()
def collect_parts(model, tokens, views, device, batch=32, k=K_MODES, induction_seed=11, raw=False):
    n_docs, T = tokens.shape
    doc, pos = np.asarray(views["doc"]), np.asarray(views["pos"])
    N = len(doc)
    layers = _layers(model)
    L = len(layers)
    grab = {}
    hooks = []
    for l, layer in enumerate(layers):
        hooks.append(layer.attention.register_forward_hook(
            lambda m, a, out, l=l: grab.__setitem__(("attn", l), out[0] if isinstance(out, tuple) else out)))
        hooks.append(layer.mlp.register_forward_hook(
            lambda m, a, out, l=l: grab.__setitem__(("mlp", l), out[0] if isinstance(out, tuple) else out)))
    S = A = Mw = None
    logit_rows, tok_loss = [None] * N, np.full(N, np.nan, np.float32)
    try:
        for start in range(0, n_docs, batch):
            ids = torch.as_tensor(tokens[start:start + batch], dtype=torch.long, device=device)
            out = model(ids, output_hidden_states=True)
            hs = out.hidden_states
            d = hs[0].shape[-1]
            if S is None:
                S = torch.zeros((L + 1, N, d), dtype=torch.float32, device=device)
                A = torch.zeros((L, N, d), dtype=torch.float32, device=device)
                Mw = torch.zeros((L, N, d), dtype=torch.float32, device=device)
            sel = np.where((doc >= start) & (doc < start + ids.shape[0]))[0]
            b = torch.as_tensor(doc[sel] - start, device=device)
            p = torch.as_tensor(pos[sel], device=device)
            ix = torch.as_tensor(sel, device=device)
            for l in range(L + 1):
                S[l, ix] = hs[l][b, p].float()
            for l in range(L):
                A[l, ix] = grab[("attn", l)][b, p].float()
                Mw[l, ix] = grab[("mlp", l)][b, p].float()
            lg = out.logits[b, p].float()
            for j, i in enumerate(sel):
                logit_rows[i] = lg[j].cpu()
                if pos[i] + 1 < T:
                    nxt = int(tokens[doc[i], pos[i] + 1])
                    tok_loss[i] = float(-torch.log_softmax(lg[j], -1)[nxt])
            grab.clear()
        # induction: a random sequence shown twice; a model that copies has a much lower loss on the second copy
        rng = np.random.default_rng(induction_seed)
        vocab = model.get_input_embeddings().weight.shape[0]
        half = rng.integers(1000, min(vocab, 30000), size=(32, 64))
        ids = torch.as_tensor(np.concatenate([half, half], 1), dtype=torch.long, device=device)
        logp = torch.log_softmax(model(ids).logits[:, :-1].float(), -1)
        nll = -logp.gather(-1, ids[:, 1:, None])[..., 0]
        ind_first, ind_second = float(nll[:, :63].mean()), float(nll[:, 64:].mean())
    finally:
        for h in hooks:
            h.remove()
    res = dict(parallel=bool(getattr(model.config, "use_parallel_residual", True)), k=k,
               tok_loss=tok_loss, tok_id=tokens[doc, pos].astype(np.int32),
               tok_next=np.where(pos + 1 < T, tokens[doc, np.minimum(pos + 1, T - 1)], -1).astype(np.int32),
               induction=ind_second - ind_first, ind_first=ind_first, ind_second=ind_second)
    kk = min(k, N - 1)
    Us, ws = zip(*[_modes(S[l], device, kk)[::-1] for l in range(L + 1)])
    res.update(U_stream=np.stack(Us), w_stream=np.stack(ws), pr_stream=np.array([_pr(S[l]) for l in range(L + 1)], np.float32))
    for name, X in (("attn", A), ("mlp", Mw)):
        Uc, wc = zip(*[_modes(X[l], device, kk)[::-1] for l in range(L)])
        base = S[:L].norm(dim=-1).mean(1)
        res[f"U_{name}"], res[f"w_{name}"] = np.stack(Uc), np.stack(wc)
        res[f"pr_{name}"] = np.array([_pr(X[l]) for l in range(L)], np.float32)
        res[f"norm_{name}"] = (X.norm(dim=-1).mean(1) / base).cpu().numpy().astype(np.float32)
        res[f"cos_{name}"] = torch.nn.functional.cosine_similarity(X, S[:L], dim=-1).mean(1).cpu().numpy().astype(np.float32)
    lg = torch.stack(logit_rows).to(device)
    res["w_logit"], res["U_logit"] = _modes(lg, device, kk)
    # v8: per-token read-outs of the stream, to see what a collapsed state (very low PR) is made of
    res["tok_pos"], res["tok_doc"] = pos.astype(np.int32), doc.astype(np.int32)
    res["tok_norm"] = S.norm(dim=-1).cpu().numpy().astype(np.float32)                       # [L+1, N]
    share, score = [], []
    for l in range(L + 1):
        X = S[l] - S[l].mean(0)
        _, sv, Vh = torch.linalg.svd(X, full_matrices=False)
        share.append(float(sv[0] ** 2 / (sv ** 2).sum().clamp_min(1e-30)))
        score.append((X @ Vh[0]).cpu().numpy().astype(np.float32))
    res["pc1_share"], res["pc1_score"] = np.array(share, np.float32), np.stack(score)       # [L+1], [L+1, N]
    if raw:   # v8 step B: the vectors themselves (float16), so that geometry restricted to any token subset can be rebuilt
        res["H_stream"], res["H_attn"], res["H_mlp"] = (X.cpu().numpy().astype(np.float16) for X in (S, A, Mw))
    return res


# ---------------------------------------------------------------- comparison measure
def _nontrivial(w, U):
    """Drop the trivial top mode (constant on the tokens after the D^-1/2 scaling)."""
    return np.asarray(w, np.float64)[1:], np.asarray(U, np.float64)[:, 1:]


def agreement(wa, Ua, wb, Ub, t, corrected=True):
    """Kernel agreement at diffusion time t: A_t = <Pa^t, Pb^t> / (|Pa^t| |Pb^t|), P^t = sum_k lam_k^t u_k u_k^T without
    the trivial mode. wa, wb are FULL spectra (norms exact); Ua, Ub hold the top-k modes (cross term truncated; see
    retained()). Chance level for unrelated geometries (a random rotation between them) is
    (sum lam_a^t)(sum lam_b^t) / ((N - 1) |Pa^t| |Pb^t|); corrected=True returns (A - chance) / (1 - chance)."""
    N = len(wa)
    la, Ua = _nontrivial(wa, Ua)
    lb, Ub = _nontrivial(wb, Ub)
    la, lb = np.clip(la, 0, None), np.clip(lb, 0, None)
    ka, kb = Ua.shape[1], Ub.shape[1]
    M = (Ua * la[:ka] ** (t / 2)).T @ (Ub * lb[:kb] ** (t / 2))
    na, nb = np.sqrt((la ** (2 * t)).sum()), np.sqrt((lb ** (2 * t)).sum())
    if na <= 0 or nb <= 0:
        return float("nan")
    A = float((M ** 2).sum() / (na * nb))
    if not corrected:
        return A
    c = float((la ** t).sum() * (lb ** t).sum() / ((N - 1) * na * nb))
    return (A - c) / (1 - c) if c < 1 else float("nan")


def retained(w, k, t):
    """Share of |P^t|^2 carried by the stored modes (flag an A_t whose retained share is below 0.95)."""
    l = np.clip(np.asarray(w, np.float64)[1:], 0, None)
    tot = (l ** (2 * t)).sum()
    return float((l[:k - 1] ** (2 * t)).sum() / tot) if tot > 0 else float("nan")


def dse(w, t=1):
    a = np.abs(np.asarray(w, np.float64)) ** t
    if not np.isfinite(a).all() or a.sum() <= 0:
        return float("nan")
    a = a / a.sum()
    a = a[a > 0]
    return float(-(a * np.log(a)).sum())
