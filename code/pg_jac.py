"""Stage B v7.1, Part 2 (22 Nov 2026): the strong modes of each component, per checkpoint. Inference only.

Changed after the smoke run on real Pythia-70M checkpoints (22 Nov; plan file section 9):
  - derivatives are exact (forward-mode AD with plain "eager" attention). Central differences failed the adjoint check
    in the late blocks of the trained model (up to 4%); they remain only as a fallback, and the check is still stored;
  - K = 4 carriers, not 16: the spectra are one to four strong modes on a flat bulk, and 16 "carriers" cut the bulk at an
    arbitrary place (measuring one checkpoint twice gave MLP carrier subspaces overlapping only 0.5-0.6);
  - components attn and mlp only (with the parallel residual of Pythia the block Jacobian is their sum), one window
    (the whole depth).

Setting. n documents, each cut to its first T tokens; the measured token is the LAST one of each document. Adding a
small vector delta to the stream entering block l at that token changes what the block writes at the same token by
J(x) delta. Because attention is causal, a change at the last token reaches no other token, so the same-token response
is exact for one block AND for the chain of all blocks (the response after L blocks is prod (I + J_block)).

For each component c (d x d Jacobians, d = stream width):
  S [q]                 singular values of the MEAN Jacobian over the n tokens (randomised SVD, q probes, one power
                        iteration): the top ones are the strong modes; the rest samples the bulk
  U, V [d, K]           top-K output and input modes (the "carriers")
  split [4]             coherent, gain jitter, coupling, leak as shares of E|J(x)|_F^2, with G(x) = U^T J(x) V:
                        coherent = sum_k mean(G_kk)^2, jitter = sum_k var(G_kk), coupling = E sum_{j != k} G_jk^2, leak = rest
  total, mean_energy    E|J(x)|_F^2 (carrier part exact, the rest by Hutchinson) and |mean J|_F^2 (Hutchinson)
  f_in, f_out [n, K]    each carrier as a function on the tokens: v_k^T h(x) and u_k^T write(x) (compared across seeds)
  gain [n, K]           the input-dependent gains G_kk(x)
adjoint_check_<l>       u^T (mean J) omega from the JVPs against (mean J^T u)^T omega from reverse mode (must be < 0.01)
exact                   1 if forward-mode AD was used, 0 if the central-difference fallback was."""
import numpy as np
import torch
import torch.autograd.forward_ad as fwad

K_CARRIERS = 4
Q_PROBES = 24
COMPS = ("attn", "mlp")


class Replay:
    """Caches the input of every block (and the arguments the model passes to it) for one batch of documents, then
    re-runs single blocks or windows of blocks with a perturbation at the last token."""

    def __init__(self, model, ids):
        self.layers = list(model.gpt_neox.layers)
        self.kw = [None] * len(self.layers)
        hooks = [layer.register_forward_pre_hook(lambda m, a, k, l=l: self._keep(l, a, k), with_kwargs=True)
                 for l, layer in enumerate(self.layers)]
        try:
            with torch.no_grad():
                out = model(ids, output_hidden_states=True, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        self.h = [x.detach().float() for x in out.hidden_states]          # h[l] = stream entering block l

    def _keep(self, l, args, kwargs):
        kw = dict(kwargs)
        for name in ("layer_past", "past_key_value", "past_key_values"):
            if name in kw:
                kw[name] = None
        if "use_cache" in kw:
            kw["use_cache"] = False
        kw.pop("hidden_states", None)
        self.kw[l] = (tuple(args[1:]), kw)

    def _run(self, l, h):
        args, kw = self.kw[l]
        grab = {}
        layer = self.layers[l]
        h1 = layer.attention.register_forward_hook(lambda m, a, o: grab.__setitem__("attn", o[0] if isinstance(o, tuple) else o))
        h2 = layer.mlp.register_forward_hook(lambda m, a, o: grab.__setitem__("mlp", o[0] if isinstance(o, tuple) else o))
        try:
            out = layer(h, *args, **kw)
        finally:
            h1.remove()
            h2.remove()
        out = out[0] if isinstance(out, tuple) else out
        return out, grab["attn"][:, -1], grab["mlp"][:, -1]

    def probe_exact(self):
        """True if forward-mode AD runs through a block (needs attention without the fused scaled-dot-product kernel)."""
        try:
            with torch.no_grad():
                self.block_jvp(0, torch.ones_like(self.h[0][:, -1]))
            return True
        except Exception:
            return False

    def _dual(self, h, tangent_last):
        t = torch.zeros_like(h)
        t[:, -1] = tangent_last
        return fwad.make_dual(h, t)

    def block_jvp(self, l, v):
        """Exact J(x) v for every token x: v is [d] (same direction for all) or [n, d]. dict attn, mlp -> [n, d]."""
        with fwad.dual_level():
            out, a, m = self._run(l, self._dual(self.h[l], v.expand_as(self.h[l][:, -1])))
            return {"attn": fwad.unpack_dual(a).tangent.detach(), "mlp": fwad.unpack_dual(m).tangent.detach()}

    def window_jvp(self, a, b, v):
        with fwad.dual_level():
            h = self._dual(self.h[a], v.expand_as(self.h[a][:, -1]))
            for l in range(a, b):
                h, _, _ = self._run(l, h)
            return fwad.unpack_dual(h[:, -1]).tangent.detach()

    def block(self, l, delta=None):
        """Writes of block l at the last token, with delta [n, d] added to its input there: dict attn, mlp, block."""
        h = self.h[l]
        if delta is not None:
            h = h.clone()
            h[:, -1] = h[:, -1] + delta
        out, a, m = self._run(l, h)
        return {"attn": a, "mlp": m, "block": out[:, -1] - h[:, -1]}

    def window(self, a, b, delta=None):
        """Stream at the last token after blocks [a, b), with delta added to the input of block a there."""
        h = self.h[a]
        if delta is not None:
            h = h.clone()
            h[:, -1] = h[:, -1] + delta
        for l in range(a, b):
            h, _, _ = self._run(l, h)
        return h[:, -1]


def _jvp(f, h_last, V, eps=1e-2):
    """Central-difference J(x) v for every token x and every column v of V [d, m]: dict name -> [m, n, d].
    The step is eps * |h(x)| along the unit vector v."""
    out = None
    scale = eps * h_last.norm(dim=1, keepdim=True)                         # [n, 1]
    with torch.no_grad():
        for j in range(V.shape[1]):
            v = V[:, j] / V[:, j].norm()
            plus, minus = f(scale * v), f(-scale * v)
            if out is None:
                out = {k: [] for k in plus}
            for k in plus:
                out[k].append((plus[k] - minus[k]) / (2 * scale) * V[:, j].norm())
    return {k: torch.stack(v) for k, v in out.items()}


def _vjp_mean(f_grad, Q):
    """mean_x J(x)^T q for every column q of Q [d, m]: [d, m]."""
    return torch.stack([f_grad(Q[:, j]) for j in range(Q.shape[1])], 1)


def _analyse(JO, omega, vjp_mean, jvp_cols, h_last, write, K, power=1):
    """JO [q, n, d] = J(x) omega_j. Returns the record of one component.
    power: subspace (power) iterations of the randomised range finder. Without one, measuring the same checkpoint twice
    with different probes gave carrier subspaces that overlapped only 0.92 on average (rehearsal of 22 Nov)."""
    q, n, d = JO.shape
    Y = JO.mean(1).T                                                       # mean J @ Omega, [d, q]
    mean_energy = float((Y ** 2).sum() / q)
    Qm, _ = torch.linalg.qr(Y)                                             # range of the mean Jacobian
    for _ in range(power):
        Z, _ = torch.linalg.qr(vjp_mean(Qm))                               # mean J^T Q, orthonormalised   [d, q]
        Qm, _ = torch.linalg.qr(jvp_cols(Z).mean(1).T)                     # mean J Z                      [d, q]
    B = vjp_mean(Qm).T                                                     # Q^T meanJ, [q, d]
    Ub, S, Vh = torch.linalg.svd(B, full_matrices=False)
    U, V = (Qm @ Ub)[:, :K], Vh.T[:, :K]
    JV = jvp_cols(V)                                                       # [K, n, d] = J(x) v_k
    # E|J(x)|_F^2 = (carrier columns, exact) + (the rest, Hutchinson on the probes with the carriers projected out).
    # A plain Hutchinson estimate is too noisy when a few modes dominate (17% off with 24 probes in the planted test).
    rest = JO - torch.einsum("knd,kq->qnd", JV, V.T @ omega)
    total = float((JV ** 2).sum((0, 2)).mean() + (rest ** 2).sum(2).mean())
    G = torch.einsum("dj,knd->njk", U, JV)                                 # G[x, j, k] = u_j^T J(x) v_k
    diag = torch.diagonal(G, dim1=1, dim2=2)                               # [n, K]
    coh = float((diag.mean(0) ** 2).sum())
    jit = float(diag.var(0, unbiased=False).sum())
    coup = float((G ** 2).sum((1, 2)).mean() - (diag ** 2).sum(1).mean())
    leak = total - coh - jit - coup
    return dict(S=S.cpu().numpy().astype(np.float32), U=U.cpu().numpy().astype(np.float16), V=V.cpu().numpy().astype(np.float16),
                split=np.array([coh, jit, coup, leak], np.float64) / max(total, 1e-30), total=total, mean_energy=mean_energy,
                f_in=(h_last @ V).cpu().numpy().astype(np.float32), f_out=(write @ U).cpu().numpy().astype(np.float32),
                gain=diag.cpu().numpy().astype(np.float32))


def set_eager(model):
    """Plain attention (matmul + softmax) so that forward-mode AD works. Same numbers as the fused kernel."""
    try:
        model.set_attn_implementation("eager")
    except Exception:
        try:
            model.config._attn_implementation = "eager"
        except Exception:
            pass


def collect_jac(model, tokens, device, n_docs=128, T=160, K=K_CARRIERS, q=Q_PROBES, seed=5, windows=True, chunk=64, power=1):
    """Returns a flat dict of arrays: '<comp>_<l>_<field>' for comp in attn, mlp and 'win_0_<L>_<field>'."""
    model = model.float()
    set_eager(model)
    for p in model.parameters():
        p.requires_grad_(False)
    L = len(model.gpt_neox.layers)
    g = torch.Generator(device="cpu").manual_seed(seed)
    recs = {}
    ids_all = torch.as_tensor(tokens[:n_docs, :T], dtype=torch.long)
    d = model.get_input_embeddings().weight.shape[1]
    omega = torch.randn(d, q, generator=g).to(device)
    replays = [Replay(model, ids_all[s:s + chunk].to(device)) for s in range(0, len(ids_all), chunk)]
    exact = replays[0].probe_exact()
    n = len(ids_all)

    def cols(fn_exact, fn_fd, h_of, V):
        """J(x) V[:, j] for all tokens: dict name -> [m, n, d]."""
        outs = []
        for r in replays:
            if exact:
                with torch.no_grad():
                    per = [fn_exact(r, V[:, j]) for j in range(V.shape[1])]
                outs.append({k: torch.stack([p[k] for p in per]) for k in per[0]})
            else:
                outs.append(_jvp(lambda dl: fn_fd(r, dl), h_of(r), V))
        return {k: torch.cat([o[k] for o in outs], dim=1) for k in outs[0]}

    def vjp_mean_of(fn_grad):
        def vjp_mean(Q):
            tot = torch.zeros(d, Q.shape[1], device=device)
            for r in replays:
                delta = torch.zeros_like(r.h[0][:, -1], requires_grad=True)
                out = fn_grad(r, delta)
                for j in range(Q.shape[1]):
                    (gr,) = torch.autograd.grad((out @ Q[:, j]).sum(), delta, retain_graph=j + 1 < Q.shape[1])
                    tot[:, j] += gr.sum(0)
            return tot / n
        return vjp_mean

    for l in range(L):
        blk = lambda V: cols(lambda r, v: r.block_jvp(l, v), lambda r, dl: {k: x for k, x in r.block(l, dl).items() if k in COMPS},
                             lambda r: r.h[l][:, -1], V)
        JO = blk(omega)
        with torch.no_grad():
            base = {c: torch.cat([r.block(l)[c] for r in replays]) for c in COMPS}
        h_last = torch.cat([r.h[l][:, -1] for r in replays])
        worst = 0.0
        for comp in COMPS:
            vjp_mean = vjp_mean_of(lambda r, delta, comp=comp: r.block(l, delta)[comp])
            rec = _analyse(JO[comp], omega, vjp_mean, lambda V, comp=comp: blk(V)[comp], h_last, base[comp], K, power)
            recs.update({f"{comp}_{l}_{k}": v for k, v in rec.items()})
            u = torch.randn(d, 1, generator=g).to(device)
            lhs, rhs = JO[comp].mean(1) @ u[:, 0], vjp_mean(u)[:, 0] @ omega
            worst = max(worst, float((lhs - rhs).norm() / rhs.norm().clamp_min(1e-30)))
        recs[f"adjoint_check_{l}"] = worst
    if windows and L >= 2:
        win = lambda V: cols(lambda r, v: {"w": r.window_jvp(0, L, v)}, lambda r, dl: {"w": r.window(0, L, dl)},
                             lambda r: r.h[0][:, -1], V)["w"]
        with torch.no_grad():
            out0 = torch.cat([r.window(0, L) for r in replays])
        rec = _analyse(win(omega), omega, vjp_mean_of(lambda r, delta: r.window(0, L, delta)), win,
                       torch.cat([r.h[0][:, -1] for r in replays]), out0, K, power)
        recs.update({f"win_0_{L}_{k}": v for k, v in rec.items()})
    recs.update(L=L, d=d, K=K, q=q, n=n, T=T, exact=int(exact), jac_tokens=ids_all[:, -1].numpy().astype(np.int32))
    return recs
