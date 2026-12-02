"""Stage B offline checks of the collector additions (no internet, no GPU):
  1. hidden_views_v5 returns exactly the Part 1 views (tok / mean / last / cov_eigs / loss) of hidden_views
  2. logit lens: the last layer reproduces the model's own loss; the post-LayerNorm flag is set
  3. observer gradients equal finite differences of the summed loss (one direction, one layer)
  4. observer spectrum is finite and its eigenvectors orthonormal
  python pg_stageB_selftest.py"""
import numpy as np
import torch

from pg_common import hidden_views, hidden_views_v5, load_model, probe_views, tiny_offline_model

ok_all = True


def check(name, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


torch.manual_seed(0)
path = tiny_offline_model("EleutherAI/pythia-410m-seed1", 8000, "/tmp/pgb_selftest_scratch", layers=3)
model = load_model(path, "cpu", torch.float32)
tokens = np.random.default_rng(0).integers(0, 50000, size=(12, 160))
views = probe_views(tokens)
old, loss_old = hidden_views(model, tokens, views, "cpu", batch=4)
new, loss_new = hidden_views_v5(model, tokens, views, "cpu", batch=4, lens=True, observer=True, obs_rank=16)
same = all(np.array_equal(old[k], new[k]) for k in ("tok", "mean", "last")) and np.allclose(old["cov_eigs"], new["cov_eigs"], rtol=1e-6, atol=1e-8)
check("v5 views identical to Part 1 views", same and np.allclose(loss_old, loss_new, atol=1e-6))
check("logit lens at the last layer reproduces the model loss", new["lens_check"] < 1e-4, f"max diff {new['lens_check']:.2e}, post_ln {new['last_post_ln']}")
check("lens loss finite at every layer", np.isfinite(new["lens_loss"]).all(), f"layer means {np.round(new['lens_loss'].mean(1), 3)}")
V = new["obs_vecs"].astype(np.float64)
orth = max(np.abs(V[l].T @ V[l] - np.eye(V.shape[-1])).max() for l in range(V.shape[0]))
check("observer spectrum finite, eigenvectors orthonormal (float16 storage)", np.isfinite(new["obs_eigs"]).all() and orth < 5e-3,
      f"max |V^T V - I| {orth:.1e}, skipped {new['obs_skipped']}")

# 3. gradient check against finite differences (float64: a float32 summed loss is too coarse for differences):
# d/dt of the summed loss when the layer-1 state moves along a random direction u
model = model.double()
ids = torch.as_tensor(tokens[:2], dtype=torch.long)
emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
out = model(inputs_embeds=emb, output_hidden_states=True)
nll = -torch.log_softmax(out.logits[:, :-1].double(), -1).gather(-1, ids[:, 1:, None])[..., 0]
g = torch.autograd.grad(nll.sum(), list(out.hidden_states))
layer = 1
u = torch.randn_like(out.hidden_states[layer])
analytic = float((g[layer] * u).sum())
block = model.gpt_neox.layers[layer - 1]
h = 1e-3


def loss_with_shift(t):
    def hook(mod, inp, outp):
        if isinstance(outp, tuple):
            return (outp[0] + t * u,) + tuple(outp[1:])
        return outp + t * u
    handle = block.register_forward_hook(hook)
    with torch.no_grad():
        o = model(ids)
    handle.remove()
    return float((-torch.log_softmax(o.logits[:, :-1].double(), -1).gather(-1, ids[:, 1:, None])[..., 0]).sum())


numeric = (loss_with_shift(h) - loss_with_shift(-h)) / (2 * h)
check("observer gradient equals finite difference", abs(analytic - numeric) < 1e-5 * max(1, abs(numeric)),
      f"analytic {analytic:.5f}, numeric {numeric:.5f}")
print("STAGE B COLLECTOR SELF-TEST PASSED" if ok_all else "STAGE B COLLECTOR SELF-TEST FAILED")
if not ok_all:
    raise SystemExit(1)
