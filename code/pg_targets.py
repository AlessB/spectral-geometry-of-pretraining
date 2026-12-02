"""Part 2, targets: everything the students are distilled toward, computed once from frozen models.

Teacher = Pythia-410M seed 0, final checkpoint; matched layer = output of the penultimate block
(hidden_states[-2]), as in Steindl et al. Target probe = target_probe_1024x512.npy (1,024 sequences).
Two views of the probe: 'mean' (mean over positions 1..511, 1,024 rows; Steindl's object) and 'tok'
(two positions >= 128 per sequence, 2,048 rows).

Writes into --out (default /workspace/pg/targets):
  feat_{view}_{name}.npy  centred features [rows, d] for name in
      teacher (410M seed0), teacher_seed1 (410M seed1), input (410M seed0 layer 0), self70m (70M seed0),
      random (Gaussian, same shape as teacher)
  phate_{view}.npy        Steindl target: PHATE (t auto) of the teacher diffusion operator into d_S = 512
                          dims, Procrustes-aligned (with scale) to the teacher's top-512 PCA projection
  diffmap_{view}.npy      diffusion-map coordinates lambda_k^t psi_k at t = 1, k = 1..512, same alignment
  band_{view}_{b0}_{b1}.npy  orthonormal teacher band bases (only with --bands, after gate G1)
  probe_positions.npz     which (sequence, position) rows the 'tok' view uses
  energy_{view}.json      share of each target's energy per teacher band (does PHATE keep only coarse bands?)
  eval_teacher.npz        teacher features on the evaluation probe (Pile-validation), both views
  targets_info.json       also holds fidelity_{view}: CKA, mutual-kNN and band overlap of every target with the
                          teacher's own features, next to another 410M seed and a trained 70M (feasibility check F5)

  python pg_targets.py --data /workspace/pg/data --out /workspace/pg/targets
  python pg_targets.py --data /tmp/pg_data --out /tmp/pg_targets --offline-test
"""
import argparse
import json
import os

import numpy as np
import torch
from scipy.linalg import orthogonal_procrustes

from pg_common import (chance_corrected, eigengap_bands, linear_cka, load_model, modes, mutual_knn, overlap, prepare,
                       probe_views, tiny_offline_model)

D_S = 512


@torch.no_grad()
def features(model, tokens, views, layer, device, batch=16):
    """Mean-pooled (positions 1..T-1) and token-position features at hidden_states[layer]."""
    mean_rows, tok_rows = [], np.zeros((len(views["doc"]), model.config.hidden_size), dtype=np.float32)
    want = {}
    for i, (d, p) in enumerate(zip(views["doc"], views["pos"])):
        want.setdefault(d, []).append((i, p))
    for s in range(0, len(tokens), batch):
        ids = torch.as_tensor(tokens[s:s + batch], dtype=torch.long, device=device)
        h = model(ids, output_hidden_states=True).hidden_states[layer].float()
        mean_rows.append(h[:, 1:].mean(1).cpu().numpy())
        for b in range(ids.shape[0]):
            for i, p in want.get(s + b, []):
                tok_rows[i] = h[b, p].cpu().numpy()
    return {"mean": np.concatenate(mean_rows), "tok": tok_rows}


def pca_project(X, k):
    Xc = X - X.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:k].T


def procrustes_to(Z, ref):
    """Rotate and scale Z onto ref (both centred), as Steindl et al. do for the PHATE target."""
    Zc, Rc = Z - Z.mean(0), ref - ref.mean(0)
    Rm, _ = orthogonal_procrustes(Zc, Rc)
    Zr = Zc @ Rm
    scale = np.sum(Zr * Rc) / max(np.sum(Zr * Zr), 1e-12)
    return (scale * Zr).astype(np.float32)


def phate_target(X, d, seed=0):
    import phate
    op = phate.PHATE(n_components=d, t="auto", knn=5, decay=40, random_state=seed, verbose=0, n_jobs=-1)
    Z = op.fit_transform(X)
    t = getattr(op, "optimal_t", None) or op.t
    return Z, t


def diffmap_target(X, d, t=1):
    w, U = modes(X, prep="center", k=d + 1)
    return U[:, 1:d + 1] * (w[1:d + 1] ** t), w


def band_energy(target, U, bands):
    """Fraction of a target's (centred) energy that lies in each teacher band."""
    T = target - target.mean(0)
    total = np.sum(T * T)
    return {f"{b0}-{b1}": float(np.sum((U[:, b0:b1].T @ T) ** 2) / total) for b0, b1 in bands}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/pg/data")
    ap.add_argument("--out", default="/workspace/pg/targets")
    ap.add_argument("--teacher", default="EleutherAI/pythia-410m")
    ap.add_argument("--teacher-seed1", default="EleutherAI/pythia-410m-seed1")
    ap.add_argument("--self-model", default="EleutherAI/pythia-70m")
    ap.add_argument("--revision", default="step143000")
    ap.add_argument("--bands", nargs="*", default=[], help="teacher bands for the band arm, e.g. 9-17 33-65")
    ap.add_argument("--offline-test", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    global D_S
    if a.offline_test:
        D_S = 32   # = the offline student width

    probe = np.load(os.path.join(a.data, "target_probe_1024x512.npy"))
    evalp = np.load(os.path.join(a.data, "eval_pileval_1024x256.npy"))
    if a.offline_test:
        probe, evalp = probe[:96, :160], evalp[:48, :160]
    views = probe_views(probe, seed=1)
    eviews = probe_views(evalp, seed=0)
    np.savez(os.path.join(a.out, "probe_positions.npz"), doc=views["doc"], pos=views["pos"])

    def get(repo, scratch="/tmp/pg_models"):
        if a.offline_test:
            return load_model(tiny_offline_model(repo, 1000, scratch, hidden=48 if "410m" in repo else 32, layers=4 if "410m" in repo else 2), device)
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(repo, revision=a.revision, torch_dtype=torch.float32).to(device).eval()

    teacher = get(a.teacher)
    L = teacher.config.num_hidden_layers
    layer = L - 1                       # hidden_states index of the penultimate block's output
    F = {"teacher": features(teacher, probe, views, layer, device),
         "input": features(teacher, probe, views, 0, device)}
    ev = features(teacher, evalp, eviews, layer, device)
    np.savez(os.path.join(a.out, "eval_teacher.npz"), mean=ev["mean"], tok=ev["tok"], layer=layer)
    del teacher
    t1 = get(a.teacher_seed1)
    F["teacher_seed1"] = features(t1, probe, views, layer, device)
    del t1
    s70 = get(a.self_model)
    F["self70m"] = features(s70, probe, views, s70.config.num_hidden_layers - 1, device)
    del s70
    rng = np.random.default_rng(0)
    F["random"] = {v: rng.standard_normal(F["teacher"][v].shape).astype(np.float32) for v in ("mean", "tok")}

    info = {"teacher_layer_index": layer, "d_S": D_S}
    for view in ("mean", "tok"):
        for name, f in F.items():
            np.save(os.path.join(a.out, f"feat_{view}_{name}.npy"), (f[view] - f[view].mean(0)).astype(np.float32))
        X = F["teacher"][view].astype(np.float64)
        ref = pca_project(X, D_S)
        Z, t = phate_target(X, D_S)
        np.save(os.path.join(a.out, f"phate_{view}.npy"), procrustes_to(Z, ref))
        Zd, w = diffmap_target(X, D_S, t=1)
        np.save(os.path.join(a.out, f"diffmap_{view}.npy"), procrustes_to(Zd, ref))
        info[f"phate_t_{view}"] = int(t) if t is not None else None
        # band energy of each target, on the teacher's own diffusion modes (centred activations)
        wT, UT = modes(X, prep="center", k=min(600, X.shape[0]))
        bands = eigengap_bands(wT, min(X.shape[0] // 2, 599))
        info[f"energy_{view}"] = {
            "bands": bands,
            "phate": band_energy(np.load(os.path.join(a.out, f"phate_{view}.npy")), UT, bands),
            "diffmap_t1": band_energy(np.load(os.path.join(a.out, f"diffmap_{view}.npy")), UT, bands),
            "gram_features": band_energy(prepare(X, "center_unit").numpy(), UT, bands),
        }
        wU, UU = modes(X, prep="center_unit", k=min(600, X.shape[0]))
        # Target fidelity (no training needed): how teacher-like is each thing a student could be pulled toward,
        # next to the two reference levels "another 410M seed" and "a fully trained 70M"? A fixed target can only
        # demonstrate transfer if it is MORE teacher-like than what ordinary training gives anyway.
        fid = {}
        cands = {"phate": np.load(os.path.join(a.out, f"phate_{view}.npy")), "diffmap_t1": np.load(os.path.join(a.out, f"diffmap_{view}.npy")),
                 "teacher_seed1": F["teacher_seed1"][view], "self70m": F["self70m"][view], "input": F["input"][view], "random": F["random"][view]}
        top = [b for b in bands if b[1] <= X.shape[0] // 2][:4]
        for name, Y in cands.items():
            Y = np.asarray(Y, np.float64)
            _, UY = modes(Y, prep="center_unit", k=min(600, Y.shape[0]))
            fid[name] = {"cka": linear_cka(X, Y), "knn10": mutual_knn(X, Y, 10),
                         "band_overlap": {f"{b0}-{b1}": chance_corrected(overlap(UU[:, b0:b1], UY[:, 1:b1]), (b1 - 1) / X.shape[0]) for b0, b1 in top}}
        info[f"fidelity_{view}"] = fid
        verdict = "BELOW" if fid["phate"]["cka"] < fid["teacher_seed1"]["cka"] and fid["phate"]["knn10"] < fid["teacher_seed1"]["knn10"] else "not below"
        info[f"fidelity_verdict_{view}"] = verdict
        print(f"view {view}: target fidelity to the teacher (CKA / kNN): " + ", ".join(f"{k} {v['cka']:.2f}/{v['knn10']:.2f}" for k, v in fid.items())
              + f"  -> the PHATE target is {verdict} the other-seed level", flush=True)
        for spec in a.bands:
            b0, b1 = (int(x) for x in spec.split("-"))
            np.save(os.path.join(a.out, f"band_{view}_{b0}_{b1}.npy"), UU[:, b0:b1].astype(np.float32))
        print(f"view {view}: PHATE t = {info[f'phate_t_{view}']}; top-band energy share PHATE "
              f"{list(info[f'energy_{view}']['phate'].values())[0]:.2f}, Gram "
              f"{list(info[f'energy_{view}']['gram_features'].values())[0]:.2f}", flush=True)
    json.dump(info, open(os.path.join(a.out, "targets_info.json"), "w"), indent=1, default=float)
    print("targets written to", a.out)


if __name__ == "__main__":
    main()
