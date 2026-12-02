"""Part 1, collection: hidden states of PolyPythias checkpoints on a fixed probe. Inference only.

For each run (size, seed) and each atlas checkpoint: download (several in parallel, ahead of the GPU),
run the probe, save one .npz, delete the checkpoint. Resumable: finished checkpoints are skipped.

Saved per checkpoint, all float16, layers 0..L (0 = token embedding):
  tok  [L+1, 2048, d]  two token positions per document (positions >= 128)
  mean [L+1, 1024, d]  mean over positions 1..255 (Steindl's pooled object; position 0 excluded)
  last [L+1, 1024, d]  last token (Li et al.'s object)
  cov_eigs [L+1, d]    eigenvalues of the covariance over ALL 1024 x 255 token positions (for RankMe / alpha-ReQ:
                       Li et al. say these need ~10k samples; the 1,024 last tokens alone are too few)
  doc_loss [1024]      mean next-token loss per probe document (sanity check against known curves)

Examples
  python pg_collect.py --plan-only --sizes 70m 160m 410m          # checks every repo and branch exists
  python pg_collect.py --offline-test --out /tmp/pg_test          # no internet, no GPU
  python pg_collect.py --sizes 70m --seeds seed0 seed1 --steps 0 1000 143000 --out /workspace/pg/atlas
  python pg_collect.py --sizes 70m 160m 410m --out /workspace/pg/atlas   # the full Part 1 collection

Stage B (plan v5, 19 Nov 2026): --preset stageB collects the checkpoint lists in pg_common.STAGE_B (plus
STAGE_B_LR_TIMING with --lr-timing) and, per checkpoint, three additions (pg_common.hidden_views_v5):
  lens_loss [L+1, 1024], last_post_ln, lens_check   logit-lens loss per layer and document (M6)
  obs_eigs [L+1, d], obs_vecs [L+1, d, 128], obs_n, obs_skipped   observer spectrum and top directions
  python pg_collect.py --preset stageB --plan-only --out /workspace/pg/stageB
  python pg_collect.py --preset stageB --out /workspace/pg/stageB
  python pg_collect.py --preset stageB --offline-test --out /tmp/pgb_test
"""
import argparse
import concurrent.futures
import os
import shutil
import time

import numpy as np
import torch

from pg_common import (ALL_SIZES, ATLAS_STEPS, OBS_BATCH, SIZES, STAGE_B, STAGE_B_LR_TIMING, download_checkpoint,
                       hidden_views, hidden_views_v5, load_model, probe_views, runs_for_size, tiny_offline_model)

# v7 (21 Nov 2026): the "movie" tier for timing. Seeds 0-2, steps evenly spread on a log axis, components and
# Jacobian modes only (no raw activations, no observer pass).
MOVIE_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 13000, 18000, 23000,
               33000, 43000, 53000, 63000, 73000, 83000, 93000, 103000, 113000, 123000, 133000, 143000]
# 70M uses every released checkpoint (154: 0, 1, 2, 4 ... 512, then every 1000 steps), so events can be
# placed to the nearest 1000 steps. Its checkpoints are small (about 0.16 GB).
ALL_154 = [0] + [2 ** i for i in range(10)] + list(range(1000, 144000, 1000))
MOVIE_STEPS_BY_SIZE = {"70m": ALL_154}
MOVIE_SIZES = ["70m", "160m", "410m"]
# v8 step A (plan of 23 Nov 2026): size -> label -> (first step, last step), every 1,000 steps
LATE = {"70m": {f"seed{i}": (30000, 90000) for i in range(3, 10)},
        "410m": {"seed3": (50000, 90000), "seed4": (110000, 143000), "seed7": (45000, 120000), "seed8": (55000, 75000),
                 "seed0": (60000, 90000), "seed1": (60000, 90000)}}
MOVIE_SEEDS = ["seed0", "seed1", "seed2"]
# v8 step D (27 Nov 2026, prediction file predictions/mode-collapse-timing.md): Jacobian modes only, 70M seeds 3-9,
# steps 30,000 to 130,000 every 2,000. Tests whether the whole-depth mode collapse follows the O_8 decoupling.
MODES_FIRST_STEP = 30000
MODES_LAST_STEP = 130000
MODES_STEP_SPACING = 2000
MODES_SEEDS = [f"seed{seed_number}" for seed_number in range(3, 10)]
# v9 item 1 (27 Nov 2026, predictions/seeds-across-training.md): 70M seeds 3-9 at every released step, parts only,
# except 30,000-90,000 (already collected by the late preset).
XSEED_SEEDS = [f"seed{seed_number}" for seed_number in range(3, 10)]
XSEED_SKIP_FIRST = 30000
XSEED_SKIP_LAST = 90000
# v9 item 2: the 160M decoupled runs (same init as seed 0 with a new data order; new init with the same data order),
# parts only, on the 33-step movie grid
DECOUPLED_LABELS = ["data-seed1", "data-seed2", "data-seed3", "weight-seed1c", "weight-seed2c"]
JAC_SIZES = ["70m"]     # v7.1: pilot stop rule applied after the smoke run of 22 Nov (no modes for 160M, 410M)
JAC_SEED_STEPS = {8000, 83000, 143000}     # seed tier: Jacobian modes at three steps only (410M has 12 Stage B steps)


def wants_jac(a, size, step):
    if a.preset in ("xseed", "decoupled"):
        return False
    if a.preset == "modes":
        return size in JAC_SIZES
    return a.jac and size in JAC_SIZES and (a.preset == "movie" or a.offline_test or step in JAC_SEED_STEPS)


def extra_paths(target):
    stem = target[:-4]
    return stem + ".parts.npz", stem + ".jac.npz"


def plan_only(jobs):
    from huggingface_hub import HfApi
    api = HfApi()
    total, seen = 0, set()
    for size, label, repo, steps in jobs:
        if repo in seen:
            continue
        seen.add(repo)
        try:
            branches = {b.name for b in api.list_repo_refs(repo).branches}
            missing = [s for s in steps if f"step{s}" not in branches]
            info = api.model_info(repo, revision=f"step{steps[-1]}", files_metadata=True)
            sizes = {f.rfilename: f.size for f in info.siblings}
            each = sizes.get("model.safetensors") or sizes.get("pytorch_model.bin") or 0
            total += each * (len(steps) - len(missing))
            flag = "OK     " if not missing else "MISSING"
            print(f"{flag} {repo}: {len(steps) - len(missing)}/{len(steps)} checkpoints, {each / 1e6:.0f} MB each, missing {missing[:6]}", flush=True)
        except Exception as error:
            print(f"PROBLEM {repo}: {type(error).__name__}: {str(error)[:160]}", flush=True)
    print(f"TOTAL download about {total / 1e9:.0f} GB ({total / 100e6 / 3600:.1f} h at 100 MB/s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", default="probe_tokens_pile-val_1024x256.npy")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default="/workspace/scratch")
    ap.add_argument("--sizes", nargs="+", default=SIZES)
    ap.add_argument("--seeds", nargs="*", default=None, help="labels to keep, e.g. seed0 seed1 data-seed1")
    ap.add_argument("--steps", nargs="*", type=int, default=None)
    ap.add_argument("--no-decoupled", action="store_true", help="skip the 160M data-seed / weight-seed runs")
    ap.add_argument("--documents", type=int, default=1024)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--stage0", action="store_true", help="the feasibility subset: 11 runs x 4 checkpoints")
    ap.add_argument("--offline-test", action="store_true")
    ap.add_argument("--preset", choices=["stageB", "movie", "late", "modes", "xseed", "decoupled"], default=None,
                    help="stageB: pg_common.STAGE_B lists; movie: seeds 0-2, 33 steps (70M: all 154) (implies --parts-only)")
    ap.add_argument("--parts", action="store_true", help="v7: also save <name>.parts.npz (pg_parts.collect_parts)")
    ap.add_argument("--jac", action="store_true", help="v7: also save <name>.jac.npz (pg_jac.collect_jac; 70m-410m)")
    ap.add_argument("--parts-only", action="store_true", help="v7: skip the main activation file (movie tier)")
    ap.add_argument("--jac-docs", type=int, default=128)
    ap.add_argument("--lr-timing", action="store_true", help="with --preset stageB: add 70M/160M at 98k, 113k, 128k")
    ap.add_argument("--no-lens", action="store_true", help="Stage B: skip the per-layer logit-lens loss")
    ap.add_argument("--no-observer", action="store_true", help="Stage B: skip the observer gradients")
    ap.add_argument("--obs-rank", type=int, default=128)
    ap.add_argument("--save-obs-tok", action="store_true", help="also save gradients at the sampled tokens (doubles disk)")
    a = ap.parse_args()

    steps = a.steps or ATLAS_STEPS
    jobs = []
    if a.preset == "late":   # v8 step A: late checkpoints every 1,000 steps, geometry only
        a.parts, a.parts_only = True, True
        for size, plan in LATE.items():
            repos = dict(runs_for_size(size, decoupled=False))
            for label, (lo, hi) in plan.items():
                if (a.sizes == SIZES or size in a.sizes) and (not a.seeds or label in a.seeds):
                    jobs.append((size, label, repos[label], [s for s in range(lo, hi + 1, 1000) if not a.steps or s in a.steps]))
    elif a.preset == "modes":   # v8 step D: no activation file, no parts file, only the .jac.npz file
        a.parts = False
        a.parts_only = True
        a.jac = True
        modes_repositories = dict(runs_for_size("70m", decoupled=False))
        modes_steps = list(range(MODES_FIRST_STEP, MODES_LAST_STEP + 1, MODES_STEP_SPACING))
        if a.steps:
            modes_steps = [step for step in modes_steps if step in a.steps]
        for label in MODES_SEEDS:
            if a.seeds and label not in a.seeds:
                continue
            jobs.append(("70m", label, modes_repositories[label], modes_steps))
    elif a.preset == "xseed":   # v9 item 1
        a.parts = True
        a.parts_only = True
        a.jac = False
        xseed_repositories = dict(runs_for_size("70m", decoupled=False))
        xseed_steps = []
        for step in ALL_154:
            inside_late_window = XSEED_SKIP_FIRST <= step <= XSEED_SKIP_LAST
            if inside_late_window:
                continue
            if a.steps and step not in a.steps:
                continue
            xseed_steps.append(step)
        for label in XSEED_SEEDS:
            if a.seeds and label not in a.seeds:
                continue
            jobs.append(("70m", label, xseed_repositories[label], xseed_steps))
    elif a.preset == "decoupled":   # v9 item 2
        a.parts = True
        a.parts_only = True
        a.jac = False
        decoupled_repositories = dict(runs_for_size("160m", decoupled=True))
        decoupled_steps = []
        for step in MOVIE_STEPS:
            if a.steps and step not in a.steps:
                continue
            decoupled_steps.append(step)
        for label in DECOUPLED_LABELS:
            if a.seeds and label not in a.seeds:
                continue
            jobs.append(("160m", label, decoupled_repositories[label], decoupled_steps))
    elif a.preset == "movie":
        a.parts, a.parts_only = True, True
        for size in [s for s in MOVIE_SIZES if a.sizes == SIZES or s in a.sizes]:
            for label, repo in runs_for_size(size, decoupled=False):
                if label in (a.seeds or MOVIE_SEEDS):
                    jobs.append((size, label, repo, [s for s in MOVIE_STEPS_BY_SIZE.get(size, MOVIE_STEPS)
                                                     if not a.steps or s in a.steps]))
    elif a.preset == "stageB":
        plan = {k: list(v) for k, v in STAGE_B.items()}
        if a.lr_timing:
            for k, v in STAGE_B_LR_TIMING.items():
                plan[k] = sorted(set(plan[k]) | set(v))
        if a.steps:   # e.g. the smoke run: keep only these steps
            plan = {k: [s for s in v if s in a.steps] for k, v in plan.items()}
        sizes = [s for s in ALL_SIZES if s in plan and (a.sizes == SIZES or s in a.sizes)]
        for size in sizes:
            for label, repo in runs_for_size(size, decoupled=False):
                if a.seeds and label not in a.seeds:
                    continue
                jobs.append((size, label, repo, plan[size]))
    else:
        for size in a.sizes:
            for label, repo in runs_for_size(size, decoupled=not a.no_decoupled):
                if a.seeds and label not in a.seeds:
                    continue
                jobs.append((size, label, repo, steps))
    if a.stage0:   # enough for every feasibility criterion: seeds per size, the decoupled 160M runs, four checkpoints
        keep = {"70m": ["seed0", "seed1", "seed2", "seed5"], "160m": ["seed0", "seed1", "data-seed1", "weight-seed1c"],
                "410m": ["seed0", "seed1", "seed2"]}
        jobs = [(s, l, r, [0, 1000, 8000, 143000]) for s, l, r, _ in jobs if l in keep.get(s, [])]
    if a.plan_only:
        plan_only(jobs)
        return
    if a.offline_test and a.preset in ("xseed", "decoupled"):   # two labels, three steps, tiny random models
        jobs = [(s, l, r, st[:3]) for s, l, r, st in jobs[:2]]
        a.documents, a.tokens, a.batch = 16, 160, 8
    elif a.offline_test and a.preset == "modes":   # two labels, three steps, tiny random models
        jobs = [(s, l, r, st[:3]) for s, l, r, st in jobs if l in ("seed3", "seed4")]
        a.documents, a.tokens, a.batch, a.jac_docs = 16, 160, 8, 12
    elif a.offline_test and a.preset == "late":   # the first nine late checkpoints of three labels per size
        jobs = [(s, l, r, st[:9]) for s, l, r, st in jobs if l in ("seed3", "seed4", "seed7")]
        a.documents, a.tokens, a.batch = 16, 160, 8
    elif a.offline_test and a.preset == "movie":   # 2 seeds of 70m and 410m labels, five steps
        jobs = [(s, l, r, [0, 64, 1000, 8000, 143000]) for s, l, r, _ in jobs if s in ("70m", "410m") and l in ("seed0", "seed1")]
        a.documents, a.tokens, a.batch, a.jac_docs = 16, 160, 8, 12
    elif a.offline_test and a.preset:   # Stage B shape: 4 runs each of 70m / 160m / 410m labels, 1 of 1.4b, two steps
        pick = []
        for size, n in (("70m", 4), ("160m", 4), ("410m", 4), ("1.4b", 1)):
            pick += [j for j in jobs if j[0] == size][:n]
        jobs = [(s, l, r, [8000, 143000]) for s, l, r, _ in pick]
        a.documents, a.tokens, a.batch, a.jac_docs = 16, 160, 8, 12
    elif a.offline_test:  # three 70m-labelled runs and two 410m-labelled runs, three checkpoints each
        pick = [j for j in jobs if j[0] == "70m"][:3] + [j for j in jobs if j[0] == "410m"][:2]
        jobs = [(s, l, r, [0, 64, 1000]) for s, l, r, _ in (pick or jobs[:3])]
        a.documents, a.tokens, a.batch = 16, 160, 8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.offline_test:
        tokens = np.random.default_rng(0).integers(0, 50000, size=(a.documents, a.tokens))
    else:
        tokens = np.load(a.probe)[: a.documents, : a.tokens].astype(np.int64)
    views = probe_views(tokens)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.scratch, exist_ok=True)
    np.savez(os.path.join(a.out, "_probe.npz"), tokens=tokens, doc=views["doc"], pos=views["pos"])
    fetch = tiny_offline_model if a.offline_test else download_checkpoint
    if a.offline_test and a.preset and a.preset != "late":   # deeper tiny models so the depth analyses (M7) have a bulk to work on
        depth = {"70m": 2, "160m": 3, "410m": 4, "1.4b": 4}

        def fetch(repo, step, scratch):
            size = repo.split("pythia-")[1].split("-seed")[0]
            return tiny_offline_model(repo, step, scratch, layers=depth.get(size, 2))

    todo = []
    for size, label, repo, st in jobs:
        for step in st:
            target = os.path.join(a.out, f"pythia-{size}_{label}_step{step:06d}.npz")
            pp, jp = extra_paths(target)
            need = ((not a.parts_only and not os.path.exists(target)) or (a.parts and not os.path.exists(pp))
                    or (wants_jac(a, size, step) and not os.path.exists(jp)))
            if need:
                todo.append((size, label, repo, step, target))
    print(f"{len(todo)} checkpoints to do on {device}", flush=True)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=a.workers)
    ahead = a.workers * 2
    futures, submitted, t0 = {}, 0, time.time()
    for i, (size, label, repo, step, target) in enumerate(todo):
        while submitted < len(todo) and submitted < i + ahead:
            job = todo[submitted]
            futures[submitted] = pool.submit(fetch, job[2], job[3], a.scratch)
            submitted += 1
        try:
            path = futures.pop(i).result()
        except Exception as error:
            print(f"SKIP {repo} step{step}: {error}", flush=True)
            continue
        loss = np.array([np.nan])
        try:
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = load_model(path, device, dtype)
            extra = {}
            pp, jp = extra_paths(target)
            main_done = a.parts_only or os.path.exists(target)
            if main_done:
                pass
            elif a.preset:
                batch = a.batch if (a.offline_test or a.no_observer) else min(a.batch, OBS_BATCH.get(size, a.batch))
                hv, loss = hidden_views_v5(model, tokens, views, device, batch=batch, lens=not a.no_lens,
                                           observer=not a.no_observer, obs_rank=a.obs_rank, save_obs_tok=a.save_obs_tok)
                extra = {k: hv[k] for k in ("lens_loss", "last_post_ln", "lens_check", "obs_eigs", "obs_vecs", "obs_n",
                                            "obs_skipped", "obs_tok") if k in hv}
            else:
                hv, loss = hidden_views(model, tokens, views, device, batch=a.batch)
            if not main_done:
                tmp = target + ".tmp.npz"
                np.savez(tmp, tok=hv["tok"], mean=hv["mean"], last=hv["last"], cov_eigs=hv["cov_eigs"], n_all=hv["n_all"],
                         doc_loss=loss.astype(np.float32),
                         step=step, size=size, label=label, repo=repo, **extra)
                os.replace(tmp, target)
            meta = dict(step=step, size=size, label=label, repo=repo)
            if a.parts and not os.path.exists(pp):
                from pg_parts import collect_parts
                t1 = time.time()
                parts = collect_parts(model, tokens, views, device, batch=a.batch)
                np.savez(pp + ".tmp.npz", seconds=time.time() - t1, **meta, **parts)
                os.replace(pp + ".tmp.npz", pp)
                loss = parts["tok_loss"][np.isfinite(parts["tok_loss"])] if main_done else loss
                print(f"  parts {time.time() - t1:.0f}s  induction {parts['induction']:+.2f}", flush=True)
            if wants_jac(a, size, step) and not os.path.exists(jp):
                from pg_jac import collect_jac
                t1 = time.time()
                jac = collect_jac(model, tokens, device, n_docs=a.jac_docs, T=min(160, a.tokens))
                np.savez(jp + ".tmp.npz", seconds=time.time() - t1, **meta, **jac)
                os.replace(jp + ".tmp.npz", jp)
                print(f"  jac {time.time() - t1:.0f}s", flush=True)
                # noise floor: the same checkpoint measured again with other random probes (seed 0, three steps)
                if label == "seed0" and (a.offline_test or step in (0, 1000, 143000)):
                    again = collect_jac(model, tokens, device, n_docs=a.jac_docs, T=min(160, a.tokens), seed=6, windows=False)
                    np.savez(jp[:-8] + ".jacB.npz.tmp.npz", **meta, **again)
                    os.replace(jp[:-8] + ".jacB.npz.tmp.npz", jp[:-8] + ".jacB.npz")
            if extra:
                msg = f"  lens_check {extra.get('lens_check', float('nan')):.2e} post_ln {extra.get('last_post_ln')}"
                if "obs_eigs" in extra:
                    w = extra["obs_eigs"][len(extra["obs_eigs"]) // 2].astype(np.float64)
                    pr = w.sum() ** 2 / max((w ** 2).sum(), 1e-30)
                    msg += f"  d_obs(mid) {pr:.1f}  obs_skipped {extra['obs_skipped']}"
                print(msg, flush=True)
            del model
        except Exception as error:
            print(f"FAILED {repo} step{step}: {type(error).__name__}: {str(error)[:200]}", flush=True)
        finally:
            shutil.rmtree(path, ignore_errors=True)
        done = i + 1
        rate = (time.time() - t0) / done
        print(f"[{done}/{len(todo)}] {size} {label} step{step}  loss {loss.mean():.3f}  "
              f"{rate:.1f}s each, about {rate * (len(todo) - done) / 3600:.1f} h left", flush=True)
    pool.shutdown()


if __name__ == "__main__":
    main()
