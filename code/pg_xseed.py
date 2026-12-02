"""v9 items 1 and 2 (27 Nov 2026): when do Pythia runs commit to their own internal organisation?

Plan and registered predictions: predictions/seeds-across-training.md (rows X1-X5 and R1-R4). Thresholds below are
copied from that file and must not change after the run.

Symbols (every vector is a column vector).
  A_8(a, b)   chance-corrected agreement of the diffusion operators of checkpoints a and b on the 2,048 probe tokens at
              diffusion time 8 (pg_parts.agreement); 1 = same geometry, 0 = chance
  between-seed agreement at step s: A_8(seed i at s, seed j at s)
  branch step of a component: first step after 64 where the mean between-seed agreement falls below 0.5
  D, W, B (160M): A_8 against seed 0 of a data-seed run (same init, new order), a weight-seed run (new init, same
              order), and a full new seed (both new)

Outputs in --out:
  xseed_pairs.csv     70M: between-seed A_8 for every pair of seeds, every common step, every component
  xseed_lag.csv       70M: A_8(seed at t, same seed at t + 10,000) for t = 30,000..80,000, final stream
  joint_<comp>.npz    70M: joint checkpoint graph over (seed, step): A_8 matrix, PHATE coordinates, diffusion pseudotime
  faithfulness.csv    the 2-D maps checked in the spirit of Valdez Cordova et al. 2025 ("Measure Before You Look"):
                      local participation ratio before embedding and 10-nearest-neighbour preservation
  dec160.csv          160M: D, W, B per component and step
  scorecard_X.csv, scorecard_R.csv

Credits. Diffusion maps: Coifman & Lafon 2006. PHATE: Moon et al. 2019 (phate package, GPL-2.0: imported and called,
not copied). Diffusion pseudotime: Haghverdi et al. 2016, written here from the formulas in the paper.

Usage on the pod:
  python pg_xseed.py --folders /workspace/pg/movie /workspace/pg/late /root/xseed /root/dec160 --out /root/xseed_res
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from pg_parts import agreement
from pg_timeline import index, load

DIFFUSION_TIME = 8
BRANCH_LEVEL = 0.5
FIRST_STEP_FOR_PEAK = 64
X1_LOW_STEP = 256
X1_HIGH_STEP = 2000
X1_MIN_PAIRS = 16
X2_MIN_PAIRS = 18
X4_FIRST_STEP = 30000
X4_LAST_STEP = 80000
X4_LAG = 10000
X4_MIN_SEEDS = 6
X5_MIN_SEEDS = 9
# X5 revised 27 Nov 2026 before any data (the planted self-test showed that Kendall tau over all steps is set by the
# arbitrary order of near-identical checkpoints such as steps 0-32): pseudotime must rise from era to era.
X5_ERAS = [(0, 32), (64, 256), (512, 8000), (8001, 143000)]
R_EARLY_STEP = 256
R_MIDDLE_STEP = 8000
R3_MAX_ORDER_MEMORY = 0.05
R4_MIN_INIT_MEMORY = 0.02
NEW_SEEDS_70M = [f"seed{seed_number}" for seed_number in range(3, 10)]
ALL_SEEDS_70M = [f"seed{seed_number}" for seed_number in range(0, 10)]
DATA_SEEDS_160M = ["data-seed1", "data-seed2", "data-seed3"]
WEIGHT_SEEDS_160M = ["weight-seed1c", "weight-seed2c"]
FULL_SEEDS_160M = ["seed1", "seed2"]


# ---------------------------------------------------------------- reading modes
class ModeSource:
    """Gives (full spectrum w, top modes U) of one component of one checkpoint. The default reads parts files; the
    self-test replaces it with planted geometries."""

    def __init__(self, folders):
        self.files = index(folders)

    def labels(self, size):
        found = set()
        for key in self.files:
            if key[0] == size and "parts" in self.files[key]:
                found.add(key[1])
        return sorted(found)

    def steps(self, size, label):
        found = []
        for key in self.files:
            if key[0] == size and key[1] == label and "parts" in self.files[key]:
                found.append(key[2])
        return sorted(found)

    def number_of_blocks(self, size, label, step):
        archive = load(self.files[(size, label, step)]["parts"])
        return int(archive["w_attn"].shape[0])

    def modes(self, size, label, step, component, layer):
        archive = load(self.files[(size, label, step)]["parts"])
        if component == "logit":
            return archive["w_logit"], archive["U_logit"]
        return archive[f"w_{component}"][layer], archive[f"U_{component}"][layer]


def components_for(number_of_blocks):
    names = []
    for layer in range(number_of_blocks + 1):
        names.append(("stream", layer))
    for layer in range(number_of_blocks):
        names.append(("attn", layer))
    for layer in range(number_of_blocks):
        names.append(("mlp", layer))
    names.append(("logit", -1))
    return names


# ---------------------------------------------------------------- item 1: between-seed agreement
def between_seed_table(source, size, labels):
    rows = []
    steps_by_label = {}
    for label in labels:
        steps_by_label[label] = set(source.steps(size, label))
    first_label = labels[0]
    some_step = sorted(steps_by_label[first_label])[0]
    number_of_blocks = source.number_of_blocks(size, first_label, some_step)
    component_list = components_for(number_of_blocks)
    all_steps = sorted(set().union(*steps_by_label.values()))
    for step in all_steps:
        present = []
        for label in labels:
            if step in steps_by_label[label]:
                present.append(label)
        for label_a, label_b in itertools.combinations(present, 2):
            for component, layer in component_list:
                modes_a = source.modes(size, label_a, step, component, layer)
                modes_b = source.modes(size, label_b, step, component, layer)
                value = agreement(modes_a[0], modes_a[1], modes_b[0], modes_b[1], DIFFUSION_TIME)
                rows.append(dict(size=size, step=step, comp=component, layer=layer, seed_a=label_a, seed_b=label_b, A8=value))
    return pd.DataFrame(rows, columns=["size", "step", "comp", "layer", "seed_a", "seed_b", "A8"])


def within_seed_lag_table(source, size, labels, component, layer):
    rows = []
    for label in labels:
        available = set(source.steps(size, label))
        for step in range(X4_FIRST_STEP, X4_LAST_STEP + 1, 1000):
            later = step + X4_LAG
            if step not in available or later not in available:
                continue
            modes_now = source.modes(size, label, step, component, layer)
            modes_later = source.modes(size, label, later, component, layer)
            value = agreement(modes_now[0], modes_now[1], modes_later[0], modes_later[1], DIFFUSION_TIME)
            rows.append(dict(label=label, step=step, A8_lag=value))
    return pd.DataFrame(rows, columns=["label", "step", "A8_lag"])


def mean_curve(pairs, component, layers, seeds):
    selected = pairs[(pairs.comp == component) & pairs.layer.isin(layers) & pairs.seed_a.isin(seeds) & pairs.seed_b.isin(seeds)]
    return selected.groupby("step").A8.mean()


def branch_step(curve):
    """First step after 64 where the curve falls below 0.5; infinity if it never does."""
    for step, value in curve.items():
        if step > FIRST_STEP_FOR_PEAK and value < BRANCH_LEVEL:
            return float(step)
    return float("inf")


def score_item_1(pairs, lag, joint_tau):
    rows = []
    final_stream = pairs[(pairs.comp == "stream") & (pairs.layer == 6)]
    new_pairs = list(itertools.combinations(NEW_SEEDS_70M, 2))

    peak_hits = 0
    drift_hits = 0
    peak_steps = []
    for label_a, label_b in new_pairs:
        one_pair = final_stream[(final_stream.seed_a == label_a) & (final_stream.seed_b == label_b)]
        one_pair = one_pair.set_index("step").A8.sort_index()
        late_enough = one_pair[one_pair.index >= FIRST_STEP_FOR_PEAK]
        if len(late_enough) == 0:
            continue
        peak_step = int(late_enough.idxmax())
        peak_steps.append(peak_step)
        if X1_LOW_STEP <= peak_step <= X1_HIGH_STEP:
            peak_hits += 1
        if 143000 in one_pair.index and 2000 in one_pair.index:
            if one_pair[143000] < one_pair[2000]:
                drift_hits += 1
    rows.append(row("X1", f"trunk peak: largest between-seed A_8 (final stream, steps >= 64) in [{X1_LOW_STEP}, {X1_HIGH_STEP}]",
                    f"{peak_hits} of {len(new_pairs)} pairs (peak steps {sorted(set(peak_steps))})", f">= {X1_MIN_PAIRS}",
                    peak_hits >= X1_MIN_PAIRS))
    rows.append(row("X2", "late drift: between-seed A_8 of the final stream lower at 143k than at 2k",
                    f"{drift_hits} of {len(new_pairs)} pairs", f">= {X2_MIN_PAIRS}", drift_hits >= X2_MIN_PAIRS))

    attention_curve = mean_curve(pairs, "attn", list(range(0, 6)), NEW_SEEDS_70M)
    mlp_curve = mean_curve(pairs, "mlp", list(range(0, 6)), NEW_SEEDS_70M)
    stream_curve = mean_curve(pairs, "stream", list(range(1, 7)), NEW_SEEDS_70M)
    attention_branch = branch_step(attention_curve)
    mlp_branch = branch_step(mlp_curve)
    stream_branch = branch_step(stream_curve)
    rows.append(row("X3a", "attention writes branch before the stream (mean curves over the 21 new pairs)",
                    f"attention {attention_branch:.0f}, stream {stream_branch:.0f}", "attention < stream",
                    attention_branch < stream_branch))
    rows.append(row("X3b", "MLP writes branch before the stream", f"MLP {mlp_branch:.0f}, stream {stream_branch:.0f}",
                    "MLP < stream", mlp_branch < stream_branch))

    tube_hits = 0
    tube_notes = []
    for label in NEW_SEEDS_70M:
        within = lag[lag.label == label]
        if len(within) == 0:
            continue
        within_mean = float(within.A8_lag.mean())
        partner_values = []
        for step in within.step.values:
            at_step = final_stream[(final_stream.step == step)
                                   & ((final_stream.seed_a == label) | (final_stream.seed_b == label))
                                   & final_stream.seed_a.isin(NEW_SEEDS_70M) & final_stream.seed_b.isin(NEW_SEEDS_70M)]
            partner_values.extend(list(at_step.A8.values))
        between_mean = float(np.mean(partner_values))
        if within_mean > between_mean:
            tube_hits += 1
        tube_notes.append(f"{label} {within_mean:.2f} vs {between_mean:.2f}")
    rows.append(row("X4", "tubes: same seed 10k steps apart agrees more than two seeds at the same step (30k-80k)",
                    f"{tube_hits} of {len(NEW_SEEDS_70M)} ({'; '.join(tube_notes)})", f">= {X4_MIN_SEEDS}",
                    tube_hits >= X4_MIN_SEEDS))

    good_order = 0
    tau_notes = []
    for label in ALL_SEEDS_70M:
        if label not in joint_tau:
            continue
        result = joint_tau[label]
        if result["rises"]:
            good_order += 1
        tau_notes.append(f"{label} rises={result['rises']} tau={result['tau']:.2f}")
    rows.append(row("X5", "instrument: diffusion pseudotime rises from era to era (0-32, 64-256, 512-8k, after 8k) in each seed",
                    f"{good_order} of {len(joint_tau)} ({'; '.join(tau_notes)})", f">= {X5_MIN_SEEDS}",
                    good_order >= X5_MIN_SEEDS))
    return pd.DataFrame(rows)


def row(identifier, test, value, threshold, passed):
    verdict = "FAIL"
    if passed:
        verdict = "PASS"
    return dict(id=identifier, test=test, value=value, threshold=threshold, verdict=verdict)


# ---------------------------------------------------------------- item 1: joint graph, PHATE, pseudotime
def weighted_modes(w, U, diffusion_time):
    """Y = U * lambda^(t/2) without the trivial mode, its norm |P^t| and the trace sum lambda^t (full spectrum)."""
    eigenvalues = np.clip(np.asarray(w, np.float64)[1:], 0, None)
    vectors = np.asarray(U, np.float64)[:, 1:]
    kept = vectors.shape[1]
    Y = vectors * eigenvalues[:kept] ** (diffusion_time / 2)
    norm = np.sqrt((eigenvalues ** (2 * diffusion_time)).sum())
    trace = (eigenvalues ** diffusion_time).sum()
    return Y, norm, trace


def joint_agreement(mode_list, diffusion_time):
    """A_8 between every pair of nodes, the same formula as pg_parts.agreement, computed in blocks (torch if present)."""
    Ys = []
    norms = []
    traces = []
    for w, U in mode_list:
        Y, norm, trace = weighted_modes(w, U, diffusion_time)
        Ys.append(Y.astype(np.float32))
        norms.append(norm)
        traces.append(trace)
    norms = np.array(norms)
    traces = np.array(traces)
    number_of_tokens = Ys[0].shape[0]
    number_of_nodes = len(Ys)
    stacked = np.stack(Ys)
    raw = np.zeros((number_of_nodes, number_of_nodes))
    try:
        import torch
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        stacked_tensor = torch.as_tensor(stacked, device=device)
        for i in range(number_of_nodes):
            cross = torch.einsum("tk,ntm->nkm", stacked_tensor[i], stacked_tensor)
            raw[i] = (cross ** 2).sum(dim=(1, 2)).double().cpu().numpy()
    except ImportError:
        for i in range(number_of_nodes):
            for j in range(number_of_nodes):
                raw[i, j] = float(((stacked[i].T @ stacked[j]) ** 2).sum())
    product_of_norms = np.outer(norms, norms)
    agreement_raw = raw / product_of_norms
    chance = np.outer(traces, traces) / ((number_of_tokens - 1) * product_of_norms)
    corrected = (agreement_raw - chance) / (1 - chance)
    return corrected


def diffusion_pseudotime(distances, root_index, neighbours=10):
    """Haghverdi et al. 2016: locally scaled Gaussian kernel, symmetric normalisation, accumulated transition matrix
    M = sum_{l >= 1} lambda_l / (1 - lambda_l) psi_l psi_l^T; DPT(x, y) = |M_x - M_y|. Returns DPT from the root."""
    sorted_distances = np.sort(distances, axis=1)
    sigma = sorted_distances[:, min(neighbours, distances.shape[0] - 1)]
    sigma = np.maximum(sigma, 1e-9)
    sigma_squared_sum = sigma[:, None] ** 2 + sigma[None, :] ** 2
    prefactor = np.sqrt(2 * np.outer(sigma, sigma) / sigma_squared_sum)
    kernel = prefactor * np.exp(-distances ** 2 / sigma_squared_sum)
    np.fill_diagonal(kernel, 0.0)
    degree = kernel.sum(axis=1)
    symmetric = kernel / np.sqrt(np.outer(degree, degree))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    order = np.argsort(-eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    right_vectors = eigenvectors / np.sqrt(degree)[:, None]
    lambdas = eigenvalues[1:]
    psis = right_vectors[:, 1:]
    weights = lambdas / (1 - np.minimum(lambdas, 1 - 1e-9))
    coordinates = psis * weights[None, :]
    difference = coordinates - coordinates[root_index][None, :]
    return np.sqrt((difference ** 2).sum(axis=1))


def faithfulness(distances, coordinates_2d, neighbours=10):
    """Local participation ratio of each node's neighbourhood before embedding (classical scaling, top 20 dimensions)
    and the share of its 10 nearest neighbours kept in the 2-D map."""
    number_of_nodes = distances.shape[0]
    squared = distances ** 2
    centring = np.eye(number_of_nodes) - 1.0 / number_of_nodes
    gram = -0.5 * centring @ squared @ centring
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(-eigenvalues)[:20]
    high_coordinates = eigenvectors[:, order] * np.sqrt(np.clip(eigenvalues[order], 0, None))
    embedded_distances = np.sqrt(((coordinates_2d[:, None, :] - coordinates_2d[None, :, :]) ** 2).sum(-1))
    local_pr = []
    kept_share = []
    for node in range(number_of_nodes):
        original_neighbours = np.argsort(distances[node])[1:neighbours + 1]
        embedded_neighbours = np.argsort(embedded_distances[node])[1:neighbours + 1]
        kept_share.append(len(set(original_neighbours) & set(embedded_neighbours)) / neighbours)
        patch = high_coordinates[np.append(original_neighbours, node)]
        patch = patch - patch.mean(axis=0)
        spectrum = np.linalg.svd(patch, compute_uv=False) ** 2
        local_pr.append(float(spectrum.sum() ** 2 / max((spectrum ** 2).sum(), 1e-30)))
    return np.array(local_pr), np.array(kept_share)


def joint_graph(source, size, labels, component, layer, out_folder):
    nodes = []
    mode_list = []
    for label in labels:
        for step in source.steps(size, label):
            nodes.append((label, step))
            mode_list.append(source.modes(size, label, step, component, layer))
    agreement_matrix = joint_agreement(mode_list, DIFFUSION_TIME)
    agreement_matrix = np.clip((agreement_matrix + agreement_matrix.T) / 2, -1, 1)
    np.fill_diagonal(agreement_matrix, 1.0)
    distances = np.sqrt(np.clip(2 * (1 - agreement_matrix), 0, None))
    root_index = 0
    for node_index, (label, step) in enumerate(nodes):
        if label == labels[0] and step == min(source.steps(size, labels[0])):
            root_index = node_index
    pseudotime = diffusion_pseudotime(distances, root_index)
    try:
        import phate
        operator = phate.PHATE(knn_dist="precomputed_distance", n_components=2, knn=5, random_state=0, verbose=0)
        coordinates = operator.fit_transform(distances)
    except Exception as error:
        print(f"PHATE not run ({type(error).__name__}); classical scaling used for the map", flush=True)
        squared = distances ** 2
        number_of_nodes = len(nodes)
        centring = np.eye(number_of_nodes) - 1.0 / number_of_nodes
        eigenvalues, eigenvectors = np.linalg.eigh(-0.5 * centring @ squared @ centring)
        coordinates = eigenvectors[:, -2:][:, ::-1] * np.sqrt(np.clip(eigenvalues[-2:][::-1], 0, None))
    local_pr, kept_share = faithfulness(distances, coordinates)
    tau_by_label = {}
    for label in labels:
        member_indices = []
        member_steps = []
        for node_index, (node_label, step) in enumerate(nodes):
            if node_label == label:
                member_indices.append(node_index)
                member_steps.append(step)
        if len(member_indices) >= 3:
            era_medians = []
            for era_first, era_last in X5_ERAS:
                in_era = []
                for member_index, member_step in zip(member_indices, member_steps):
                    if era_first <= member_step <= era_last:
                        in_era.append(pseudotime[member_index])
                if len(in_era) > 0:
                    era_medians.append(float(np.median(in_era)))
            rises = all(later > earlier for earlier, later in zip(era_medians, era_medians[1:]))
            tau_value = float(kendalltau(member_steps, pseudotime[member_indices]).correlation)
            tau_by_label[label] = dict(rises=bool(rises and len(era_medians) == len(X5_ERAS)), tau=tau_value,
                                       era_medians=era_medians)
    name = f"{component}{layer}" if component != "logit" else "logit"
    np.savez(os.path.join(out_folder, f"joint_{size}_{name}.npz"), labels=np.array([n[0] for n in nodes]),
             steps=np.array([n[1] for n in nodes]), A=agreement_matrix.astype(np.float32), xy=coordinates.astype(np.float32),
             dpt=pseudotime.astype(np.float32), local_pr=local_pr.astype(np.float32), knn_kept=kept_share.astype(np.float32))
    summary = dict(size=size, comp=name, nodes=len(nodes), median_local_pr=float(np.median(local_pr)),
                   share_local_pr_below_2_5=float(np.mean(local_pr <= 2.5)), median_knn_kept=float(np.median(kept_share)))
    return tau_by_label, summary


# ---------------------------------------------------------------- item 2: initial weights vs data order (160M)
def decoupled_table(source, size="160m"):
    reference = "seed0"
    reference_steps = set(source.steps(size, reference))
    others = DATA_SEEDS_160M + WEIGHT_SEEDS_160M + FULL_SEEDS_160M
    rows = []
    for label in others:
        steps_here = sorted(set(source.steps(size, label)) & reference_steps)
        if len(steps_here) == 0:
            continue
        number_of_blocks = source.number_of_blocks(size, label, steps_here[0])
        for step in steps_here:
            for component, layer in components_for(number_of_blocks):
                modes_reference = source.modes(size, reference, step, component, layer)
                modes_other = source.modes(size, label, step, component, layer)
                value = agreement(modes_reference[0], modes_reference[1], modes_other[0], modes_other[1], DIFFUSION_TIME)
                kind = "B"
                if label in DATA_SEEDS_160M:
                    kind = "D"
                if label in WEIGHT_SEEDS_160M:
                    kind = "W"
                rows.append(dict(step=step, comp=component, layer=layer, label=label, kind=kind, A8=value))
    return pd.DataFrame(rows)


def stream_gap(table, step, kind_a, kind_b, layers):
    at_step = table[(table.step == step) & (table.comp == "stream") & table.layer.isin(layers)]
    mean_a = at_step[at_step.kind == kind_a].groupby("layer").A8.mean()
    mean_b = at_step[at_step.kind == kind_b].groupby("layer").A8.mean()
    return float((mean_a - mean_b).mean())


def score_item_2(table, number_of_blocks=12):
    rows = []
    final_layer = number_of_blocks
    stream_layers = list(range(1, number_of_blocks + 1))
    last_step = int(table.step.max())
    early = table[(table.step == R_EARLY_STEP) & (table.comp == "stream") & (table.layer == final_layer)]
    best_full = early[early.kind == "B"].A8.max()
    data_values = early[early.kind == "D"].A8.values
    hits = int((data_values > best_full).sum())
    rows.append(row("R1", f"init memory early: D > max B at step {R_EARLY_STEP}, final stream",
                    f"{hits} of {len(data_values)} (D {np.round(data_values, 3).tolist()}, max B {best_full:.3f})", "3 of 3",
                    hits == 3 and len(data_values) == 3))
    gap_early = stream_gap(table, R_EARLY_STEP, "D", "B", stream_layers)
    gap_middle = stream_gap(table, R_MIDDLE_STEP, "D", "B", stream_layers)
    rows.append(row("R2", f"init memory fades: mean (D - B) of the stream at {R_MIDDLE_STEP} <= half its value at {R_EARLY_STEP}",
                    f"{gap_middle:.3f} vs {gap_early:.3f}", "<= 0.5 x early", gap_middle <= 0.5 * gap_early))
    order_memory = stream_gap(table, last_step, "W", "B", stream_layers)
    rows.append(row("R3", f"order memory small: mean (W - B) of the stream at step {last_step}",
                    f"{order_memory:.3f}", f"<= {R3_MAX_ORDER_MEMORY}", order_memory <= R3_MAX_ORDER_MEMORY))
    init_memory = stream_gap(table, last_step, "D", "B", stream_layers)
    rows.append(row("R4", f"init memory still present at step {last_step}: mean (D - B) of the stream",
                    f"{init_memory:.3f}", f"> {R4_MIN_INIT_MEMORY}", init_memory > R4_MIN_INIT_MEMORY))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folders", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-joint", action="store_true")
    arguments = parser.parse_args()
    os.makedirs(arguments.out, exist_ok=True)
    source = ModeSource(arguments.folders)

    labels_70m = [label for label in ALL_SEEDS_70M if label in source.labels("70m")]
    print(f"70M labels: {labels_70m}; steps per label: {[len(source.steps('70m', l)) for l in labels_70m]}", flush=True)
    pairs = between_seed_table(source, "70m", labels_70m)
    pairs.to_csv(os.path.join(arguments.out, "xseed_pairs.csv"), index=False)
    lag = within_seed_lag_table(source, "70m", labels_70m, "stream", 6)
    lag.to_csv(os.path.join(arguments.out, "xseed_lag.csv"), index=False)
    print(f"between-seed rows {len(pairs)}, lag rows {len(lag)}", flush=True)

    joint_tau = {}
    summaries = []
    if not arguments.skip_joint:
        first_label = labels_70m[0]
        blocks_70m = source.number_of_blocks("70m", first_label, source.steps("70m", first_label)[0])
        joint_components = [("stream", blocks_70m), ("logit", -1), ("attn", min(2, blocks_70m - 1))]
        for component, layer in joint_components:
            tau_by_label, summary = joint_graph(source, "70m", labels_70m, component, layer, arguments.out)
            summaries.append(summary)
            print(f"joint graph {summary}", flush=True)
            if component == "stream":
                joint_tau = tau_by_label
    pd.DataFrame(summaries).to_csv(os.path.join(arguments.out, "faithfulness.csv"), index=False)
    card_x = score_item_1(pairs, lag, joint_tau)
    card_x.to_csv(os.path.join(arguments.out, "scorecard_X.csv"), index=False)
    print(card_x.to_string(index=False), flush=True)

    if "seed0" in source.labels("160m") and any(label in source.labels("160m") for label in DATA_SEEDS_160M):
        table = decoupled_table(source, "160m")
        table.to_csv(os.path.join(arguments.out, "dec160.csv"), index=False)
        card_r = score_item_2(table)
        card_r.to_csv(os.path.join(arguments.out, "scorecard_R.csv"), index=False)
        print(card_r.to_string(index=False), flush=True)
    else:
        print("160M decoupled runs not found: item 2 not scored", flush=True)
    json.dump(dict(done=True), open(os.path.join(arguments.out, "xseed_done.json"), "w"))


if __name__ == "__main__":
    main()
