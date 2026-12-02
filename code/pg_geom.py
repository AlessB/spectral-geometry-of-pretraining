"""v9 item 5 (30 Nov 2026): three graph-theoretic read-outs of the stored diffusion modes, plus a per-token loss check.

Input: the *.parts.npz files written by `pg_valley.py modes` (one per checkpoint). Nothing is trained or downloaded.
Predictions: predictions/graph-readouts.md (frozen before any of these numbers is computed).

  python pg_geom.py measure --modes R/modes --out G      # one row per checkpoint and component (resumable)
  python pg_geom.py score   --out G

Setting (all vectors are column vectors). For one component of one checkpoint, the N = 2,048 probe tokens are the
nodes of a graph with Gaussian edge weights K. The stored operator is the symmetric one, T = D^-1/2 K D^-1/2, with
eigenvalues 1 = lambda_0 >= lambda_1 >= ... and orthonormal eigenvectors u_k (top 140 stored). The random-walk matrix
of the course convention, W = K D^-1 (column-stochastic), has the same eigenvalues; its right eigenvectors are
D^1/2 u_k, and psi_k = u_k / u_0 (entry by entry) are the eigenvectors of the row-stochastic walk D^-1 K.

1. Spectral gap (Cheeger).   nu_2 = 1 - lambda_1 is the second-smallest eigenvalue of the normalised Laplacian I - T.
     Cheeger's inequality: nu_2 / 2 <= phi <= sqrt(2 * nu_2), phi = the conductance of the best cut of the token graph.
     Small example: 6 tokens in two tight groups of 3 give lambda_1 near 1, nu_2 near 0: an almost free cut.
2. Diffusion-wavelet energies of the loss (first-order geometric scattering, after Gao, Wolf and Hirn 2019, with
     the diffusion wavelets of Coifman and Maggioni 2006).   f = the next-token loss at each probe token, with its part
     along u_0 removed. Wavelet at scale j: Psi_j = T^(2^(j-1)) - T^(2^j), j = 1..5.
     E_j = |Psi_j f|^2 / |f|^2 = sum_k (lambda_k^(2^(j-1)) - lambda_k^(2^j))^2 * (u_k . f)^2 / |f|^2.
     captured = sum_{k=1..139} (u_k . f)^2 / |f|^2: the share of the loss pattern that lives on the 139 smoothest modes.
     smooth = f'Tf / f'f = 1 - (Rayleigh quotient of f on the normalised Laplacian I - T). 1 = f is constant along
       strong edges; near 0 = f changes between neighbours as if at random. The modes beyond the 140 stored enter
       through the mean of their eigenvalues (the full spectrum is stored), times the energy not captured.
     Null: the same with f shuffled over the tokens (20 shuffles); z = (captured - null mean) / null sd.
3. Persistent homology of the diffusion geometry (Vietoris-Rips, package ripser, Bauer 2021 / Tralie et al. 2018).
     Diffusion coordinates at time t = 2 (fine structure; at t = 8 the factor lambda_k^8 flattens any loop whose two
     directions have unequal eigenvalues): token i -> (lambda_k^2 * psi_k(i)), k = 1..139; distances between a fixed
     random set of 400 tokens, divided by their median. H0 bars = clusters merging; H1 bars = loops.
     Reported: total length of the H0 bars, total length of the H1 bars, the longest H1 bar, H1 bars longer than 0.1.
4. Per-token loss agreement between runs: the correlation of the 2,048 per-token losses of two runs at the same step.

The code is ours; no code was copied from the cited works.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

DIFFUSION_TIME = 8
TOPOLOGY_TIME = 2
WAVELET_SCALES = [1, 2, 3, 4, 5]
NULL_SHUFFLES = 20
LANDMARKS = 400
H1_MIN_LENGTH = 0.1
SLOW_EIGENVALUE = 0.5
FILE_PATTERN = re.compile(r"pythia-(\d+m)_(.+)_step(\d+)\.parts\.npz$")
SAME_START_RUNS = ["data-seed1", "data-seed2", "data-seed3"]
NEW_START_RUNS = ["weight-seed1c", "weight-seed2c", "seed1"]
REFERENCE_RUN = "seed0"
MEMORY_STEPS = [4000, 8000]
MEMORY_MAX_RATIO = 0.8
LAST_STEP = 143000
FIRST_STEP = 2000
T0_MIN_Z = 5.0
W1_MIN_SPEARMAN = 0.8
B1_MAX_GAP = 0.02


# ---------------------------------------------------------------- the three read-outs for one component
def oriented(eigenvectors):
    """Float64 copy with the trivial mode made positive."""
    vectors = np.asarray(eigenvectors, np.float64)
    if vectors[:, 0].sum() < 0:
        vectors = -vectors
    return vectors


def spectral_gap(eigenvalues):
    second = float(eigenvalues[1])
    gap = max(1.0 - second, 0.0)
    slow = int((np.asarray(eigenvalues[1:]) > SLOW_EIGENVALUE).sum())
    return dict(nu2=gap, cheeger_low=gap / 2.0, cheeger_high=float(np.sqrt(2.0 * gap)), slow_modes=slow)


def wavelet_energies(eigenvalues, eigenvectors, signal, generator):
    count = eigenvectors.shape[1]
    values = np.asarray(eigenvalues[:count], np.float64)
    trivial = eigenvectors[:, 0]

    def coefficients(vector):
        centred = vector - trivial * float(trivial @ vector)
        total = float(centred @ centred)
        squared = (eigenvectors[:, 1:].T @ centred) ** 2
        return squared, total

    squared, total = coefficients(signal)
    result = dict(captured=float(squared.sum() / total))
    remaining = np.asarray(eigenvalues[count:], np.float64)
    tail_value = 0.0
    if len(remaining) > 0:
        tail_value = float(remaining.mean())
    tail_energy = max(1.0 - result["captured"], 0.0)
    result["smooth"] = float((values[1:] * squared).sum() / total) + tail_energy * tail_value
    for scale in WAVELET_SCALES:
        band = values[1:] ** (2 ** (scale - 1)) - values[1:] ** (2 ** scale)
        result[f"E{scale}"] = float((band ** 2 * squared).sum() / total)
    null_values = []
    for shuffle in range(NULL_SHUFFLES):
        shuffled_squared, shuffled_total = coefficients(generator.permutation(signal))
        null_values.append(float(shuffled_squared.sum() / shuffled_total))
    null_sd = float(np.std(null_values))
    result["captured_null"] = float(np.mean(null_values))
    result["captured_z"] = (result["captured"] - result["captured_null"]) / max(null_sd, 1e-12)
    return result


def diffusion_distances(eigenvalues, eigenvectors, landmarks):
    count = eigenvectors.shape[1]
    values = np.asarray(eigenvalues[:count], np.float64)
    trivial = np.maximum(eigenvectors[:, 0], 1e-12)
    psi = eigenvectors[:, 1:] / trivial[:, None]
    coordinates = psi[landmarks] * values[1:] ** TOPOLOGY_TIME
    squares = (coordinates ** 2).sum(1)
    squared_distance = squares[:, None] + squares[None, :] - 2.0 * coordinates @ coordinates.T
    distance = np.sqrt(np.maximum(squared_distance, 0.0))
    np.fill_diagonal(distance, 0.0)
    median = float(np.median(distance[np.triu_indices(len(landmarks), 1)]))
    return distance / max(median, 1e-12)


def persistence(distance):
    from ripser import ripser
    diagrams = ripser(distance, distance_matrix=True, maxdim=1)["dgms"]
    zero = diagrams[0]
    zero = zero[np.isfinite(zero[:, 1])]
    one = diagrams[1]
    one_lengths = one[:, 1] - one[:, 0]
    longest = 0.0
    if len(one_lengths) > 0:
        longest = float(one_lengths.max())
    return dict(h0_total=float((zero[:, 1] - zero[:, 0]).sum()), h1_total=float(one_lengths.sum()), h1_longest=longest,
                h1_long_bars=int((one_lengths > H1_MIN_LENGTH).sum()))


def read_component(archive, component, layer):
    if component == "logit":
        return archive["w_logit"], archive["U_logit"]
    return archive[f"w_{component}"][layer], archive[f"U_{component}"][layer]


def component_list(archive):
    blocks = int(archive["w_attn"].shape[0])
    names = []
    for layer in range(blocks + 1):
        names.append(("stream", layer))
    for layer in range(blocks):
        names.append(("attn", layer))
    for layer in range(blocks):
        names.append(("mlp", layer))
    names.append(("logit", -1))
    return names


def clean_loss(loss):
    signal = np.asarray(loss, np.float64).copy()
    missing = ~np.isfinite(signal)
    signal[missing] = signal[~missing].mean()
    return signal


def measure_checkpoint(path):
    archive = np.load(path)
    signal = clean_loss(archive["tok_loss"])
    generator = np.random.default_rng(0)
    landmarks = np.sort(np.random.default_rng(0).choice(len(signal), size=min(LANDMARKS, len(signal)), replace=False))
    rows = []
    for component, layer in component_list(archive):
        eigenvalues, stored_vectors = read_component(archive, component, layer)
        eigenvectors = oriented(stored_vectors)
        row = dict(comp=component, layer=layer)
        row.update(spectral_gap(eigenvalues))
        row.update(wavelet_energies(eigenvalues, eigenvectors, signal, generator))
        row.update(persistence(diffusion_distances(eigenvalues, eigenvectors, landmarks)))
        rows.append(row)
    return rows, signal


def command_measure(arguments):
    os.makedirs(arguments.out, exist_ok=True)
    table_path = os.path.join(arguments.out, "geom_metrics.csv")
    loss_folder = os.path.join(arguments.out, "tok_loss")
    os.makedirs(loss_folder, exist_ok=True)
    done = set()
    if os.path.exists(table_path):
        existing = pd.read_csv(table_path)
        for row in existing[["size", "run", "step"]].drop_duplicates().itertuples():
            done.add((row.size, row.run, int(row.step)))
    for path in sorted(glob.glob(os.path.join(arguments.modes, "*.parts.npz"))):
        match = FILE_PATTERN.search(os.path.basename(path))
        if match is None:
            continue
        size = match.group(1)
        run = match.group(2)
        step = int(match.group(3))
        if (size, run, step) in done:
            continue
        rows, signal = measure_checkpoint(path)
        for row in rows:
            row.update(size=size, run=run, step=step)
        frame = pd.DataFrame(rows)
        frame.to_csv(table_path, mode="a", header=not os.path.exists(table_path), index=False)
        np.save(os.path.join(loss_folder, f"pythia-{size}_{run}_step{step:06d}.npy"), signal.astype(np.float32))
        print(f"measured {size} {run} step {step}", flush=True)
    print("MEASURE DONE")


# ---------------------------------------------------------------- scorer
def verdict_word(passed):
    if passed:
        return "PASS"
    return "FAIL"


def memory_ratio(metrics, columns, component="attn", size="160m", steps=None):
    """Mean distance of the same-start runs to seed 0 divided by the mean distance of the new-start runs to seed 0.
    Distance = mean over blocks and columns of |value(run) - value(seed 0)|, each column divided by its own
    standard deviation over all runs at that step (so columns with large numbers do not dominate).
    Below 1: runs that share seed 0's initial weights look more like seed 0 on this read-out."""
    if steps is None:
        steps = MEMORY_STEPS
    same_distances = []
    new_distances = []
    for step in steps:
        selected = metrics[(metrics["size"] == size) & (metrics.step == step) & (metrics.comp == component)]
        scale = selected[columns].std(ddof=0).replace(0.0, 1.0)
        reference = selected[selected.run == REFERENCE_RUN].set_index("layer")[columns]
        for run, bucket in [(name, same_distances) for name in SAME_START_RUNS] + [(name, new_distances) for name in NEW_START_RUNS]:
            other = selected[selected.run == run].set_index("layer")[columns]
            if len(other) == 0:
                continue
            difference = ((other - reference).abs() / scale).to_numpy()
            bucket.append(float(np.nanmean(difference)))
    return float(np.mean(same_distances) / np.mean(new_distances)), float(np.mean(same_distances)), float(np.mean(new_distances))


def loss_correlations(loss_folder, size="160m", step=LAST_STEP):
    def load(run):
        return np.load(os.path.join(loss_folder, f"pythia-{size}_{run}_step{step:06d}.npy")).astype(np.float64)
    reference = load(REFERENCE_RUN)
    same = []
    new = []
    for run in SAME_START_RUNS:
        same.append(float(np.corrcoef(reference, load(run))[0, 1]))
    for run in NEW_START_RUNS:
        new.append(float(np.corrcoef(reference, load(run))[0, 1]))
    return same, new


def score(metrics, loss_folder):
    from scipy.stats import spearmanr
    rows = []
    trained = metrics[(metrics.step >= FIRST_STEP)]
    final_layer = trained[trained.comp == "stream"].groupby(["size", "run", "step"]).layer.transform("max")
    final_stream = trained[trained.comp == "stream"][trained[trained.comp == "stream"].layer == final_layer]
    count = int((final_stream.captured_z > T0_MIN_Z).sum())
    rows.append(dict(id="T0", test="instrument: the loss pattern sits on the smooth modes of the final stream far more than a shuffled loss does",
                     value=f"{count} of {len(final_stream)} checkpoints with z > {T0_MIN_Z} (smallest z {float(final_stream.captured_z.min()):.1f})",
                     threshold="all", verdict=verdict_word(count == len(final_stream))))
    end = metrics[(metrics["size"] == "160m") & (metrics.step == LAST_STEP) & (metrics.comp == "stream")]
    passed_runs = 0
    listing = []
    for run, group in end.groupby("run"):
        correlation = float(spearmanr(group.layer, group.smooth).correlation)
        listing.append(f"{run} {correlation:.2f}")
        if correlation >= W1_MIN_SPEARMAN:
            passed_runs += 1
    rows.append(dict(id="W1", test=f"the loss becomes a smoother signal on the stream graph with depth (step {LAST_STEP}, 160M)",
                     value=f"{passed_runs} of {end.run.nunique()} runs with Spearman >= {W1_MIN_SPEARMAN} ({'; '.join(listing)})",
                     threshold=f"at least {end.run.nunique() - 1} runs", verdict=verdict_word(passed_runs >= end.run.nunique() - 1)))
    wavelet_columns = ["smooth"] + [f"E{scale}" for scale in WAVELET_SCALES]
    for row_id, label, columns in (("C1", "spectral gap nu_2", ["nu2"]), ("W2", "wavelet energies of the loss", wavelet_columns),
                                   ("H1", "persistent homology (H0 and H1 totals, longest H1 bar)", ["h0_total", "h1_total", "h1_longest"])):
        ratio, same, new = memory_ratio(metrics, columns)
        rows.append(dict(id=row_id, test=f"memory of the start in the attention writes, by {label} (steps {MEMORY_STEPS})",
                         value=f"same-start distance {same:.3f} / new-start distance {new:.3f} = {ratio:.2f}",
                         threshold=f"ratio <= {MEMORY_MAX_RATIO}", verdict=verdict_word(ratio <= MEMORY_MAX_RATIO)))
    same, new = loss_correlations(loss_folder)
    gap = float(np.mean(same) - np.mean(new))
    rows.append(dict(id="B1", test=f"behaviour: per-token losses at step {LAST_STEP} are no closer to seed 0's for same-start runs than for new-start runs",
                     value=f"correlation with seed 0: same start {np.mean(same):.3f}, new start {np.mean(new):.3f} (gap {gap:+.3f})",
                     threshold=f"|gap| <= {B1_MAX_GAP}", verdict=verdict_word(abs(gap) <= B1_MAX_GAP)))
    return pd.DataFrame(rows)


def command_score(arguments):
    metrics = pd.read_csv(os.path.join(arguments.out, "geom_metrics.csv"))
    card = score(metrics, os.path.join(arguments.out, "tok_loss"))
    card.to_csv(os.path.join(arguments.out, "scorecard_G.csv"), index=False)
    summary = metrics[metrics["size"] == "160m"].groupby(["step", "comp"])[["nu2", "captured", "smooth", "h1_total"]].mean()
    print(summary.round(3).to_string())
    print(card.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["measure", "score"])
    parser.add_argument("--modes", default="")
    parser.add_argument("--out", required=True)
    arguments = parser.parse_args()
    if arguments.cmd == "measure":
        command_measure(arguments)
    else:
        command_score(arguments)


if __name__ == "__main__":
    main()
