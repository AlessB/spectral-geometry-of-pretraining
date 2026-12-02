"""Self-test for pg_geom.py (30 Nov 2026): planted geometries with known answers, planted scorer tables, and one
end-to-end pass on tiny random models.

  python pg_geom_selftest.py
"""
import os
import tempfile
import types

import numpy as np
import pandas as pd

import pg_geom as geom
import pg_zoom
from pg_common import modes
from pg_parts import collect_parts


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("ok  ", message)


def modes_of(points):
    eigenvalues, eigenvectors = modes(points, bw=1.0, prep="center_unit", device="cpu", k=140, full_w=True)
    return eigenvalues, geom.oriented(eigenvectors)


def part_planted_geometry():
    generator = np.random.default_rng(0)
    count = 400
    labels = np.repeat([0, 1], count // 2)
    centres = np.zeros((2, 20))
    centres[0, 0] = 4.0
    centres[1, 1] = 4.0
    two_groups = centres[labels] + 0.3 * generator.normal(size=(count, 20))
    blob = generator.normal(size=(count, 20))
    values_groups, vectors_groups = modes_of(two_groups)
    values_blob, vectors_blob = modes_of(blob)
    gap_groups = geom.spectral_gap(values_groups)
    gap_blob = geom.spectral_gap(values_blob)
    check(gap_groups["nu2"] < 0.7 * gap_blob["nu2"], f"two tight groups have a smaller spectral gap than one blob ({gap_groups['nu2']:.3f} vs {gap_blob['nu2']:.3f})")
    check(gap_groups["cheeger_low"] <= gap_groups["cheeger_high"], "Cheeger bounds are ordered")

    smooth_signal = labels + 0.1 * generator.normal(size=count)
    noise_signal = generator.normal(size=count)
    smooth = geom.wavelet_energies(values_groups, vectors_groups, smooth_signal, np.random.default_rng(1))
    noise = geom.wavelet_energies(values_groups, vectors_groups, noise_signal, np.random.default_rng(1))
    check(smooth["captured"] > 0.9 and smooth["captured_z"] > 10, f"a signal that follows the groups sits on the smooth modes (captured {smooth['captured']:.2f}, z {smooth['captured_z']:.0f})")
    check(abs(noise["captured_z"]) < 4, f"a random signal does not (z {noise['captured_z']:.1f})")
    check(smooth["smooth"] > 3 * noise["smooth"], f"smoothness (1 - Rayleigh quotient): {smooth['smooth']:.2f} for the group signal against {noise['smooth']:.2f} for noise")
    full_values, full_vectors = modes(two_groups, bw=1.0, prep="center_unit", device="cpu", k=None, full_w=True)
    full_vectors = geom.oriented(full_vectors)
    centred = smooth_signal - full_vectors[:, 0] * float(full_vectors[:, 0] @ smooth_signal)
    exact = float(((full_vectors[:, 1:].T @ centred) ** 2 * full_values[1:]).sum() / (centred @ centred))
    check(abs(exact - smooth["smooth"]) < 0.01, f"smoothness from 140 stored modes matches the exact value from all modes ({smooth['smooth']:.4f} vs {exact:.4f})")
    energies = [smooth[f"E{scale}"] for scale in geom.WAVELET_SCALES]
    check(min(energies) >= 0.0 and max(energies) <= 1.0, "wavelet energies lie between 0 and 1")

    angles = generator.uniform(0, 2 * np.pi, size=count)
    frame, unused = np.linalg.qr(generator.normal(size=(20, 2)))
    ring = np.stack([np.cos(angles), np.sin(angles)], 1) @ frame.T + 0.02 * generator.normal(size=(count, 20))
    values_ring, vectors_ring = modes_of(ring)
    landmarks = np.sort(np.random.default_rng(0).choice(count, size=200, replace=False))
    ring_bars = geom.persistence(geom.diffusion_distances(values_ring, vectors_ring, landmarks))
    blob_bars = geom.persistence(geom.diffusion_distances(values_blob, vectors_blob, landmarks))
    check(ring_bars["h1_longest"] > 3 * blob_bars["h1_longest"], f"a ring has one long loop bar, a blob does not ({ring_bars['h1_longest']:.2f} vs {blob_bars['h1_longest']:.2f})")
    groups_bars = geom.persistence(geom.diffusion_distances(values_groups, vectors_groups, landmarks))
    check(groups_bars["h0_total"] > 0, "H0 bars are measured")


def planted_metrics(same_shift, new_shift):
    rows = []
    generator = np.random.default_rng(3)
    columns = ["nu2", "smooth", "E1", "E2", "E3", "E4", "E5", "h0_total", "h1_total", "h1_longest"]
    for step in geom.MEMORY_STEPS:
        for layer in range(12):
            base = {}
            for column in columns:
                base[column] = float(generator.uniform(1.0, 2.0))
            for run in [geom.REFERENCE_RUN] + geom.SAME_START_RUNS + geom.NEW_START_RUNS:
                shift = 0.0
                if run in geom.SAME_START_RUNS:
                    shift = same_shift
                if run in geom.NEW_START_RUNS:
                    shift = new_shift
                row = dict(size="160m", run=run, step=step, comp="attn", layer=layer)
                for column in columns:
                    row[column] = base[column] + shift * float(generator.normal())
                rows.append(row)
    return pd.DataFrame(rows)


def part_scorer():
    ratio, same, new = geom.memory_ratio(planted_metrics(0.05, 0.5), ["nu2"])
    check(ratio < 0.3, f"planted memory (same-start runs 10 times closer): ratio {ratio:.2f}")
    ratio, same, new = geom.memory_ratio(planted_metrics(0.5, 0.5), ["smooth", "E1", "E2"])
    check(0.7 < ratio < 1.3, f"planted no memory: ratio {ratio:.2f}")
    folder = tempfile.mkdtemp(prefix="geom_loss_")
    generator = np.random.default_rng(5)
    shared = generator.normal(size=2048)
    for run in [geom.REFERENCE_RUN] + geom.SAME_START_RUNS + geom.NEW_START_RUNS:
        own = 0.5
        if run in geom.NEW_START_RUNS:
            own = 1.5
        np.save(os.path.join(folder, f"pythia-160m_{run}_step{geom.LAST_STEP:06d}.npy"), shared + own * generator.normal(size=2048))
    same, new = geom.loss_correlations(folder)
    check(np.mean(same) > np.mean(new) + 0.1, f"planted behaviour memory is seen ({np.mean(same):.2f} vs {np.mean(new):.2f})")


def part_pipeline():
    import torch
    modes_folder = tempfile.mkdtemp(prefix="geom_modes_")
    out = tempfile.mkdtemp(prefix="geom_out_")
    probe_tokens, views = pg_zoom.load_probe("", True, 2000)
    for run, seed in (("seed0", 0), ("seed1", 1)):
        model = pg_zoom.tiny_model(seed).float()
        parts = collect_parts(model, probe_tokens, views, "cpu", batch=8, raw=False)
        np.savez(os.path.join(modes_folder, f"pythia-70m_{run}_step002000.parts.npz"), **parts)
    arguments = types.SimpleNamespace(modes=modes_folder, out=out)
    geom.command_measure(arguments)
    table = pd.read_csv(os.path.join(out, "geom_metrics.csv"))
    expected = 2 * (3 + 2 + 2 + 1)
    check(len(table) == expected, f"pipeline: {expected} component rows for two tiny checkpoints")
    check(bool(np.isfinite(table[["nu2", "captured", "smooth", "h0_total", "h1_total"]].to_numpy()).all()), "pipeline: every read-out is a finite number")
    geom.command_measure(arguments)
    check(len(pd.read_csv(os.path.join(out, "geom_metrics.csv"))) == expected, "pipeline: a second pass adds nothing (resumable)")
    check(len(os.listdir(os.path.join(out, "tok_loss"))) == 2, "pipeline: per-token losses saved")


def main():
    part_planted_geometry()
    part_scorer()
    part_pipeline()
    print("GEOM SELFTEST OK")


if __name__ == "__main__":
    main()
