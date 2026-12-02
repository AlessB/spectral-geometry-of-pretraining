"""Planted self-test for pg_xseed.py (27 Nov 2026). Worlds with known answers, built from synthetic token clouds.

Each component's token cloud mixes a part shared by all seeds, a part fixed for each seed, and a slowly turning part
common to all seeds (so that training time has a direction). The shared fraction depends on the step, so each
component has a planted branch step.

World A (70M-like): attention branches after step 256, MLP after 512, the stream after 2,000 (peak at 512), logits
after 8,000. Expected: X1, X2, X3a, X3b, X4, X5 pass.
World B: the stream branches first (after 128) and attention last (after 4,000). Expected: X3a fails.
World C (160M-like): data-seed runs share seed 0's initial part, which fades; weight-seed runs share nothing extra.
Expected: R1, R2, R3, R4 pass.
"""
import itertools
import zlib

import numpy as np

import pg_xseed as xs
from pg_common import modes
from pg_parts import agreement

NUMBER_OF_TOKENS = 160
NUMBER_OF_FEATURES = 24
KEPT_MODES = 40
STEPS_70M = ([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 13000, 23000]
             + list(range(30000, 90001, 5000)) + [143000])
STEPS_160M = [0, 64, 128, 256, 512, 1000, 2000, 4000, 8000, 23000, 53000, 103000, 143000]


def field(seed_text):
    generator = np.random.default_rng(zlib.crc32(seed_text.encode()))
    return generator.standard_normal((NUMBER_OF_TOKENS, NUMBER_OF_FEATURES))


class PlantedSource:
    def __init__(self, size, labels, steps, number_of_blocks, shared_fraction, init_memory=None):
        self.size = size
        self.label_list = labels
        self.step_list = steps
        self.blocks = number_of_blocks
        self.shared_fraction = shared_fraction
        self.init_memory = init_memory
        self.cache = {}

    def labels(self, size):
        if size != self.size:
            return []
        return list(self.label_list)

    def steps(self, size, label):
        return list(self.step_list)

    def number_of_blocks(self, size, label, step):
        return self.blocks

    def modes(self, size, label, step, component, layer):
        key = (label, step, component, layer)
        if key in self.cache:
            return self.cache[key]
        share = self.shared_fraction(component, step)
        angle = np.log10(step + 1.0) / np.log10(143001.0) * np.pi / 2
        turning = np.cos(angle) * field(f"timeA{component}{layer}") + np.sin(angle) * field(f"timeB{component}{layer}")
        shared = field(f"shared{component}{layer}")
        own_label = label
        own = field(f"own{own_label}{component}{layer}")
        cloud = np.sqrt(share) * shared + np.sqrt(1 - share) * own + 0.6 * turning
        if self.init_memory is not None:
            memory = self.init_memory(label, step)
            initial_part = field(f"init_of_seed0{component}{layer}")
            cloud = np.sqrt(1 - memory) * cloud + np.sqrt(memory) * initial_part
        w, U = modes(cloud, k=KEPT_MODES, full_w=True)
        self.cache[key] = (w, U)
        return w, U


def world_a_share(component, step):
    if component == "attn":
        if step <= 256:
            return 0.9
        return 0.15
    if component == "mlp":
        if step <= 512:
            return 0.9
        return 0.2
    if component == "stream":
        if step == 512:
            return 0.97
        if step <= 2000:
            return 0.9
        return 0.25
    if step <= 8000:
        return 0.9
    return 0.4


def world_b_share(component, step):
    if component == "stream":
        if step <= 128:
            return 0.9
        return 0.2
    if component == "attn":
        if step <= 4000:
            return 0.9
        return 0.2
    return world_a_share(component, step)


def world_c_memory(label, step):
    shares_initial_weights = label == "seed0" or label.startswith("data-seed")
    if not shares_initial_weights:
        return 0.0
    if step <= 256:
        return 0.8
    if step <= 8000:
        return 0.3
    return 0.15


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("ok  ", message)


def verdicts(card):
    return dict(zip(card.id, card.verdict))


def run_world_70m(share_function):
    source = PlantedSource("70m", xs.ALL_SEEDS_70M, STEPS_70M, 6, share_function)
    pairs = xs.between_seed_table(source, "70m", xs.ALL_SEEDS_70M)
    lag = xs.within_seed_lag_table(source, "70m", xs.ALL_SEEDS_70M, "stream", 6)
    return source, pairs, lag


def main():
    source_a, pairs_a, lag_a = run_world_70m(world_a_share)
    tau_a, summary_a = xs.joint_graph(source_a, "70m", xs.ALL_SEEDS_70M, "stream", 6, "/tmp")
    print("world A joint graph:", summary_a)
    card_a = xs.score_item_1(pairs_a, lag_a, tau_a)
    print(card_a.to_string(index=False))
    found_a = verdicts(card_a)
    for identifier in ("X1", "X2", "X3a", "X3b", "X4", "X5"):
        check(found_a[identifier] == "PASS", f"world A: {identifier} passes")

    some_modes = [source_a.modes("70m", "seed0", step, "stream", 6) for step in (0, 512, 143000)]
    some_modes.append(source_a.modes("70m", "seed5", 512, "stream", 6))
    matrix = xs.joint_agreement(some_modes, xs.DIFFUSION_TIME)
    for i, j in itertools.combinations(range(len(some_modes)), 2):
        direct = agreement(some_modes[i][0], some_modes[i][1], some_modes[j][0], some_modes[j][1], xs.DIFFUSION_TIME)
        check(abs(matrix[i, j] - direct) < 1e-4, f"joint matrix entry ({i}, {j}) equals pg_parts.agreement ({direct:.4f})")

    source_b, pairs_b, lag_b = run_world_70m(world_b_share)
    card_b = xs.score_item_1(pairs_b, lag_b, tau_a)
    found_b = verdicts(card_b)
    check(found_b["X3a"] == "FAIL", "world B: X3a fails (stream branches first)")

    labels_c = ["seed0"] + xs.DATA_SEEDS_160M + xs.WEIGHT_SEEDS_160M + xs.FULL_SEEDS_160M
    source_c = PlantedSource("160m", labels_c, STEPS_160M, 12, lambda component, step: 0.3, init_memory=world_c_memory)
    table = xs.decoupled_table(source_c, "160m")
    card_c = xs.score_item_2(table)
    print(card_c.to_string(index=False))
    found_c = verdicts(card_c)
    for identifier in ("R1", "R2", "R3", "R4"):
        check(found_c[identifier] == "PASS", f"world C: {identifier} passes")
    print("XSEED SELFTEST OK")


if __name__ == "__main__":
    main()
