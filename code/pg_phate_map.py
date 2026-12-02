"""PHATE maps of the 1,540 checkpoints of Pythia-70M (10 seeds x 154 steps), final stream.

Input: the agreement matrix A_8 between every pair of checkpoints.
Output: a wide 2-D map and a 3-D map, one row per checkpoint.
PHATE: Moon et al. 2019 (phate package, imported and called).

  python code/pg_phate_map.py        (run from the repository root)
"""
import numpy as np
import pandas as pd
import phate

SOURCE = "data/results_v9/xseed_res/joint_70m_final_stream_agreement.npz"
TARGET = "data/results_v9/fig/v9_phate_final_stream_70m_wide.csv"
NEIGHBOURS = 15
DIFFUSION_TIME_2D = 40
CHECKED_NEIGHBOURS = 10


def neighbours_kept(distances, coordinates):
    difference = coordinates[:, None, :] - coordinates[None, :, :]
    map_distances = np.sqrt((difference ** 2).sum(axis=2))
    true_order = np.argsort(distances, axis=1)[:, 1:CHECKED_NEIGHBOURS + 1]
    map_order = np.argsort(map_distances, axis=1)[:, 1:CHECKED_NEIGHBOURS + 1]
    shares = []
    for node in range(len(distances)):
        common = set(true_order[node]) & set(map_order[node])
        shares.append(len(common) / CHECKED_NEIGHBOURS)
    return float(np.mean(shares))


def main():
    archive = np.load(SOURCE)
    agreement = archive["agreement"].astype(np.float64)
    # distance between two checkpoints: d = sqrt(2 (1 - A_8))
    distances = np.sqrt(np.clip(2 * (1 - agreement), 0, None))
    flat_operator = phate.PHATE(knn_dist="precomputed_distance", n_components=2, knn=NEIGHBOURS, t=DIFFUSION_TIME_2D,
                                random_state=0, verbose=0)
    flat = flat_operator.fit_transform(distances)
    solid_operator = phate.PHATE(knn_dist="precomputed_distance", n_components=3, knn=NEIGHBOURS, random_state=0, verbose=0)
    solid = solid_operator.fit_transform(distances)
    print("2-D map keeps", round(neighbours_kept(distances, flat), 2), "of the 10 nearest neighbours")
    print("3-D map keeps", round(neighbours_kept(distances, solid), 2), "of the 10 nearest neighbours")
    seeds = []
    for label in archive["labels"]:
        seeds.append(str(label).replace("seed", "s"))
    table = pd.DataFrame({"seed": seeds, "step": archive["steps"], "x": flat[:, 0], "y": flat[:, 1],
                          "x3": solid[:, 0], "y3": solid[:, 1], "z3": solid[:, 2]})
    table.round(6).to_csv(TARGET, index=False)


if __name__ == "__main__":
    main()
