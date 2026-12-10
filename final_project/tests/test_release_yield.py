"""One-request public scoring must keep TRAIN, invalid and duplicate attempts in B."""
import json
from pathlib import Path
import runpy

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
scorer = runpy.run_path(str(PROJECT / "scripts/final_paper_20261212/score_masks.py"))
score = scorer["score"]
data = scorer["DATA"]


def test_symmetry_duplicate_and_denominator():
    with np.load(data / "mixed/learning.npz", allow_pickle=False) as f:
        train_ids = set(f["structure_ids"][f["split"] == "train"])
        train_mask = f["occupancy"][np.flatnonzero(f["split"] == "train")[0]]
    with np.load(data / "mixed/SEARCH_reference.npz", allow_pickle=False) as f:
        index = next(i for i, sid in enumerate(f["structure_ids"]) if sid not in train_ids)
        eligible = f["occupancy"][index]
        energy = f["energy_eV"][index] / f["n_atoms"][index]
    requests = json.loads((data / "mixed/requests.json").read_text())
    window = next(r["index"] for r in requests if (r["upper_eV_atom"] is None or energy <= r["upper_eV_atom"]))
    with np.load(data / "parent.npz") as f:
        shifted = next(eligible[p] for p in f["permutations"] if np.any(eligible[p] != eligible))
    attempts = np.stack([eligible, shifted, train_mask, np.zeros_like(eligible)])
    result = score(attempts, "mixed", window)
    assert (result["attempts"], result["valid"], result["distinct_novel"], result["distinct_qualifying"]) == (4, 3, 1, 1)
    assert result["yield_percent"] == 25
    assert score(attempts, "mixed", (window + 1) % 9)["distinct_qualifying"] == 0


def test_joint_yield_uses_per_window_order_threshold():
    directory = data / "mace"
    requests = json.loads((directory / "requests.json").read_text())
    with np.load(directory / "learning.npz") as f:
        train = f["split"] == "train"
        train_ids = set(f["structure_ids"][train])
        train_x = f["occupancy"][train]
        train_energies = f["energy_eV_atom"][train]
    with np.load(directory / "SEARCH_reference.npz") as f:
        x = f["occupancy"]
        energies = f["energy_eV"] / f["n_atoms"]
        ids = f["structure_ids"]
    with np.load(data / "parent.npz") as f:
        heights = np.linalg.solve(f["cell_A"].T, f["positions_A"][f["target_indices"]].T)[2]
        perms = f["permutations"]
    # Independent derivation via a complex Fourier sum on exact nominal layers.
    phase = np.exp(2j * np.pi * np.rint(6 * heights) / 6)
    train_in = (train_energies > requests[4]["lower_eV_atom"]) & (train_energies <= requests[4]["upper_eV_atom"])
    train_power = np.abs((train_x[train_in] - .5) @ phase)**2 / 12**2
    thresholds = dict(zip(("q25","q75"), np.quantile(train_power,[.25,.75])))
    eligible = np.flatnonzero(np.array([sid not in train_ids for sid in ids]) &
                              (energies > requests[4]["lower_eV_atom"]) & (energies <= requests[4]["upper_eV_atom"]))
    attempts = x[np.random.default_rng(285).choice(eligible, 50, replace=False)]
    power = np.abs((attempts - .5) @ phase)**2 / 12**2
    for direction, expected in (("q25", power <= thresholds["q25"] + 1e-12),
                                ("q75", power >= thresholds["q75"] - 1e-12)):
        assert 0 < expected.sum() < len(attempts)
        result = score(attempts, "mace", 4, direction)
        assert result["distinct_qualifying"] == expected.sum()
        assert abs(result["order_power_cutoff"] - thresholds[direction]) < 1e-12
        on_threshold = np.flatnonzero(np.isclose(power, thresholds[direction], atol=1e-12, rtol=0))
        assert len(on_threshold) > 0
        tied = attempts[on_threshold[0]]
        all_images = tied[perms]
        with np.load(data / "parent.npz") as parent:
            numerator = scorer["order_numerator"](all_images, scorer["layer_coefficients"](parent))
        assert len(np.unique(numerator)) == 1
        across_orbit = score(all_images, "mace", 4, direction)
        assert across_orbit["attempts"] == 288 and across_orbit["distinct_qualifying"] == 1


def test_baseline_replays_archived_attempts_and_hits():
    import csv
    labels = ("mixed", "uma", "mace")
    seed, window, draws = 2026111601, 4, 512
    for label in labels:
        table = data.parent / "results/n24" / label / "core_per_request.csv"
        with table.open() as stream:
            archived = {r["method"]: r for r in csv.DictReader(stream)
                        if int(r["fit_seed"]) == seed and int(r["request_index"]) == window}
        for option, key in (("uniform", "uniform_fixed_count"), ("one-swap", "training_interval_one_swap")):
            masks = scorer["baseline_masks"](option, label, window, seed, draws)
            measured = score(masks, label, window)
            row = archived[key]
            assert (measured["attempts"], measured["distinct_novel"], measured["distinct_qualifying"]) == (
                int(row["attempts"]), int(row["unique_novel_orbits"]), int(row["unique_correct_interval_orbits"]))
