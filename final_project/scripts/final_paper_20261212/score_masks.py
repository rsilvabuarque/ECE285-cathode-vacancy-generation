"""Score raw attempts on the 24-site public development pool for one requested window."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "artifacts/final_paper_20261212/data"


def layer_coefficients(parent):
    """Twice the real/imaginary first harmonic weights on the N24 six-layer parent."""
    fractional = np.linalg.solve(parent["cell_A"].T, parent["positions_A"][parent["target_indices"]].T)[2]
    layers = np.rint(6 * fractional).astype(np.int64) % 6
    if not np.array_equal(np.bincount(layers, minlength=6), np.full(6, 4)):
        raise ValueError("The N24 reference must have four Li sites per layer")
    return np.array([2, 1, -1, -2, -1, 1])[layers], np.array([0, 1, 1, 0, -1, -1])[layers]


def order_numerator(masks, coefficients):
    """Exact relative layer order on the nominal lattice. Divide by 4 × 12² for power."""
    a, b = coefficients
    return (masks @ a) ** 2 + 3 * (masks @ b) ** 2


def score(occupancy, label, window, order=None):
    """All rows enter the denominator. Count each eligible canonical orbit once."""
    masks = np.asarray(occupancy)
    if masks.ndim != 2 or masks.shape[1] != 24 or len(masks) == 0:
        raise ValueError("Require a nonempty (attempts, 24) array of occupancy masks")
    if window not in range(9) or label not in ("mixed", "mace", "uma") or order not in (None, "q25", "q75"):
        raise ValueError("Unknown reference, energy window or order request")
    directory = DATA / label
    request = json.loads((directory / "requests.json").read_text())[window]
    with np.load(DATA / "parent.npz", allow_pickle=False) as parent:
        perm = parent["permutations"]
        if order:
            coeff = layer_coefficients(parent)

    # Transform vacancy masks under the parent group and take the lowest
    # binary integer with site zero as the most significant bit.
    weights = (1 << np.arange(23, -1, -1, dtype=np.int64))[perm].T
    low = request["lower_eV_atom"] if request["lower_eV_atom"] is not None else -np.inf
    high = request["upper_eV_atom"] if request["upper_eV_atom"] is not None else np.inf
    with np.load(directory / "learning.npz", allow_pickle=False) as training:
        train = training["split"] == "train"
        train_ids = set(training["structure_ids"][train])
        if order:
            energies = training["energy_eV_atom"]
            selected = train & (low < energies) & (energies <= high)
            values = order_numerator(training["occupancy"][selected], coeff)
            threshold = np.quantile(values, 0.25 if order == "q25" else 0.75, method="linear")
    with np.load(directory / "SEARCH_reference.npz", allow_pickle=False) as pool:
        eligible = {
            int(code): energy / atoms
            for code, sid, energy, atoms in zip(pool["canonical_vacancy_codes"], pool["structure_ids"],
                                                  pool["energy_eV"], pool["n_atoms"], strict=True)
            if sid not in train_ids
        }
    unique_novel, unique_hit = set(), set()
    valid_count = 0
    for start in range(0, len(masks), 512):
        block = masks[start:start + 512]
        valid = np.isin(block, (0, 1)).all(axis=1) & (block.sum(axis=1) == 12)
        block = block[valid].astype(np.int64)
        valid_count += len(block)
        codes = ((1 - block) @ weights).min(axis=1)
        order_hits = np.ones(len(block), dtype=bool)
        if order:
            numerator = order_numerator(block, coeff)
            order_hits = numerator <= threshold if order == "q25" else numerator >= threshold
        for code, order_hit in zip(codes, order_hits, strict=True):
            if code in eligible:
                unique_novel.add(int(code))
                if low < eligible[code] <= high and order_hit:
                    unique_hit.add(int(code))
    return dict(reference=label, window=window, order=order, order_power_cutoff=float(threshold / 576) if order else None,
                attempts=len(masks),
                valid=valid_count, distinct_novel=len(unique_novel), distinct_qualifying=len(unique_hit),
                yield_percent=100 * len(unique_hit) / len(masks))


def baseline_masks(method, reference, window, seed, draws):
    """Use the seeded uniform or one-swap control from the archived N24 comparison."""
    rng = np.random.default_rng(np.random.SeedSequence([20261116, seed, window, 3 if method == "uniform" else 2]))
    if method == "uniform":
        occupied = np.argsort(rng.random((draws, 24)), axis=1)[:, :12]
        masks = np.zeros((draws, 24), dtype=np.uint8)
        np.put_along_axis(masks, occupied, 1, axis=1)
        return masks
    directory = DATA / reference
    request = json.loads((directory / "requests.json").read_text())[window]
    low = request["lower_eV_atom"] if request["lower_eV_atom"] is not None else -np.inf
    high = request["upper_eV_atom"] if request["upper_eV_atom"] is not None else np.inf
    with np.load(directory / "learning.npz") as f:
        train = f["split"] == "train"
        energy = f["energy_eV_atom"][train]
        bank = np.flatnonzero((energy > low) & (energy <= high))
        masks = f["occupancy"][train][rng.choice(bank, draws)].copy()
    for mask in masks:
        remove = rng.choice(np.flatnonzero(mask))
        add = rng.choice(np.flatnonzero(mask == 0))
        mask[remove], mask[add] = 0, 1
    return masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline", choices=("uniform", "one-swap"))
    group.add_argument("--samples", type=Path, help="Raw NPZ with occupancy, one row per attempt")
    parser.add_argument("--reference", choices=("mixed", "mace", "uma"), required=True)
    parser.add_argument("--window", type=int, choices=range(9), required=True)
    parser.add_argument("--order", choices=("q25", "q75"), help="Also require low or high layer-normal power")
    parser.add_argument("--draws", type=int, default=512, help="Number of baseline attempts")
    parser.add_argument("--seed", type=int, default=2026111601, help="Baseline proposal seed")
    args = parser.parse_args()
    if args.baseline:
        if args.draws <= 0:
            parser.error("A baseline requires at least one attempt")
        masks = baseline_masks(args.baseline, args.reference, args.window, args.seed, args.draws)
        print(json.dumps(score(masks, args.reference, args.window, args.order), indent=2))
        return
    if args.samples.name.endswith(".unique.npz"):
        parser.error("Use the original attempt file, not the unique-only export")
    with np.load(args.samples, allow_pickle=False) as samples:
        if "request_index" in samples and not np.all(samples["request_index"] == args.window):
            parser.error("This command scores one request at a time")
        result = score(samples["occupancy"], args.reference, args.window, args.order)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
