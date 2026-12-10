"""Independently score the N24 generator draws from released SEARCH data on a CPU."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
# Historical quartile comparisons allowed 1e-12 dimensionless Fourier-power units for symmetry/FP ties.
ORDER_TIE = 1e-12
# The source CSV stores percentages as floating-point text. A single hit is >= 100/9216 pp.
ROUNDING_PP = 1e-10


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def records(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read(path):
    return json.loads(path.read_text())


def invariant_power(layer_counts):
    """First-mode power for six equally spaced planes. The numerator is an exact integer."""
    counts = np.asarray(layer_counts, dtype=np.int32)
    real = counts @ np.array([2, 1, -1, -2, -1, 1], dtype=np.int32)
    imag = counts @ np.array([0, 1, 1, 0, -1, -1], dtype=np.int32)
    return (real**2 + 3 * imag**2) / (4 * 12**2)


def load_reference(data, ref, expected_digest, membership):
    folder = data / ref
    path = folder / "SEARCH_reference.npz"
    if sha(path) != expected_digest:
        raise ValueError(f"SEARCH row identities for {ref} differ from the export")
    with np.load(path, allow_pickle=False) as table, np.load(folder / "learning.npz", allow_pickle=False) as learning:
        codes = table["canonical_vacancy_codes"]
        if len(codes) != 9856 or len(np.unique(codes)) != len(codes) or not np.all(table["role"] == "search"):
            raise ValueError("Unexpected SEARCH catalogue")
        train_ids = learning["structure_ids"][learning["split"] == "train"]
        eligible = ~np.isin(table["structure_ids"], train_ids)
        if len(train_ids) != 2048 or eligible.sum() != 7808:
            raise ValueError("Novelty exclusion differs from the published cohort")
        if not np.all(table["n_atoms"] == 84):
            raise ValueError("Unexpected number of atoms in the endpoint")
        energy = table["energy_eV"] / table["n_atoms"]
        occupancy = table["occupancy"]
        if occupancy.shape != (len(codes), 24) or not np.all(occupancy.sum(axis=1) == 12):
            raise ValueError("Expected 12 Li per 24-site mask")
        order = invariant_power(occupancy @ membership)

    windows = read(folder / "requests.json")
    levels = read(folder / "layer_order_reference.json")["windows"]
    if [r["index"] for r in windows] != list(range(9)) or [r["index"] for r in levels] != list(range(9)):
        raise ValueError("Expected the nine frozen percentile requests")
    energy_hit, ideal_low_hit, ideal_high_hit, quartiles, threshold_rows = [], [], [], [], []
    for r, q in zip(windows, levels):
        lo = float("-inf") if r["lower_eV_atom"] is None else r["lower_eV_atom"]
        hi = float("inf") if r["upper_eV_atom"] is None else r["upper_eV_atom"]
        within = eligible & (energy > lo) & (energy <= hi)
        energy_hit.append(within)
        train_in_window = (~eligible) & (energy > lo) & (energy <= hi)
        if train_in_window.sum() != q["train_count"]:
            raise ValueError("Wrong within-window TRAIN population for computing order quartiles")
        low, high = np.quantile(order[train_in_window], [.25, .75], method="linear")
        ideal_low_hit.append(within & (order <= low))
        ideal_high_hit.append(within & (order >= high))
        quartiles.append((q["q25"], q["q75"]))
        for level, value in (("q25", low), ("q75", high)):
            threshold_rows.append(dict(reference=ref, request=r["index"], level=level,
                                       historical=float(q[level]), exact_plane=float(value),
                                       train_count=int(train_in_window.sum()),
                                       train_ties=int(np.count_nonzero(order[train_in_window] == value))))
    return codes, np.array(energy_hit), np.stack([ideal_low_hit, ideal_high_hit], axis=1), np.array(quartiles), order, threshold_rows


def score(draws, accepts):
    """Return counts of distinct qualifying orbits per request, preserving every raw attempt."""
    if draws.shape[:-1] != accepts.shape[:-1] or draws.shape[-1] != 512:
        raise ValueError("Unexpected number of requests or draws")
    counts = []
    for block, eligible_hit in zip(draws.reshape(-1, 512), accepts.reshape(-1, accepts.shape[-1])):
        candidates = np.unique(block[block >= 0])
        counts.append(int(eligible_hit[candidates].sum()))
    return 100. * sum(counts) / draws.size


def score_historical_joint(draws, raw_order, energy_hit, quartiles):
    """Historical order was measured before canonicalization; novelty uses canonical identities."""
    count = 0
    for req in range(9):
        for q in range(2):
            rows = draws[req, q]
            power = raw_order[req, q]
            cut = quartiles[req, q]
            order_hit = (power <= cut + ORDER_TIE) if q == 0 else (power >= cut - ORDER_TIE)
            accepted = (rows >= 0) & energy_hit[req, rows] & order_hit
            count += np.unique(rows[accepted]).size
    return 100. * count / draws.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=HERE.parent, help="Evidence packet with data/ and results/")
    parser.add_argument("--output", type=Path, help="Write fit-level and summary CSVs for the historical and exact-plane joint scores")
    args = parser.parse_args()
    packet = args.packet
    spec = read(HERE / "manifest.json")
    if (spec["schema"] != 2 or spec["missing_row"] != -1 or spec["order_levels"] != ["q25", "q75"] or
            spec["references"] != ["mixed", "uma", "mace"] or spec["seeds"] != list(range(2026111601, 2026111606))):
        raise ValueError("Unexpected draw schema, references, or seed cohort")
    for name, field in [("search_draws.npz", "search_draws_sha256"), ("sources.csv", "sources_sha256")]:
        if sha(HERE / name) != spec[field]:
            raise ValueError(f"{name} digest differs from the manifest")
    sources = records(HERE / "sources.csv")
    receipt = {(r["reference"], r["task"], r["method"], int(r["seed"])): r for r in sources}
    results = packet / "results/n24/three_way"
    expected = {(r["group"], r["method"], r["metric"], r["labels"], int(r["seed"])): float(r["value"])
                for r in records(results / "per_seed.csv")}
    frozen = {(r["method"], r["metric"], r["labels"]): r for r in records(results / "frozen_proposal_summary.csv")}
    with np.load(packet / "data/parent.npz", allow_pickle=False) as parent:
        li_sites = parent["positions_A"][parent["target_indices"]]
        height = np.linalg.solve(parent["cell_A"].T, li_sites.T)[2]
        heights, layer = np.unique(height, return_inverse=True)
        membership = (layer[:, None] == np.arange(6)).astype(np.int32)
        if membership.shape != (24, 6) or not np.all(membership.sum(axis=0) == 4):
            raise ValueError("Expected six equal-sized layers")
        if np.max(np.abs(heights - np.arange(6)/6)) > 1e-8:
            raise ValueError("Site heights incompatible with this ideal six-plane observable")
        real = np.array([2, 1, -1, -2, -1, 1])
        kernel = real[(layer[:, None] - layer[None, :]) % 6]
        permutations = parent["permutations"]
        if len(permutations) != 288 or any(not np.array_equal(kernel, kernel[np.ix_(p, p)]) for p in permutations):
            raise ValueError("Exact-plane order fails an enumerated parent symmetry")
        phase = np.exp(2j * np.pi * heights)
    joint_fits = []
    all_quartiles = []
    checked = set()
    replays = 0
    attempts = 0
    refs = spec["references"]
    with np.load(HERE / "search_draws.npz", allow_pickle=False) as arrays:
        if set(arrays.files) != {"energy", "joint", "joint_layer_counts"}:
            raise ValueError("Expected only SEARCH row-index arrays")
        for task, group, metric in [("energy", "core", "novel_correct_interval_yield"),
                                    ("joint", "joint", "joint_targeted_novel_yield_mean")]:
            methods = spec[f"{task}_methods"]
            draws = arrays[task]
            trailing = (9, 512) if task == "energy" else (9, 2, 512)
            if draws.shape != (3, len(methods), 5, *trailing) or draws.dtype != np.int16 or draws.min() < -1 or draws.max() >= 9856:
                raise ValueError(f"Malformed row indices: {task}")
            attempts += draws.size
            print(f"\n{task.capitalize()} yield (%), mean and sample SD over five fits")
            print(f"{'Method':32}  {'UMA on MACE':>16}  {'UMA on UMA':>16}  {'MACE on MACE':>16}")
            summaries = {name: [] for name in methods}
            if task == "joint":
                counts = arrays["joint_layer_counts"]
                valid = draws >= 0
                if counts.shape != (*draws.shape, 6) or counts.dtype != np.uint8 or not np.all(counts[~valid] == 255):
                    raise ValueError("Unexpected layer counts for suppressed draws")
                if np.max(counts[valid]) > 4 or not np.all(counts[valid].sum(axis=-1) == 12):
                    raise ValueError("Invalid layer occupancies")
                raw_power = np.abs(np.einsum("...k,k->...", counts.astype(float)-2, phase)/12.)**2
            for ri, ref in enumerate(refs):
                codes, energy_hit, ideal_hit, quartiles, canonical_order, calibration = load_reference(
                    packet / "data", ref, spec["search_reference_sha256"][ref], membership)
                if task == "joint":
                    all_quartiles.extend(calibration)
                    rows = draws[ri][valid[ri]]
                    if not np.array_equal(invariant_power(counts[ri][valid[ri]]), canonical_order[rows]):
                        raise ValueError("Raw draw and canonical SEARCH identity differ in exact-plane order")
                if ri == 0:
                    mixed_codes = codes
                # Transform mixed SEARCH row indices to the target reference even if the rows are reordered.
                lookup = {int(c): i for i, c in enumerate(codes)}
                to_target = np.array([lookup[int(c)] for c in mixed_codes] + [-1], dtype=np.int16)
                for mi, method in enumerate(methods):
                    measured, rescored = [], []
                    for si, seed in enumerate(spec["seeds"]):
                        key = (ref, task, method, seed)
                        source = receipt[key]
                        fit = draws[ri, mi, si]
                        if fit.size != int(source["attempts"]) or (fit < 0).sum() != int(source["absent_from_search"]):
                            raise ValueError(f"Draw accounting differs from export: {key}")
                        mixed_fit = to_target[draws[0, mi, si]]
                        if task == "energy":
                            actual = score(fit, energy_hit)
                            replay = score(mixed_fit, energy_hit)
                        else:
                            actual = score_historical_joint(fit, raw_power[ri, mi, si], energy_hit, quartiles)
                            replay = score_historical_joint(mixed_fit, raw_power[0, mi, si], energy_hit, quartiles)
                            exact = score(fit, ideal_hit)
                            joint_fits.append(dict(reference=ref, method=method, seed=seed,
                                                   historical_percent=actual, exact_plane_percent=exact,
                                                   change_pp=exact-actual))
                        target = expected[group, method, metric, ref, seed]
                        if abs(actual - target) > ROUNDING_PP:
                            raise ValueError(f"{key}: {actual} vs archived {target} percent")
                        measured.append(actual)
                        checked.add(key)
                        rescored.append(replay)
                    summaries[method].append(f"{np.mean(measured):.2f} ± {np.std(measured, ddof=1):.2f}")
                    saved = frozen[method, metric, ref]
                    for value, column in [(np.mean(rescored), "mean_percent"),
                                          (np.std(rescored, ddof=1), "sample_sd_percent")]:
                        if abs(value - float(saved[column])) > ROUNDING_PP:
                            raise ValueError(f"Frozen mixed proposals scored with {ref}, {method}, {column}: {value}")
                    replays += 1
            for method in methods:
                print(f"{method:32}  " + "  ".join(f"{cell:>16}" for cell in summaries[method]))
    if len(checked) != len(sources) or checked != set(receipt):
        raise ValueError("Mismatch in coverage of archived proposal files")
    report_joint(joint_fits, all_quartiles, spec, args.output)
    print(f"\nValidated {len(checked)} per-fit yields from {attempts:,} draws; {replays} frozen-replay means and sample SDs.")



def report_joint(fits, quartiles, spec, output):
    groups = {(r, m): sorted([f for f in fits if f["reference"] == r and f["method"] == m], key=lambda f:f["seed"])
              for r in spec["references"] for m in spec["joint_methods"]}
    summaries, contrasts = [], []
    for (ref, method), rows in groups.items():
        result = dict(reference=ref, method=method, fits=len(rows))
        for key in ("historical_percent", "exact_plane_percent", "change_pp"):
            vals = [f[key] for f in rows]
            result[key+"_mean"] = float(np.mean(vals))
            result[key+"_sd"] = float(np.std(vals, ddof=1))
        summaries.append(result)
        print(f"{ref:6} {method:22} invariant joint yield {result['exact_plane_percent_mean']:.2f} ± "
              f"{result['exact_plane_percent_sd']:.2f}% (change {result['change_pp_mean']:+.3f} pp)")
    for ref in spec["references"]:
        for left, right in (("SOAP_CVAE_calibrated", "SOAP_CVAE"), ("Explicit_AR", "SOAP_CVAE_calibrated")):
            paired = [a["exact_plane_percent"]-b["exact_plane_percent"]
                      for a,b in zip(groups[ref,left], groups[ref,right])]
            contrasts.append(dict(reference=ref, treatment=left, control=right, fits=len(paired),
                                  mean_difference_pp=float(np.mean(paired)), sample_sd_pp=float(np.std(paired,ddof=1))))
    if output:
        output.mkdir(parents=True, exist_ok=True)
        for filename, rows in (("joint_fits",fits), ("joint_summary", summaries), ("joint_contrasts", contrasts),
                               ("joint_thresholds", quartiles)):
            with (output / (filename+".csv")).open("w",newline="") as f:
                writer=csv.DictWriter(f, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

if __name__ == "__main__":
    main()
