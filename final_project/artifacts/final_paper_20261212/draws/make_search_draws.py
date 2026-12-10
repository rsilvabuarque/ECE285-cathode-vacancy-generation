"""Export only SEARCH row references from the original frozen N24 generator draws."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REFERENCES = ("mixed", "uma", "mace")
ENERGY = ("uniform_fixed_count", "training_interval_one_swap", "AR_continuous_percentile",
          "CVAE_D2_continuous_percentile", "AR_multibin", "CVAE_D2_multibin")
JOINT = ("SOAP_CVAE", "SOAP_CVAE_calibrated", "Explicit_AR")
SEEDS = tuple(range(2026111601, 2026111606))
ORDER = ("q25", "q75")
HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def export(packet, project, out):
    native = project / "runs/native_endpoints_20261208"
    original = project / "final_project/runs"
    files = {
        "energy": np.empty((3, len(ENERGY), 5, 9, 512), dtype=np.int16),
        "joint": np.empty((3, len(JOINT), 5, 9, 2, 512), dtype=np.int16),
    }
    with np.load(packet / "data/parent.npz", allow_pickle=False) as parent:
        positions = parent["positions_A"][parent["target_indices"]]
        heights = np.linalg.solve(parent["cell_A"].T, positions.T)[2]
        heights, layers = np.unique(heights, return_inverse=True)
        if len(heights) != 6 or not np.all(np.bincount(layers) == 4):
            raise ValueError("Expected six distinct planes of four Li sites")
        membership = (layers[:, None] == np.arange(6)).astype(np.uint8)
    files["joint_layer_counts"] = np.full((*files["joint"].shape, 6), 255, dtype=np.uint8)
    sources = []
    hashes = {}
    for ir, ref in enumerate(REFERENCES):
        search_path = packet / "data" / ref / "SEARCH_reference.npz"
        hashes[ref] = sha(search_path)
        with np.load(search_path, allow_pickle=False) as cache:
            codes = cache["canonical_vacancy_codes"]
            if len(codes) != 9856 or len(set(codes)) != len(codes) or set(cache["role"]) != {"search"}:
                raise ValueError(f"Unexpected SEARCH reference: {ref}")
            lookup = {int(c): i for i, c in enumerate(codes)}
        core = original / "energy_aware_20261116/learning" if ref == "mixed" else native / ref / "core"
        combined = (original / "denoising_joint_20261201/joint" if ref == "mixed" else
                    native / ref / "soap/followup/calibrated_joint")
        generation = read(combined / "generation.json")
        if read(combined / "receipt.json")["generation_sha256"] != sha(combined / "generation.json"):
            raise ValueError("Modified joint generation manifest")
        joint_records = {(r["method"], r["seed"]): r for r in generation["archive"]}
        for task, methods in (("energy", ENERGY), ("joint", JOINT)):
            for im, method in enumerate(methods):
                for iseed, seed in enumerate(SEEDS):
                    if task == "energy":
                        path = core / "proposals" / method / f"{seed}.npz"
                        record = read(path.with_suffix(".json"))
                        expected = record["proposal_sha256"]
                    else:
                        record = joint_records[method, seed]
                        if method == "SOAP_CVAE_calibrated":
                            path = combined / f"{method}_{seed}.npz"
                        else:
                            folder = original / "soap_training_20261125/joint_order" if ref == "mixed" else combined.parent / "joint_order"
                            path = folder / f"{method}_{seed}.npz"
                        expected = record["sha256"]
                    if sha(path) != expected:
                        raise ValueError(f"Modified source draw archive: {path}")
                    # Only consult the public SEARCH lookup. No non-SEARCH identity or label is written.
                    with np.load(path, allow_pickle=False) as data:
                        indices = np.array([lookup.get(int(code), -1) for code in data["canonical_vacancy_codes"]], dtype=np.int16)
                        request_index = data["request_index"]
                        if task == "joint":
                            quantile = data["quantile"]
                            known = indices >= 0
                            layer_counts = np.full((len(indices), 6), 255, dtype=np.uint8)
                            layer_counts[known] = data["occupancy"][known] @ membership
                        if len(indices) != 9 * 512 * (2 if task == "joint" else 1):
                            raise ValueError("Unexpected proposal budget")
                        for req in range(9):
                            block = files[task][ir, im, iseed, req]
                            take = request_index == req
                            if task == "energy":
                                block[:] = indices[take]
                            else:
                                for iq, q in enumerate(ORDER):
                                    selected = take & (quantile == q)
                                    block[iq] = indices[selected]
                                    files["joint_layer_counts"][ir, im, iseed, req, iq] = layer_counts[selected]
                    sources.append(dict(reference=ref, task=task, method=method, seed=seed,
                                        source=path.relative_to(project).as_posix(), source_sha256=expected,
                                        checkpoint_sha256=record.get("checkpoint_sha256") or "",
                                        attempts=len(indices), absent_from_search=int((indices < 0).sum())))
    out.mkdir(parents=True, exist_ok=True)
    bundle = out / "search_draws.npz"
    np.savez_compressed(bundle, **files)
    with (out / "sources.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(sources[0]))
        writer.writeheader()
        writer.writerows(sources)
    meta = dict(schema=2, search_draws_sha256=sha(bundle), sources_sha256=sha(out / "sources.csv"),
                search_reference_sha256=hashes, missing_row=-1, energy_methods=list(ENERGY),
                joint_methods=list(JOINT), references=list(REFERENCES), seeds=list(SEEDS), order_levels=list(ORDER))
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Exported {len(sources)} independently hashed proposal files for {files['energy'].size + files['joint'].size:,} draws.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", type=Path, required=True, help="Directory containing data/ and results/")
    ap.add_argument("--historical-project", type=Path, required=True, help="Archive with the original final_project/runs and native runs")
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args()
    export(a.packet.resolve(), a.historical_project.resolve(), a.out.resolve())
