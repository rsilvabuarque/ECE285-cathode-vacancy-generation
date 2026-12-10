# Replaying the 24-site experiment from individual proposals

The archive contains actual draws from the trained models and sampling controls. A CPU can recompute each method’s yield from the development structure and energy tables. From this directory in the released evidence packet, run the following command with Python 3.11+ and NumPy.

```bash
python verify_draws.py --output /tmp/lco-joint-scores
```

Use `--packet PATH` if the packet containing `data/` and `results/` is elsewhere. The verifier scores 829,440 stored attempts. It checks 135 historical fit-level yields against `per_seed.csv` and 27 frozen-proposal replay summaries against `frozen_proposal_summary.csv`. It also computes the symmetry-invariant joint results and produces the CSVs in [joint_check](joint_check/). A run takes a few seconds and uses no model checkpoint or electronic-structure software.

## Which draws and measurements are included?

The three energy references use the same 2,048 training orbits. Each reference has its own TRAIN energy windows. The nine energy requests contribute 512 attempts each per fit (4,608 total). The six energy methods cover uniform fixed-count sampling, one-swap mutation, the radial AR and CVAE with continuous percentiles, and their three-label counterparts. A hit must be a nontraining SEARCH orbit with energy in the requested interval. Each distinct hit earns one credit per request.

The three joint methods are SOAP CVAE, window-calibrated SOAP CVAE, and explicit-order AR. For each TRAIN energy percentile window, low and high targets are the 25th and 75th percentiles of layer-order power within that window. The 18 requests receive 512 attempts each (9,216 total). The energy and physical criteria must both hold, with duplicate orbits counted once per request. Both studies have five fits or proposal replicates per method per energy reference.

## Why the release contains two joint scores

In the frozen experiment the layer-order calculation used the fractional heights recorded in the parent structure. They differ from the exact planes $k/6$ by up to $1.78\times10^{-10}$ of the cell height. Under a symmetry operation, this can split a physically equal ordering value across a quartile boundary. The original evaluation allowed $10^{-12}$ in dimensionless power for tied scores. We first reproduce that evaluation, including its published per-fit values. Then we rescore the **same proposals** with their crystal symmetry enforced exactly. Training, sampled masks, energy labels, eligible orbits, and proposal budgets are shared by both readouts.

Let $c_k$ be the number of Li atoms in layer $k$, among six layers of four sites each. At 12 Li per cell, the first harmonic of the centered occupancy has power $P=|\sum_k(c_k-2)e^{2\pi i k/6}|^2/12^2$. The constant subtracts to zero in this sum. Equivalently, with $A=(2,1,-1,-2,-1,1)\cdot c$ and $B=(0,1,1,0,-1,-1)\cdot c$, we have $P=(A^2+3B^2)/(4\times 12^2)$. Thus the numerator is integral. The verifier checks equality of the integer pair kernel under all 288 parent permutations. It also checks equality of the exact order computed from each available generated orientation and from its canonical SEARCH representative.

For the revised readout, the verifier recomputes the order quartiles using the 2,048 TRAIN masks, separately inside each reference’s original nine energy windows. It admits ties at the corresponding tail. The largest absolute change in a TRAIN order threshold is approximately $1.28\times10^{-10}$ in dimensionless power. Many patterns land exactly on these physical ties, which changes joint yield appreciably. Energy-only yield uses none of these thresholds.

[Per-fit yields](joint_check/joint_fits.csv) · [Means and sample SDs](joint_check/joint_summary.csv) · [Paired differences](joint_check/joint_contrasts.csv) · [TRAIN thresholds and tie counts](joint_check/joint_thresholds.csv)

## File format and provenance

- [search_draws.npz](search_draws.npz) stores integer row indices in the matching `data/<reference>/SEARCH_reference.npz`. A value of `-1` means the generated orbit is outside SEARCH. It keeps its position in the denominator. The integer contents of `energy` have axes **reference, method, seed, window, draw**. The axes of `joint` are **reference, method, seed, window, order request, draw**. [manifest.json](manifest.json) records the axis labels and SHA-256 digests.
- `joint_layer_counts` appends a six-plane axis to `joint`. For SEARCH draws it records the number of Li atoms in each layer of the generated orientation. This permits exact reproduction of the historical order calculation. All six values are `255` for an excluded draw. The archive contains no excluded identities, their energies, or their physical order values.
- [sources.csv](sources.csv) lists the source proposal file, its SHA-256 from the original generation records, the generating checkpoint SHA-256 where applicable, the attempt count, and the count outside SEARCH for each file. Paths in that CSV identify the historical archive.
- [make_search_draws.py](make_search_draws.py) is the export procedure for an investigator with the original draw files. It accepts `--packet`, `--historical-project`, and `--out`. It matches only against the released SEARCH catalogue. All calculations required for the paper tables can be run with [verify_draws.py](verify_draws.py) from the released files.
