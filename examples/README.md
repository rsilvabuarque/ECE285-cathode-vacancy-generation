# A generated Li₁₂Co₂₄O₄₈ crystal

The [POSCAR](POSCAR) is the first qualifying draw in the [eight-sample CPU example](../checkpoints/README.md#run-the-cpu-example). It can be opened in VESTA or ASE. It shows the coordinates produced by the generator’s mask on the pristine parent, with 12 Li sites occupied and 12 vacant. The reported energy belongs to the MACE-relaxed endpoint associated with that mask, scored by UMA.

| Quantity | Value |
| --- | --- |
| Generator and fit | Radial percentile-conditioned CVAE, D = 2, seed 2026111601 |
| Request | Median TRAIN energy rank, window 4 (zero-based), mixed reference |
| Attempt in the example | 3 of 8, in generation order |
| Site-order occupancy mask | `111101110000010011000110` |
| Eligible SEARCH ID | `mask24_08fb39` |
| Canonical vacancy code | 588601 |
| Accepted energy interval | (-5.7386664904, -5.7380114331] eV/atom |
| Cached endpoint energy | -5.7381110715 eV/atom |

Running the default checkpoint example with `--verify-example --output median_masks.npy` regenerates the eight occupancy masks. To reconstruct this crystal, take row 2 of that array (zero-based), keep all Co/O atoms, and retain the entries of `parent.npz:target_indices` whose mask bit is one. The POSCAR groups atoms by species. Four distinct eligible SEARCH orbits appeared in the eight draws, and two qualified for the energy request. This small example illustrates how to audit a successful draw. Table 1 uses every attempt over all nine requests and five fit seeds.
