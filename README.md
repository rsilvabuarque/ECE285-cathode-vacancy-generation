# Conditional Generation of Lithium-Vacancy Configurations for Cathode Relithiation

**Ricardo Silva Buarque, Beihao Gu, and Varad Kottawar** · University of California San Diego

[Manuscript PDF](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/download/v1.0.3/manuscript.pdf) · [Reproducibility archive](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/tag/v1.0.3) · [Reproduction guide](REPRODUCE.md) · [Trained generators](checkpoints/README.md)

We ask a generator for a pattern of occupied and vacant lithium sites with a specified Li count and energy rank. A successful proposal must represent a new crystal arrangement under periodic symmetry and fall in the requested energy window. Each distinct success counts once per request. Repeats, training masks, and off-target proposals all consume attempts. A second task asks for an energy window and a particular degree of Li ordering across layers.

## Results

At 12 occupied sites out of 24, we compare four samplers with the same 2,048 training masks, nine energy requests and 512 attempts per request. Each column uses the same masks and its own energy reference. The first potential in a column scores energy, the second relaxed the starting structure at fixed cell. Values are mean percentages of all attempts over five paired runs. Table 1 in the paper gives the fit-to-fit spread.

| Sampler | UMA on MACE | UMA on UMA | MACE on MACE |
| --- | ---: | ---: | ---: |
| Uniform fixed-count sampling | 7.80 | 7.77 | 8.21 |
| One-swap mutation of a training mask | 19.91 | 20.57 | 18.80 |
| Radial autoregressive model (AR) | 26.60 | 26.19 | 24.51 |
| Radial conditional variational autoencoder (CVAE) | 27.34 | 26.53 | 25.01 |

Across all three energy references, the radial generators improved yield over mutation. The mean paired difference between radial CVAE and AR was below one percentage point. A CVAE equipped with local SOAP descriptors learned a more informative latent representation. Giving its decoder a different validation mask’s latent draw from the same energy window increased reconstruction loss by 8.79 ± 0.46 nats per mask under UMA on MACE. A direction fitted after training could steer average layer ordering, while energy-window yield remained higher for radial AR than for calibrated SOAP. [Fit-level results](final_project/artifacts/final_paper_20261212/results/n24/three_way/per_seed.csv) · [Model interventions](final_project/artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md#latent-interventions)

For the joint energy-and-order task, original SOAP, calibrated SOAP and explicit-order AR yielded **11.80%, 11.81% and 15.77%**, respectively, under UMA on MACE. The final evaluation uses the exact six-plane crystal symmetry when assigning order quartiles. Counting those ties raised all nine method-by-reference means by 2.37–4.06 percentage points. The same saved proposals and the original coordinate-based measurements are available for comparison. [Draw-level audit](final_project/artifacts/final_paper_20261212/draws/README.md) · [Final joint scores](final_project/artifacts/final_paper_20261212/draws/joint_check/joint_summary.csv)

## Reproduction

Recalculate energy-only and joint yields from the saved proposals with Python 3.11+ and NumPy.

```bash
python final_project/artifacts/final_paper_20261212/draws/verify_draws.py
```

The [CPU sampling example](checkpoints/README.md#run-the-cpu-example) verifies eight masks drawn from a trained generator, including two novel patterns in the requested energy window. Coordinates and the corresponding endpoint energy are provided for the [first qualifying pattern](examples/README.md).

## Code and data

| Resource | Contents |
| --- | --- |
| [Manuscript source](final_project/docs/final_submission_20261212/) | LaTeX, build commands, and scripts for the figures and tables |
| [Model implementation](final_project/src/cathode_cvae/learning/) | Training objectives, encoders, decoders, sampling and conditioning |
| [Benchmark data](final_project/artifacts/final_paper_20261212/) | Development data, cached reference energies, per-fit measurements and draw-level verification |
| [Trained generators](checkpoints/README.md) | Checkpoints, SOAP feature caches, sample configurations and manifest |
| [Reproduction guide](REPRODUCE.md) | CPU replay, retraining commands and a map of the ablation experiments |

The 24-site scores evaluate generated masks on the SEARCH development catalogue. The protected TEST partition stayed sealed. The separate 48-site experiments use three Li compositions, unrelaxed geometries and different novelty exclusions. Their absolute yields have a different interpretation. Predictions from these generative models concern vacancy arrangements and surrogate energy labels. Improvements in DFT accuracy, molecular dynamics or battery performance would require separate experiments.
