# Conditional Generation of Lithium-Vacancy Configurations for Cathode Relithiation

**Ricardo Silva Buarque, Beihao Gu, and Varad Kottawar** · ECE 285, Deep Generative Models · UC San Diego, Fall 2026

[Read the eight-page report](final_project/docs/final_submission_20261212/main.pdf) · [Download the submission PDF](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/latest/download/ECE285_final_report.pdf) · [Reproduce the experiments](REPRODUCE.md) · [Download trained generators](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/tag/v1.0.0)

We ask a generator for a pattern of occupied and vacant lithium sites with a specified Li count and energy rank. A successful proposal must represent a new crystal arrangement under periodic symmetry and fall in the requested energy window. Each distinct success counts once per request. Repeats, training masks, and off-target proposals all consume attempts. A second task asks for an energy window and a particular degree of Li ordering across layers.

## What the models learned

At 12 occupied sites out of 24, we compare four samplers with the same 2,048 training masks, nine energy requests and 512 attempts per request. Each column uses the same masks and its own energy reference. The first potential in a column scores energy, the second relaxed the starting structure at fixed cell. Values are mean percentages of all attempts over five paired runs. Table 1 in the paper gives the fit-to-fit spread.

| Sampler | UMA on MACE | UMA on UMA | MACE on MACE |
| --- | ---: | ---: | ---: |
| Uniform fixed-count sampling | 7.80 | 7.77 | 8.21 |
| One-swap mutation of a training mask | 19.91 | 20.57 | 18.80 |
| Radial autoregressive model (AR) | 26.60 | 26.19 | 24.51 |
| Radial conditional variational autoencoder (CVAE) | 27.34 | 26.53 | 25.01 |

The radial generators clearly improved on mutation. Their paired differences from one another were below one percentage point on average. A CVAE equipped with local SOAP descriptors learned a more informative latent representation. Giving its decoder a different validation mask’s latent draw from the same energy window increased reconstruction loss by 8.79 ± 0.46 nats per mask under UMA on MACE. A direction fitted after training could steer average layer ordering, while energy-window yield remained higher for radial AR than for calibrated SOAP. [Fit-level results](final_project/artifacts/final_paper_20261212/results/n24/three_way/per_seed.csv) · [Model interventions](final_project/artifacts/final_paper_20261212/results/n24/three_way/RESULTS.md#latent-interventions)

For the joint energy-and-order task, original SOAP, calibrated SOAP and explicit-order AR yielded **11.80%, 11.81% and 15.77%**, respectively, under UMA on MACE. The final evaluation uses the exact six-plane crystal symmetry when assigning order quartiles. Counting those ties raised all nine method-by-reference means by 2.37–4.06 percentage points. The same saved proposals and the original coordinate-based measurements are available for comparison. [Draw-level audit](final_project/artifacts/final_paper_20261212/draws/README.md) · [Final joint scores](final_project/artifacts/final_paper_20261212/draws/joint_check/joint_summary.csv)

## Try it

With Python 3.11+ and NumPy, this command recalculates paper yields from the saved proposals. It typically takes a few seconds on CPU.

```bash
python final_project/artifacts/final_paper_20261212/draws/verify_draws.py
```

To sample the trained model yourself, follow the [CPU checkpoint example](checkpoints/README.md#run-the-cpu-example). The eight-mask demonstration includes two novel, in-window patterns. Open the [first qualifying crystal and its lookup record](examples/README.md) to inspect one of them.

## What to inspect

| Question | Evidence and entry point |
| --- | --- |
| How are structures encoded, generated and scored? | [Data and featurization](final_project/docs/final_submission_20261212/sections/data.tex) · [Model, loss and baselines](final_project/docs/final_submission_20261212/sections/model_varad.tex) · [Yield definition](final_project/docs/final_submission_20261212/sections/evaluation.tex) |
| Can I verify the tables without training or running an interatomic potential? | [Reproduction commands](REPRODUCE.md) · [Published development surveys and cached reference energies](final_project/artifacts/final_paper_20261212/data/) |
| Can I generate masks with the trained models? | [Checkpoint inventory and inference instructions](checkpoints/README.md) · [Versioned assets](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/tag/v1.0.0) |
| What happened in the ablations? | [Section 6](final_project/docs/final_submission_20261212/sections/ablations_beihao.tex) · [Radial, SOAP, local, layer-first, denoising and prior-calibration results](final_project/artifacts/final_paper_20261212/results/n24/three_way/) · [48-site context, latent and angular comparisons](REPRODUCE.md) |
| Can I rebuild the figures and the paper? | [LaTeX, figures and build instructions](final_project/docs/final_submission_20261212/README.md) |

The 24-site scores evaluate generated masks on the SEARCH development catalogue. The protected TEST partition stayed sealed. The separate 48-site experiments use three Li compositions, unrelaxed geometries and different novelty exclusions. Their absolute yields have a different interpretation. Predictions from these generative models concern vacancy arrangements and surrogate energy labels. Improvements in DFT accuracy, molecular dynamics or battery performance would require separate experiments.

The [original collaboration repository](https://github.com/rsilvabuarque/ECE285-1/tree/project/final-paper-20261208/final_project) records the project history, including [Varad’s methods and main results](https://github.com/rsilvabuarque/ECE285-1/pull/2) and [Beihao’s latent-control study](https://github.com/rsilvabuarque/ECE285-1/pull/3). Ricardo developed the materials motivation, data and representation, evaluation protocol, and discussion. The pretrained UMA and MACE potentials supplied the scalar energy labels. The downloadable fitted models are this project’s vacancy generators.
