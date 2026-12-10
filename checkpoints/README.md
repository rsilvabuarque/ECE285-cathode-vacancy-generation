# Trained vacancy generators

To see the main model work, load its first published fit, request a half-lithiated 24-site structure at the median training energy, and generate eight masks on CPU. The command also checks the eight masks against the corresponding draws saved in the GPU experiment. It takes only the smaller of the two generator archives. [Release v1.0.0](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/tag/v1.0.0)

## Run the CPU example

From the repository root, install the learning package into your Python environment, download the weights, and extract them. The examples use Python 3.11 or 3.12. Sampling uses PyTorch and the packaged parent and energy data. A GPU and a running ML interatomic potential are unnecessary.

```bash
python -m pip install -e 'final_project[learn]'
repo=rsilvabuarque/ECE285-cathode-vacancy-generation
gh release download v1.0.0 -R "$repo" -p lco-generators-n24.zip -D checkpoints
(cd checkpoints && sha256sum --check --ignore-missing SHA256SUMS)
python -m zipfile -e checkpoints/lco-generators-n24.zip checkpoints
python checkpoints/sample.py --verify-example --output median_masks.npy
```

Without the GitHub CLI, download the ZIP from the linked release and save it under `checkpoints/`. Each row in the output array is a 24-site binary Li occupancy mask. The default example has 12 occupied sites in every row. On the released mixed-reference model (seed 2026111601), four of the eight attempts give distinct eligible SEARCH patterns and two hit the median energy window. These eight draws illustrate the scoring rule. The reported benchmark averages nine windows with 512 attempts per window and five fits. The numerical comparison in the paper uses those budgets.

The sampler verifies the trained tensor and configuration digests before loading, and uses restricted PyTorch tensor loading. The first eight masks matched the saved GPU outputs byte-for-byte in the nine N24 checks below. Tiny backend differences near a discrete decision threshold can change an individual proposal across library versions. Use the stored fit-level evidence for the aggregate paper results. [Recorded small CPU examples](cpu_examples.json)

## Pick a model or change the request

The median is window 4 of 9 (numbered 0–8). For half-lithiated `n24`, the exact energy limits change with the reference. `mixed` uses UMA energies on MACE-relaxed endpoints. `uma` and `mace` each score the endpoints they relaxed themselves.

```bash
# Same median request, native UMA score and relaxer, matched AR.
python checkpoints/sample.py --method AR_continuous_percentile --reference uma --verify-example

# Ask the trained SOAP CVAE for the upper quarter of layer order inside the median window.
python checkpoints/sample.py --method SOAP_CVAE --order q75 --calibrated --verify-example

# Explicitly order-conditioned AR on the native MACE reference.
python checkpoints/sample.py --method explicit_ar --reference mace --order q25 --verify-example

# Three-seed masked denoising experiment, mixed reference.
python checkpoints/sample.py --method Denoiser --verify-example

# A different energy target using the default radial CVAE.
python checkpoints/sample.py --window 0 --seed 2026111605 --output first_window.npy
```

For each joint request the code checks the TRAIN-defined energy window and the within-window quartile of layer-order power. The generator receives the original numerical order target used in training and sampling. Scientific scoring uses the final paper’s nominal six equally spaced Li planes, integer first-harmonic numerator, and within-window TRAIN quartiles recomputed on those planes. Tied patterns receive the same classification under every parent symmetry. The denominator includes all generated attempts. The released SOAP calibration files contain the TRAIN-fitted Gaussian moments, ordering direction, and target projections for each reference and fit. Both SOAP sampling variants use the same trained weights. The only data required for these prior draws are the model, its small calibration file when requested, and the scoring data. Original SOAP descriptor caches are optional for posterior reconstruction and encoder analysis.

To try the separate 48-site fixed-parent benchmark, obtain and extract the other archive. This example uses a 1D-latent CVAE from the matched dimension study.

```bash
gh release download v1.0.0 -R "$repo" -p lco-generators-n48.zip -D checkpoints
(cd checkpoints && sha256sum --check --ignore-missing SHA256SUMS)
python -m zipfile -e checkpoints/lco-generators-n48.zip checkpoints
python checkpoints/sample.py --reference uma_static --method d1 --seed 2026111301 \
  --n48-count 24 --n48-bin middle --output n48_masks.npy
```

The N48 example demonstrates the saved generator and exact composition. Its historical score requires its original novelty history and surrogate evaluations. The instructor repository provides measured N48 results for those comparisons. A fresh N48 sample from this CPU example receives no energy label.

## What is in the release

| File | Content |
| --- | --- |
| [lco-generators-n24.zip](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/download/v1.0.0/lco-generators-n24.zip) | **204 terminal fits**, 68 per energy reference. Six radial model/condition combinations, local AR/CVAE and free-nats CVAE, layer-first AR/CVAE, SOAP CVAE and explicit-order AR each have five fits. The masked denoiser has three. Calibration parameters are included for the 15 SOAP fits. |
| [lco-generators-n48.zip](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/download/v1.0.0/lco-generators-n48.zip) | **73 fits**. These cover the historical dense/graph/context comparison (15), the paired radial-shell comparison (20), three angular CVAEs and their respective width-matched radial controls (18), and the AR versus D=1, 2 and 4 latent-dimension comparison (20). |
| Original [mixed](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/download/v1.0.0/soap-posterior-mixed.npz), [UMA](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/download/v1.0.0/soap-posterior-uma.npz) and [MACE](https://github.com/rsilvabuarque/ECE285-cathode-vacancy-generation/releases/download/v1.0.0/soap-posterior-mace.npz) SOAP caches | For posterior inference, each reference has its exact trained encoder feature cache. All 2,176 rows were matched to the published 2,048 TRAIN and 128 VAL records, including masks, identities and roles. Use `model.encoder.bind_soap_cache(path)` with the model’s matching cached input. |
| [Checkpoint manifest](manifest.csv) and [asset checksums](SHA256SUMS) | One row per fit maps the assay, seed, checkpoint policy, optimizer updates, parent SHA-256, original archived path and digest, fit receipt, and distributed tensor/configuration digests. Calibration files also have [per-file checksums](calibration_sha256.json). |

Every `model.pt` holds the complete original learned state dictionary, including the graph buffers, re-exported as CPU tensors. Every tensor was reloaded and compared element-by-element with the original checkpoint. Its adjacent `configuration.json` holds the architecture, request encoding, parent graph and relevant training parameters. N24 source hashes were checked against both fit receipts and the frozen generating-proposal metadata (the joint protocol for explicit-order AR). The selected N48 historical checkpoints use the recorded validation selection at beta 0.1. The N48 dimension sweep uses terminal weights. The archive omits optimizer state and site-specific job metadata. Uniform and one-swap samplers have no learned weights.

The included smoke checks exercise radial, local, layer-first, denoising, original and calibrated SOAP, and explicit-order generation, plus the N48 dimension-study composition check. All 18 N48 angular or width-matched checkpoint variants across three seeds were also loaded strictly and used for a count-checked CPU sample. Larger-scale N24 replay can use `--draws 512` on a compute node or workstation, one energy window at a time. For per-fit evidence, matched statistics and the historical experimental drivers, use the paper repository’s data and reproduction guide.
