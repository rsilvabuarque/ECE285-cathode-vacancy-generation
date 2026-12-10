# Reproducing the Li-vacancy generation experiments

The primary experiment asks how often a generator proposes a **distinct new orbit in the requested energy window**, per raw attempt. At 12 of 24 sites occupied, each of the three endpoint energy references uses the same 2,048 training masks and its own energy quantiles. The 48-site evidence uses three compositions, broader energy classes, and a different frozen history of known masks. Compare models within each experiment.

## A CPU check with the public inputs

From the repository root, use a Bash shell and Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e './final_project[figures]'
run_dir=$(mktemp -d)
scripts=final_project/scripts/final_paper_20261212
data=final_project/artifacts/final_paper_20261212
python "$data/verify_artifacts.py"
python "$scripts/stage_source.py"
python "$scripts/replay_report.py" --plots --output "$run_dir/replay"
python "$scripts/score_masks.py" --baseline one-swap --reference mixed --window 4
python "$scripts/score_masks.py" --baseline uniform --reference mixed --window 4
```

The first two checks verify SHA-256 digests for the 87-file historical evidence packet, its split and parent bindings, and the archived implementation. The report replay rebuilds five historical tables from 2,070 stored seed-level measurements including the original order readout. **The final joint-order table uses the symmetry-exact rescoring of the same draws.** Its evidence and replay are in the [draw-level audit](final_project/artifacts/final_paper_20261212/draws/). The historical records retain the rounded-coordinate scoring used during the experiment.

The last two commands actually generate and score fresh baseline masks with the original site ordering and RNG streams. At the mixed-reference median and seed 2026111601, one-swap yields **85 distinct in-window hits / 512 attempts**; uniform gives **34 / 512**. These are single-request checks, so their percentages differ from the paper’s averages over all nine requests and five seeds. Change `--window` (0 through 8), `--reference` (`mixed`, `uma`, `mace`), or `--seed` to inspect another case.

For each raw attempt, the scorer checks for a binary mask and exactly 12 occupied sites. It canonicalizes the vacancy mask with the 288 parent permutations. Only nontraining orbits in the released SEARCH cache can earn credit. Each unique hit counts once within the request and all raw attempts enter the denominator. Energy windows are open on the left and closed on the right, with unbounded tails. For a joint request, append `--order q25` or `--order q75`. The scorer computes layer power on the six nominal layers and fits the requested order quartile to TRAIN within that energy window. The integer Fourier-power numerator gives every symmetry copy exactly the same value at an inclusive cutoff. [Scorer](final_project/scripts/final_paper_20261212/score_masks.py) · [Known-answer and symmetry tests](final_project/tests/test_release_yield.py)

## Train and sample

Install the learning dependencies in the same environment. Choose a PyTorch build compatible with the workstation or GPU allocation. Cached endpoint energies are sufficient for the generator.

```bash
python -m pip install -e './final_project[learn,test]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q final_project/tests
```

The [training and sampling recipe](final_project/scripts/final_paper_20261212/README.md#train-a-radial-occupancy-model-from-the-published-survey) gives exact arguments for a 4,000-update, width-64 radial CVAE and its AR control. It uses the published occupancy vectors, parent, reference-specific condition lineage, and TRAIN/VAL split. A real fit or large sampling run belongs on a compute node or GPU workstation. The release includes the installed model modules that were executed for the N24 study. Each of these modules is byte-verified against the execution manifest. For SOAP fitting, add `python -m pip install -e './final_project[soap]'` to the learning installation and follow the cache-building command in the recipe. A single fit has one seed. Matching the manuscript means using the five specified fit/proposal seed pairs (three for the masked denoiser).

To score the **raw** `sample.npz` from the recipe, run this command from the repository root with the path printed by the sampling command. The example request is for the median, window index 4, with native UMA labels. Select the reference and request actually used for your samples.

```bash
python final_project/scripts/final_paper_20261212/score_masks.py \
  --samples "$ece285_work/sample.npz" --reference uma --window 4
```

Use the raw attempt file so repetition and misses remain in the denominator. A fresh fit, seed or inference device can change the proposals. The [draw-level audit](final_project/artifacts/final_paper_20261212/draws/) verifies the paper’s actual counts. See [the repository overview](README.md) for trained checkpoints and inference instructions.

## Where to inspect each experiment

| Paper comparison | Implementation and evidence |
| --- | --- |
| 24-site radial CVAE, AR, conditioning resolution and baseline ladder | [Model and sampler code](final_project/src/cathode_cvae/learning/), [requests, masks and scores for each energy reference](final_project/artifacts/final_paper_20261212/data/), [per-fit and per-request historical readouts](final_project/artifacts/final_paper_20261212/results/n24/), [fixed-proposal replay and matched retraining](final_project/artifacts/final_paper_20261212/results/n24/three_way/) |
| Posterior swap, zero-latent and low-to-high latent intervention | [Swap and interventions](final_project/scripts/final_paper_20261212/archive/source_project/scripts/local_latent_20261124/), [per-fit measurements](final_project/artifacts/final_paper_20261212/results/n24/three_way/per_seed.csv) |
| SOAP encoder, layer order and window-specific prior | [Encoder](final_project/src/cathode_cvae/learning/soap_graph_encoder.py), [original joint sampler](final_project/scripts/final_paper_20261212/archive/source_project/scripts/soap_training_20261125/joint_order.py), [calibrated comparison](final_project/scripts/final_paper_20261212/archive/scripts/calibrated_joint.py), [final rescoring](final_project/artifacts/final_paper_20261212/draws/) |
| Local decoder, free nats, layer-first models and discrete denoiser | [Local decoder driver](final_project/scripts/final_paper_20261212/archive/scripts/native_local.py), [layer-first model](final_project/src/cathode_cvae/learning/coarse_layer_model.py), [masked denoiser](final_project/scripts/final_paper_20261212/archive/source_project/denoising_scripts/denoiser.py), [matched readouts](final_project/artifacts/final_paper_20261212/results/n24/archive/) |
| 48-site historical context, dense versus graph validation KL and three-shell ablation | [TRAIN/VAL survey and parent](final_project/artifacts/n48_training/), [original fit design](final_project/scripts/conditioning_20261107/make_fit_tasks.py), [three-seed final yields](final_project/artifacts/conditioning_20261107/evaluation/final_matched/), [validation trajectories](final_project/reports/conditioning_20261107/spatial_confirmed_diagnostics/fit_history.csv), [separate five-fit shell comparison](final_project/artifacts/final_paper_20261212/results/n48/frozen_final/) |
| 48-site decoder angular features and latent dimension | [Angular features](final_project/src/cathode_cvae/angular_context.py), [matched controls](final_project/artifacts/angular_20261110/development_aggregated/), [dimension study](final_project/artifacts/final_paper_20261212/results/n48/development/) |

The upstream 24-site calculation enumerated mask orbits on a fixed O3 parent. At fixed cell, the original protocol used ASE FIRE relaxation with a final force target of 0.002 eV/Å, a step limit of 2,000 and a maximum ionic step of 0.15 Å. These are the declared settings for the reference campaign. The three scoring columns correspond to the energy model and endpoint geometry together. The public development tables contain scalar results keyed by starting vacancy orbit. [Enumeration and endpoint kernels](final_project/scripts/enumerable_20261114/reference/) · [Reference protocol](final_project/artifacts/reference_protocols/PRIMARY_PROTOCOL.json) · [Parent symmetry receipt](final_project/artifacts/reference_protocols/parent.npz.json)

The historical HPC drivers preserve the original paths, GPU checks and execution roles. They document exactly how the study ran. Use the portable fitting recipe, public-cache scorer and numerical replays for a fresh clone. Exact reruns of the original 48-site held-out campaign additionally need its protected history and teacher calculations. The repository supplies the fit-level measurements used in the paper and the released TRAIN/VAL masks. Reported endpoint energies are surrogate labels (eV/cell in the SEARCH table; eV/atom in training). They describe the model and relaxation protocol specified in each column.
