# Final report

[Paper (PDF)](main.pdf) · [LaTeX source](main.tex) · [Experiment and checkpoint guide](../../../README.md)

The manuscript has eight body pages, including four figures and two tables, followed by one page of references. Ricardo Silva Buarque contributed the materials background, training data, representations, evaluation and discussion. Varad Kottawar contributed the model, baselines, conditional generation results and radial latent diagnostics. Beihao Gu contributed the ablations, latent interventions and joint energy-and-order comparisons.

To build the PDF, install a TeX distribution with pdfLaTeX, BibTeX, and the standard NeurIPS packages used in the preamble. From the repository root run

```bash
bash final_project/docs/final_submission_20261212/build.sh
```

Figures and tables are checked in. To regenerate them, install the Python dependencies listed in the [reproduction guide](../../../REPRODUCE.md) and run the following from the root. The first script draws the workflow and the paired latent interventions and writes the two tables. The second draws the 48-site KL trajectories from the saved validation histories. The third uses the archived five-fit statistics to draw the comparison of latent use and energy yield.

```bash
paper=final_project/docs/final_submission_20261212
python "$paper/make_figures.py"
python "$paper/make_varad_figure.py"
python "$paper/make_beihao_figure.py"
bash "$paper/build.sh"
```
