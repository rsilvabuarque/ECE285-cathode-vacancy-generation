# Manuscript

[Manuscript PDF](main.pdf) · [LaTeX source](main.tex) · [Reproduction guide](../../../REPRODUCE.md)

The manuscript describes conditional generation of vacancy patterns in layered LiCoO₂ and reports energy-window yield, sensitivity to the reference potential, and latent-space interventions.

To build the PDF, install a TeX distribution with pdfLaTeX, BibTeX, and the standard NeurIPS packages used in the preamble. From the repository root run

```bash
bash final_project/docs/final_submission_20261212/build.sh
```

To regenerate the figures and tables from the archived benchmark results, install the dependencies in the [reproduction guide](../../../REPRODUCE.md) and run the following from the repository root.

```bash
paper=final_project/docs/final_submission_20261212
python "$paper/make_figures.py"
python "$paper/make_figure1.py"
python "$paper/make_varad_figure.py"
python "$paper/make_beihao_figure.py"
bash "$paper/build.sh"
```
