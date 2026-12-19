# Robustness of PCA and LDA to Noise in Image Data

Code and results for the manuscript *Robustness of PCA and LDA to Noise in Image Data: Statistical Validation, Cross-Dataset Evidence and Noise-Aware Shrinkage* by Mahmoud Waleed Khalil (corresponding author, ORCID 0009-0000-2557-0964) and Mohammed Alhanjouri.

The study compares principal component analysis (PCA) and linear discriminant analysis (LDA) as noise-robust subspace projections on eight image datasets (UCI $8\times8$ digits, MNIST, ORL and Yale faces, USPS, Fashion-MNIST, SVHN scenes and UBIRIS.v2 visible-light iris images), the MNIST-C benchmark and a Poisson–Gaussian sensor model, with structured corruptions (blur, occlusion, low-light Poisson noise) and real codec degradations. The protocol uses paired repeated noise realisations, exact Wilcoxon tests with Holm correction (plus a family-wise/FDR multiplicity analysis), bootstrap confidence intervals, five-fold cross-validation, a shrinkage study, noise-aware training and neural, kernel and discriminant baselines.

Current repository version: **v1.2.0** (see `CITATION.cff`). Archived versions: v1.1.0 (DOI 10.5281/zenodo.25414342), v1.0.0 (DOI 10.5281/zenodo.25342272); the concept DOI [10.5281/zenodo.25342271](https://doi.org/10.5281/zenodo.25342271) always resolves to the latest version.

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | LaTeX sources (IEEEtran), compiled `main.pdf` (18 pages), and `main_elsevier.pdf` (47 pages) in the Pattern Recognition (Elsevier) format |
| `paper/tables/`, `paper/figures/` | Generated LaTeX tables (22 used in the manuscript) and figures (12 used) |
| `code/` | Every experiment, analysis, table and figure script (39 scripts) |
| `results/` | Raw per-repeat results and summaries of the main UCI protocol |
| `results_ext/` | Raw results and summaries of the extended experiments |
| `data/` | UCI Optical Digits (public data, included for convenience) |
| `DATA_SOURCES.md` | Where each public dataset comes from and its expected local path |
| `README_AR.md` | Arabic summary of the project |
| `requirements.txt` | pinned Python dependencies |

## Data

All datasets are public benchmarks. Only the UCI Optical Digits are included here (`data/`). MNIST, ORL/AT&T faces, USPS, Fashion-MNIST, MNIST-C, Yale faces, SVHN and UBIRIS.v2 are not redistributed; `DATA_SOURCES.md` lists their sources and the expected local paths under `data_extra/`.

**UBIRIS.v2 license note.** The UBIRIS.v2 visible-wavelength iris images are distributed by the SOCIA Lab (University of Beira Interior) only under a signed license agreement, requested by e-mail or through the author's application form. They must **not** be redistributed with this repository or in any submission archive; each user must obtain them directly from the data owner and place them under `data_extra/ubiris2/`. Cite Proença et al. (2010) when using them.

## Reproducing the results

Install the pinned dependencies and run from the repository root. The scripts only use the datasets present under `data/` and `data_extra/`; nothing is downloaded automatically.

```bash
python3 -m pip install -r requirements.txt

# --- Core protocol (UCI 8x8 digits) ---
python3 code/experiment.py             # main UCI protocol (uses data/ only)
python3 code/ext_shrinkage.py          # LDA shrinkage sweep
python3 code/ext_cv.py                 # five-fold CV on all 5,620 UCI images
python3 code/ext_revisions.py          # NCM/whitened classifiers, noise-aware training, class-wise, energy
python3 code/ext_noisy_eps.py          # noisy-validation vs clean-validation shrinkage selection

# --- Core extended datasets ---
python3 code/ext_mnist.py              # MNIST balanced subsets
python3 code/ext_mnist_full.py         # control with the full 60,000-image MNIST training set
python3 code/ext_orl.py                # ORL/AT&T faces
python3 code/ext_orl_cv.py             # five-fold CV on ORL faces
python3 code/ext_tuned_lda.py          # CV-selected shrinkage on UCI, MNIST and ORL

# --- Additional datasets and corruptions ---
python3 code/ext_extra_datasets.py     # USPS and Fashion-MNIST
python3 code/ext_yale.py               # Yale Face Database
python3 code/ext_svhn.py               # SVHN street-view digits
python3 code/ext_ubiris.py             # UBIRIS.v2 visible-light iris images
python3 code/ext_mnist_c.py            # MNIST-C benchmark (15 corruptions)
python3 code/ext_structured_noise.py   # blur, occlusion, low-light Poisson, confusion matrices
python3 code/ext_sensor_noise.py       # Poisson-Gaussian camera-sensor model
python3 code/ext_real_degradations.py  # JPEG, resolution, bit-depth, motion blur, gamma

# --- Statistics and analysis ---
python3 code/ext_stats.py              # exact Wilcoxon + Holm on the UCI repeated experiments
python3 code/ext_stats_strong.py       # bootstrap CIs, Cliff's delta, corrected ORL CV test
python3 code/ext_noise_propagation.py  # per-discriminant Fisher-ratio propagation
python3 code/ext_decision_rule.py      # decision rule from the propagation formula
python3 code/ext_decision_link.py      # probit link for the decision rule
python3 code/ext_multiplicity.py       # family-wise and FDR multiplicity analysis

# --- Baselines ---
python3 code/ext_mlp.py                # one-hidden-layer NumPy MLP
python3 code/ext_cnn.py                # PyTorch CNN on UCI and MNIST
python3 code/ext_baselines_extra.py    # Nyström kernel PCA, RDA, denoising autoencoder
python3 code/classifier_check.py       # 1-NN vs NCM vs whitened 1-NN

# --- Tables and figures ---
python3 code/make_tables.py            # UCI tables
python3 code/ext_tables.py             # extended UCI/MNIST/ORL tables
python3 code/make_extra_tables.py      # tables of the additional datasets and analyses
python3 code/make_figures.py           # main UCI figures
python3 code/ext_figures.py            # extended figures (shrinkage, propagation, ORL, MNIST, CV)
python3 code/ext_figures2.py           # revised figures (augmentation, class-wise, energy, NCM)
python3 code/ext_confusion_figure.py   # confusion-matrix figure
python3 code/ext_tuned_figures.py      # noise figures including CV-tuned LDA

# The figure scripts write to figures/ at the repository root; the LaTeX
# sources read paper/figures/. Copy the regenerated figures before building.
mkdir -p paper/figures && cp figures/*.pdf paper/figures/

# --- Audit and manuscript build ---
python3 code/consistency_check.py      # audit LaTeX tables against their CSV sources
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main && cd ..
python3 code/make_elsevier.py
cd paper && pdflatex main_elsevier && bibtex main_elsevier && pdflatex main_elsevier && pdflatex main_elsevier && cd ..
```

Every random draw is seeded, and each experiment shares the same noisy realisations across methods (paired design). The scripts write CSV/JSON/log files to `results/` and `results_ext/`; table and figure scripts consume those files. Some scripts take a long time (the full MNIST control, CNN, UBIRIS.v2); logs are kept next to the results.

## Tables and figures

The manuscript uses 22 tables and 12 figures. The map below links each included table/figure to its generator script and the CSV (or image) it reads. Four tables have no generator script in `code/` and were assembled by hand from the listed CSV (flagged "hand-assembled"); `code/consistency_check.py` audits all tables against these CSVs.

### Tables

| Table file | Generator | Source CSV |
|---|---|---|
| `tab_clean.tex` | `make_tables.py` | `results/clean_accuracy.csv` |
| `tab_gaussian.tex` | `make_tables.py` | `results/noise_accuracy_summary.csv` |
| `tab_saltpepper.tex` | `make_tables.py` | `results/noise_accuracy_summary.csv` |
| `tab_ncm.tex` | `ext_revisions.py` (data); layout hand-assembled | `results_ext/classifier_revision.csv` |
| `tab_cv.tex` | `ext_tables.py` | `results_ext/cv_accuracy_summary.csv` |
| `tab_orl.tex` | `ext_tables.py` | `results_ext/orl_accuracy_summary.csv` |
| `tab_mnist.tex` | `ext_tables.py` | `results_ext/mnist_accuracy_summary.csv` |
| `tab_shrinkage.tex` | `ext_tables.py` | `results_ext/lda_shrinkage_summary.csv` |
| `tab_aug_fixed.tex` | `ext_tables.py` | `results_ext/augmentation_fixed.csv` |
| `tab_mlp.tex` | `ext_tables.py` | `results_ext/mlp_baseline.csv` |
| `tab_stats.tex` | `ext_stats.py` | `results/noise_accuracy.csv` → `results_ext/stats_tests.csv` |
| `tab_sensor.tex` | `make_extra_tables.py` | `results_ext/sensor_noise.csv` |
| `tab_mnistc.tex` | `make_extra_tables.py` | `results_ext/mnist_c.csv` |
| `tab_extra_data.tex` | `make_extra_tables.py` | `results_ext/{usps,fashion,yale,svhn,ubiris}_summary.csv` |
| `tab_stats_strong.tex` | `make_extra_tables.py` | `results_ext/stats_strong.csv` |
| `tab_baselines_extra.tex` | `make_extra_tables.py` | `results_ext/baselines_extra.csv` |
| `tab_real.tex` | `make_extra_tables.py` | `results_ext/real_degradations.csv` |
| `tab_noisy_eps.tex` | `make_extra_tables.py` | `results_ext/noisy_eps.csv` |
| `tab_tuned.tex` | hand-assembled | `results_ext/tuned_lda_summary.csv` (CV-tuned column) |
| `tab_cnn.tex` | hand-assembled | `results_ext/cnn_baseline.csv` |
| `tab_decision.tex` | hand-assembled | `results_ext/decision_rule_stats.csv` |
| `tab_structured.tex` | hand-assembled | `results_ext/structured_corruption_summary.csv` |

`paper/tables/tab_augmentation.tex` also exists (generated by `make_tables.py` from `results/noise_augmented_training.csv`) but is not included in the current manuscript.

### Figures

| Figure file | Generator | Source CSV / input |
|---|---|---|
| `fig_accuracy_gaussian.pdf` | `ext_tuned_figures.py` (final; `make_figures.py` writes a base version) | `results/noise_accuracy_summary.csv`, `results_ext/tuned_lda_summary.csv` |
| `fig_accuracy_saltpepper.pdf` | `ext_tuned_figures.py` (final; `make_figures.py` writes a base version) | `results/noise_accuracy_summary.csv`, `results_ext/tuned_lda_summary.csv` |
| `fig_accuracy_uniform_dropout.pdf` | `ext_tuned_figures.py` (final; `make_figures.py` writes a base version) | `results/noise_accuracy_summary.csv`, `results_ext/tuned_lda_summary.csv` |
| `fig_classwise_fixed.pdf` | `ext_figures2.py` | `results_ext/classwise_lda_mean.csv` |
| `fig_components.pdf` | `make_figures.py` | `results/component_sweep.csv` |
| `fig_confusion.pdf` | `ext_confusion_figure.py` | `results_ext/confusion_PCA_30_g03.csv`, `results_ext/confusion_LDA_9_g03.csv` |
| `fig_energy.pdf` | `ext_figures2.py` | `results_ext/corruption_energy.csv`, `results/noise_accuracy_summary.csv` |
| `fig_mnist.pdf` | `ext_figures.py` | `results_ext/mnist_accuracy_summary.csv` |
| `fig_noise_propagation.pdf` | `ext_figures.py` | `results_ext/noise_propagation.csv` |
| `fig_orl.pdf` | `ext_figures.py` | `results_ext/orl_accuracy_summary.csv` |
| `fig_scree.pdf` | `make_figures.py` | `results/pca_scree.csv`, `results/lda_spectrum.csv` |
| `fig_shrinkage.pdf` | `ext_figures.py` | `results_ext/lda_shrinkage_summary.csv` |

Additional figures generated by the scripts but not included in the manuscript: `fig_samples.pdf`, `fig_reconstruction.pdf`, `fig_augmentation.pdf`, `fig_augmentation_fixed.pdf`, `fig_classwise.pdf`, `fig_cv.pdf`, `fig_accuracy_uniform.pdf`, `fig_accuracy_dropout.pdf`.

## Scripts by category

All 39 scripts in `code/`:

- **Core protocol**: `experiment.py` (UCI protocol), `ext_common.py` (SVD PCA, regularised LDA, loaders, noise models, metrics), `ext_shrinkage.py`, `ext_tuned_lda.py`, `ext_cv.py`, `ext_orl.py`, `ext_orl_cv.py`, `ext_mnist.py`, `ext_mnist_full.py`, `ext_revisions.py`.
- **Additional datasets and corruptions**: `ext_extra_datasets.py` (USPS, Fashion-MNIST), `ext_yale.py`, `ext_svhn.py`, `ext_ubiris.py`, `ext_mnist_c.py`, `ext_structured_noise.py`, `ext_sensor_noise.py`, `ext_real_degradations.py`.
- **Statistics and analysis**: `ext_stats.py`, `ext_stats_strong.py`, `ext_multiplicity.py`, `ext_noise_propagation.py`, `ext_noisy_eps.py`, `ext_decision_rule.py`, `ext_decision_link.py`.
- **Baselines**: `ext_mlp.py` (NumPy MLP), `ext_cnn.py` (PyTorch CNN), `ext_baselines_extra.py` (Nyström kernel PCA, RDA, denoising autoencoder), `classifier_check.py` (1-NN / NCM / whitened 1-NN).
- **Figures and tables**: `make_tables.py`, `ext_tables.py`, `make_extra_tables.py`, `make_figures.py`, `ext_figures.py`, `ext_figures2.py`, `ext_confusion_figure.py`, `ext_tuned_figures.py`.
- **Audit and build**: `consistency_check.py` (numeric audit of LaTeX tables vs CSVs), `make_elsevier.py` (generates the elsarticle variant from `main.tex`).

## Environment

Tested with Python 3.14.10, NumPy 2.5.4, pandas 2.3.3, SciPy 1.18.1, PyTorch 2.15.0, Matplotlib 3.11.2 and Pillow 13.0.0, with TeX Live 2026 (pdfTeX). PCA, LDA, the MLP and the denoising autoencoder are implemented from scratch in NumPy; PyTorch is used only for the CNN baseline (`ext_cnn.py`) and SciPy for statistical tests.

## License

The code is released under the MIT License (`LICENSE`); the manuscript text and figures are released under CC BY 4.0 (`LICENSE-PAPER`). The external datasets keep their own licenses and are not redistributed here (see `DATA_SOURCES.md`), in particular UBIRIS.v2, which may not be redistributed.

## Citation

See `CITATION.cff`.
