# Robustness of PCA and LDA to Noise in Image Data

Code and results for the manuscript *Robustness of PCA and LDA to Noise in Image Data: Statistical Validation, Cross-Dataset Evidence and Noise-Aware Shrinkage* by Mahmoud Waleed Khalil (corresponding author, ORCID 0009-0000-2557-0964) and Mohammed Alhanjouri.

The study compares principal component analysis (PCA) and linear discriminant analysis (LDA) as noise-robust subspace projections on seven image datasets (UCI 8x8 digits, MNIST, ORL and Yale faces, USPS, Fashion-MNIST and SVHN), the MNIST-C benchmark and a Poisson-Gaussian sensor model, with paired repeated noise realisations, exact Wilcoxon tests with Holm/BH correction, bootstrap confidence intervals, five-fold cross-validation, a shrinkage study and neural and kernel baselines.

Archived version with DOI: [10.5281/zenodo.25342272](https://doi.org/10.5281/zenodo.25342272) (v1.0.0; concept DOI [10.5281/zenodo.25342271](https://doi.org/10.5281/zenodo.25342271) for all versions).

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | LaTeX sources (IEEEtran), compiled `main.pdf`, and `main_elsevier.pdf` in the Pattern Recognition format |
| `code/` | Every experiment and analysis script |
| `results/` | Raw per-repeat results and summaries of the main UCI protocol |
| `results_ext/` | Raw results and summaries of the extended experiments |
| `data/` | UCI Optical Digits (public data, included for convenience) |
| `DATA_SOURCES.md` | Where each public dataset comes from |

## Data

All datasets are public benchmarks. MNIST, ORL, USPS, Fashion-MNIST, MNIST-C, Yale and SVHN are not redistributed here; `DATA_SOURCES.md` lists their sources and the expected local paths under `data_extra/`.

## Reproducing the results

```bash
python3 -m pip install -r requirements.txt
python3 code/experiment.py          # main UCI protocol (downloads nothing)
python3 code/ext_mnist.py           # MNIST subset experiments
python3 code/ext_orl.py            # ORL faces experiments
python3 code/ext_tuned_lda.py      # cross-validated shrinkage
python3 code/ext_sensor_noise.py   # Poisson-Gaussian sensor model
python3 code/ext_mnist_c.py        # MNIST-C benchmark
python3 code/ext_extra_datasets.py # USPS and Fashion-MNIST
python3 code/ext_stats_strong.py   # bootstrap intervals and corrected CV test
python3 code/ext_baselines_extra.py# kernel PCA, RDA and denoising autoencoder
python3 code/ext_decision_rule.py  # decision rule from the propagation formula
python3 code/make_figures.py       # figures
python3 code/make_extra_tables.py  # tables of the extended experiments
```

Every random draw is seeded. The scripts write to `results/` and `results_ext/`; the LaTeX sources in `paper/` consume the generated tables and figures.

## License

The code is released under the MIT License (`LICENSE`); the manuscript text and figures are released under CC BY 4.0 (`LICENSE-PAPER`).

## Citation

See `CITATION.cff`.
