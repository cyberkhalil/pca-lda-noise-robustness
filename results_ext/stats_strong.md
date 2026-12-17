# Stronger statistics (bootstrap CI, Cliff's delta, corrected t-test)

All figures are on the saved repeated runs; nothing was re-executed. Differences are `first method - second method` in percentage points (pp), so a positive UCI difference favours PCA-30 and a negative ORL difference favours adding LDA.

## Top 5 numbers

1. **UCI, PCA-30 vs CV-tuned LDA-9:** PCA-30 wins at **10/10** noise levels, gaps from **+2.13 pp** (gaussian 0.05) to **+9.25 pp** (gaussian 0.3).
2. **Largest UCI gap** (gaussian 0.3): **+9.25 pp**, 95% CI [+8.81, +9.69], Cliff's delta = 1.00, p_Holm = 0.0195.
3. **Smallest UCI gap** (gaussian 0.05): **+2.13 pp**, 95% CI [+1.99, +2.29], Cliff's delta = 1.00, p_Holm = 0.0195.
4. **Holm across the whole UCI family (10 tests):** every exact Wilcoxon p-value equals the minimum attainable with n=10 (2/2^10 = 0.00195), so all adjusted values are **p_Holm = 0.0195** - the PCA-30 lead survives family-wise correction at alpha = 0.05.
5. **ORL CV, PCA-100 vs PCA-100+LDA-39 (Nadeau-Bengio):** the strongest condition is gaussian 0.1 with **-1.75 pp** (LDA gains 1.75 pp), t = -1.74, p = 0.156, p_Holm = 0.624 - **no condition is significant**, the ORL advantage of LDA is not established.

## Notes and limits

- **UCI:** PCA-30 repeats come from `results/noise_accuracy.csv`, the CV-tuned LDA-9 repeats from `results_ext/tuned_lda.csv`; pairs are joined on (noise, level, repeat), 10 repeats each. Bootstrap: 10,000 paired resamples, fixed seeds. Cliff's delta uses all 10x10 cross pairs.
- **Gaussian 0.4 not available:** the saved runs stop at gaussian 0.3, so the requested 0.05-0.4 range could only be covered up to 0.3; saltpepper 0.05-0.2 is complete.
- **MNIST not tested:** `tuned_lda.csv` contains no PCA-100 repeats (only LDA-9 and PCA-100+LDA-9), and the summary file gives no per-repeat values, so the paired test against PCA-100 cannot be computed from the provided inputs.
- **ORL:** `orl_cv.csv` has 5 folds x 5 repeats for gaussian 0.1, gaussian 0.2 and saltpepper 0.2, but only 1 repeat per fold for clean (r = 1 in its formula) and no saltpepper 0.1. d is the per-fold mean difference; df = 4; the CI is a cluster bootstrap over the 5 folds.
- Holm is applied within each dataset family (10 UCI tests; 4 ORL tests).

## Table

| dataset | comparison | noise | level | diff (pp) | 95% CI | Cliff's d | p | p_Holm |
|---|---|---|---|---|---|---|---|---|
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.05 | +2.13 | [+1.99, +2.29] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.1 | +2.85 | [+2.54, +3.13] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.15 | +3.91 | [+3.68, +4.13] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.2 | +5.19 | [+4.96, +5.44] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.25 | +6.78 | [+6.44, +7.17] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.3 | +9.25 | [+8.81, +9.69] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.05 | +3.68 | [+3.13, +4.30] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.1 | +5.16 | [+4.69, +5.58] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.15 | +7.07 | [+6.57, +7.57] | +1.00 | 0.0020 | 0.0195 |
| UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.2 | +8.43 | [+7.93, +8.93] | +1.00 | 0.0020 | 0.0195 |
| ORL-faces | PCA-100 vs PCA-100+LDA-39 | clean | 0 | -1.50 | [-3.50, +0.00] | -0.36 | 0.3739 | 0.6415 |
| ORL-faces | PCA-100 vs PCA-100+LDA-39 | gaussian | 0.1 | -1.75 | [-3.25, -0.40] | -0.44 | 0.1560 | 0.6238 |
| ORL-faces | PCA-100 vs PCA-100+LDA-39 | gaussian | 0.2 | -1.40 | [-3.05, +0.05] | -0.36 | 0.2581 | 0.6415 |
| ORL-faces | PCA-100 vs PCA-100+LDA-39 | saltpepper | 0.2 | -1.75 | [-3.25, +0.10] | -0.44 | 0.2138 | 0.6415 |
