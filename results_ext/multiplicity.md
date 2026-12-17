# Multiplicity across the paper family (Holm + BH-FDR)

All values come from the saved repeated runs (10 paired repeats for UCI, 5 folds x 5 repeats for ORL); nothing was re-executed. `core_uci` = PCA-30 vs CV-tuned LDA-9 on UCI, four noise models; `extended_uci_orl` adds the four ORL conditions of PCA-100 vs PCA-100+LDA-39 (exact Wilcoxon on the five per-fold means).

## Eight-line summary

1. Core family: **21** exact Wilcoxon tests (gaussian 6, saltpepper 5, uniform 5, dropout 5), each on 10 paired repeats; clean (level 0) is a single run and cannot be tested.
2. Every UCI test is 10/10 in favour of PCA-30, so every exact p equals the n=10 floor **0.00195** - the family is uniformly maximal-evidence, not mixed.
3. After Holm over all 21: max p_Holm = **0.0410** (0.00195 x 21); all 21/21 stay below 0.05.
4. After BH: max q = **0.00195**; all 21/21 stay below 0.05 (FDR 5%). The conclusion does not depend on the correction, only on family size.
5. Extended family: **25** tests (21 UCI + 4 ORL); ORL p-values are 0.5000, 0.0625, 0.3125, 0.1875, minimum 0.0625.
6. With 5 fold units the exact Wilcoxon floor is 0.0625 > 0.05, so ORL can never be rejected regardless of correction; Holm still keeps all 21 UCI tests (the 21st rank faces the threshold 0.05/5 = 0.01).
7. Size ceiling with n=10: since p_min = 0.00195, Holm can reject only while m <= **25** (0.00195 x 26 > 0.05); the extended family sits exactly on the ceiling, and any further test (MNIST, Yale, more levels) would make even a perfect 10/10 sweep non-significant.
8. Recommendation: pre-register the core family (or only the headline comparison) as primary, keep the rest exploratory under BH, and never include underpowered fold-level ORL tests in a confirmatory family.

## The two key numbers

- **0.0410** - the largest Holm-adjusted p in the core family: the PCA-30 lead survives whole-family FWER correction at 0.05, with the floor p = 0.00195 and m = 21.
- **25** - the maximum family size for which a 10-pair exact Wilcoxon can survive Holm at all; beyond it even 10/10 agreement in every pair gives nothing.

## Notes and limits

- The ORL entries use per-fold means (n=5). As a sensitivity only, the 25 fold x repeat pairs (normal approximation, many ties) give p = 0.00006 for gaussian 0.1 (mean -1.75 pp): more power, but the paired unit is no longer the fold and the approximation is questionable with tied accuracies.
- The Nadeau-Bengio corrected t on the same folds (results_ext/stats_strong.csv) gives ORL p in [0.156, 0.374]; the fold-level exact test and the corrected t agree that no ORL condition is significant at the 0.05 level before correction - only the 25-pair normal approximation finds one, which is why it stays a sensitivity and not a confirmatory result.
- Gaussian 0.4 is not in the saved runs (the sweep stops at 0.3); saltpepper 0.25 is likewise absent, so the core family is exactly the 21 conditions available in both input files.
- Differences are first method minus second in percentage points: positive on UCI favours PCA-30, negative on ORL favours adding LDA.

## Table

| family | dataset | comparison | noise | level | n | diff (pp) | wins | p | p_Holm | q_BH | Holm | BH |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.05 | 10 | +2.13 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.1 | 10 | +2.85 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.15 | 10 | +3.91 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.2 | 10 | +5.19 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.25 | 10 | +6.78 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.3 | 10 | +9.25 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.05 | 10 | +3.68 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.1 | 10 | +5.16 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.15 | 10 | +7.07 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.2 | 10 | +8.43 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.3 | 10 | +8.67 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.1 | 10 | +2.02 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.2 | 10 | +3.16 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.3 | 10 | +4.52 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.4 | 10 | +6.73 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.5 | 10 | +9.74 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.1 | 10 | +4.28 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.2 | 10 | +6.48 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.3 | 10 | +8.26 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.4 | 10 | +9.27 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| core_uci | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.5 | 10 | +9.45 | 10/10 | 0.00195 | 0.04102 | 0.00195 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.05 | 10 | +2.13 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.1 | 10 | +2.85 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.15 | 10 | +3.91 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.2 | 10 | +5.19 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.25 | 10 | +6.78 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | gaussian | 0.3 | 10 | +9.25 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.05 | 10 | +3.68 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.1 | 10 | +5.16 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.15 | 10 | +7.07 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.2 | 10 | +8.43 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | saltpepper | 0.3 | 10 | +8.67 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.1 | 10 | +2.02 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.2 | 10 | +3.16 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.3 | 10 | +4.52 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.4 | 10 | +6.73 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | uniform | 0.5 | 10 | +9.74 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.1 | 10 | +4.28 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.2 | 10 | +6.48 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.3 | 10 | +8.26 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.4 | 10 | +9.27 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | UCI-8x8 | PCA-30 vs LDA-9 (CV-tuned) | dropout | 0.5 | 10 | +9.45 | 10/10 | 0.00195 | 0.04883 | 0.00233 | yes | yes |
| extended_uci_orl | ORL-faces | PCA-100 vs PCA-100+LDA-39 | clean | 0 | 5 | -1.50 | 0/5 | 0.50000 | 0.62500 | 0.50000 | no | no |
| extended_uci_orl | ORL-faces | PCA-100 vs PCA-100+LDA-39 | gaussian | 0.1 | 5 | -1.75 | 0/5 | 0.06250 | 0.25000 | 0.07102 | no | no |
| extended_uci_orl | ORL-faces | PCA-100 vs PCA-100+LDA-39 | gaussian | 0.2 | 5 | -1.40 | 1/5 | 0.31250 | 0.62500 | 0.32552 | no | no |
| extended_uci_orl | ORL-faces | PCA-100 vs PCA-100+LDA-39 | saltpepper | 0.2 | 5 | -1.75 | 1/5 | 0.18750 | 0.56250 | 0.20380 | no | no |
