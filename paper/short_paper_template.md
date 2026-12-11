# Title: Regional Sensitivity Bias in CNN and Tiny Vision Transformer Models on CIFAR-10

## Abstract

We quantify whether image classifiers depend more on upper or lower image regions using the Sensitivity Bias Index (SBI) and Normalized Regional Bias (NRB). We compare a compact CNN and Tiny Vision Transformer on CIFAR-10 using matched masking, a random-model control, and mask-ratio ablations. [Insert principal result from `results_table.csv`.]

## 1. Introduction

Regional masking tests whether a model's confidence is differentially sensitive to spatial image regions. We provide a small, fully reproducible evaluation on CIFAR-10, a balanced benchmark with a fixed held-out test set.

## 2. Method

For each test image, let c be the original predicted class confidence. We mask the top or bottom alpha fraction of rows with the normalized dataset mean, obtaining SBI_R = |p_c(x) - p_c(x^R)|. Per-image NRB is (SBI_top - SBI_bottom)/(SBI_top + SBI_bottom + epsilon). Positive values indicate top-region sensitivity.

## 3. Experiments and Results

Describe the fixed stratified validation split, model sizes, epochs, seed, and selected checkpoints. Insert `alpha_ablation.png` and report mean NRB, 95% bootstrap CI, one-sample t-test, Cohen's d, and paired permutation comparison from the outputs.

## 4. Limitations and Conclusion

CIFAR-10 is a small natural-image benchmark; results do not establish causal feature importance or generalize automatically to other domains. State whether the observed regional sensitivity was consistent across architectures and mask ratios.
