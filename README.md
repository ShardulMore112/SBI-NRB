# Fast SBI/NRB Short-Paper Kit

A clean replacement for the notebooks: train a small CNN and small Vision Transformer on balanced CIFAR-10, calculate top-versus-bottom SBI/NRB, run alpha ablations, and write a four-page short paper.

## Why this project

It uses CIFAR-10 instead of Malimg: fixed official test set, balanced classes, fast 32x32 training, and no malware handling. It keeps the useful notebook logic: mean-fill masking in normalized space, per-sample NRB, bootstrap intervals, significance testing, effect sizes, and paired model comparison.

## Run it

Use your existing CUDA-enabled virtual environment, then from this project folder run:

```powershell
pip install -e .
nrb-paper --config configs/cifar10_quick.yaml
```

The first run downloads CIFAR-10. On an RTX 3050, the small models are intentionally much faster than ViT-B/16. Results appear in `outputs/cifar10_quick/`.

## Deliverables

- `results_table.csv`: accuracy, mean NRB, standard deviation, bootstrap CI, t-test, and Cohen's d.
- `comparison_stats.json`: paired CNN-versus-TinyViT test and permutation result.
- `alpha_ablation.png`: paper figure.
- `baseline_corrected_results.csv` and `baseline_corrected_nrb.png`: trained NRB minus the architecture-matched untrained-model NRB.
- `paper/short_paper_template.md`: four-page writing skeleton.

To add the random CNN/TinyViT controls and corrected figures without retraining, run:

```powershell
nrb-paper --config configs/cifar10_quick.yaml --analyze-only
```

## Two-day plan

Day 1: run the baseline, inspect the result table/figure, then rerun with `epochs: 20` if validation accuracy is still rising.

Day 2: write the paper from the template, include only observed results, and state the limitations plainly.
