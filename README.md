# Regional Sensitivity Bias: A Fast SBI/NRB Research Kit

A reproducible, laptop-friendly implementation of **Sensitivity Bias Index (SBI)** and **Normalized Regional Bias (NRB)** for image classifiers. The project evaluates whether a model's confidence is more sensitive to masking the upper (header) or lower (footer) region of an image.

It is designed for a compact empirical study on **CIFAR-10**: a small CNN and a Tiny Vision Transformer are trained on the same split, evaluated with identical masks, compared across mask sizes, and checked against architecture-matched untrained controls.

> **Manuscript:** [open the shared manuscript](https://drive.google.com/file/d/1WuSOrA2w83-TtzIcP5GT1gGrzTmozwz8/view?usp=sharing)

## Research question

When a classifier recognizes an image, does hiding the top of the image change its confidence more than hiding the bottom? Does that effect differ between a CNN and a Transformer, and does it remain after accounting for the spatial behavior of an untrained model?

## Formulation

For an input image `x`, a classifier produces logits `z(x)` and softmax probabilities `p(x)`. Let `c = argmax_k p_k(x)` be the original predicted class. For a region `R`, let `x^(R)` denote the image after masking that region.

The **Sensitivity Bias Index** for region `R` is the absolute change in confidence for the original predicted class:

```text
SBI_R(x) = | p_c(x) - p_c(x^(R)) |
```

For top/header and bottom/footer regions, the per-image **Normalized Regional Bias** is:

```text
NRB(x) = (SBI_top(x) - SBI_bottom(x)) /
         (SBI_top(x) + SBI_bottom(x) + epsilon)
```

- `NRB > 0`: confidence is more sensitive to the top region.
- `NRB < 0`: confidence is more sensitive to the bottom region.
- `NRB ≈ 0`: no directional difference under this masking intervention.

The implementation follows the supplied formulation's predicted-class confidence, regional masking, SBI, per-sample NRB, dataset mean, and variability definitions. The experiment additionally uses normalized-mean masking, uncertainty intervals, architecture-matched random controls, and baseline correction.

## Why random controls are required

Masking can create a directional effect even for an untrained network. Therefore, a raw NRB value alone should not be interpreted as learned spatial preference.

For each architecture and mask ratio, this repository evaluates an untrained model of the same architecture and reports:

```text
Corrected NRB = NRB_trained - NRB_random
```

This answers a stricter question: **what regional sensitivity remains after subtracting the architecture's untrained masking baseline?**

## Experimental design

| Component | Choice |
| --- | --- |
| Dataset | CIFAR-10, using its official train/test partition |
| Validation data | Fixed class-balanced validation subset from the training partition |
| Models | Small CNN and TinyViT (a compact Vision Transformer) |
| Mask ratios | `alpha = 0.10`, `0.15`, `0.20` |
| Fill method | Dataset mean in normalized tensor space |
| Primary measures | Mean NRB, standard deviation, 95% bootstrap CI, t-test, Cohen's d |
| Controls | Untrained CNN and untrained TinyViT at every mask ratio |
| Comparison | Paired CNN-vs-TinyViT NRB analysis on the same test images |

The lightweight models intentionally avoid a large ViT-B/16, making the workflow suitable for a laptop GPU with limited memory.

## Quick start

This repository needs Python 3.10+ and a CUDA-enabled PyTorch environment for the quickest run.

```powershell
git clone <your-repository-url>
cd nrb-short-paper-kit
pip install -e .

# Downloads CIFAR-10, trains both models, runs all raw and corrected analyses.
nrb-paper --config configs/cifar10_quick.yaml
```

The first run downloads CIFAR-10 automatically. No manual dataset upload is required.

### Recreate analysis without training again

After trained checkpoints exist, regenerate raw scores, random controls, corrected tables, and figures without retraining:

```powershell
nrb-paper --config configs/cifar10_quick.yaml --analyze-only
```

## Outputs

All generated artifacts are stored in `outputs/cifar10_quick/`.

| File | Purpose |
| --- | --- |
| `results_table.csv` | Raw NRB, accuracy, bootstrap CI, t-test, and effect size for trained and random models |
| `baseline_corrected_results.csv` | Main corrected result table: trained NRB minus matched random-model NRB |
| `alpha_ablation.png` | Raw trained and random NRB across mask ratios |
| `baseline_corrected_nrb.png` | Baseline-corrected NRB figure with 95% bootstrap error bars |
| `comparison_stats.json` | Paired CNN-vs-TinyViT comparison on the primary mask ratio |
| `*_scores.csv` | Per-image SBI and NRB values for audit and follow-up analysis |

## Current single-seed result snapshot

The included workflow produced the following baseline-corrected mean NRB values on the CIFAR-10 test set. These are **single-seed exploratory results**, not state-of-the-art claims.

| Model | alpha = 0.10 | alpha = 0.15 | alpha = 0.20 |
| --- | ---: | ---: | ---: |
| CNN | -0.007 | +0.010 | +0.025 |
| TinyViT | +0.023 | -0.093 | -0.211 |

In this run, the CNN was close to the random baseline at all mask sizes. TinyViT showed increasingly bottom-region-sensitive behavior as the masked fraction increased. The corrected result, rather than the raw NRB alone, is the central finding to investigate further.

## Repository layout

```text
configs/                 Reproducible experiment settings
src/nrb_paper/           Data loading, models, SBI/NRB metrics, and runner
tests/                   Small model and metric checks
paper/                   Four-page short-paper template
outputs/                 Generated checkpoints, tables, scores, and figures
```

## Reproducibility notes

- The configuration fixes the data split seed and all reported mask ratios.
- Test images are processed in the same deterministic order for paired analyses.
- The random control is architecture-matched, but a stronger follow-up should average over multiple random initializations and training seeds.
- Do not treat masking sensitivity as proof of causal feature importance.
- Report the raw and corrected NRB values together, along with confidence intervals and effect sizes.

## Short-paper scope

This is an empirical methods study, not a state-of-the-art classification benchmark. A defensible conclusion is that regional masking behavior can be architecture-dependent and that random-model baselines materially affect interpretation. The current four-page writing scaffold is available at `paper/short_paper_template.md`.

## Suggested next steps

1. Repeat the complete experiment with two additional seeds.
2. Add a second balanced image dataset.
3. Report class-conditional NRB to determine whether effects vary by image class.
4. Compare the baseline-corrected result across fill strategies.

## License and use

This code is intended for research and educational use. Ensure that you comply with CIFAR-10's dataset terms and cite any external datasets or models used in extensions of this work.
