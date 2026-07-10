# Calibrated & Fair Face-Attribute Classification

A from-scratch machine learning pipeline that predicts facial attributes from images and rigorously audits *how trustworthy* its predicted probabilities are — both overall and across demographic subgroups — before applying and comparing multiple calibration and multicalibration techniques to fix them.

High test accuracy is easy to report and easy to misread. This project asks the harder question: when the model says "70% confident," is it actually right 70% of the time — for every demographic group, not just on average?

## Overview

The pipeline has four stages:

1. **Feature extraction & classification** — 20,000 face images are embedded with a pre-trained Vision Transformer (`ViT-B/16`), then classified with a Gaussian Naive Bayes model implemented from first principles (no `sklearn.naive_bayes`) using log-space arithmetic for numerical stability.
2. **Population calibration analysis** — Expected Calibration Error (ECE) and Mean Squared Error (MSE) are computed and visualised via reliability diagrams to check whether predicted probabilities match empirical outcome frequencies.
3. **Subgroup / fairness calibration analysis** — the same metrics are recomputed across eight demographic subgroups (defined by sex, age, hair colour, and headwear) to test whether a model that looks well-calibrated on average is quietly failing specific groups — a common and easily-missed fairness failure mode.
4. **Calibration correction** — four correction strategies are implemented and benchmarked against each other: linear recalibration (solved via the normal equations, not a library call), Platt scaling, isotonic regression, and a custom **iterative multicalibration** algorithm that explicitly targets the worst-performing subgroup each round until all groups meet a calibration threshold.

## Key Results

| Method | ECE | Improvement vs. baseline |
|---|---|---|
| Uncalibrated (Naive Bayes) | 0.283 | — |
| Isotonic Regression | 0.028 | 90.2% |
| Platt Scaling | 0.017 | 94.0% |
| Linear Recalibration | 0.017 | 94.1% |

- The base classifier reaches **70.2% test accuracy**, but its confidence scores are extremely overconfident (mean predicted confidence of 98.4%), which linear recalibration alone corrects almost entirely.
- Global calibration improves *every* subgroup, but not equally — worst-case subgroup ECE after global correction still varies by up to 2x between groups.
- Iterative multicalibration closes that gap directly, bringing all eight subgroups under a 0.03 ECE threshold, illustrating why population-level metrics alone are insufficient for fairness auditing.

## Techniques Implemented From Scratch

- Gaussian Naive Bayes classifier (log-likelihood computation, variance smoothing)
- Expected Calibration Error / MSE calibration metrics and reliability diagram plotting
- Linear recalibration via normal equations (no `sklearn.linear_model`)
- Iterative multicalibration algorithm for subgroup fairness

## Stack

Python · PyTorch / TorchVision (ViT-B/16) · NumPy · Pandas · scikit-learn (Platt/isotonic baselines only) · Matplotlib

## Project Structure

```
project.ipynb   # Full pipeline: feature extraction, GNB, calibration, fairness analysis
```

## Running It

1. Download the [CelebA dataset](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) (`img_align_celeba/` images + `list_attr_celeba.txt`) and place them where `project.ipynb` expects.
2. Install dependencies:
   ```
   pip install torch torchvision numpy pandas scikit-learn matplotlib pillow
   ```
3. Run `project.ipynb` top to bottom. ViT embeddings are cached to disk after the first run so subsequent runs skip re-extraction.

## Notes

Trained and evaluated on a 20,000-image subset of CelebA (70/15/15 train/calibration/test split) predicting the "Smiling" attribute, with subgroup fairness analysis across `Male`, `Young`, `Blond_Hair`, and `Wearing_Hat` attributes.
