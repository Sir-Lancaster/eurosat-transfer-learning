# How Much Labeled Data Does a Satellite Classifier Need?

**Transfer learning vs. training from scratch on EuroSAT**

Kayden Lancaster · CS 5640/6640 Artificial Neural Networks · Utah State University · Fall 2026

This repository contains the code and results for a controlled study of how much ImageNet pretraining helps satellite land-use classification as labeled data becomes scarce. Two ImageNet-1k-pretrained models (ResNet-18 and DeiT-Tiny) are compared against a small CNN trained from scratch on the EuroSAT RGB dataset, at five label budgets (5%, 10%, 25%, 50%, and 100% of the training pool), with three random seeds each, for 45 training runs in total.

## Repository contents

| Path | Description |
|---|---|
| `notebooks/eurosat_training.ipynb` | Data loading, fixed test split, label-budget sampler, transforms, models, training loop with early stopping, and the resumable run loop |
| `notebooks/eurosat_analysis.ipynb` | Builds the results table and figures from `results.csv` |
| `results/results.csv` | One row per training run (45 rows): model, budget, seed, test accuracy, macro-F1, train accuracy, train–test gap, best validation accuracy, epochs, and training time |
| `figures/` | Figures used in the paper (PDF) |
| `requirements.txt` | Python package versions used |

## Requirements

- **Recommended:** Google Colab with a T4 GPU runtime, and a Google Drive account (used to store the data split, normalization statistics, and results so that runs persist across sessions).
- **Locally:** Python 3 with the packages in `requirements.txt` and a CUDA-capable GPU. The Colab-specific cells (Drive mount and `/content` paths) need to be pointed at local folders.

Main libraries: PyTorch, torchvision, timm, scikit-learn, pandas, NumPy, and matplotlib.

## Running the experiments

1. Open `notebooks/eurosat_training.ipynb` in Google Colab.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Check the configuration lists in the last cell:
   ```python
   models = ["scratch", "resnet", "deit"]
   fractions = [0.05, 0.1, 0.25, 0.5, 1.0]
   seeds = [0, 1, 2]
   ```
4. Choose **Runtime → Run all**, and allow the notebook to access Google Drive when prompted.

On the first run, the notebook downloads EuroSAT (about 90 MB) to `MyDrive/EuroSAT/Dataset/`, creates the fixed stratified 80/20 train/test split (seed 42), and computes the EuroSAT normalization statistics from the training pool. These are saved to Drive and reused afterward. Each session copies the dataset to Colab's local disk for faster training.

**Results and resuming.** Each finished run is appended immediately to `MyDrive/EuroSAT/results/results.csv`. The run loop skips any (model, budget, seed) combination already in that file, so if Colab disconnects, re-run all cells and training continues where it stopped.

**Runtime.** All 45 runs took about 10 GPU hours on a Colab T4 (scratch CNN about 1.6 h, ResNet-18 about 3.3 h, DeiT-Tiny about 5.1 h). The 100% runs are the longest, at roughly 20–60 minutes each. Free Colab sessions may disconnect during long batches; the resume logic handles this.

Small run-to-run differences (under about 1 point) are expected even with fixed seeds, because some GPU operations are not deterministic.

## Reproducing the table and figures

1. Open `notebooks/eurosat_analysis.ipynb` in Colab (no GPU needed).
2. Upload `results/results.csv` through the file sidebar.
3. Choose **Runtime → Run all**. The figures are saved as PDFs.

## Training setup

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rate | 1e-3 (scratch CNN), 1e-4 (pretrained models) |
| Batch size | 64 |
| Epochs | Up to 100, early stopping with patience 15 on validation accuracy |
| Validation | 10% of each label budget |
| Augmentation | Random horizontal and vertical flips (training only) |
| Input | 64×64 with EuroSAT normalization (scratch CNN); resized to 224×224 with ImageNet normalization (pretrained models) |

Models: a 4-block scratch CNN (391,946 parameters), torchvision ResNet-18 with `IMAGENET1K_V1` weights (11,181,642 parameters after replacing the head), and timm `deit_tiny_patch16_224.fb_in1k` (5,526,346 parameters).

## Results

Test accuracy (%), mean ± standard deviation over three seeds:

| Budget | Scratch CNN | ResNet-18 | DeiT-Tiny |
|---|---|---|---|
| 5% | 79.6 ± 0.9 | 94.6 ± 0.3 | 95.1 ± 0.9 |
| 10% | 87.9 ± 1.2 | 96.0 ± 0.6 | 96.2 ± 0.4 |
| 25% | 93.0 ± 0.6 | 97.4 ± 0.4 | 97.8 ± 0.1 |
| 50% | 95.0 ± 0.3 | 98.0 ± 0.2 | 97.8 ± 0.6 |
| 100% | 96.8 ± 0.4 | 98.4 ± 0.04 | 98.5 ± 0.2 |

The pretrained models with 5% of the labels match the scratch CNN with 50%. Their advantage shrinks from about 15.5 points at 5% to 1.7 points at 100%, but never closes.

## Data

EuroSAT: P. Helber, B. Bischke, A. Dengel, and D. Borth, “EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification,” *IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.*, vol. 12, no. 7, pp. 2217–2226, 2019. The dataset is downloaded automatically by torchvision; see the EuroSAT repository for its license terms.

## Use of AI tools

Claude (Anthropic) was used for design guidance, explanations, hints, and code review. The training and analysis code was written by the author. This README was drafted with Claude and edited by the author.