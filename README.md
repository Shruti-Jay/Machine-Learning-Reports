# CS7641 Machine Learning: Course Reports

Code, experiments, and write-ups for the four assignments in Georgia Tech's CS7641 (Machine Learning), Fall 2026.

| Report | Topic | Task / data | Headline result |
|--------|-------|-------------|-----------------|
| **SL** | Supervised Learning | Predict `GenHlth` on BRFSS | Wide PyTorch MLP is best (Macro-F1 0.451, seed 40) |
| **OL** | Optimization and Uncertainty | Same MLP, different optimizers and regularizers | Early stopping matters more than the optimizer (Macro-F1 0.443) |
| **UL** | Unsupervised Learning | Clustering and dimensionality reduction on the same data | Clusters follow a health-burden gradient, not the 5 classes |
| **RL** | Reinforcement Learning | Blackjack-v1 and CartPole-v1 | Representation matters more than the algorithm |

## Repository layout

```
.
├── sl/
├── ol/
├── ul/
├── rl/
└── README.md
```
<!-- TODO: adjust to your actual folders; list main scripts and the report PDFs -->

## Shared dataset (SL, OL, UL)

The [Diabetes Health Indicators dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) from the CDC's BRFSS survey.

- **Full data:** 253,680 rows, 21 attributes (14 binary, 4 ordinal, 3 count/continuous)
- **Target:** `GenHlth`, five classes from Excellent (1) to Poor (5). Classes are imbalanced (Poor is 4.8%), so reports use Macro-F1 and balanced accuracy rather than accuracy alone.
- **Sample:** `sampled_20k.csv`, a 20,000-row stratified sample (seed 40) that preserves the class distribution
- **Splits:** stratified 80/20 train/test (16,000 / 4,000). OL and UL further split the training rows into 12,800 train / 3,200 validation.
- **Leakage control:** `StandardScaler` and all other fitted transforms use training rows only. The test set is used only for final metrics.

The dataset is not redistributed here. Download it from Kaggle and generate the sample with the seed above.

## Reports

### SL: Supervised Learning
Compares decision tree, kNN, SVM (linear and RBF), a scikit-learn MLP, and PyTorch MLPs (wide-shallow 1x100 and narrow-deep 3x30), with and without feature scaling.

- Best model: wide PyTorch MLP (2,705 parameters), Macro-F1 0.451, balanced accuracy 0.440. It is also cheap: under 1 s to fit.
- Scaling mattered for the RBF SVM and the PyTorch networks, but not for the decision tree, kNN, or linear SVM.
- Most errors are between neighboring classes (Excellent vs. Very Good, Poor vs. Fair).

### OL: Optimization and Uncertainty
Uses the SL wide MLP as the backbone and studies how it is trained.

- **Randomized optimization** (RHC, SA, GA) on the 505 output-layer parameters
- **Seven optimizers:** SGD, momentum, Nesterov, Adam, Adam without bias correction, Adam with beta1 = 0, AdamW
- **Regularization** on Adam: L2, early stopping, dropout, label smoothing, input noise, and combinations
- Adam-family optimizers reach a target validation loss about 4x faster than SGD but overfit sooner. Adam with early stopping reaches Macro-F1 0.443 in 1,520 updates (0.49 s).
- Randomized optimization lowered validation loss but not test Macro-F1, so it was not worth its cost.

### UL: Unsupervised Learning
K-Means and Gaussian mixtures (EM) on the original attributes, then PCA, ICA, and random projection (d = 7 and 15), then clustering again in each reduced space. The OL network is then trained on reduced inputs and on cluster-derived features. Extra credit compares t-SNE with PCA.

- K-Means selects k = 2: a healthier group and a high-burden group. Agreement with `GenHlth` stays weak in every space (ARI at most 0.119).
- No reduced input beat the original 21 features (baseline Macro-F1 0.440 +/- 0.007).
- Appending cluster features changed Macro-F1 by about one seed standard deviation or less. Replacing the inputs with them lost information.

### RL: Reinforcement Learning
Two MDPs from Gymnasium: **Blackjack-v1** (small, discrete, stochastic) and **CartPole-v1** (continuous state, discretized into bins). Methods: Value Iteration, Policy Iteration, SARSA, and Q-Learning. Extra credit compares DQN and Double DQN on CartPole.

- Blackjack: VI and PI give the same basic-strategy policy (exact return -0.0466 per hand). PI needs far fewer iterations but not less computation. SARSA and Q-Learning come within 0.004 per hand.
- CartPole: DP needs a fine grid (at least 16k states) to balance reliably. TD methods reach 370-470 on a 324-state grid.
- DQN and Double DQN were not significantly different at a 60k-step budget.

## Setup

All experiments ran on a MacBook Pro (Apple M4 Pro, 24 GB).

| | SL / OL / UL |
|---|---|
| Python | 3.14 |
| PyTorch | 2.14.0 |
| scikit-learn | 1.9.1 |
| NumPy | 2.5.2 |
| pandas | 3.0.6 |
| matplotlib | 3.11.2 (OL, UL) |
| SciPy | 1.18.1 (UL) |

RL also uses Gymnasium and SciPy. Exact RL versions and the CartPole bin edges are listed in `REPRO`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch scikit-learn numpy pandas matplotlib scipy gymnasium
```
<!-- TODO: replace with `pip install -r requirements.txt` if you add one -->

## Reproducing results

- **Data splits:** seed 40 everywhere.
- **SL:** single seed (40).
- **OL / UL:** model seeds 0-4 (initialization and batch order). OL tuning uses seed 100 so tuning never reuses evaluation seeds.
- **RL:** seeds 40-44. Held-out evaluation seeds are offset by 10,000.
- **Reproducibility caveat:** CartPole TD and DQN results are not bit-reproducible across hardware, because the chaotic dynamics amplify floating-point differences. DP and Blackjack results are identical across machines.

```bash
# TODO: one run command per report, e.g.
python sl/nn_pt_report.py
```

## Author

Shruti Jayavardhanan, MS in Computer Science (AI / Machine Learning), Georgia Tech.
