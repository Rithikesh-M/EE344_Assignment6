# Power Quality Fault Detection

Supervised and unsupervised pipeline for classifying power-quality disturbances (Harmonics, Sag, Swell, Transient, Normal) from voltage-signal features. Compares two learned 3-D embeddings (kernel PCA and a multi-head autoencoder) as inputs to an RBF SVM, then evaluates how well K-Means and Gaussian mixture clustering recover the true classes without labels.

## Data

`power_quality_fault_dataset.csv` (included): 2,367 samples, balanced across the five classes.

- 8 numeric features: RMS voltage, peak voltage, THD, duration (ms), DWT energy at levels 1 and 2, DWT entropy, SNR (dB)
- 1 categorical feature: phase (A/B/C), one-hot encoded

Preprocessing: 70/30 split stratified on (fault type, phase), `RobustScaler` on numeric features fit on the training set only. Final feature dimension is 11.

## Pipeline and results

All test numbers are on the 711-sample held-out split.

**1. Kernel PCA (RBF, 3 components) → RBF SVM**
Test accuracy **0.98**. Remaining errors are Harmonics ↔ Transient and Transient ↔ Normal confusions.

**2. Multi-head autoencoder → RBF SVM**
Encoder 11 → 6 → 3 (BatchNorm + ReLU + Dropout on the hidden layer, linear bottleneck). The decoder reconstructs the numeric features (MSE) and predicts the phase (cross-entropy, weighted 0.005). Trained 1,000 epochs, Adam lr 1e-2, batch 512. An RBF SVM on the 3-D bottleneck reaches test accuracy **0.99**, with per-class F1 of 0.99 (Harmonics), 0.99 (Normal), 1.00 (Sag), 1.00 (Swell), 1.00 (Transient).

**3. t-SNE** (2-D) on the scaled features, for visual comparison with the learned embeddings.

**4. K-Means**, k = 2..15, scored by WCSS, silhouette, and Fowlkes–Mallows index (FMI) against the true labels. FMI peaks sharply at **k = 5** (0.932, vs. 0.765 at k = 4), matching the number of true classes. At k = 5 on the test set, four of the five clusters are ≥ 98.6% a single class; the Normal cluster is 87.5% pure.

**5. Gaussian mixture (full covariance)**, k = 1..15, scored by BIC, AIC, and FMI. At k = 5 the FMI is only 0.486: Sag is isolated cleanly, Transient is split across two components, and the remaining two components are roughly even mixtures of Harmonics, Normal, and Swell. BIC keeps improving past k = 5, so the likelihood criterion does not point to the true class count.

**Takeaway**: after robust scaling, the classes form compact, roughly convex groups, which suits K-Means. The full-covariance GMM (330 covariance parameters for 1,656 training rows) finds higher-likelihood partitions that do not line up with the fault types.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook power_quality_fault_detection.ipynb
```

Runs in a few minutes on CPU.

## Layout

```
power_quality_fault_detection.ipynb   full pipeline
power_quality_fault_dataset.csv       dataset
requirements.txt
```
