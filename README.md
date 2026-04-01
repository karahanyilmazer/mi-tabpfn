# MI-TabPFN: Can AutoML Beat LDA on Motor Imagery EEG?

This project benchmarks **TabPFN** (a tabular foundation model) and **AutoGluon** (an AutoML ensemble framework) against the standard **CSP+LDA** baseline for binary motor imagery (MI) EEG classification.

**Short answer: No.** LDA wins almost everywhere. TabPFN consistently underperforms, and AutoGluon — when enabled — sits in between but still can't beat a single linear classifier.

## Datasets

Both datasets are loaded via [MOABB](https://moabb.neurotechx.com/) and use the **LeftRightImagery** paradigm (left hand vs right hand), bandpass filtered to 8-30 Hz.

| Dataset | Channels | Subjects | Sessions | Sampling Rate |
|---------|----------|----------|----------|---------------|
| [BNCI2014_004](http://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_004.html) | 3 (C3, Cz, C4) | 9 | 5 | 250 Hz |
| [BNCI2014_001](http://moabb.neurotechx.com/docs/generated/moabb.datasets.BNCI2014_001.html) | 22 | 9 | 2 | 250 Hz |

BNCI2014_001 was added specifically to test whether more EEG channels (and thus more features) would give TabPFN an advantage over LDA.

## Pipelines

Each pipeline combines a **feature extraction** step with a **classifier**:

### Feature Extraction

| Method | Description | Features (004 / 001) |
|--------|------------|---------------------|
| **CSP** | Common Spatial Patterns — learns spatial filters that maximize class variance ratio | 2 / 8 |
| **FBCSP** | Filter-Bank CSP — applies CSP across 6 frequency sub-bands (8-12, 12-16, ..., 28-32 Hz), then selects the top features via mutual information | 4 / 16 |
| **BandPower** | Log band power in mu (8-13 Hz), low-beta (13-20 Hz), high-beta (20-30 Hz) per channel via Welch's method | 9 / 66 |

### Classifiers

| Classifier | Description |
|-----------|------------|
| **LDA** | Linear Discriminant Analysis — assumes Gaussian classes with shared covariance |
| **TabPFN** | Pre-trained transformer for tabular data — does in-context learning in a single forward pass, no iterative training |
| **AutoGluon** | AutoML framework — trains and ensembles LightGBM, XGBoost, CatBoost, Random Forest, Neural Networks (optional, off by default) |

### Pipeline Matrix

|  | LDA | TabPFN | AutoGluon (optional) |
|--|-----|--------|---------------------|
| CSP | CSP+LDA | CSP+TabPFN | CSP+AutoGluon |
| FBCSP | FBCSP+LDA | FBCSP+TabPFN | FBCSP+AutoGluon |
| BandPower | BandPower+LDA | BandPower+TabPFN | BandPower+AutoGluon |

## Results

Evaluation uses MOABB's `WithinSessionEvaluation` (k-fold CV within each session) and `CrossSessionEvaluation` (train on some sessions, test on others). The metric is **ROC-AUC**.

### BNCI2014_004 (3 EEG channels)

**WithinSession**

| Rank | Pipeline | Mean ROC-AUC | Std |
|------|----------|-------------|-----|
| 1 | BandPower+LDA | 0.807 | 0.163 |
| 2 | CSP+LDA | 0.776 | 0.168 |
| 3 | FBCSP+LDA | 0.733 | 0.153 |
| 4 | CSP+TabPFN | 0.682 | 0.149 |
| 5 | BandPower+TabPFN | 0.653 | 0.115 |
| 6 | FBCSP+TabPFN | 0.631 | 0.147 |

**CrossSession**

| Rank | Pipeline | Mean ROC-AUC | Std |
|------|----------|-------------|-----|
| 1 | BandPower+LDA | 0.816 | 0.139 |
| 2 | CSP+LDA | 0.791 | 0.160 |
| 3 | FBCSP+LDA | 0.738 | 0.149 |
| 4 | CSP+TabPFN | 0.713 | 0.152 |
| 5 | BandPower+TabPFN | 0.696 | 0.150 |
| 6 | FBCSP+TabPFN | 0.664 | 0.144 |

### BNCI2014_001 (22 EEG channels)

**WithinSession**

| Rank | Pipeline | Mean ROC-AUC | Std |
|------|----------|-------------|-----|
| 1 | CSP+LDA | 0.838 | 0.163 |
| 2 | FBCSP+LDA | 0.783 | 0.159 |
| 3 | BandPower+TabPFN | 0.756 | 0.168 |
| 4 | BandPower+LDA | 0.745 | 0.132 |
| 5 | CSP+TabPFN | 0.721 | 0.134 |
| 6 | FBCSP+TabPFN | 0.690 | 0.153 |

**CrossSession**

| Rank | Pipeline | Mean ROC-AUC | Std |
|------|----------|-------------|-----|
| 1 | CSP+LDA | 0.833 | 0.159 |
| 2 | FBCSP+LDA | 0.764 | 0.186 |
| 3 | BandPower+TabPFN | 0.739 | 0.166 |
| 4 | BandPower+LDA | 0.730 | 0.154 |
| 5 | CSP+TabPFN | 0.716 | 0.139 |
| 6 | FBCSP+TabPFN | 0.693 | 0.164 |

## Key Takeaways

1. **LDA dominates.** It ranks 1st or 2nd in every comparison across both datasets and both evaluation types.

2. **TabPFN consistently underperforms LDA.** On the same feature set, TabPFN is 5-15 ROC-AUC points below LDA in nearly every case. The one near-exception is BandPower on the 22-channel dataset, where TabPFN edges out LDA by ~1 point — within noise.

3. **More channels didn't help TabPFN.** The hypothesis that 22 channels (8 CSP components, 66 band-power features) would give TabPFN enough dimensionality to shine was not supported. CSP+LDA benefits *more* from extra channels than CSP+TabPFN does.

4. **BandPower features are surprisingly competitive.** On the 3-channel dataset, BandPower+LDA is the overall best pipeline. On the 22-channel dataset, BandPower+TabPFN is the only TabPFN variant that comes close to LDA.

5. **FBCSP underperforms standard CSP.** Despite adding frequency sub-band information with mutual-information-based feature selection, the multi-band approach doesn't improve over single-band CSP on either dataset.

## Explainability

### CSP Spatial Patterns

CSP topomaps visualize which brain regions the spatial filters focus on. On BNCI2014_001 (22 channels), the first components show the expected pattern: strong weights over the motor cortex (C3/C4), consistent with the known neurophysiology of left/right hand motor imagery.

### SHAP Analysis

Permutation-based SHAP values (via `tabpfn-extensions`) reveal which features TabPFN relies on for its predictions. This helps verify whether TabPFN is learning physiologically meaningful patterns (e.g., mu-band power over motor cortex) or fitting to noise.

## Why TabPFN Likely Fails on EEG

TabPFN was pre-trained on millions of synthetic tabular datasets with complex non-linear decision boundaries. Motor imagery EEG after CSP or band-power extraction is a **low-dimensional, approximately linearly separable** problem:

- **LDA's inductive bias is a near-perfect match.** It assumes Gaussian classes with shared covariance, which closely describes the distribution of CSP log-variance and band-power features.
- **TabPFN overfits on small folds.** Each CV fold has only ~100-200 training samples. TabPFN's transformer architecture has far more capacity than needed and likely memorizes noise.
- **The features are already well-engineered.** CSP and band-power extraction are decades-old techniques specifically designed for MI-EEG. They already capture the discriminative structure; there's little non-linearity left for TabPFN to exploit.

This doesn't mean TabPFN is a bad model — it excels on generic tabular datasets. It means MI-EEG classification is a domain where strong, physics-informed feature engineering makes complex classifiers unnecessary.

## Project Structure

```
mi-tabpfn/
  benchmark_2014_001.py   # BNCI2014_001 benchmark (22 channels)
  benchmark_2014_004.py   # BNCI2014_004 benchmark (3 channels)
  utils.py                # Shared: transformers, classifiers, evaluation, plotting,
                          #         CSP visualization, SHAP analysis
  test_autogluon.py       # Standalone AutoGluon runtime test
  results/                # Output CSVs, plots, SHAP figures, MOABB HDF5 cache
  cache/                  # Joblib-cached fitted pipelines (for SHAP)
  context/                # API reference docs for MOABB, TabPFN, AutoGluon
```

## Configuration

Both benchmark scripts have flags in the Configuration cell:

| Flag | Default | Description |
|------|---------|-------------|
| `USE_AUTOGLUON` | `False` | Enable AutoGluon pipelines (adds ~2h runtime) |
| `OVERWRITE` | `False` | Force re-evaluation (ignores MOABB HDF5 cache) |
| `N_JOBS` | `1` | Parallel jobs (keep at 1 for TabPFN compatibility) |
| `N_CSP_COMPONENTS` | `2` / `8` | Number of CSP components (dataset-dependent) |

## Setup

```bash
# Requires Python >= 3.13
uv sync
uv run python benchmark_2014_001.py
uv run python benchmark_2014_004.py
```

Or run cell-by-cell in VS Code / Jupyter (scripts are organized into `# %%` cells).

Results are cached — re-running with `OVERWRITE = False` skips already-computed pipeline/subject/session combinations.

## Dependencies

- [MOABB](https://moabb.neurotechx.com/) — dataset loading, paradigm handling, standardized evaluation
- [MNE-Python](https://mne.tools/) — EEG processing, CSP implementation, spatial pattern visualization
- [TabPFN](https://github.com/PriorLabs/TabPFN) — tabular foundation model
- [tabpfn-extensions](https://github.com/PriorLabs/TabPFN) — SHAP explainability for TabPFN
- [AutoGluon](https://auto.gluon.ai/) — AutoML framework (optional)
- [scikit-learn](https://scikit-learn.org/) — LDA, pipelines, feature selection
