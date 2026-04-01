# %%
"""
Motor Imagery Classification Benchmark
=======================================

Dataset: BNCI2014_004 (9 subjects, 5 sessions, 3 EEG channels: C3/Cz/C4)
Task:    Binary classification — left hand vs right hand motor imagery

Pipeline matrix (feature extraction × classifier):

  Features / Classifier    LDA    TabPFN    AutoGluon
  CSP     (2 features)      ✓       ✓          ✓
  FBCSP  (12 features)      ✓       ✓          ✓
  BandPower (9 features)    ✓       ✓          ✓

Design choices:
- CSP n_components=2: only 3 EEG channels, so 2 is the practical max for
  meaningful spatial filter pairs.
- FBCSP pipelines require FilterBankLeftRightImagery paradigm (4D data), while
  others use LeftRightImagery (3D data). We run separate evaluations and concat.
- BandPower bypasses CSP entirely. It extracts spectral power in mu (8-13 Hz),
  low-beta (13-20 Hz), and high-beta (20-30 Hz) per channel via Welch's method,
  yielding 3 channels × 3 bands = 9 tabular features.
- AutoGluon wraps TabularPredictor in an sklearn-compatible classifier. It auto-
  trains and ensembles LightGBM, CatBoost, XGBoost, NNs, etc. We use
  medium_quality preset with a 60s time limit per fit (each CV fold is small).
- n_jobs=1 to avoid conflicts with TabPFN's internal compute.
"""

# %%
import shutil
import tempfile
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from mne.decoding import CSP
from moabb import set_log_level
from moabb.datasets import BNCI2014_004
from moabb.evaluations import CrossSessionEvaluation, WithinSessionEvaluation
from moabb.paradigms import FilterBankLeftRightImagery, LeftRightImagery
from moabb.pipelines.utils import FilterBank
from scipy.signal import welch
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline
from tabpfn import TabPFNClassifier

# %%
# == Configuration =====================================================================
set_log_level("info")
RANDOM_STATE = 42
N_JOBS = 1
OVERWRITE = False
N_CSP_COMPONENTS = 2


# %%
# == Band-power feature extractor ======================================================
class BandPowerTransformer(BaseEstimator, TransformerMixin):
    """Extract per-channel spectral band powers from 3D epoch data.

    Takes (n_trials, n_channels, n_times) arrays and returns
    (n_trials, n_channels * n_bands) log-band-power features.

    Parameters
    ----------
    sfreq : float
        Sampling frequency of the input signal.
    bands : list of (float, float)
        Frequency bands as (fmin, fmax) pairs.
    """

    def __init__(self, sfreq=250.0, bands=None):
        self.sfreq = sfreq
        self.bands = (
            bands
            if bands is not None
            else [
                (8, 13),  # mu / alpha
                (13, 20),  # low beta
                (20, 30),  # high beta
            ]
        )

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        n_trials, n_channels, _ = X.shape
        n_bands = len(self.bands)
        features = np.empty((n_trials, n_channels * n_bands))

        for i in range(n_trials):
            for ch in range(n_channels):
                freqs, psd = welch(
                    X[i, ch], fs=self.sfreq, nperseg=min(256, X.shape[2])
                )
                for b, (fmin, fmax) in enumerate(self.bands):
                    mask = (freqs >= fmin) & (freqs <= fmax)
                    # Log band power — avoids scale issues and matches CSP output
                    features[i, ch * n_bands + b] = np.log(np.mean(psd[mask]) + 1e-10)

        return features


# == AutoGluon sklearn wrapper =========================================================
class AutoGluonClassifier(ClassifierMixin, BaseEstimator):
    """Sklearn-compatible wrapper around AutoGluon TabularPredictor.

    Parameters
    ----------
    presets : str
        AutoGluon quality preset.
    time_limit : int
        Maximum training time in seconds per fit() call.
    """

    def __init__(self, presets="medium_quality", time_limit=10):
        self.presets = presets
        self.time_limit = time_limit
        self._predictor = None
        self._tmp_dir = None

    def fit(self, X, y):
        # Clean up any previous fit
        self._cleanup()
        self._tmp_dir = tempfile.mkdtemp(prefix="ag_mi_")

        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        df["target"] = y

        self._predictor = TabularPredictor(
            label="target",
            path=self._tmp_dir,
            verbosity=0,
        ).fit(
            train_data=df,
            presets=self.presets,
            time_limit=self.time_limit,
        )
        self.classes_ = np.array(self._predictor.class_labels)
        return self

    def predict(self, X):
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        return self._predictor.predict(df).values

    def predict_proba(self, X):
        df = pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        proba = self._predictor.predict_proba(df)
        # Ensure columns are ordered by self.classes_
        return proba[self.classes_].values

    def _cleanup(self):
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
        self._predictor = None

    def __del__(self):
        self._cleanup()


# %%
# == Dataset & paradigms ===============================================================
dataset = BNCI2014_004()

paradigm_lr = LeftRightImagery(fmin=8, fmax=30)
paradigm_fb = FilterBankLeftRightImagery()

# %%
# == Pipelines ========================================================================
pipelines_standard = {
    "CSP+LDA": make_pipeline(
        CSP(n_components=N_CSP_COMPONENTS),
        LDA(),
    ),
    "CSP+TabPFN": make_pipeline(
        CSP(n_components=N_CSP_COMPONENTS),
        TabPFNClassifier(),
    ),
    "CSP+AutoGluon": make_pipeline(
        CSP(n_components=N_CSP_COMPONENTS),
        AutoGluonClassifier(),
    ),
    "BandPower+LDA": make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        LDA(),
    ),
    "BandPower+TabPFN": make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        TabPFNClassifier(),
    ),
    "BandPower+AutoGluon": make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        AutoGluonClassifier(),
    ),
}

pipelines_filterbank = {
    "FBCSP+LDA": make_pipeline(
        FilterBank(estimator=CSP(n_components=N_CSP_COMPONENTS)),
        LDA(),
    ),
    "FBCSP+TabPFN": make_pipeline(
        FilterBank(estimator=CSP(n_components=N_CSP_COMPONENTS)),
        TabPFNClassifier(),
    ),
    "FBCSP+AutoGluon": make_pipeline(
        FilterBank(estimator=CSP(n_components=N_CSP_COMPONENTS)),
        AutoGluonClassifier(),
    ),
}


# == Helper ============================================================================
def run_benchmark(evaluation_class, paradigm, pipelines, label):
    """Run a MOABB evaluation and tag results with evaluation type."""
    evaluation = evaluation_class(
        paradigm=paradigm,
        datasets=[dataset],
        overwrite=OVERWRITE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
    results = evaluation.process(pipelines)
    results["evaluation"] = label
    return results


# %%
# == Main execution ===================================================================
all_results = []

print("=" * 60)
print("Running WithinSession — standard paradigm (6 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        WithinSessionEvaluation, paradigm_lr, pipelines_standard, "WithinSession"
    )
)

print("=" * 60)
print("Running WithinSession — filterbank paradigm (3 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        WithinSessionEvaluation, paradigm_fb, pipelines_filterbank, "WithinSession"
    )
)

print("=" * 60)
print("Running CrossSession — standard paradigm (6 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        CrossSessionEvaluation, paradigm_lr, pipelines_standard, "CrossSession"
    )
)

print("=" * 60)
print("Running CrossSession — filterbank paradigm (3 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        CrossSessionEvaluation, paradigm_fb, pipelines_filterbank, "CrossSession"
    )
)

results = pd.concat(all_results, ignore_index=True)

# %%
# == Summary ===========================================================================
print("\n" + "=" * 60)
print("OVERALL RESULTS (ROC-AUC)")
print("=" * 60)
summary = (
    results.groupby(["evaluation", "pipeline"])["score"]
    .agg(["mean", "std", "count"])
    .round(3)
)
print(summary.to_string())

print("\n" + "=" * 60)
print("PER-SUBJECT RESULTS (ROC-AUC)")
print("=" * 60)
for grp_name in ["WithinSession", "CrossSession"]:
    subset = results[results["evaluation"] == grp_name]
    per_subject = (
        subset.groupby(["subject", "pipeline"])["score"]
        .mean()
        .unstack("pipeline")
        .round(3)
    )
    print(f"\n--- {grp_name} ---")
    print(per_subject.to_string())

results.to_csv("benchmark_results.csv", index=False)
print("\nResults saved to benchmark_results.csv")

# %%
# == Plotting ==========================================================================
PIPELINE_ORDER = [
    "CSP+LDA",
    "CSP+TabPFN",
    "CSP+AutoGluon",
    "FBCSP+LDA",
    "FBCSP+TabPFN",
    "FBCSP+AutoGluon",
    "BandPower+LDA",
    "BandPower+TabPFN",
    "BandPower+AutoGluon",
]
COLORS = {
    "CSP+LDA": "#4C72B0",
    "CSP+TabPFN": "#DD8452",
    "CSP+AutoGluon": "#8C564B",
    "FBCSP+LDA": "#55A868",
    "FBCSP+TabPFN": "#C44E52",
    "FBCSP+AutoGluon": "#E377C2",
    "BandPower+LDA": "#7F7F7F",
    "BandPower+TabPFN": "#8172B3",
    "BandPower+AutoGluon": "#BCBD22",
}

for grp_name in ["WithinSession", "CrossSession"]:
    subset = results[results["evaluation"] == grp_name]
    per_subject = (
        subset.groupby(["subject", "pipeline"])["score"].mean().unstack("pipeline")
    )
    # Reorder columns to match PIPELINE_ORDER (only those present)
    cols = [c for c in PIPELINE_ORDER if c in per_subject.columns]
    per_subject = per_subject[cols]

    # --- Grouped bar chart: per-subject scores ---
    fig, ax = plt.subplots(figsize=(14, 5))
    n_subjects = len(per_subject)
    n_pipes = len(cols)
    bar_width = 0.8 / n_pipes
    x = np.arange(n_subjects)

    for i, pipe in enumerate(cols):
        offset = (i - n_pipes / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            per_subject[pipe],
            width=bar_width,
            label=pipe,
            color=COLORS.get(pipe, None),
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"S{int(s)}" for s in per_subject.index])
    ax.set_xlabel("Subject")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"{grp_name} — Per-Subject ROC-AUC")
    ax.set_ylim(0.3, 1.05)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Chance")
    ax.legend(fontsize=7, loc="lower right", ncol=2)
    fig.tight_layout()
    fig.savefig(f"results_{grp_name.lower()}_subjects.png", dpi=150)
    plt.show()

    # --- Box plot: overall distribution per pipeline ---
    fig, ax = plt.subplots(figsize=(10, 5))
    data_to_plot = [per_subject[c].dropna().values for c in cols]
    bp = ax.boxplot(data_to_plot, labels=cols, patch_artist=True)
    for patch, pipe in zip(bp["boxes"], cols):
        patch.set_facecolor(COLORS.get(pipe, "#AAAAAA"))
        patch.set_alpha(0.7)

    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"{grp_name} — Pipeline Comparison")
    ax.set_ylim(0.3, 1.05)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(f"results_{grp_name.lower()}_boxplot.png", dpi=150)
    plt.show()

# %%
