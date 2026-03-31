# %%
"""
Motor Imagery Classification Benchmark
=======================================

Dataset: BNCI2014_004 (9 subjects, 5 sessions, 3 EEG channels: C3/Cz/C4)
Task:    Binary classification — left hand vs right hand motor imagery

Pipelines:
  1. CSP+LDA          — standard spatial-filter baseline
  2. CSP+TabPFN       — CSP features → TabPFN classifier
  3. FBCSP+LDA        — multi-band CSP baseline (FilterBankLeftRightImagery)
  4. FBCSP+TabPFN     — multi-band CSP features → TabPFN
  5. BandPower+TabPFN — per-channel band-power features → TabPFN

Design choices:
- CSP n_components=2: only 3 EEG channels, so 2 is the practical max for
  meaningful spatial filter pairs.
- FBCSP pipelines require FilterBankLeftRightImagery paradigm (4D data), while
  others use LeftRightImagery (3D data). We run separate evaluations and concat.
- BandPower+TabPFN bypasses CSP entirely. Instead it extracts spectral power in
  mu (8-13 Hz), low-beta (13-20 Hz), and high-beta (20-30 Hz) per channel via
  Welch's method, yielding 3 channels × 3 bands = 9 tabular features. This is
  the EEG analog of the feature-engineering approach used by tabpfn_time_series:
  convert raw time series to meaningful tabular features, then let TabPFN learn.
- n_jobs=1 to avoid conflicts with TabPFN's internal compute.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mne.decoding import CSP
from moabb import set_log_level
from moabb.datasets import BNCI2014_004
from moabb.evaluations import CrossSessionEvaluation, WithinSessionEvaluation
from moabb.paradigms import FilterBankLeftRightImagery, LeftRightImagery
from moabb.pipelines.utils import FilterBank
from scipy.signal import welch
from sklearn.base import BaseEstimator, TransformerMixin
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
    "BandPower+TabPFN": make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        TabPFNClassifier(),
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
}


# %%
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
print("Running WithinSession — CSP+LDA, CSP+TabPFN, BandPower+TabPFN")
print("=" * 60)
all_results.append(
    run_benchmark(
        WithinSessionEvaluation, paradigm_lr, pipelines_standard, "WithinSession"
    )
)

print("=" * 60)
print("Running WithinSession — FBCSP+LDA, FBCSP+TabPFN")
print("=" * 60)
all_results.append(
    run_benchmark(
        WithinSessionEvaluation, paradigm_fb, pipelines_filterbank, "WithinSession"
    )
)

print("=" * 60)
print("Running CrossSession — CSP+LDA, CSP+TabPFN, BandPower+TabPFN")
print("=" * 60)
all_results.append(
    run_benchmark(
        CrossSessionEvaluation, paradigm_lr, pipelines_standard, "CrossSession"
    )
)

print("=" * 60)
print("Running CrossSession — FBCSP+LDA, FBCSP+TabPFN")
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
    "FBCSP+LDA",
    "FBCSP+TabPFN",
    "BandPower+TabPFN",
]
COLORS = {
    "CSP+LDA": "#4C72B0",
    "CSP+TabPFN": "#DD8452",
    "FBCSP+LDA": "#55A868",
    "FBCSP+TabPFN": "#C44E52",
    "BandPower+TabPFN": "#8172B3",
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
    fig, ax = plt.subplots(figsize=(12, 5))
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
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"results_{grp_name.lower()}_subjects.png", dpi=150)
    plt.show()

    # --- Box plot: overall distribution per pipeline ---
    fig, ax = plt.subplots(figsize=(8, 5))
    data_to_plot = [per_subject[c].dropna().values for c in cols]
    bp = ax.boxplot(data_to_plot, labels=cols, patch_artist=True)
    for patch, pipe in zip(bp["boxes"], cols):
        patch.set_facecolor(COLORS.get(pipe, "#AAAAAA"))
        patch.set_alpha(0.7)

    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"{grp_name} — Pipeline Comparison")
    ax.set_ylim(0.3, 1.05)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(f"results_{grp_name.lower()}_boxplot.png", dpi=150)
    plt.show()

# %%
