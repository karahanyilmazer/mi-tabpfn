"""Shared utilities for MI-EEG classification benchmarks."""

import shutil
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from scipy.signal import welch
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


# == Transformers ======================================================================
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
                    features[i, ch * n_bands + b] = np.log(np.mean(psd[mask]) + 1e-10)

        return features


# == Classifiers =======================================================================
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
        return proba[self.classes_].values

    def _cleanup(self):
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
        self._predictor = None

    def __del__(self):
        self._cleanup()


# == Evaluation helper =================================================================
def run_benchmark(
    evaluation_class,
    paradigm,
    dataset,
    pipelines,
    label,
    overwrite=False,
    random_state=42,
    n_jobs=1,
):
    """Run a MOABB evaluation and tag results with evaluation type."""
    evaluation = evaluation_class(
        paradigm=paradigm,
        datasets=[dataset],
        overwrite=overwrite,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    results = evaluation.process(pipelines)
    results["evaluation"] = label
    return results


# == Reporting =========================================================================
def print_summary(results):
    """Print overall and per-subject ROC-AUC tables."""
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
    for grp_name in results["evaluation"].unique():
        subset = results[results["evaluation"] == grp_name]
        per_subject = (
            subset.groupby(["subject", "pipeline"])["score"]
            .mean()
            .unstack("pipeline")
            .round(3)
        )
        print(f"\n--- {grp_name} ---")
        print(per_subject.to_string())


# == Plotting ==========================================================================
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


def plot_results(results, pipeline_order, colors=None, prefix="results"):
    """Generate grouped bar charts and box plots per evaluation type.

    Parameters
    ----------
    results : pd.DataFrame
        MOABB results with 'evaluation', 'pipeline', 'subject', 'score' columns.
    pipeline_order : list of str
        Display order for pipelines.
    colors : dict or None
        Pipeline name → hex color. Falls back to COLORS.
    prefix : str
        Filename prefix for saved PNGs.
    """
    if colors is None:
        colors = COLORS

    for grp_name in results["evaluation"].unique():
        subset = results[results["evaluation"] == grp_name]
        per_subject = (
            subset.groupby(["subject", "pipeline"])["score"]
            .mean()
            .unstack("pipeline")
        )
        cols = [c for c in pipeline_order if c in per_subject.columns]
        per_subject = per_subject[cols]

        # --- Grouped bar chart ---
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
                color=colors.get(pipe, None),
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
        fig.savefig(f"{prefix}_{grp_name.lower()}_subjects.png", dpi=150)
        plt.show()

        # --- Box plot ---
        fig, ax = plt.subplots(figsize=(10, 5))
        data_to_plot = [per_subject[c].dropna().values for c in cols]
        bp = ax.boxplot(data_to_plot, labels=cols, patch_artist=True)
        for patch, pipe in zip(bp["boxes"], cols):
            patch.set_facecolor(colors.get(pipe, "#AAAAAA"))
            patch.set_alpha(0.7)

        ax.set_ylabel("ROC-AUC")
        ax.set_title(f"{grp_name} — Pipeline Comparison")
        ax.set_ylim(0.3, 1.05)
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(f"{prefix}_{grp_name.lower()}_boxplot.png", dpi=150)
        plt.show()
