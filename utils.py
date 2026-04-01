"""Shared utilities for MI-EEG classification benchmarks."""

import shutil
import tempfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

# == Output directories ================================================================
RESULTS_DIR = Path("./results")
CACHE_DIR = Path("./cache")


def ensure_dirs():
    """Create output directories if they don't exist."""
    RESULTS_DIR.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)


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
        from autogluon.tabular import TabularPredictor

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
    hdf5_path=None,
):
    """Run a MOABB evaluation and tag results with evaluation type.

    Results are cached to hdf5_path. With overwrite=False, previously computed
    pipeline/subject/session combinations are loaded from cache instead of re-run.
    """
    if hdf5_path is None:
        hdf5_path = str(RESULTS_DIR)

    evaluation = evaluation_class(
        paradigm=paradigm,
        datasets=[dataset],
        overwrite=overwrite,
        random_state=random_state,
        n_jobs=n_jobs,
        hdf5_path=hdf5_path,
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
        Filename prefix for saved PNGs (inside RESULTS_DIR).
    """
    if colors is None:
        colors = COLORS

    for grp_name in results["evaluation"].unique():
        subset = results[results["evaluation"] == grp_name]
        per_subject = (
            subset.groupby(["subject", "pipeline"])["score"].mean().unstack("pipeline")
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
        fig.savefig(RESULTS_DIR / f"{prefix}_{grp_name.lower()}_subjects.png", dpi=150)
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
        fig.savefig(RESULTS_DIR / f"{prefix}_{grp_name.lower()}_boxplot.png", dpi=150)
        plt.show()


# == CSP pattern visualization =========================================================
def plot_csp_patterns(dataset, paradigm, n_components, subject=1, prefix="csp"):
    """Fit CSP and plot spatial filter patterns as topomaps.

    Parameters
    ----------
    dataset : moabb dataset
        MOABB dataset instance.
    paradigm : moabb paradigm
        Paradigm used to extract epochs.
    n_components : int
        Number of CSP components.
    subject : int
        Subject number to analyze.
    prefix : str
        Filename prefix for saved PNGs (inside RESULTS_DIR).
    """
    from mne.decoding import CSP, get_spatial_filter_from_estimator

    # Get epochs (with info for topomaps)
    epochs, y, meta = paradigm.get_data(
        dataset=dataset, subjects=[subject], return_epochs=True
    )
    info = epochs.info
    X = epochs.get_data()

    # Use first session only
    first_session = meta["session"].iloc[0]
    mask = meta["session"] == first_session
    X_sess, y_sess = X[mask], y[mask]

    # Fit CSP
    csp = CSP(n_components=n_components)
    csp.fit(X_sess, y_sess)

    # Extract spatial filter and plot patterns
    spf = get_spatial_filter_from_estimator(csp, info=info)
    fig = spf.plot_patterns(
        components=np.arange(n_components),
        show=False,
    )
    fig.suptitle(f"CSP Patterns — Subject {subject}", fontsize=14, y=1.02)
    fig.savefig(
        RESULTS_DIR / f"{prefix}_patterns_s{subject}.png", dpi=150, bbox_inches="tight"
    )
    plt.show()

    return csp, spf


# == SHAP explainability ===============================================================
def _pipeline_cache_path(prefix, pipe_name, subject):
    """Return a deterministic cache path for a fitted pipeline."""
    key = f"{prefix}_{pipe_name}_s{subject}"
    return CACHE_DIR / f"{key}.joblib"


def shap_analysis(
    dataset,
    paradigm,
    pipelines,
    subject=1,
    prefix="shap",
):
    """Compute and plot SHAP values for TabPFN pipelines on one subject.

    Fitted pipelines are cached to CACHE_DIR via joblib. Delete the cache
    directory to force re-fitting.

    Parameters
    ----------
    dataset : moabb dataset
        MOABB dataset instance.
    paradigm : moabb paradigm
        Paradigm used to extract epochs.
    pipelines : dict
        Dict of name -> sklearn Pipeline (must end with TabPFNClassifier).
    subject : int
        Subject number to analyze.
    prefix : str
        Filename prefix for saved PNGs (inside RESULTS_DIR).
    """
    from sklearn.model_selection import StratifiedShuffleSplit
    from tabpfn import TabPFNClassifier as _TabPFNClassifier
    from tabpfn_extensions.interpretability.shap import get_shap_values, plot_shap

    CACHE_DIR.mkdir(exist_ok=True)

    X, y, meta = paradigm.get_data(dataset=dataset, subjects=[subject])

    # Use first session only
    first_session = meta["session"].iloc[0]
    mask = meta["session"] == first_session
    X, y = X[mask], y[mask]

    # Train/test split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, test_idx = next(sss.split(X, y))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    for pipe_name, pipeline in pipelines.items():
        print(f"\n--- SHAP: {pipe_name} (subject {subject}) ---")

        # Load from cache or fit
        cache_path = _pipeline_cache_path(prefix, pipe_name, subject)
        if cache_path.exists():
            print(f"  Loading cached pipeline from {cache_path}")
            pipeline = joblib.load(cache_path)
        else:
            pipeline.fit(X_train, y_train)
            joblib.dump(pipeline, cache_path)
            print(f"  Pipeline cached to {cache_path}")

        # Extract the feature extractor (all steps except last) and classifier
        feature_steps = pipeline[:-1]
        classifier = pipeline[-1]

        if not isinstance(classifier, _TabPFNClassifier):
            print(f"  Skipping {pipe_name}: last step is not TabPFNClassifier")
            continue

        # Transform to features
        X_test_feat = feature_steps.transform(X_test)

        # Build feature names
        n_features = X_test_feat.shape[1]
        feature_names = [f"f{i}" for i in range(n_features)]

        # Try to build meaningful names from the pipeline
        first_step = pipeline[0]
        step_name = type(first_step).__name__
        if step_name == "CSP":
            feature_names = [f"CSP_{i}" for i in range(n_features)]
        elif step_name == "BandPowerTransformer":
            bands = first_step.bands
            ch_names = [f"ch{c}" for c in range(n_features // len(bands))]
            feature_names = [
                f"{ch}_{fmin}-{fmax}Hz" for ch in ch_names for fmin, fmax in bands
            ]

        # Compute SHAP
        shap_values = get_shap_values(
            estimator=classifier,
            test_x=X_test_feat,
            attribute_names=feature_names,
        )

        # Plot
        print(f"  SHAP values shape: {shap_values.shape}")
        plot_shap(shap_values)
        plt.title(f"SHAP — {pipe_name} (Subject {subject})")
        plt.tight_layout()
        plt.savefig(
            RESULTS_DIR / f"{prefix}_{pipe_name.lower().replace('+', '_')}.png",
            dpi=150,
        )
        plt.show()
