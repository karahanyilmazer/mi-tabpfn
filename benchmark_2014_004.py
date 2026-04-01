# %%
"""
Motor Imagery Benchmark — BNCI2014_004
======================================

Dataset: BNCI2014_004 (9 subjects, 5 sessions, 3 EEG channels: C3/Cz/C4)
Task:    Binary classification — left hand vs right hand motor imagery

Pipeline matrix (feature extraction x classifier):

  Features / Classifier    LDA    TabPFN    AutoGluon
  CSP     (2 features)      y       y          y
  FBCSP  (12 features)      y       y          y
  BandPower (9 features)    y       y          y

Design choices:
- CSP n_components=2: only 3 EEG channels, so 2 is the practical max.
- FBCSP pipelines require FilterBankLeftRightImagery paradigm (4D data), while
  others use LeftRightImagery (3D data). We run separate evaluations and concat.
- BandPower extracts spectral power in mu/low-beta/high-beta per channel via
  Welch's method, yielding 3 channels x 3 bands = 9 tabular features.
- AutoGluon wraps TabularPredictor (medium_quality, 10s time limit per fit).
- n_jobs=1 to avoid conflicts with TabPFN's internal compute.
"""

# %%
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
from mne.decoding import CSP
from moabb import set_log_level
from moabb.datasets import BNCI2014_004
from moabb.evaluations import CrossSessionEvaluation, WithinSessionEvaluation
from moabb.paradigms import FilterBankLeftRightImagery, LeftRightImagery
from moabb.pipelines.utils import FilterBank
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline
from tabpfn import TabPFNClassifier

from utils import (
    AutoGluonClassifier,
    BandPowerTransformer,
    plot_results,
    print_summary,
    run_benchmark,
    shap_analysis,
)

# %%
# == Configuration =====================================================================
set_log_level("info")
RANDOM_STATE = 42
N_JOBS = 1
OVERWRITE = False
N_CSP_COMPONENTS = 2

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

# %%
# == Run evaluations ===================================================================
all_results = []

print("=" * 60)
print("Running WithinSession — standard paradigm (6 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        WithinSessionEvaluation,
        paradigm_lr,
        dataset,
        pipelines_standard,
        "WithinSession",
        overwrite=OVERWRITE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
)

print("=" * 60)
print("Running WithinSession — filterbank paradigm (3 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        WithinSessionEvaluation,
        paradigm_fb,
        dataset,
        pipelines_filterbank,
        "WithinSession",
        overwrite=OVERWRITE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
)

print("=" * 60)
print("Running CrossSession — standard paradigm (6 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        CrossSessionEvaluation,
        paradigm_lr,
        dataset,
        pipelines_standard,
        "CrossSession",
        overwrite=OVERWRITE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
)

print("=" * 60)
print("Running CrossSession — filterbank paradigm (3 pipelines)")
print("=" * 60)
all_results.append(
    run_benchmark(
        CrossSessionEvaluation,
        paradigm_fb,
        dataset,
        pipelines_filterbank,
        "CrossSession",
        overwrite=OVERWRITE,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )
)

results = pd.concat(all_results, ignore_index=True)

# %%
# == Summary & save ====================================================================
print_summary(results)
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
plot_results(results, PIPELINE_ORDER, prefix="results")

# %%
# == SHAP explainability ===============================================================
shap_pipelines = {
    "CSP+TabPFN": make_pipeline(
        CSP(n_components=N_CSP_COMPONENTS),
        TabPFNClassifier(),
    ),
    "BandPower+TabPFN": make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        TabPFNClassifier(),
    ),
}
shap_analysis(dataset, paradigm_lr, shap_pipelines, subject=1, prefix="shap_004")

# %%
