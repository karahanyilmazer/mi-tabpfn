# %%
"""
Motor Imagery Benchmark — BNCI2014_004
======================================

Dataset: BNCI2014_004 (9 subjects, 5 sessions, 3 EEG channels: C3/Cz/C4)
Task:    Binary classification — left hand vs right hand motor imagery

Pipeline matrix (feature extraction x classifier):

  Features / Classifier    LDA    TabPFN    AutoGluon (optional)
  CSP     (2 features)      y       y          n
  FBCSP  (12 features)      y       y          n
  BandPower (9 features)    y       y          n

Design choices:
- CSP n_components=2: only 3 EEG channels, so 2 is the practical max.
- FBCSP pipelines require FilterBankLeftRightImagery paradigm (4D data), while
  others use LeftRightImagery (3D data). We run separate evaluations and concat.
- BandPower extracts spectral power in mu/low-beta/high-beta per channel via
  Welch's method, yielding 3 channels x 3 bands = 9 tabular features.
- AutoGluon wraps TabularPredictor (medium_quality, 10s time limit per fit).
  Set USE_AUTOGLUON = True to enable (adds ~2h to runtime).
- n_jobs=1 to avoid conflicts with TabPFN's internal compute.
"""

# %%
import pandas as pd
from mne.decoding import CSP
from moabb import set_log_level
from moabb.datasets import BNCI2014_004
from moabb.evaluations import CrossSessionEvaluation, WithinSessionEvaluation
from moabb.paradigms import FilterBankLeftRightImagery, LeftRightImagery
from moabb.pipelines.utils import FilterBank
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.pipeline import make_pipeline
from tabpfn import TabPFNClassifier

from utils import (
    RESULTS_DIR,
    AutoGluonClassifier,
    BandPowerTransformer,
    ensure_dirs,
    plot_csp_patterns,
    plot_results,
    print_summary,
    run_benchmark,
    shap_analysis,
)

# %%
# == Configuration =====================================================================
set_log_level("info")
ensure_dirs()
RANDOM_STATE = 42
N_JOBS = 1
OVERWRITE = False
N_CSP_COMPONENTS = 2
USE_AUTOGLUON = False  # Set to True to include AutoGluon pipelines (~2h extra)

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
    "BandPower+LDA": make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        LDA(),
    ),
    "BandPower+TabPFN": make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        TabPFNClassifier(),
    ),
}

# FBCSP: select top features via mutual information to discard noisy bands.
# The original FBCSP (Ang et al., 2008) includes this step; without it,
# uninformative high-frequency bands dilute the discriminative CSP features.
FBCSP_K = 2 * N_CSP_COMPONENTS  # keep top-k from 6 bands × N_CSP_COMPONENTS

pipelines_filterbank = {
    "FBCSP+LDA": make_pipeline(
        FilterBank(estimator=CSP(n_components=N_CSP_COMPONENTS)),
        SelectKBest(mutual_info_classif, k=FBCSP_K),
        LDA(),
    ),
    "FBCSP+TabPFN": make_pipeline(
        FilterBank(estimator=CSP(n_components=N_CSP_COMPONENTS)),
        SelectKBest(mutual_info_classif, k=FBCSP_K),
        TabPFNClassifier(),
    ),
}

if USE_AUTOGLUON:
    pipelines_standard["CSP+AutoGluon"] = make_pipeline(
        CSP(n_components=N_CSP_COMPONENTS),
        AutoGluonClassifier(),
    )
    pipelines_standard["BandPower+AutoGluon"] = make_pipeline(
        BandPowerTransformer(sfreq=250.0),
        AutoGluonClassifier(),
    )
    pipelines_filterbank["FBCSP+AutoGluon"] = make_pipeline(
        FilterBank(estimator=CSP(n_components=N_CSP_COMPONENTS)),
        SelectKBest(mutual_info_classif, k=FBCSP_K),
        AutoGluonClassifier(),
    )

# %%
# == Run evaluations ===================================================================
n_std = len(pipelines_standard)
n_fb = len(pipelines_filterbank)
all_results = []

print("=" * 60)
print(f"Running WithinSession — standard paradigm ({n_std} pipelines)")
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
print(f"Running WithinSession — filterbank paradigm ({n_fb} pipelines)")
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
print(f"Running CrossSession — standard paradigm ({n_std} pipelines)")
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
print(f"Running CrossSession — filterbank paradigm ({n_fb} pipelines)")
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
results.to_csv(RESULTS_DIR / "benchmark_004_results.csv", index=False)
print(f"\nResults saved to {RESULTS_DIR / 'benchmark_004_results.csv'}")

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
plot_results(results, PIPELINE_ORDER, prefix="benchmark_004")

# %%
# == CSP spatial patterns ==============================================================
plot_csp_patterns(dataset, paradigm_lr, N_CSP_COMPONENTS, subject=1, prefix="csp_004")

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
