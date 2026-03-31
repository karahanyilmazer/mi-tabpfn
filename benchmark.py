"""
Motor Imagery Classification Benchmark: CSP+LDA vs FBCSP+LDA vs CSP+TabPFN
============================================================================

Dataset: BNCI2014_004 (9 subjects, 5 sessions, 3 EEG channels: C3/Cz/C4)
Task:    Binary classification — left hand vs right hand motor imagery

Design choices:
- CSP n_components=2 because the dataset has only 3 EEG channels. CSP produces
  filter pairs (one maximizing, one minimizing class variance ratio), so 2 is
  the practical maximum for meaningful spatial filters.
- FBCSP requires FilterBankLeftRightImagery (multi-band paradigm), while the
  other pipelines use LeftRightImagery. We run separate evaluations per paradigm
  and concatenate results. Both paradigms default to ROC-AUC scoring.
- TabPFN receives CSP log-variance features (2 features per trial). Despite the
  low dimensionality, TabPFN's in-context learning can still capture non-linear
  decision boundaries that LDA cannot.
- n_jobs=1 to avoid conflicts between joblib parallelism and TabPFN's internal
  compute management.
"""

import warnings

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

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
set_log_level("info")
RANDOM_STATE = 42
N_JOBS = 1
OVERWRITE = False
N_CSP_COMPONENTS = 2

# ---------------------------------------------------------------------------
# Dataset & paradigms
# ---------------------------------------------------------------------------
dataset = BNCI2014_004()

paradigm_lr = LeftRightImagery(fmin=8, fmax=32)
paradigm_fb = FilterBankLeftRightImagery()

# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
pipelines_standard = {
    "CSP+LDA": make_pipeline(
        CSP(n_components=N_CSP_COMPONENTS),
        LDA(),
    ),
    "CSP+TabPFN": make_pipeline(
        CSP(n_components=N_CSP_COMPONENTS),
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


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Run all evaluations
# ---------------------------------------------------------------------------
all_results = []

print("=" * 60)
print("Running WithinSession — CSP+LDA, CSP+TabPFN")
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
print("Running CrossSession — CSP+LDA, CSP+TabPFN")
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

# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------------
results.to_csv("benchmark_results.csv", index=False)
print("\nResults saved to benchmark_results.csv")
