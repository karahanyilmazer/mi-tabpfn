import pandas as pd

for name, path in [
    ("BNCI2014_004 (3 EEG channels)", "results/benchmark_004_results.csv"),
    ("BNCI2014_001 (22 EEG channels)", "results/benchmark_001_results.csv"),
]:
    df = pd.read_csv(path)

    print(f"### {name}")
    print()
    for ev in ["WithinSession", "CrossSession"]:
        subset = df[df.evaluation == ev]
        summary = (
            subset.groupby("pipeline")["score"]
            .agg(["mean", "std"])
            .round(3)
            .sort_values("mean", ascending=False)
        )
        summary.columns = ["Mean ROC-AUC", "Std"]

        # Markdown table
        print(f"**{ev}**")
        print()
        print("| Rank | Pipeline | Mean ROC-AUC | Std |")
        print("|------|----------|-------------|-----|")
        for i, (pipe, row) in enumerate(summary.iterrows(), 1):
            print(f"| {i} | {pipe} | {row['Mean ROC-AUC']:.3f} | {row['Std']:.3f} |")
        print()
