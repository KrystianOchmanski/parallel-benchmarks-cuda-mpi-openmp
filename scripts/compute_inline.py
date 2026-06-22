#!/usr/bin/env python3
"""Compute inline numbers for main.tex from results_pipeline_v3.csv."""
import pandas as pd
import numpy as np

df = pd.read_csv("results_pipeline_v3.csv")
df["label"] = df["label"].astype(str)

# Drop first 2 warmup for uniform_100M
df = df.sort_values("timestamp").reset_index(drop=True)
mask = df["dataset"].astype(str).str.startswith("uniform_") & (df["n_elements"] == 100_000_000)
idx = df[mask].groupby("label").head(2).index
df = df.drop(idx).reset_index(drop=True)

def dk(d):
    l = d.lower()
    if l.startswith("uniform_"): return "uniform"
    if l.startswith("heavy_"): return "heavy"
    if l.startswith("threshold_"): return "threshold"
    return "unknown"

df["dk"] = df["dataset"].astype(str).map(dk)

# 1B uniform means
u1b = df[(df["dk"] == "uniform") & (df["n_elements"] == 1_000_000_000)]
m = u1b.groupby("label").agg(
    sort=("sort_ms", "mean"),
    total=("total_ms", "mean"),
    filt=("filter_kept", "mean"),
).sort_index()
print("=== 1B Uniform Means ===")
print(m)

seq_sort = float(m.loc["sequential", "sort"])
omp_sort = float(m.loc["openmp", "sort"])
mpi_sort = float(m.loc["mpi_sample_sort", "sort"])
cuda_sort = float(m.loc["cuda", "sort"])

print(f"\nSort speedup OMP 1B: {seq_sort / omp_sort:.1f}x")
print(f"Sort speedup MPI 1B: {seq_sort / mpi_sort:.1f}x")
print(f"Sort speedup CUDA 1B: {seq_sort / cuda_sort:.1f}x")
print(f"CUDA sort 1B (s): {cuda_sort / 1000:.1f} s")

# Filter speedup OMP for all uniform sizes
for n in [100_000_000, 250_000_000, 500_000_000, 1_000_000_000]:
    sub = df[(df["dk"] == "uniform") & (df["n_elements"] == n)]
    fm = sub.groupby("label")["filter_ms"].mean()
    sp = float(fm.loc["sequential"]) / float(fm.loc["openmp"])
    print(f"Filter speedup OMP {n//1_000_000}M: {sp:.1f}x")

# Post-filter data per MPI rank at 1B
Nf_1b = float(m.loc["sequential", "filt"])
mb_per_rank = Nf_1b / 32 * 4 / 1e6
print(f"\nNf at 1B uniform: {Nf_1b:.0f}")
print(f"MB per MPI rank: {mb_per_rank:.0f} MB")

# DoS ratios at 1B (all distributions)
dos_1b = df[df["n_elements"] == 1_000_000_000].groupby(["dk", "label"])["sort_ms"].mean().unstack(level=0)
for lbl in ["openmp", "mpi_sample_sort", "cuda"]:
    for dist in ["heavy", "threshold"]:
        ratio = dos_1b.loc[lbl, dist] / dos_1b.loc[lbl, "uniform"]
        print(f"DoS ratio {lbl} {dist}: {ratio:.2f}x")

# Validation table prose numbers
print("\n=== Validation Table ===")
print("(see table_validation.tex for exact values)")
