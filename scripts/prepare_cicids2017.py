#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def norm_col(name: str) -> str:
    return " ".join(str(name).strip().lower().split())


def resolve_columns(columns: list[str]) -> tuple[str, str]:
    normalized = {norm_col(c): c for c in columns}

    fwd_candidates = [
        "total length of fwd packets",
        "total length of forward packets",
        "totlen fwd pkts",
    ]
    bwd_candidates = [
        "total length of bwd packets",
        "total length of backward packets",
        "totlen bwd pkts",
    ]

    fwd = next((normalized[c] for c in fwd_candidates if c in normalized), None)
    bwd = next((normalized[c] for c in bwd_candidates if c in normalized), None)

    if fwd is None or bwd is None:
        raise KeyError("Could not resolve CICIDS columns for total forward/backward packet length")

    return fwd, bwd


def transformed_series(chunk: pd.DataFrame, fwd_col: str, bwd_col: str) -> np.ndarray:
    fwd = pd.to_numeric(chunk[fwd_col], errors="coerce").to_numpy(dtype=np.float64)
    bwd = pd.to_numeric(chunk[bwd_col], errors="coerce").to_numpy(dtype=np.float64)
    total = fwd + bwd
    total[~np.isfinite(total)] = np.nan
    total[total < 0] = np.nan
    return np.log1p(total)


def first_pass(path: Path, chunksize: int) -> tuple[float, float, int, str, str]:
    """Skanuje cały plik wejściowy, aby wyznaczyć poprawne min/max z oryginalnych danych."""
    min_v = math.inf
    max_v = -math.inf
    seen = 0
    fwd_col = None
    bwd_col = None

    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        if fwd_col is None:
            fwd_col, bwd_col = resolve_columns(list(chunk.columns))

        vals = transformed_series(chunk, fwd_col, bwd_col)
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            min_v = min(min_v, float(vals.min()))
            max_v = max(max_v, float(vals.max()))
            seen += int(vals.size)

    if seen == 0:
        raise RuntimeError("No valid CICIDS rows after preprocessing")

    if min_v == max_v:
        max_v = min_v + 1.0

    return min_v, max_v, seen, fwd_col, bwd_col


def second_pass(path: Path, out_path: Path, chunksize: int, target_size: int, min_v: float, max_v: float, fwd_col: str, bwd_col: str) -> int:
    """Zapisuje dane, zapętlając odczyt pliku CSV, aż osiągnie dokładnie target_size."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with out_path.open("wb") as out:
        while written < target_size:
            for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
                vals = transformed_series(chunk, fwd_col, bwd_col)
                vals = vals[np.isfinite(vals)]
                if vals.size == 0:
                    continue

                # Jeśli ten chunk przekroczy limit target_size, przycinamy go
                if written + vals.size > target_size:
                    remains = target_size - written
                    vals = vals[:remains]

                norm = (vals - min_v) / (max_v - min_v)
                norm = np.clip(norm, 0.0, 1.0).astype(np.float32)
                out.write(norm.tobytes(order="C"))
                written += int(norm.size)

                if written >= target_size:
                    break

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CICIDS2017 feature as float32 binary with oversampling")
    parser.add_argument("--input", required=True, help="Input CICIDS CSV path")
    parser.add_argument("--output", required=True, help="Output .bin path")
    parser.add_argument("--chunksize", type=int, default=200000, help="CSV chunk size")
    parser.add_argument("--target-size", type=int, required=True, help="Exact number of float32 elements to output")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    print(f"Phase 1: Scanning input data for min/max range...")
    min_v, max_v, seen, fwd_col, bwd_col = first_pass(in_path, args.chunksize)
    
    print(f"Phase 2: Generating output binary up to {args.target_size} elements...")
    written = second_pass(in_path, out_path, args.chunksize, args.target_size, min_v, max_v, fwd_col, bwd_col)

    print("\n[SUCCESS]")
    print(f"Resolved columns: fwd='{fwd_col}', bwd='{bwd_col}'")
    print(f"Value range after log1p: min={min_v:.6f}, max={max_v:.6f}")
    print(f"Original valid values seen: {seen}")
    print(f"Written float32 values: {written} (File size: {written * 4 / 1024 / 1024:.2f} MB)")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()