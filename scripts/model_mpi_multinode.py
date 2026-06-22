#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def load_mpi_row(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    mpi = df[df["label"] == "mpi_sample_sort"].copy()
    if mpi.empty:
        raise RuntimeError("No mpi_sample_sort rows in breakdown CSV")
    row = mpi.sort_values("n_elements", ascending=False).iloc[0]
    return row


def build_model_rows(row: pd.Series) -> pd.DataFrame:
    total_ms = float(row["total_ms"])
    exchange_ms = float(row.get("h2d_ms", 0.0)) + float(row.get("d2h_ms", 0.0)) + float(row.get("cpu_merge_ms", 0.0))
    non_exchange_ms = max(total_ms - exchange_ms, 0.0)

    scenarios = [
        ("slow", 2.0),
        ("medium", 1.0),
        ("fast", 0.6),
    ]

    rows = []
    for name, scale in scenarios:
        modeled = non_exchange_ms + scale * exchange_ms
        rows.append(
            {
                "scenario": name,
                "scale": scale,
                "dataset": row.get("dataset", "unknown"),
                "n_elements": int(row.get("n_elements", 0)),
                "base_total_ms": total_ms,
                "base_exchange_ms": exchange_ms,
                "base_non_exchange_ms": non_exchange_ms,
                "model_total_ms": modeled,
                "delta_pct": ((modeled - total_ms) / total_ms * 100.0) if total_ms > 0 else 0.0,
            }
        )

    return pd.DataFrame(rows)


def write_tex(df: pd.DataFrame, path: Path) -> None:
    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"  \centering")
    lines.append(r"  \caption{Model-based MPI multi-node sensitivity to communication cost}")
    lines.append(r"  \label{tab:mpi_multinode_model}")
    lines.append(r"  \begin{tabular}{lrrrr}")
    lines.append(r"    \toprule")
    lines.append(r"    \textbf{Scenario} & \textbf{Scale} & \textbf{Model total (ms)} & \textbf{Baseline (ms)} & \textbf{Delta (\%)} \\ \midrule")
    for _, r in df.iterrows():
        lines.append(f"    {r['scenario']} & {r['scale']:.2f} & {r['model_total_ms']:.1f} & {r['base_total_ms']:.1f} & {r['delta_pct']:.1f}\\% \\")
    lines.append(r"    \bottomrule")
    lines.append(r"  \end{tabular}")
    lines.append(r"\end{table}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Model MPI multi-node sensitivity from breakdown CSV")
    parser.add_argument("--input", default="wyniki/results_breakdown.csv", help="Breakdown CSV path")
    parser.add_argument("--out", default="materialy_dodatkowe", help="Output base directory")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_base = Path(args.out)

    row = load_mpi_row(in_path)
    model_df = build_model_rows(row)

    csv_out = out_base / "csv" / "mpi_multinode_model.csv"
    tex_out = out_base / "tabele" / "table_mpi_multinode_model.tex"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(csv_out, index=False)
    write_tex(model_df, tex_out)

    print(f"Wrote: {csv_out}")
    print(f"Wrote: {tex_out}")


if __name__ == "__main__":
    main()
