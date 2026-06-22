# Comparison of Parallel Computing Paradigms (Sequential / OpenMP / MPI / CUDA)

A project accompanying a master's thesis. It contains implementations of the same data
processing pipeline in four computing variants, together with a set of scripts for running
benchmarks, validation on a real-world dataset (CICIDS2017), and result analysis.

The processing pipeline is identical across all implementations and consists of four
stages performed on an array of `float` values:

1. **Map** – transform each element (`x * 2` plus an optional compute loop controlled by
   the `MAP_VARIANT` variable).
2. **Filter** – discard elements `<= 0.5`.
3. **Reduce** – sum the remaining elements.
4. **Sort** – sort the remaining elements in ascending order.

Each implementation measures the timing of every stage and appends a result row to a CSV file.

---

## Repository Structure

### `src/` – benchmark source code

| File | Description |
|------|-------------|
| [src/generate_random_floats.cpp](src/generate_random_floats.cpp) | Generator of deterministic input data (binary `float` file). Modes: `uniform`, `heavy`, `threshold`, `stress`. |
| [src/seq_benchmark.cpp](src/seq_benchmark.cpp) | **Sequential** version (single core, C++ standard library). Reference baseline. |
| [src/openmp_benchmark.cpp](src/openmp_benchmark.cpp) | **OpenMP** version – shared-memory parallelism (CPU multithreading). |
| [src/mpi_benchmark.cpp](src/mpi_benchmark.cpp) | **MPI** version – distributed-memory parallelism (*sample sort* sorting). |
| [src/cuda_benchmark.cu](src/cuda_benchmark.cu) | **CUDA** version – GPU computation (Thrust library). Supports streaming mode for large data. |

### `scripts/` – run and analysis scripts

| File | Description |
|------|-------------|
| [scripts/run_benchmarks.sh](scripts/run_benchmarks.sh) | Main script: generates datasets and runs all four benchmarks for multiple sizes and repetitions. |
| [scripts/run_breakdown.sh](scripts/run_breakdown.sh) | Measures the breakdown of time across individual pipeline phases. |
| [scripts/run_compute_variants.sh](scripts/run_compute_variants.sh) | Runs benchmarks for different compute-intensity variants (`MAP_VARIANT=baseline/medium/high`). |
| [scripts/cuda_compute_variants.sh](scripts/cuda_compute_variants.sh) | GPU-focused variant of the above (CUDA). |
| [scripts/run_cicids_validation.sh](scripts/run_cicids_validation.sh) | External validation on data derived from CICIDS2017. |
| [scripts/prepare_cicids2017.py](scripts/prepare_cicids2017.py) | Processes the raw CICIDS2017 CSV file into a binary `float` file (`log1p` transform, normalization). |
| [scripts/predict.py](scripts/predict.py) | Fits scaling models (`N·logN`, linear) to the measured sort times and extrapolates. |
| [scripts/model_mpi_multinode.py](scripts/model_mpi_multinode.py) | Models MPI behavior in multi-node scenarios (different communication costs). |
| [scripts/compute_inline.py](scripts/compute_inline.py) | Computes the numbers/metrics (speedups, etc.) used directly in the thesis text. |

### `results/` – results

| Path | Description |
|------|-------------|
| [results/results_raw/](results/results_raw/) | Raw benchmark results (CSV) from individual experiments. |
| [results/breakdown_summary.csv](results/breakdown_summary.csv) | Summary of the per-phase time breakdown. |
| [results/cicids_external_validity.csv](results/cicids_external_validity.csv) | Results of the CICIDS2017 validation. |
| [results/compute_variants_summary.csv](results/compute_variants_summary.csv) | Summary of the compute-intensity variants. |
| [results/mpi_multinode_model.csv](results/mpi_multinode_model.csv) | Results of the MPI multi-node model. |

### `CICIDS2017/` – external data

| Path | Description |
|------|-------------|
| [CICIDS2017/](CICIDS2017/) | Raw CSV file from the CICIDS2017 dataset used for external validation. |

---

## Requirements

### Benchmarks (C++ / CUDA)
- A C++ compiler with C++17 support (`g++` / `clang++`).
- OpenMP (usually built into `g++`, the `-fopenmp` flag).
- An MPI implementation (e.g., OpenMPI or MPICH) – the `mpicxx` and `mpirun` commands.
- CUDA Toolkit (`nvcc`) together with the Thrust library – for the GPU version (requires an NVIDIA card).

### Analysis scripts (Python 3)
- `numpy`, `pandas`, `matplotlib`, `scipy`

```bash
pip install numpy pandas matplotlib scipy
```

> The `*.sh` scripts are intended for a Linux (Bash) environment. They assume the presence
> of the compiled binaries in the `bin/` directory.

---

## Compilation

The repository does not include a build system (Makefile) – binaries are compiled manually.
The scripts expect executables in the `bin/` directory with the names:
`gen`, `seq`, `omp`, `mpi`, `cuda`.

```bash
mkdir -p bin

# Data generator
g++ -O3 -std=c++17 src/generate_random_floats.cpp -o bin/gen

# Sequential version
g++ -O3 -std=c++17 src/seq_benchmark.cpp -o bin/seq

# OpenMP version
g++ -O3 -std=c++17 -fopenmp src/openmp_benchmark.cpp -o bin/omp

# MPI version
mpicxx -O3 -std=c++17 src/mpi_benchmark.cpp -o bin/mpi

# CUDA version (adjust -arch to your card's architecture)
nvcc -O3 -std=c++17 src/cuda_benchmark.cu -o bin/cuda
```

---

## Running

### 1. A single benchmark (manually)

First generate the input data, then run the chosen version:

```bash
mkdir -p data

# Generate 100 million uniformly distributed floats
bin/gen 100000000 data/uniform_100000000.bin uniform

# Run the benchmarks (second argument = element limit; 0 = all)
bin/seq data/uniform_100000000.bin 0
OMP_NUM_THREADS=32 bin/omp data/uniform_100000000.bin 0
mpirun -np 32 bin/mpi data/uniform_100000000.bin 0
bin/cuda data/uniform_100000000.bin 0
```

Results are appended to the CSV file indicated by the `RESULTS_CSV` variable
(default `results_pipeline.csv`). The intensity of the Map stage is controlled by the
`MAP_VARIANT` variable (`baseline` | `medium` | `high`).

### 2. Full benchmark suite (script)

```bash
# Defaults: 10 repetitions, 32 threads/processes, sizes 100M–1B, with data generation
./scripts/run_benchmarks.sh

# Examples with options
./scripts/run_benchmarks.sh --omp-threads 16 --mpi-procs 16 --repeats 3
./scripts/run_benchmarks.sh --sizes "100000000 250000000" --clean-csv
./scripts/run_benchmarks.sh --skip-gen   # when the data already exists
```

The remaining scripts (`run_breakdown.sh`, `run_compute_variants.sh`,
`run_cicids_validation.sh`) work analogously – they support the `-h/--help` option.

### 3. Validation on CICIDS2017

```bash
# Prepare the binary data from the raw CSV
python3 scripts/prepare_cicids2017.py \
  "CICIDS2017/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" \
  data/cicids.bin

# Run the validation
./scripts/run_cicids_validation.sh
```

### 4. Result analysis

```bash
python3 scripts/predict.py             # fit scaling models
python3 scripts/model_mpi_multinode.py # MPI multi-node model
python3 scripts/compute_inline.py      # metrics for the thesis text
```

---

## Result Format (CSV)

Each benchmark appends a row with the columns:

```
timestamp, label, input_file, n_elements, n_threads,
load_ms, map_ms, filter_ms, filter_kept, reduce_ms, sum,
sort_ms, total_ms, sort_valid, sort_elements, dataset, map_variant
```

- `label` – computing version (`sequential`, `openmp`, `mpi_sample_sort`, `cuda`),
- `*_ms` – timings of individual stages in milliseconds,
- `sort_valid` – `1` if the sort result is correct (consistency check),
- `map_variant` – the Map stage intensity variant.
