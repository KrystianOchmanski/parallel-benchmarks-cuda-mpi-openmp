#!/usr/bin/env bash
set -euo pipefail

# Runs seq/omp/mpi/cuda benchmarks for multiple datasets and sizes.
# Also (optionally) generates the input datasets deterministically.
#
# Assumptions:
# - Binaries exist: bin/gen, bin/seq, bin/omp, bin/mpi, bin/cuda
# - Benchmarks append to results_pipeline.csv in the current directory.
#
# Usage examples:
#   ./scripts/run_benchmarks.sh
#   ./scripts/run_benchmarks.sh --omp-threads 32 --mpi-procs 32 --repeats 3
#   ./scripts/run_benchmarks.sh --clean-csv
#   ./scripts/run_benchmarks.sh --skip-gen

REPEATS=10
OMP_THREADS=32
MPI_PROCS=32
CLEAN_CSV=0
SKIP_GEN=0
DATA_DIR="data"
RESULTS_CSV="results_pipeline.csv"
LOG_DIR="logs"

# Default sizes (number of floats)
SIZES=(100000000 250000000 500000000 1000000000)

# Generator parameters (match your paper/experiment defaults)
HEAVY_HOT_K=1024
HEAVY_P=0.95
THRESH_EPS=1e-4
BASE_SEED=123456789

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --repeats N         Number of repeats per case (default: ${REPEATS})
  --omp-threads N     OMP_NUM_THREADS value (default: ${OMP_THREADS})
  --mpi-procs N       mpirun -np value (default: ${MPI_PROCS})
  --clean-csv         Remove ${RESULTS_CSV} before running
  --skip-gen          Do not generate datasets (assume files already exist)
  --sizes "a b c"      Override sizes (floats) e.g. "100000000 250000000"
  -h, --help          Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repeats) REPEATS="$2"; shift 2;;
    --omp-threads) OMP_THREADS="$2"; shift 2;;
    --mpi-procs) MPI_PROCS="$2"; shift 2;;
    --clean-csv) CLEAN_CSV=1; shift;;
    --skip-gen) SKIP_GEN=1; shift;;
    --sizes)
      # shellcheck disable=SC2206
      SIZES=($2)
      shift 2
      ;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown option: $1"; usage; exit 1;;
  esac
done

need_bin() {
  local p="$1"
  if [[ ! -x "$p" ]]; then
    echo "ERROR: missing executable: $p" >&2
    exit 1
  fi
}

need_bin bin/seq
need_bin bin/omp
need_bin bin/mpi
need_bin bin/cuda

if [[ "$SKIP_GEN" -eq 0 ]]; then
  need_bin bin/gen
fi

mkdir -p "$DATA_DIR"
mkdir -p "$LOG_DIR"

if [[ "$CLEAN_CSV" -eq 1 ]]; then
  rm -f "$RESULTS_CSV"
fi

# Returns 0 if file exists and has expected size in bytes.
file_has_size() {
  local path="$1"
  local expected_bytes="$2"
  [[ -f "$path" ]] || return 1
  local actual
  actual=$(stat -c%s "$path" 2>/dev/null || echo 0)
  [[ "$actual" -eq "$expected_bytes" ]]
}

seed_for() {
  local mode="$1"
  local n="$2"
  local mode_id=0
  case "$mode" in
    uniform) mode_id=1;;
    heavy) mode_id=2;;
    threshold) mode_id=3;;
    *) mode_id=9;;
  esac
  # Deterministic seed per (mode, size)
  echo $((BASE_SEED + mode_id*1000003 + n/10))
}

maybe_generate() {
  local n="$1"
  local out="$2"
  local mode="$3"
  shift 3
  local expected_bytes=$((n * 4))

  if file_has_size "$out" "$expected_bytes"; then
    echo "OK: dataset exists: $out ($n floats)"
    return 0
  fi

  if [[ "$SKIP_GEN" -eq 1 ]]; then
    echo "ERROR: missing dataset (and --skip-gen set): $out" >&2
    exit 1
  fi

  echo "GEN: $out ($n floats, mode=$mode)"
  bin/gen "$n" "$out" "$mode" "$@"
}

run_case() {
  local name="$1"
  local log_path="$2"
  shift 2
  local cmd=("$@")

  echo "---- $name ----"
  {
    echo "[meta] name=$name"
    echo "[meta] pwd=$(pwd)"
    echo "[meta] ts=$(date -Is 2>/dev/null || date)"
    echo "[meta] host=$(hostname 2>/dev/null || echo unknown)"
    echo "[meta] omp_num_threads=${OMP_NUM_THREADS:-unset}"
    echo "[meta] omp_proc_bind=${OMP_PROC_BIND:-unset} omp_places=${OMP_PLACES:-unset}"
    echo "[meta] governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
    echo "[meta] mpirun=$(mpirun --version 2>/dev/null | head -n1 || echo unknown)"
    echo -n "[cmd]"
    printf " %q" "${cmd[@]}"
    echo
    echo
  } >"$log_path"

  if ! "${cmd[@]}" >>"$log_path" 2>&1; then
    echo "ERROR: $name failed. Log: $log_path" >&2
    echo "---- $name (log) ----" >&2
    cat "$log_path" >&2
    return 1
  fi

  echo "---- $name (log) ----"
  cat "$log_path"
}

# Generate and run for each size + mode
for n in "${SIZES[@]}"; do
  # Filenames include size so 'dataset' column in CSV disambiguates.
  uniform_file="${DATA_DIR}/uniform_${n}.bin"
  heavy_file="${DATA_DIR}/heavy_${n}.bin"
  threshold_file="${DATA_DIR}/threshold_${n}.bin"

  u_seed=$(seed_for uniform "$n")
  h_seed=$(seed_for heavy "$n")
  t_seed=$(seed_for threshold "$n")

  maybe_generate "$n" "$uniform_file" uniform "$u_seed"
  maybe_generate "$n" "$heavy_file" heavy "$HEAVY_HOT_K" "$HEAVY_P" "$h_seed"
  maybe_generate "$n" "$threshold_file" threshold "$THRESH_EPS" "$t_seed"

  for input in "$uniform_file" "$heavy_file" "$threshold_file"; do
    base=$(basename "$input")

    # Warmup (NOT recorded): primes OS page cache, allocator and CPU clocks.
    # Same backends, same order as the measured runs; CSV output discarded via /dev/null.
    echo "-------- warmup size=$n file=$base (not recorded) --------"
    env RESULTS_CSV=/dev/null bin/seq "$input" 0 >/dev/null 2>&1 || true
    env RESULTS_CSV=/dev/null OMP_NUM_THREADS="$OMP_THREADS" bin/omp "$input" 0 >/dev/null 2>&1 || true
    env RESULTS_CSV=/dev/null mpirun -np "$MPI_PROCS" bin/mpi "$input" 0 >/dev/null 2>&1 || true
    env RESULTS_CSV=/dev/null bin/cuda "$input" 0 >/dev/null 2>&1 || true

    for ((rep=1; rep<=REPEATS; rep++)); do
      echo "======== size=$n file=$base rep=$rep/$REPEATS ========"

      ts=$(date +%Y%m%d_%H%M%S_%N 2>/dev/null || date +%Y%m%d_%H%M%S)
      log_prefix="${LOG_DIR}/n${n}_${base}_rep${rep}_${ts}"

      run_case "seq"  "${log_prefix}_seq.log"  bin/seq  "$input" 0
      run_case "omp"  "${log_prefix}_omp.log"  env OMP_NUM_THREADS="$OMP_THREADS" bin/omp "$input" 0
      run_case "mpi"  "${log_prefix}_mpi.log"  mpirun -np "$MPI_PROCS" bin/mpi "$input" 0
      run_case "cuda" "${log_prefix}_cuda.log" bin/cuda "$input" 0

      echo
    done
  done
done

echo "DONE. Results appended to ${RESULTS_CSV}";
