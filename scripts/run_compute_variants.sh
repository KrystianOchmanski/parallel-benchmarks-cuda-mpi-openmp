#!/usr/bin/env bash
set -euo pipefail

REPEATS=1
OMP_THREADS=32
MPI_PROCS=32
SIZES=(100000000 500000000)
DATA_DIR="data"
RESULTS_CSV_DEFAULT="wyniki/results_compute_variants.csv"

detect_available_cpus() {
  if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    echo "${SLURM_CPUS_PER_TASK}"
    return
  fi
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return
  fi
  echo 1
}

cap_threads() {
  local requested="$1"
  local available="$2"
  if [[ "$requested" -gt "$available" ]]; then
    echo "WARNING: requested OMP threads=${requested} > available=${available}; capping to ${available}" >&2
    echo "$available"
  elif [[ "$requested" -lt 1 ]]; then
    echo 1
  else
    echo "$requested"
  fi
}

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --sizes "a b"      Sizes in number of floats (default: "100000000 500000000")
  --repeats N         Repeats per case (default: 1)
  --omp-threads N     OMP thread count (default: 32)
  --mpi-procs N       MPI process count (default: 32)
  --results-csv PATH  Output CSV (default: wyniki/results_compute_variants.csv)
  -h, --help          Show help
EOF
}

RESULTS_CSV="${RESULTS_CSV_DEFAULT}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sizes)
      # shellcheck disable=SC2206
      SIZES=($2)
      shift 2
      ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --omp-threads) OMP_THREADS="$2"; shift 2 ;;
    --mpi-procs) MPI_PROCS="$2"; shift 2 ;;
    --results-csv) RESULTS_CSV="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1"; usage; exit 1 ;;
  esac
done

AVAILABLE_CPUS="$(detect_available_cpus)"
OMP_THREADS="$(cap_threads "$OMP_THREADS" "$AVAILABLE_CPUS")"
export OMP_NUM_THREADS="$OMP_THREADS"
export OMP_DYNAMIC=false

need_bin() {
  local p="$1"
  if [[ ! -x "$p" ]]; then
    echo "ERROR: missing executable: $p" >&2
    exit 1
  fi
}

need_bin bin/gen
need_bin bin/seq
need_bin bin/omp
need_bin bin/mpi
need_bin bin/cuda

mkdir -p "$DATA_DIR"
mkdir -p "$(dirname "$RESULTS_CSV")"

seed_for_uniform() {
  local n="$1"
  echo $((123456789 + 1*1000003 + n/10))
}

for n in "${SIZES[@]}"; do
  in_file="${DATA_DIR}/uniform_${n}.bin"
  expected_bytes=$((n * 4))
  if [[ ! -f "$in_file" ]] || [[ "$(stat -c%s "$in_file" 2>/dev/null || echo 0)" -ne "$expected_bytes" ]]; then
    seed="$(seed_for_uniform "$n")"
    echo "GEN: $in_file"
    bin/gen "$n" "$in_file" uniform "$seed"
  fi

  # Warmup (NOT recorded): primes OS page cache, allocator and CPU clocks.
  # Same backends, same order as the measured runs; CSV output discarded via /dev/null.
  echo "== warmup size=$n (not recorded) =="
  env MAP_VARIANT=baseline RESULTS_CSV=/dev/null bin/seq "$in_file" 0 >/dev/null 2>&1 || true
  env MAP_VARIANT=baseline RESULTS_CSV=/dev/null OMP_NUM_THREADS="$OMP_THREADS" bin/omp "$in_file" 0 >/dev/null 2>&1 || true
  env MAP_VARIANT=baseline RESULTS_CSV=/dev/null mpirun -np "$MPI_PROCS" bin/mpi "$in_file" 0 >/dev/null 2>&1 || true
  env MAP_VARIANT=baseline RESULTS_CSV=/dev/null bin/cuda "$in_file" 0 >/dev/null 2>&1 || true

  for map_variant in baseline medium high; do
    for ((rep=1; rep<=REPEATS; rep++)); do
      echo "== size=$n map_variant=$map_variant rep=$rep/$REPEATS =="
      echo "Using OMP threads: ${OMP_THREADS} (available: ${AVAILABLE_CPUS})"
      MAP_VARIANT="$map_variant" RESULTS_CSV="$RESULTS_CSV" bin/seq "$in_file" 0
      MAP_VARIANT="$map_variant" RESULTS_CSV="$RESULTS_CSV" OMP_NUM_THREADS="$OMP_THREADS" bin/omp "$in_file" 0
      MAP_VARIANT="$map_variant" RESULTS_CSV="$RESULTS_CSV" mpirun -np "$MPI_PROCS" bin/mpi "$in_file" 0
      MAP_VARIANT="$map_variant" RESULTS_CSV="$RESULTS_CSV" bin/cuda "$in_file" 0
    done
  done
done

echo "DONE: $RESULTS_CSV"
