#!/usr/bin/env bash
set -euo pipefail

RESULTS_CSV_DEFAULT="wyniki/results_cicids2017.csv"
OMP_THREADS=32
MPI_PROCS=32
SIZES=(10000000 50000000)
REPEATS=1
DATA_DIR="data"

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
  --sizes "a b"       Sizes in number of rows prepared as .bin
  --repeats N         Repeats per case (default: 1)
  --omp-threads N     OMP thread count (default: 32)
  --mpi-procs N       MPI process count (default: 32)
  --results-csv PATH  Output CSV (default: wyniki/results_cicids2017.csv)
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

need_bin bin/seq
need_bin bin/omp
need_bin bin/mpi
need_bin bin/cuda

mkdir -p "$DATA_DIR"
mkdir -p "$(dirname "$RESULTS_CSV")"

for n in "${SIZES[@]}"; do
  out_file="${DATA_DIR}/cicids2017_${n}.bin"
  
  if [[ ! -f "$out_file" ]]; then
    echo "WARNING: Plik wejściowy ${out_file} nie istnieje! Pomijam ten rozmiar..."
    continue
  fi

  for ((rep=1; rep<=REPEATS; rep++)); do
    echo "Running CICIDS validation on ${out_file} (rep ${rep}/${REPEATS})"
    echo "Using OMP threads: ${OMP_THREADS} (available: ${AVAILABLE_CPUS})"

    MAP_VARIANT=baseline RESULTS_CSV="$RESULTS_CSV" bin/seq "$out_file" 0
    MAP_VARIANT=baseline RESULTS_CSV="$RESULTS_CSV" OMP_NUM_THREADS="$OMP_THREADS" bin/omp "$out_file" 0
    MAP_VARIANT=baseline RESULTS_CSV="$RESULTS_CSV" mpirun -np "$MPI_PROCS" bin/mpi "$out_file" 0
    MAP_VARIANT=baseline RESULTS_CSV="$RESULTS_CSV" bin/cuda "$out_file" 0
  done
done

echo "DONE: $RESULTS_CSV"