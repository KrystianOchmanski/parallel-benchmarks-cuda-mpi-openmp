#!/usr/bin/env bash
set -euo pipefail

OMP_THREADS=32
MPI_PROCS=32
SIZES=(100000000 500000000)
REPEATS=1
DATA_DIR="data"
CUDA_FORCE_STREAMING=0
CUDA_CHUNK_ELEMENTS=0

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
BREAKDOWN_CSV_DEFAULT="wyniki/results_breakdown.csv"
RESULTS_CSV_DEFAULT="wyniki/results_breakdown_pipeline.csv"

usage() {
  cat <<EOF
Usage: $0 [options]

Options:
  --sizes "a b"       Sizes in floats (default: "100000000 500000000")
  --repeats N         Repeats per case (default: 1)
  --omp-threads N     OMP thread count (default: 32)
  --mpi-procs N       MPI process count (default: 32)
  --breakdown-csv P   Breakdown CSV path (default: wyniki/results_breakdown.csv)
  --results-csv P     Pipeline CSV path (default: wyniki/results_breakdown_pipeline.csv)
  --cuda-force-streaming  Force CUDA streaming mode (0/1, default: 0)
  --cuda-chunk-elements N CUDA chunk size in elements for streaming mode (default: 0=auto)
  -h, --help          Show help
EOF
}

BREAKDOWN_CSV="${BREAKDOWN_CSV_DEFAULT}"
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
    --breakdown-csv) BREAKDOWN_CSV="$2"; shift 2 ;;
    --results-csv) RESULTS_CSV="$2"; shift 2 ;;
    --cuda-force-streaming) CUDA_FORCE_STREAMING="$2"; shift 2 ;;
    --cuda-chunk-elements) CUDA_CHUNK_ELEMENTS="$2"; shift 2 ;;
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
mkdir -p "$(dirname "$BREAKDOWN_CSV")"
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

  for ((rep=1; rep<=REPEATS; rep++)); do
    echo "== breakdown size=$n rep=$rep/$REPEATS =="
    echo "Using OMP threads: ${OMP_THREADS} (available: ${AVAILABLE_CPUS})"
    MAP_VARIANT=baseline BREAKDOWN_CSV="$BREAKDOWN_CSV" RESULTS_CSV="$RESULTS_CSV" bin/seq "$in_file" 0
    MAP_VARIANT=baseline BREAKDOWN_CSV="$BREAKDOWN_CSV" RESULTS_CSV="$RESULTS_CSV" OMP_NUM_THREADS="$OMP_THREADS" bin/omp "$in_file" 0
    MAP_VARIANT=baseline BREAKDOWN_CSV="$BREAKDOWN_CSV" RESULTS_CSV="$RESULTS_CSV" mpirun -np "$MPI_PROCS" bin/mpi "$in_file" 0
    if [[ "$CUDA_FORCE_STREAMING" == "1" ]]; then
      echo "CUDA run: forced streaming, chunk_elements=${CUDA_CHUNK_ELEMENTS}"
      MAP_VARIANT=baseline CUDA_FORCE_STREAMING=1 BREAKDOWN_CSV="$BREAKDOWN_CSV" RESULTS_CSV="$RESULTS_CSV" bin/cuda "$in_file" 0 "$CUDA_CHUNK_ELEMENTS"
    else
      MAP_VARIANT=baseline BREAKDOWN_CSV="$BREAKDOWN_CSV" RESULTS_CSV="$RESULTS_CSV" bin/cuda "$in_file" 0
    fi
  done
done

echo "DONE breakdown: $BREAKDOWN_CSV"
