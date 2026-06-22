for rep in 1 2 3 4 5; do
  echo "=== REPEAT ${rep}/5 ==="
  for n in 100000000 500000000; do
    for v in baseline medium high; do
      if [[ "$n" == "500000000" ]]; then
        MAP_VARIANT="$v" \
        CUDA_FORCE_STREAMING=1 \
        RESULTS_CSV="wyniki/results_compute_variants.csv" \
        bin/cuda "data/uniform_${n}.bin" 0 4000000
      else
        MAP_VARIANT="$v" \
        RESULTS_CSV="wyniki/results_compute_variants.csv" \
        bin/cuda "data/uniform_${n}.bin" 0
      fi
    done
  done
done