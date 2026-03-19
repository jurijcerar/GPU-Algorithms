# GPU Algorithms: Histogram, RLE, Radix Sort

CUDA and Thrust implementations of three parallel algorithms, benchmarked across input sizes from 2^16 to 2^28 elements.

## Structure

```
histogram/   – shared-memory atomic histogram
rle/         – run-length encoding via parallel compaction (uses chag::pp)
sort/        – radix sort with three Thrust execution policies
```

Each subdirectory has:
- `cuda_impl/` – hand-written CUDA kernel
- `thrust_impl/` – Thrust-based implementation
- `tools/` – input generation, benchmarking, and plotting scripts
- `measurements/` – raw timing results (ms) from the benchmark runs

## Requirements

- CUDA toolkit (nvcc)
- g++
- Python 3 with numpy and matplotlib (for tools)

## Build & Run

```bash
cd histogram   # or rle, sort
make cuda      # builds cuda_impl/cuda
make thrust    # builds thrust_impl/thrust (sort: thrust_1/2/3)
make test      # quick correctness check
```

### Generate test data

```bash
# histogram
cd histogram/tools && python bench.py

# rle
cd rle/tools && python gen_input.py

# sort
cd sort/tools && python gen_input.py
```

Test data files are not tracked; regenerate them before benchmarking.

### Benchmark

```bash
make bench_cuda
make bench_thrust   # sort: bench_thrust_1 / bench_thrust_2 / bench_thrust_3
```

Timing output goes to stdout (ms per run, 10 iterations).

### Plot results

```bash
cd histogram/tools && python plot.py
cd rle/tools      && python plot.py
cd sort/tools     && python plot.py
```

## Notes

- The RLE CUDA implementation depends on the bundled `chag::pp` prefix-sum library (`rle/cuda_impl/chag/`).
- Sort's three Thrust policies correspond to `thrust::device`, `thrust::cuda::par`, and a custom stream-based policy, compiled via `-D POLICY_1/2/3`.
