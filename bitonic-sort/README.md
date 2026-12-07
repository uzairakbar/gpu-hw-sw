# Bitonic Sort in CUDA

Parallel integer sort on the GPU, tuned with the Nsight Compute profiler. Source: [`bitonic_sort.cu`](bitonic_sort.cu).

## Why bitonic sort

A plain parallel merge sort halves the number of active threads at every level, and the last merge is basically serial. A bitonic sorting network does the same number of compare-exchanges at every step, so every step keeps `n/2` threads busy.

## What I did

Each step below was measured on 10M integers.

| Step | Change | Effect |
| --- | --- | --- |
| 1 | Baseline: one kernel launch per compare-exchange step, everything in global memory | kernel time 26 ms (L40S) |
| 2 | Once a sub-sequence fits in a thread block, load it into shared memory and finish the remaining steps of the stage in one launch | kernel time 26 ms → 16 ms |
| 3 | Pin the input buffer before the host to device copy | H2D 7 ms → 3.5 ms |
| 4 | Pin the output buffer while the sort kernels are still running on their stream | D2H 14 ms → 1.5 ms |

Other details:

* The array is padded to the next power of two on the device. The padding is zeros at the front, which works because the inputs are non-negative, so the result is just the tail of the sorted array.
* Each thread owns exactly one compare-exchange pair per step, so there are no idle threads and no branching on "is this my pair".

## Results

10M integers, against `std::sort` on the CPU.

| | L40S | H100 |
| --- | --- | --- |
| Million elements / s | 493 | 616 |
| Achieved occupancy | 91.8 % | 88.8 % |
| Memory throughput | 74.5 % | 46.3 % |
| Kernel time | 10 - 15 ms | 10 - 15 ms |
| H2D / D2H | 3.5 ms / 1.5 ms | 3.5 ms / 1.5 ms |
| Speedup over CPU | 70 - 80x | 75 - 85x |

## Running it

The file here has the kernels, the launch loop and the transfer code (`sortOnDevice`). The `main()` with the timing and the correctness check is the class harness, which I have left out, so the file does not build on its own. With a harness around it:

```
nvcc -x cu kernel.cu
./a.out 10000000
```
