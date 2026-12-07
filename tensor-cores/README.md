# Modeling Tensor Cores

An execution model for compute and tensor instructions in a cycle level GPU simulator (a trimmed down [MacSim](https://github.com/gthparch/macsim) used in class), evaluated on single precision and half precision GEMM traces.

Source: [`tensor_core.cpp`](tensor_core.cpp). It is an excerpt of what I wrote. The simulator, configs and traces belong to the class and are not included.

## What I did

**Compute core (CC).** Compute instructions used to retire in the cycle they were issued. Now:

* `is_compute` checks the opcode against the list of compute instructions.
* Each compute instruction goes into a per-core execution buffer with its completion cycle (`current cycle + latency`).
* The buffer has a limited width. If it is full the warp stalls for the cycle.
* Entries leave the buffer once their completion cycle has passed.

**Tensor core (TC).** On top of that:

* Half precision instructions (opcode starting with `H`) get a configurable tensor latency, everything else takes one cycle.
* A warp may not issue an instruction that reads a register which one of its own in-flight instructions still has to write. `check_dependency` compares the source registers against the destination registers in the buffer, for the same warp only.
* Round robin was changed to skip warps that are blocked on such a dependency.

## Results

`gemm_half` (the tensor core workload), sweeping tensor latency and execution width. Size and opacity of the bubbles follow the value of the metric.

![Latency and execution width sweep](figures/latency_width_sweep.png)

| Core | Latency (cycles) | Execution width | Benchmark | Cycles | Instructions retired | Stall cycles |
| --- | --- | --- | --- | --- | --- | --- |
| CC | 64 | 8 | `gemm_float` | 109220 | 485376 | 362254 |
| CC | 64 | 8 | `gemm_half` | 68512 | 254208 | 277680 |
| TC | 32 | 2 | `gemm_half` | 68713 | 254208 | 278940 |
| TC | 32 | 16 | `gemm_half` | 68713 | 254208 | 278940 |
| TC | 64 | 8 | `gemm_half` | 69344 | 254208 | 283688 |
| TC | 128 | 2 | `gemm_half` | 71404 | 254208 | 300236 |
| TC | 128 | 16 | `gemm_half` | 71402 | 254208 | 300381 |

`gemm_float` has no tensor instructions, so its numbers are the same in every configuration.

* Half precision GEMM finishes in far fewer cycles than the float version in every configuration (about 69k vs 109k).
* Latency matters: going from 128 to 32 cycles removes around 7 % of the stall cycles.
* Execution width barely matters. My read is that the round robin scheduler is the bottleneck: the core is under-used no matter how wide the buffer is.
* I did not run GTO or CCWS here, but I would expect both to keep the core busier than round robin, which should make the tensor core more sensitive to execution width.
