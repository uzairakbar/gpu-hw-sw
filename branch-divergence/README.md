# Warp Branch Divergence Detection

A static analysis pass that finds branches in a CUDA kernel where threads of the same warp can go different ways. It works on SASS, the assembly that NVIDIA GPUs actually run.

Source: [`branchdivergence.py`](branchdivergence.py).

## Why

Threads in a warp execute in lockstep. When a branch condition differs between them, the GPU runs both sides one after the other with part of the warp masked off. Knowing where that can happen is the first step for things like predication or restructuring the kernel.

## How it works

The pass runs inside the SASS lifter used in class, which parses SASS into functions, basic blocks, instructions and operands. Per function:

1. **Traverse the CFG.** Depth first from the entry block, following successor edges.
2. **Def-use table.** For every register, record which instructions write it and which instructions read each of those writes.
3. **Taint the thread index.** `S2R` is the instruction that loads the thread index into a register. That register is the seed, and any register computed from a tainted one becomes tainted as well.
4. **Report.** Every integer compare (`ISETP`) that reads a tainted register sets a predicate that can differ within a warp. Their instruction ids are the output.

Example output for one of the loop kernels (instruction addresses):

```
00a8 00f0 0110 0138 01d8 0228 0238 0270 0288 02b8
```

## Limitations

* The taint is propagated in one pass over the blocks in DFS order. A fixed point iteration would be the proper way to handle dependencies that are carried around a loop back edge.
* The taint is tracked per register name, not per definition, so it over-approximates when a register is reused for something unrelated.
* Only integer compares are considered.

## Running it

The pass is a drop-in for `transform/branchdivergence.py` of the lifter, which is not included here. It needs Python 3 with `llvmlite`:

```
python3 main.py -i test/<kernel>.sass -o out.ll
```
