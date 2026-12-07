# Warp Scheduling: GTO and CCWS

Two warp schedulers added to a cycle level GPU simulator (a trimmed down [MacSim](https://github.com/gthparch/macsim) used in class) and compared against the round robin (RR) baseline on trace driven benchmarks.

* [`gto.cpp`](gto.cpp): Greedy Then Oldest
* [`ccws.cpp`](ccws.cpp): Cache-Conscious Wavefront Scheduling

Both files are excerpts of what I wrote. The simulator, configs and traces belong to the class and are not included.

## Greedy Then Oldest

Keep running the warp that ran last. If it is not ready, fall back to the oldest one.

* `core_c::last_scheduled` remembers the last warp a core ran.
* `warp_s::timestamp` is set to the current cycle when a warp is dispatched, and "oldest" is the lowest timestamp in the dispatch queue.

Sticking with one warp keeps its data in the L1 cache instead of cycling every warp through it.

## Cache-Conscious Wavefront Scheduling

Follows Rogers et al., Cache-Conscious Wavefront Scheduling (MICRO 2012). If too many warps share a small L1 cache they evict each other's lines, so CCWS detects that and throttles the number of warps that are allowed to run.

1. **Victim tag array.** When a line is evicted from L1, its tag goes into the VTA of the warp that owned it. This happens in two places: on the core when the running warp causes the eviction, and in the memory response path when the fill arrives for a suspended warp.
2. **Lost locality score.** On an L1 miss the warp probes its own VTA. A hit means it lost a line it needed, and its score is set to `VTA_hits * K_throttle * cutoff / instructions`, never below the base score. The VTA hit counter is kept per core.
3. **Decay.** Every cycle all scores (running, dispatched and suspended warps) drop by one, down to the base score.
4. **Schedule.** Sort the dispatch queue by score, admit warps until the cumulative score passes `running_warps * base_score`, then do round robin over the admitted ones only.

## Results

8 core config, benchmarks from Rodinia and Crystal.

![Misses per 1k instructions](figures/misses_per_1k_instr.png)

![Stall cycles](figures/stall_cycles.png)

* GTO has fewer stall cycles than RR on `nn`, `backprop` and `crystal`, and cuts the L1 misses per 1k instructions on `lavaMD` to about a third. It is slightly worse than RR on `hotspot`.
* CCWS only moves the needle a little on `lavaMD` and is otherwise on top of RR. On these traces the scores rarely get high enough to throttle anything, so it falls back to its round robin baseline.
* Cache heavier benchmarks would be needed to really show what CCWS can do.
