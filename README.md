# GPU Hardware and Software

My project work for the Georgia Tech class CS 8803: GPU Hardware and Software (Fall 2024). The class goes from writing CUDA down to how a GPU schedules and executes it, and the projects follow the same path.

## Projects

| Project | What it is | Stack |
| --- | --- | --- |
| [Bitonic Sort](bitonic-sort) | Parallel integer sort tuned with Nsight Compute. Around 490M elements/s on an L40S, 70 - 80x over `std::sort`. | CUDA, C++ |
| [Warp Scheduling](warp-scheduling) | Greedy Then Oldest and Cache-Conscious Wavefront Scheduling in a cycle level GPU simulator. | C++ |
| [Tensor Cores](tensor-cores) | Execution buffer, tensor latency and register dependency model for compute and tensor instructions in the same simulator. | C++ |
| [Branch Divergence](branch-divergence) | Static analysis over SASS that flags branches which can split a warp. | Python |

Each folder has its own README with the approach and the results.

## What is in here

Only the parts I wrote, plus write-ups of the results. The simulator, the SASS lifter, the traces and the assignment handouts belong to the class, so they are not in this repo. That means the C++ and CUDA sources are excerpts and do not build on their own.

## Acknowledgements

* Prof. Hyesoon Kim and the CS 8803 GPU teaching team
* [MacSim](https://github.com/gthparch/macsim), the simulator the class framework is based on
* Rogers, O'Connor and Aamodt, Cache-Conscious Wavefront Scheduling, MICRO 2012
