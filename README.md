# GPU Hardware and Software

My projects for the Georgia Tech class [CS 8803](https://omscs.gatech.edu/sites/default/files/documents/2024/Syllabi-CS%208803%20O21%202024-1.pdf): GPU Hardware and Software (Fall 2024).

## Projects

| Project | Description | Stack | Course repo |
| --- | --- | --- | --- |
| [Bitonic Sort](bitonic-sort) | Sorting 10M integers on the GPU, about 490M elements/s on an L40S | CUDA, C++ | |
| [Warp Scheduling](warp-scheduling) | GTO and CCWS warp schedulers in a GPU simulator | C++ | [CS8803_Proj3_frame](https://github.gatech.edu/hkim358/CS8803_Proj3_frame) |
| [Tensor Cores](tensor-cores) | Tensor core model in the same simulator | C++ | [CS8803GPU_Proj4_frame](https://github.gatech.edu/hkim358/CS8803GPU_Proj4_frame/tree/master) |
| [Branch Divergence](branch-divergence) | Finds branches in SASS that can split a warp | Python | [CS8803_GPU_prj5](https://github.gatech.edu/hkim358/CS8803_GPU_prj5/tree/main) |

## Acknowledgements

* Prof. Hyesoon Kim and the CS 8803 GPU teaching team
* [MacSim](https://github.com/gthparch/macsim), the simulator the class framework is based on
* Rogers, O'Connor and Aamodt, Cache-Conscious Wavefront Scheduling, MICRO 2012
