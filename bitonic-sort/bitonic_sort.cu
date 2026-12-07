// Bitonic sort on the GPU.
//
// The sorting network is run with two kernels. Compare-exchange steps whose
// stride is larger than a thread block go through global memory, one kernel
// launch per step. As soon as the stride fits in a block, a second kernel
// pulls the data into shared memory and finishes all the remaining steps of
// that stage in a single launch.
//
// This file holds the kernels, the launch loop and the host side transfer
// code. The timing / verification harness that calls sortOnDevice() comes
// from the class and is not part of this repo.

#include <cstdint>
#include <cuda_runtime.h>
#include "device_launch_parameters.h"

#define SHARED_MEMORY_SIZE 2048
#define THREADS_PER_BLOCK 256


// Bitonic sort needs a power of two, so the input is padded up to one.
int nextPowerOfTwo(int n) {
    if (n <= 1) return 1;

    // Decrease n by 1 to handle cases where n is already a power of two
    n--;

    // Set all bits to the right of the leftmost bit
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;

    // Return the next power of two
    return n + 1;
}


// One compare-exchange step in global memory.
//   size:         length of the sub-sequence being split in this step
//   originalSize: length of the bitonic sequence being merged in this stage
// Every thread owns exactly one (startIdx, endIdx) pair, so no thread idles.
__global__ void SortKernel(int* array, uint64_t size, uint64_t originalSize)
{
    uint64_t threadId = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t step = size >> 1;
    uint64_t startIdx = (threadId / step) * size + (threadId % step);
    uint64_t endIdx = startIdx + step;

    // even chunks are sorted ascending, odd chunks descending
    bool direction = ((threadId / (originalSize / 2)) & 1) != 0;

    int a = array[startIdx];
    int b = array[endIdx];
    if (direction ? (a < b) : (a > b))
    {
        array[startIdx] = b;
        array[endIdx] = a;
    }
}


// All the remaining steps of a stage, done in shared memory.
// Called once the sub-sequences fit in the 2 * blockDim.x elements that a
// block owns: load them once, run size, size/2, ..., 2 locally, write back.
__global__ void SortKernelShared(int* array, uint64_t size, uint64_t originalSize, int numThreads)
{
    uint64_t GlobalThreadId = (blockIdx.x * blockDim.x) + threadIdx.x;
    uint64_t step = size >> 1;

    // false is down, true is up
    bool direction = ((GlobalThreadId / (originalSize / 2)) % 2) == 0 ? false : true;
    __shared__ int sharedArr[SHARED_MEMORY_SIZE]; // Cannot exceed this without going over 48k

    int localIdx = threadIdx.x;
    uint64_t globalIdx = GlobalThreadId;
    uint64_t endIdx, startIdx;

    // Load Data from Global -> Shared
    startIdx = ((localIdx / step) * size) + (localIdx % step);
    uint64_t GlobalStartIdx = ((globalIdx / step) * size) + (globalIdx % step);
    sharedArr[startIdx] = array[GlobalStartIdx];
    sharedArr[startIdx + step] = array[GlobalStartIdx + step];

    // Begin operation
    uint64_t stageSize = size;
    uint64_t stageStep = stageSize >> 1;

    for (; stageSize > 1; stageSize >>= 1, stageStep >>= 1)
    {
        startIdx = ((localIdx / stageStep) * stageSize) + (localIdx % stageStep);
        endIdx = startIdx + stageStep;

        int a = sharedArr[startIdx];
        int b = sharedArr[endIdx];
        if (direction ? (a < b) : (a > b))
        {
            sharedArr[startIdx] = b;
            sharedArr[endIdx] = a;
        }

        // Wait for all threads to finish before continuing to the next level
        __syncthreads();
    }

    // Write back Shared -> Global
    startIdx = ((localIdx / step) * size) + (localIdx % step);
    GlobalStartIdx = ((globalIdx / step) * size) + (globalIdx % step);
    array[GlobalStartIdx] = sharedArr[startIdx];
    array[GlobalStartIdx + step] = sharedArr[startIdx + step];
}


// Launch loop: stages of length 2, 4, ..., size, each one split down to 2.
void bitonicSort(int* d_arr, int size, cudaStream_t stream) {
    int maxThreads = THREADS_PER_BLOCK;
    int maxBlocks = ((size / 2) + maxThreads - 1) / maxThreads;

    dim3 threads(maxThreads, 1);
    dim3 blocks(maxBlocks, 1);

    for (uint64_t stageSize = 2; stageSize <= size; stageSize <<= 1)
    {
        for (uint64_t stepSize = stageSize; stepSize > 1; stepSize >>= 1)
        {
            if (stepSize <= maxThreads)
            {
                // fits in a block: finish the stage in shared memory
                SortKernelShared<<<blocks, threads, 0, stream>>>(d_arr, stepSize, stageSize, maxThreads);
                break;
            }
            else
            {
                SortKernel<<<blocks, threads, 0, stream>>>(d_arr, stepSize, stageSize);
            }
        }
    }
}


// Host side: copy in, sort, copy out.
// Inputs are non-negative, so zero padding at the front stays at the front
// after sorting and the real data is simply the tail of the device array.
void sortOnDevice(int* arrCpu, int* arrSortedGpu, int size) {
    // ---- host to device ----
    // pinned host memory roughly halves the copy time
    cudaHostRegister(arrCpu, size * sizeof(int), cudaHostRegisterDefault);

    int paddedSize = nextPowerOfTwo(size);

    int* d_arr;
    cudaMalloc(&d_arr, paddedSize * sizeof(int));

    // pad zeros
    cudaMemset(d_arr, 0, (paddedSize - size) * sizeof(int));

    cudaMemcpy(d_arr + (paddedSize - size), arrCpu, size * sizeof(int), cudaMemcpyHostToDevice);

    // ---- sort ----
    cudaStream_t streamingSort;
    cudaStreamCreate(&streamingSort);

    bitonicSort(d_arr, paddedSize, streamingSort);

    // the launches above are asynchronous, so the output buffer gets pinned
    // while the GPU is still busy sorting
    cudaHostRegister(arrSortedGpu, size * sizeof(int), cudaHostRegisterDefault);

    cudaStreamSynchronize(streamingSort);

    // ---- device to host ----
    cudaMemcpy(arrSortedGpu, d_arr + (paddedSize - size), size * sizeof(int), cudaMemcpyDeviceToHost);
}
