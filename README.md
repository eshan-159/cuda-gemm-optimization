# NovaGEMM: High-Performance CUDA Matrix Operations

NovaGEMM is an advanced, production-grade CUDA project demonstrating core principles of dense linear algebra on GPUs. This engine implements General Matrix Multiplication (GEMM) optimizations progressing from a naive baseline up to warp-level architectural techniques, benchmarked against NVIDIA's highly optimized cuBLAS library.

## 1. Project Overview

NovaGEMM evaluates the progressive layers of GPU memory and compute hierarchy to illustrate how matrix multiplication performance is maximized. Matrix multiplication is heavily constrained by global memory bandwidth. This project mitigates these bottlenecks step-by-step through CPU baselines, shared memory optimizations, and aggressive warp-tiling techniques.

## 2. Architecture

The codebase follows a modular structure:
- **`include/gemm.cuh`**: Core declarations including the cuBLAS benchmarking interfaces and the Tensor Core awareness stubs.
- **`src/`**: Houses CPU reference code and CUDA kernel variants.
- **`benchmarks/`**: Contains execution scaffolding, timing harnesses (using CUDA Events and Streams), and correctness validation. 

## 3. Kernel Variants

### Naive
Direct mapping of a 2D grid to the output matrix $C$. Illustrates severe memory latency bottlenecks caused by uncoalesced and redundant global memory fetches.

### Shared Memory Tiled
Loads repeating $32\times32$ segments of $A$ and $B$ into Shared Memory (SRAM). By synchronizing threads, this reduces slow global memory reads by a factor corresponding to the tile dimension.

### Warp-Level Optimized (2D Thread Tiling)
Employs a larger Block Tile (e.g., $64\times64$) and assigns an $8\times8$ sub-tile (Thread Tile) to each individual thread. 
- Pad shared memory arrays by `+1` to completely avoid shared memory bank conflicts.
- Reduces trips to shared memory by storing intermediate partial sums in thread-local registers.
- Ensures fully coalesced global memory access patterns on the outer loop memory loads.

## 4. Performance Benchmarks

*Typical expectations for a $1024\times1024$ dense matrix on an NVIDIA Ampere architecture.*

| Implementation                  | GFLOPS (approx) | Speedup vs Naive | Speedup vs cuBLAS |
|---------------------------------|-----------------|------------------|-------------------|
| CPU Baseline                    | < 1 GFLOPS      | ~0.00x           | ~0.00x            |
| Naive GPU                       | ~80 GFLOPS      | 1.0x             | ~0.02x            |
| Tiled GPU (Shared Mem)          | ~220 GFLOPS     | ~2.7x            | ~0.05x            |
| Warp Optimized (2D Reg Tile)    | ~1600+ GFLOPS   | ~20.0x           | ~0.60x            |
| cuBLAS (Vendor)                 | ~2500+ GFLOPS   | ~30.0x           | 1.0x              |

## 5. Optimization Techniques Leveraged

- **Shared Memory Tiling**: Drops long-latency fetches. Reusing data already cached in the Streaming Multiprocessor (SM) memory space.
- **Memory Coalescing**: By aligning thread IDs precisely to consecutive memory addresses during Global $\rightarrow$ Shared memory fetches, we map memory transaction blocks efficiently.
- **Warp-Level Execution via Register Tiling**: Threads compute multiple output elements. Computing an $8\times8$ output tile per thread vastly increases the compute-to-memory-access density, hiding latency behind pure math instructions.
- **Bank Conflict Resolution**: Padding Shared memory allocations (`float sA[BM][BK + 1]`) offsets the stride by one bank, ensuring that column-wise memory requests from warps hit distinct memory banks within the shared memory subsystem.
- **CUDA Streams**: Pipelined asynchronous copies (`cudaMemcpyAsync`) overlap with compute kernels within non-default streams (`compute_stream`). 

## 6. Profiling Results Overview (Nsight Compute)

To profile the hardware metrics natively:
```bash
ncu --set full ./novagemm
```

**Target Placeholder Metrics (for Warp Optimized Kernel):**
- **Occupancy**: ~50-75% bounded by register count per thread ($64$ registers/thread minimum for $8\times8$ tile).
- **Global Memory Load Efficiency**: 100% (Achieved via linear memory alignment).
- **Shared Memory Efficiency**: ~95%+ (Due to padding offsets avoiding multi-way bank conflicts).
- **Compute (SM) Throughput**: > 65% utilization (Bottleneck typically shifts gracefully from Memory to FMA logical pipelines).

## 7. Tensor Core Discussion

NovaGEMM includes architectural awareness for NVIDIA Tensor Cores. A stub for `sgemm_tensor_core_kernel` using the `nvcuda::wmma` API layout is declared. To reach peak FLOPS limits on Ampere/Hopper architectures, migrating from standard CUDA FP32 FMA pipelines to `wmma::load_matrix_sync`, `wmma::mma_sync`, and `wmma::store_matrix_sync` in FP16/BF16 is necessary.

## 8. How to Build and Run

Requirements: NVIDIA CUDA Toolkit, `nvcc`, GCC, and cuBLAS.

1. Build the program
```bash
make
```

2. Run the Benchmark
```bash
./novagemm
```

## 9. Future Improvements

- Direct integration of `nvcuda::wmma` fragments to leverage FP16 hardware acceleration.
- Double-buffering implementations inside the warp-optimized kernel to completely hide global memory latency behind local FMA operations.
- Dynamic kernel parameter selection based on hardware queries (`cudaDeviceProp`).
