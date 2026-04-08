#pragma once

#ifndef NOVA_GEMM_CUH
#define NOVA_GEMM_CUH

// SGEMM: C = alpha * A * B + beta * C
// A is MxK, B is KxN, C is MxN

// CPU implementation reference
void sgemm_cpu(int M, int N, int K, const float* A, const float* B, float* C);

// Naive GPU implementation
__global__ void sgemm_naive_kernel(int M, int N, int K, const float* A, const float* B, float* C);
void sgemm_gpu_naive(int M, int N, int K, const float* A, const float* B, float* C);

// Optimized GPU implementation using shared memory (tiled)
__global__ void sgemm_tiled_kernel(int M, int N, int K, const float* A, const float* B, float* C);
void sgemm_gpu_tiled(int M, int N, int K, const float* A, const float* B, float* C);

// Highly Optimized GPU implementation using 2D register blocking and loop unrolling
__global__ void sgemm_tiled_unrolled_kernel(int M, int N, int K, const float* A, const float* B, float* C);
void sgemm_gpu_tiled_unrolled(int M, int N, int K, const float* A, const float* B, float* C);

// Warp-Level Optimized GPU implementation using 2D thread tiling and conflict-free shared memory
__global__ void sgemm_warp_optimized_kernel(int M, int N, int K, const float* A, const float* B, float* C);
void sgemm_gpu_warp_optimized(int M, int N, int K, const float* A, const float* B, float* C, cudaStream_t stream);

// Tensor Core WMMA Stub (For future FP16 implementation)
// __global__ void sgemm_tensor_core_kernel(int M, int N, int K, const half* A, const half* B, float* C);

#endif // NOVA_GEMM_CUH
