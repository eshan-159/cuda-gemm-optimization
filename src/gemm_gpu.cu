#include <cuda_runtime.h>
#include "../include/gemm.cuh"

// ---------------------------------------------------------
// Naive implementation: Global memory only
// ---------------------------------------------------------
__global__ void sgemm_naive_kernel(int M, int N, int K, const float* A, const float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            // Uncoalesced reads if not completely aligned depending on grid mapping
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

void sgemm_gpu_naive(int M, int N, int K, const float* A, const float* B, float* C) {
    dim3 threads(32, 32);
    dim3 blocks((N + threads.x - 1) / threads.x, (M + threads.y - 1) / threads.y);
    sgemm_naive_kernel<<<blocks, threads>>>(M, N, K, A, B, C);
}

// ---------------------------------------------------------
// Shared Memory Tiled Implementation
// ---------------------------------------------------------
#define TILE_SIZE 32

__global__ void sgemm_tiled_kernel(int M, int N, int K, const float* A, const float* B, float* C) {
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    // Loop through tiles
    for (int t = 0; t < (K + TILE_SIZE - 1) / TILE_SIZE; ++t) {
        // Load into shared memory with bounds checking
        if (row < M && t * TILE_SIZE + threadIdx.x < K) {
            sA[threadIdx.y][threadIdx.x] = A[row * K + t * TILE_SIZE + threadIdx.x];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < N && t * TILE_SIZE + threadIdx.y < K) {
            sB[threadIdx.y][threadIdx.x] = B[(t * TILE_SIZE + threadIdx.y) * N + col];
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // Compute partial dot product
        if (row < M && col < N) {
            for (int k = 0; k < TILE_SIZE; ++k) {
                sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];
            }
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

void sgemm_gpu_tiled(int M, int N, int K, const float* A, const float* B, float* C) {
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
    sgemm_tiled_kernel<<<blocks, threads>>>(M, N, K, A, B, C);
}


// ---------------------------------------------------------
// Highly Optimized: Shared Memory + Compute Loop Unrolling
// ---------------------------------------------------------
#define TILE_W 32
#define TILE_H 32

__global__ void sgemm_tiled_unrolled_kernel(int M, int N, int K, const float* A, const float* B, float* C) {
    __shared__ float sA[TILE_H][TILE_W];
    __shared__ float sB[TILE_H][TILE_W];

    int row = blockIdx.y * TILE_H + threadIdx.y;
    int col = blockIdx.x * TILE_W + threadIdx.x;
    
    float sum = 0.0f;

    for (int t = 0; t < (K + TILE_W - 1) / TILE_W; ++t) {
        if (row < M && t * TILE_W + threadIdx.x < K) {
            sA[threadIdx.y][threadIdx.x] = A[row * K + t * TILE_W + threadIdx.x];
        } else {
            sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (col < N && t * TILE_H + threadIdx.y < K) {
            sB[threadIdx.y][threadIdx.x] = B[(t * TILE_H + threadIdx.y) * N + col];
        } else {
            sB[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        if (row < M && col < N) {
            #pragma unroll
            for (int k = 0; k < TILE_W; ++k) {
                sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];
            }
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------
// Warp-Level Optimized: 2D Thread Tiling + Padded Shared Mem
// ---------------------------------------------------------
#define BM 64
#define BN 64
#define BK 8
#define TM 8
#define TN 8

__global__ void sgemm_warp_optimized_kernel(int M, int N, int K, const float* A, const float* B, float* C) {
    // Pad shared memory to avoid bank conflicts
    __shared__ float sA[BM][BK + 1];
    __shared__ float sB[BK][BN + 1];

    // Thread local storage for C tile
    float thread_results[TM * TN] = {0.0f};
    
    // Thread / block indices
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    // Linear thread index inside block
    int tid = ty * blockDim.x + tx;

    // A and B tile mapped to global memory
    int load_A_row = by * BM + (tid / BK);
    int load_A_col = tid % BK;
    
    int load_B_row = tid / BN;
    int load_B_col = bx * BN + (tid % BN);

    int num_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {
        // Coalesced global to shared loads
        if (load_A_row < M && (t * BK + load_A_col) < K) {
            sA[tid / BK][load_A_col] = A[load_A_row * K + t * BK + load_A_col];
        } else {
            sA[tid / BK][load_A_col] = 0.0f;
        }

        if ((t * BK + load_B_row) < K && load_B_col < N) {
            sB[load_B_row][tid % BN] = B[(t * BK + load_B_row) * N + load_B_col];
        } else {
            sB[load_B_row][tid % BN] = 0.0f;
        }

        __syncthreads();

        // Compute outer product for the thread tile
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    thread_results[i * TN + j] += sA[ty * TM + i][k] * sB[k][tx * TN + j];
                }
            }
        }
        __syncthreads();
    }

    // Write back to global memory (coalesced per warp)
    for (int i = 0; i < TM; ++i) {
        for (int j = 0; j < TN; ++j) {
            int row = by * BM + ty * TM + i;
            int col = bx * BN + tx * TN + j;
            if (row < M && col < N) {
                C[row * N + col] = thread_results[i * TN + j];
            }
        }
    }
}

void sgemm_gpu_warp_optimized(int M, int N, int K, const float* A, const float* B, float* C, cudaStream_t stream) {
    dim3 threads(BN / TN, BM / TM); // 8x8 threads = 64 threads per block
    dim3 blocks((N + BN - 1) / BN, (M + BM - 1) / BM);
    sgemm_warp_optimized_kernel<<<blocks, threads, 0, stream>>>(M, N, K, A, B, C);
}
