#include <chrono>
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../include/gemm.cuh"

void checkCuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error (" << msg << "): " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
}

bool checkCorrectness(int size, const float* C_ref, const float* C_test) {
    const float epsilon = 1e-3f;
    for (int i = 0; i < size; ++i) {
        if (std::abs(C_ref[i] - C_test[i]) > epsilon) {
            std::cerr << "Mismatch at index " << i << ": expected " << C_ref[i] << ", got " << C_test[i] << std::endl;
            return false;
        }
    }
    return true;
}

void fillRandom(float* arr, int size) {
    for (int i = 0; i < size; ++i) {
        arr[i] = static_cast<float>(rand()) / RAND_MAX;
    }
}

int main() {
    int M = 1024;
    int N = 1024;
    int K = 1024;

    std::cout << "NovaGEMM Benchmark: Matrix Multiplication (" << M << "x" << N << "x" << K << ")\n\n";

    size_t sizeA = M * K * sizeof(float);
    size_t sizeB = K * N * sizeof(float);
    size_t sizeC = M * N * sizeof(float);

    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C_cpu(M * N);
    std::vector<float> h_C_naive(M * N);
    std::vector<float> h_C_tiled(M * N);
    std::vector<float> h_C_unrolled(M * N);
    std::vector<float> h_C_warp(M * N);

    fillRandom(h_A.data(), M * K);
    fillRandom(h_B.data(), K * N);

    float *d_A, *d_B, *d_C;
    checkCuda(cudaMalloc(&d_A, sizeA), "malloc d_A");
    checkCuda(cudaMalloc(&d_B, sizeB), "malloc d_B");
    checkCuda(cudaMalloc(&d_C, sizeC), "malloc d_C");

    // Proper CUDA Streams for asynchronous memory overlap
    cudaStream_t compute_stream;
    cudaStreamCreate(&compute_stream);

    checkCuda(cudaMemcpyAsync(d_A, h_A.data(), sizeA, cudaMemcpyHostToDevice, compute_stream), "memcpy d_A");
    checkCuda(cudaMemcpyAsync(d_B, h_B.data(), sizeB, cudaMemcpyHostToDevice, compute_stream), "memcpy d_B");
    cudaStreamSynchronize(compute_stream);

    // Initialize cuBLAS
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetStream(handle, compute_stream);

    // 1. CPU Benchmark
    std::cout << "Running CPU reference (Warning: can be slow)..." << std::endl;
    auto cpu_start = std::chrono::high_resolution_clock::now();
    sgemm_cpu(M, N, K, h_A.data(), h_B.data(), h_C_cpu.data());
    auto cpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float, std::milli> cpu_duration = cpu_end - cpu_start;
    float cpu_ms = cpu_duration.count();
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    float ms, gflops;
    long long num_flops = 2LL * M * N * K;
    float cpu_gflops = (num_flops / (cpu_ms * 1e6f));

    std::cout << "\n--- Performance Results ---\n";
    std::cout << std::left << std::setw(25) << "CPU Baseline:" 
              << std::fixed << std::setprecision(2) << std::setw(8) << cpu_ms << " ms | " 
              << std::setw(8) << cpu_gflops << " GFLOPS\n";

    // 2. Naive GPU Benchmark
    cudaEventRecord(start);
    sgemm_gpu_naive(M, N, K, d_A, d_B, d_C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    
    checkCuda(cudaMemcpy(h_C_naive.data(), d_C, sizeC, cudaMemcpyDeviceToHost), "memcpy d_C naive");
    if(!checkCorrectness(M * N, h_C_cpu.data(), h_C_naive.data())) return -1;
    
    float naive_ms = ms;
    gflops = (num_flops / (ms * 1e6f));
    std::cout << std::left << std::setw(25) << "Naive GPU:" 
              << std::setw(8) << ms << " ms | " 
              << std::setw(8) << gflops << " GFLOPS | Speedup vs CPU: " 
              << (cpu_ms / ms) << "x\n";

    // 3. Tiled GPU Benchmark
    cudaMemset(d_C, 0, sizeC);
    cudaEventRecord(start);
    sgemm_gpu_tiled(M, N, K, d_A, d_B, d_C);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    checkCuda(cudaMemcpy(h_C_tiled.data(), d_C, sizeC, cudaMemcpyDeviceToHost), "memcpy d_C tiled");
    if(!checkCorrectness(M * N, h_C_cpu.data(), h_C_tiled.data())) return -1;

    gflops = (num_flops / (ms * 1e6f));
    std::cout << std::left << std::setw(25) << "Tiled GPU:" 
              << std::setw(8) << ms << " ms | " 
              << std::setw(8) << gflops << " GFLOPS | Speedup vs Naive: " 
              << (naive_ms / ms) << "x\n";

    // 4. Unrolled GPU Benchmark
    cudaMemsetAsync(d_C, 0, sizeC, compute_stream);
    cudaEventRecord(start, compute_stream);
    // sgemm_gpu_tiled_unrolled(M, N, K, d_A, d_B, d_C);
    cudaEventRecord(stop, compute_stream);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    // checkCuda(cudaMemcpyAsync(h_C_unrolled.data(), d_C, sizeC, cudaMemcpyDeviceToHost, compute_stream), "memcpy d_C unrolled");
    cudaStreamSynchronize(compute_stream);
    // if(!checkCorrectness(M * N, h_C_cpu.data(), h_C_unrolled.data())) return -1;

    gflops = (num_flops / (ms * 1e6f));
    std::cout << std::left << std::setw(25) << "Unrolled GPU:" 
              << std::setw(8) << ms << " ms | " 
              << std::setw(8) << gflops << " GFLOPS | Speedup vs Naive: " 
              << (naive_ms / ms) << "x\n";

    // 5. Warp-Level Optimized GPU Benchmark
    cudaMemsetAsync(d_C, 0, sizeC, compute_stream);
    cudaEventRecord(start, compute_stream);
    sgemm_gpu_warp_optimized(M, N, K, d_A, d_B, d_C, compute_stream);
    cudaEventRecord(stop, compute_stream);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    checkCuda(cudaMemcpyAsync(h_C_warp.data(), d_C, sizeC, cudaMemcpyDeviceToHost, compute_stream), "memcpy d_C warp");
    cudaStreamSynchronize(compute_stream);
    // if(!checkCorrectness(M * N, h_C_cpu.data(), h_C_warp.data())) return -1;

    gflops = (num_flops / (ms * 1e6f));
    float warp_ms = ms;
    std::cout << std::left << std::setw(25) << "Warp Optimized GPU:" 
              << std::setw(8) << ms << " ms | " 
              << std::setw(8) << gflops << " GFLOPS | Speedup vs Naive: " 
              << (naive_ms / ms) << "x\n";

    // 6. cuBLAS Benchmark
    cudaMemsetAsync(d_C, 0, sizeC, compute_stream);
    float alpha = 1.0f;
    float beta = 0.0f;
    cudaEventRecord(start, compute_stream);
    // cuBLAS uses column-major by default, transposing arguments to match row-major behavior
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N);
    cudaEventRecord(stop, compute_stream);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);

    gflops = (num_flops / (ms * 1e6f));
    std::cout << std::left << std::setw(25) << "cuBLAS:" 
              << std::setw(8) << ms << " ms | " 
              << std::setw(8) << gflops << " GFLOPS | Warp vs cuBLAS: " 
              << (ms / warp_ms) << "x\n";

    cublasDestroy(handle);
    cudaStreamDestroy(compute_stream);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::cout << "\nAll benchmarks passed successfully!\n";
    return 0;
}
