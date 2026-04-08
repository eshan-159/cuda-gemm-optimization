NVCC=nvcc
CXXFLAGS=-O3 -std=c++14
CUDA_FLAGS=-arch=sm_70 -O3 -Xcompiler -Wall -lcublas

SRC=src/gemm_cpu.cpp src/gemm_gpu.cu benchmarks/benchmark.cu
BIN=novagemm

all:
	$(NVCC) $(CUDA_FLAGS) $(SRC) -o $(BIN)

clean:
	rm -f $(BIN)
