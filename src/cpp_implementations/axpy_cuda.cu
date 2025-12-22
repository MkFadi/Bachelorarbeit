// axpy_cuda.cu - Native CUDA Version für AXPY (y = a*x + y)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 100000000
#endif

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// CUDA Kernel für AXPY
__global__ void axpy_kernel(double a, const double* x, double* y, std::size_t N) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Grid-stride loop für große Arrays
    for (std::size_t idx = i; idx < N; idx += blockDim.x * gridDim.x) {
        y[idx] = a * x[idx] + y[idx];
    }
}

// Host-Funktion für CUDA AXPY
void cuda_axpy(double a, const double* d_x, double* d_y, std::size_t N, int numBlocks, int blockSize) {
    axpy_kernel<<<numBlocks, blockSize>>>(a, d_x, d_y, N);
    CUDA_CHECK(cudaGetLastError());
}

int main(int argc, char* argv[]) {
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 5;
    std::cout << "Repeats: " << repeats << "\n";

    int deviceId;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&deviceId));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
    
    std::cout << "Execution space: CUDA (Native)\n";
    std::cout << "Device: " << prop.name << "\n";
    std::cout << "Vector size: " << N << "\n";
    std::cout << "Concurrency (SMs): " << prop.multiProcessorCount << "\n";

    int blockSize = 256;
    int numBlocks = std::min((int)((N + blockSize - 1) / blockSize), 65535);
    int launchedThreads = numBlocks * blockSize;
    int maxConcurrency = prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor;
    std::cout << "Block size: " << blockSize << ", Num blocks: " << numBlocks << "\n";
    std::cout << "Threads launched: " << launchedThreads << "\n";
    std::cout << "Concurrency (max simultaneous): " << maxConcurrency << "\n";

    using clock = std::chrono::high_resolution_clock;
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    
    auto t0_alloc = clock::now();
    std::vector<double> h_x(N), h_y(N);
    auto t1_alloc = clock::now();
    double alloc_ms = std::chrono::duration<double, std::milli>(t1_alloc - t0_alloc).count();
    
    double a = 0.0;
    auto t0_init = clock::now();
    a = dist(gen);
    for (std::size_t i = 0; i < N; ++i) {
        h_x[i] = dist(gen);
        h_y[i] = dist(gen);
    }
    auto t1_init = clock::now();
    double init_ms = std::chrono::duration<double, std::milli>(t1_init - t0_init).count();
    
    double* d_x;
    double* d_y;
    auto t0_dalloc = clock::now();
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(double)));
    auto t1_dalloc = clock::now();
    alloc_ms += std::chrono::duration<double, std::milli>(t1_dalloc - t0_dalloc).count();
    
    auto t0_copy = clock::now();
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1_copy = clock::now();
    init_ms += std::chrono::duration<double, std::milli>(t1_copy - t0_copy).count();
    
    std::cout << "Allocation time: " << alloc_ms << " ms\n";
    std::cout << "Initialization time: " << init_ms << " ms\n";
    std::cout << "Allocation + Initialization time: " << (alloc_ms + init_ms) << " ms\n";

    // Warmup
    cuda_axpy(a, d_x, d_y, N, numBlocks, blockSize);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    auto t0_loop = clock::now();
    
    for (int r = 0; r < repeats; ++r) {
        cuda_axpy(a, d_x, d_y, N, numBlocks, blockSize);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    auto t1_loop = clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    
    // Ergebnis zurückkopieren für Ausgabe
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, N * sizeof(double), cudaMemcpyDeviceToHost));
    
    std::cout << "Result (first 5 elements): ";
    for (int i = 0; i < std::min<std::size_t>(5, N); ++i) {
        std::cout << h_y[i] << " ";
    }
    std::cout << "\n";

    std::cout << "Axpy time total: " << total_ms << " ms\n";
    std::cout << "Axpy time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken (2R+1W)
    double flops = 2.0 * static_cast<double>(N) * repeats;
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    double bytes_read = 2.0 * static_cast<double>(N) * sizeof(double) * repeats;
    double bytes_written = static_cast<double>(N) * sizeof(double) * repeats;
    double total_bytes = bytes_read + bytes_written;
    double bandwidth_gb_s = total_bytes / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    
    return 0;
}

