// mat_mul_transp_cuda.cu - Native CUDA Version für transponierte Matrix-Vektor-Multiplikation (y = A^T * x)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000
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

// CUDA Kernel für transponierte Matrix-Vektor-Multiplikation: y = A^T * x
// Jeder Thread berechnet eine Spalte von A (= eine Zeile von A^T)
__global__ void matvec_transp_kernel(const double* A, const double* x, double* y, std::size_t N) {
    std::size_t j = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (j < N) {
        double sum = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            sum += A[i * N + j] * x[i];  // A^T(j,i) = A(i,j)
        }
        y[j] = sum;
    }
}

// Host-Funktion für CUDA Matrix^T-Vektor
void cuda_matvec_transp(const double* d_A, const double* d_x, double* d_y, std::size_t N, int numBlocks, int blockSize) {
    matvec_transp_kernel<<<numBlocks, blockSize>>>(d_A, d_x, d_y, N);
    CUDA_CHECK(cudaGetLastError());
}

int main(int argc, char* argv[]) {
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    int deviceId;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&deviceId));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
    
    std::cout << "Execution space: CUDA (Native)\n";
    std::cout << "Device: " << prop.name << "\n";
    std::cout << "Matrix size: " << N << "x" << N << " (transposed)\n";
    std::cout << "Concurrency (SMs): " << prop.multiProcessorCount << "\n";

    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;
    int launchedThreads = numBlocks * blockSize;
    int maxConcurrency = prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor;
    std::cout << "Block size: " << blockSize << ", Num blocks: " << numBlocks << "\n";
    std::cout << "Threads launched: " << launchedThreads << "\n";
    std::cout << "Concurrency (max simultaneous): " << maxConcurrency << "\n";

    using clock = std::chrono::high_resolution_clock;
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    
    auto t0_alloc = clock::now();
    std::vector<double> h_A(N * N);
    std::vector<double> h_x(N);
    std::vector<double> h_y(N);
    auto t1_alloc = clock::now();
    double alloc_ms = std::chrono::duration<double, std::milli>(t1_alloc - t0_alloc).count();
    
    auto t0_init = clock::now();
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            h_A[i * N + j] = dist(gen);
        }
        h_x[i] = dist(gen);
    }
    auto t1_init = clock::now();
    double init_ms = std::chrono::duration<double, std::milli>(t1_init - t0_init).count();
    
    double* d_A;
    double* d_x;
    double* d_y;
    auto t0_dalloc = clock::now();
    CUDA_CHECK(cudaMalloc(&d_A, N * N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y, N * sizeof(double)));
    auto t1_dalloc = clock::now();
    alloc_ms += std::chrono::duration<double, std::milli>(t1_dalloc - t0_dalloc).count();
    
    auto t0_copy = clock::now();
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1_copy = clock::now();
    init_ms += std::chrono::duration<double, std::milli>(t1_copy - t0_copy).count();
    
    std::cout << "Allocation time: " << alloc_ms << " ms\n";
    std::cout << "Initialization time: " << init_ms << " ms\n";
    std::cout << "Allocation + Initialization time: " << (alloc_ms + init_ms) << " ms\n";

    // Warmup
    cuda_matvec_transp(d_A, d_x, d_y, N, numBlocks, blockSize);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark
    auto t0_loop = clock::now();
    
    for (int r = 0; r < repeats; ++r) {
        cuda_matvec_transp(d_A, d_x, d_y, N, numBlocks, blockSize);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    auto t1_loop = clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    
    // Ergebnis zurückkopieren
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, N * sizeof(double), cudaMemcpyDeviceToHost));
    
    std::cout << "Result (first 5 elements): ";
    for (int i = 0; i < std::min(5, (int)N); ++i) {
        std::cout << h_y[i] << " ";
    }
    std::cout << "\n";

    std::cout << "Matrix^T-Vector time total: " << total_ms << " ms\n";
    std::cout << "Matrix^T-Vector time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken
    double flops = 2.0 * N * N * repeats;
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    double bytes_read = (N * N + N) * sizeof(double) * repeats;
    double bytes_written = N * sizeof(double) * repeats;
    double total_bytes = bytes_read + bytes_written;
    double bandwidth_gb_s = total_bytes / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    
    return 0;
}

