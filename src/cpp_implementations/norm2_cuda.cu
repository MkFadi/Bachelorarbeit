// norm2_cuda.cu - Native CUDA Version für Norm² (x * x)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

// Fehlerprüfung Makro
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// CUDA Kernel für Block-weise Reduktion
__global__ void norm2_kernel(const double* x, double* partial_sums, std::size_t N) {
    extern __shared__ double sdata[];
    
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Lade und quadriere (mit Grid-Stride für große Arrays)
    double sum = 0.0;
    for (std::size_t idx = i; idx < N; idx += blockDim.x * gridDim.x) {
        double val = x[idx];
        sum += val * val;
    }
    sdata[tid] = sum;
    __syncthreads();
    
    // Block-weise Reduktion im Shared Memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    // Schreibe Block-Ergebnis
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

// Host-Funktion für CUDA norm2
double cuda_dot_self(const double* d_x, std::size_t N, int numBlocks, int blockSize) {
    // Temporärer Speicher für partielle Summen
    double* d_partial;
    CUDA_CHECK(cudaMalloc(&d_partial, numBlocks * sizeof(double)));
    
    // Kernel ausführen
    norm2_kernel<<<numBlocks, blockSize, blockSize * sizeof(double)>>>(d_x, d_partial, N);
    CUDA_CHECK(cudaGetLastError());
    
    // Partielle Summen auf Host kopieren
    std::vector<double> h_partial(numBlocks);
    CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial, numBlocks * sizeof(double), cudaMemcpyDeviceToHost));
    
    // Finale Reduktion auf Host
    double result = 0.0;
    for (int i = 0; i < numBlocks; ++i) {
        result += h_partial[i];
    }
    
    CUDA_CHECK(cudaFree(d_partial));
    return result;
}

int main(int argc, char* argv[]) {
    // Problemgröße aus CLI oder Fallback
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    // Anzahl Wiederholungen (Default z. B. 10)
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    // CUDA Device Info
    int deviceId;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&deviceId));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
    
    // Meta-Infos
    std::cout << "Execution space: CUDA (Native)" << "\n";
    std::cout << "Device: " << prop.name << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (SMs): " << prop.multiProcessorCount << "\n";

    // Kernel-Konfiguration
    int blockSize = 256;
    int numBlocks = std::min((int)((N + blockSize - 1) / blockSize), 1024);
    int launchedThreads = numBlocks * blockSize;  // Gestartete Threads
    // Hardware-Concurrency: max. gleichzeitig laufende Threads
    int maxConcurrency = prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor;
    std::cout << "Block size: " << blockSize << ", Num blocks: " << numBlocks << "\n";
    std::cout << "Threads launched: " << launchedThreads << "\n";
    std::cout << "Concurrency (max simultaneous): " << maxConcurrency << "\n";

    using clock = std::chrono::high_resolution_clock;
    
    // Host-Daten: reproduzierbare Zufallszahlen
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    
    // Host-Allokation
    auto t0_alloc = clock::now();
    std::vector<double> h_x(N);
    auto t1_alloc = clock::now();
    double alloc_ms = std::chrono::duration<double, std::milli>(t1_alloc - t0_alloc).count();
    
    // Host-Initialisierung
    auto t0_init = clock::now();
    for (std::size_t i = 0; i < N; ++i) {
        h_x[i] = dist(gen);
    }
    auto t1_init = clock::now();
    double init_ms = std::chrono::duration<double, std::milli>(t1_init - t0_init).count();
    
    // Device-Allokation
    double* d_x;
    auto t0_dalloc = clock::now();
    CUDA_CHECK(cudaMalloc(&d_x, N * sizeof(double)));
    auto t1_dalloc = clock::now();
    alloc_ms += std::chrono::duration<double, std::milli>(t1_dalloc - t0_dalloc).count();
    
    // Host -> Device Kopie
    auto t0_copy = clock::now();
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), N * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1_copy = clock::now();
    init_ms += std::chrono::duration<double, std::milli>(t1_copy - t0_copy).count();
    
    std::cout << "Allocation time: " << alloc_ms << " ms\n";
    std::cout << "Initialization time: " << init_ms << " ms\n";
    std::cout << "Allocation + Initialization time: " << (alloc_ms + init_ms) << " ms\n";

    // Warmup
    double dot = cuda_dot_self(d_x, N, numBlocks, blockSize);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark-Loop
    auto t0_loop = clock::now();
    
    for (int r = 0; r < repeats; ++r) {
        (void)cuda_dot_self(d_x, N, numBlocks, blockSize);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    
    auto t1_loop = clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    
    std::cout << "Dot result: " << dot << "\n";
    std::cout << "Dot time total: " << total_ms << " ms\n";
    std::cout << "Dot time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken
    double flops = 2.0 * N * repeats;
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    // Bandbreite
    double bytes_read = 1.0 * N * sizeof(double) * repeats;
    double bandwidth_gb_s = bytes_read / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    
    // Aufräumen
    CUDA_CHECK(cudaFree(d_x));
    
    return 0;
}

