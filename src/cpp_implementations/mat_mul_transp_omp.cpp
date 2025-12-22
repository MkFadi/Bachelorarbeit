// mat_mul_transp_omp.cpp - Native OpenMP Version für transponierte Matrix-Vektor-Multiplikation (y = A^T * x)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <omp.h>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000
#endif

// OpenMP Parallel transponierte Matrix-Vektor-Multiplikation: y = A^T * x
// A ist 1D-Array im Row-Major Layout: A[i*N + j]
void omp_matrix_transpose_vector_mult(const std::vector<double>& A, 
                                      const std::vector<double>& x, 
                                      std::vector<double>& y,
                                      std::size_t N) {
    #pragma omp parallel for
    for (std::size_t j = 0; j < N; ++j) {
        double sum = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            sum += A[i * N + j] * x[i];  // A^T(j,i) = A(i,j)
        }
        y[j] = sum;
    }
}

int main(int argc, char* argv[]) {
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    std::cout << "Execution space: OpenMP (Native)\n";
    std::cout << "Matrix size: " << N << "x" << N << " (transposed)\n";
    std::cout << "Concurrency (threads): " << omp_get_max_threads() << "\n";

    using clock = std::chrono::high_resolution_clock;

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    
    auto t0_alloc = clock::now();
    std::vector<double> A(N * N);
    std::vector<double> x(N);
    std::vector<double> y(N);
    auto t1_alloc = clock::now();
    double ms_alloc = std::chrono::duration<double, std::milli>(t1_alloc - t0_alloc).count();
    std::cout << "Allocation time: " << ms_alloc << " ms\n";

    auto t0_init = clock::now();
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            A[i * N + j] = dist(gen);
        }
        x[i] = dist(gen);
    }
    auto t1_init = clock::now();
    double ms_init = std::chrono::duration<double, std::milli>(t1_init - t0_init).count();
    std::cout << "Initialization time: " << ms_init << " ms\n";
    std::cout << "Allocation + Initialization time: " << (ms_alloc + ms_init) << " ms\n";

    // Warmup
    omp_matrix_transpose_vector_mult(A, x, y, N);

    auto t0_loop = clock::now();
    for (int r = 0; r < repeats; ++r) {
        omp_matrix_transpose_vector_mult(A, x, y, N);
    }
    auto t1_loop = clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    
    std::cout << "Result (first 5 elements): ";
    for (int i = 0; i < std::min(5, (int)N); ++i) {
        std::cout << y[i] << " ";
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
    
    return 0;
}

