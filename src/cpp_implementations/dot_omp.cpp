// dot_omp.cpp - Native OpenMP Version für Dot-Produkt (x · y)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>
#include <omp.h>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

// OpenMP Parallel Reduction für Dot-Produkt
double omp_dot(const std::vector<double>& x, const std::vector<double>& y) {
    double sum = 0.0;
    const std::size_t n = x.size();
    
    #pragma omp parallel for reduction(+:sum)
    for (std::size_t i = 0; i < n; ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

int main(int argc, char* argv[]) {
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    std::cout << "Execution space: OpenMP (Native)" << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): " << omp_get_max_threads() << "\n";

    using clock = std::chrono::high_resolution_clock;
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    
    auto t0_alloc = clock::now();
    std::vector<double> x(N), y(N);
    auto t1_alloc = clock::now();
    auto ms_alloc = std::chrono::duration_cast<std::chrono::milliseconds>(t1_alloc - t0_alloc).count();
    std::cout << "Allocation time: " << ms_alloc << " ms\n";
    
    auto t0_init = clock::now();
    for (std::size_t i = 0; i < N; ++i) {
        x[i] = dist(gen);
        y[i] = dist(gen);
    }
    auto t1_init = clock::now();
    auto ms_init = std::chrono::duration_cast<std::chrono::milliseconds>(t1_init - t0_init).count();
    std::cout << "Initialization time: " << ms_init << " ms\n";
    std::cout << "Allocation + Initialization time: " << (ms_alloc + ms_init) << " ms\n";

    // Warmup
    double dot = omp_dot(x, y);

    double total_ms = 0.0;
    auto t0_loop = clock::now();

    volatile double result_sum = 0.0;
    for (int r = 0; r < repeats; ++r) {
        result_sum += omp_dot(x, y);
    }
    
    auto t1_loop = clock::now();
    total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    
    std::cout << "Dot result: " << dot << "\n";
    (void)result_sum;
    std::cout << "Dot time total: " << total_ms << " ms\n";
    std::cout << "Dot time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken
    double flops = 2.0 * N * repeats;
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    double bytes_read = 2.0 * N * sizeof(double) * repeats;  // x und y gelesen
    double bandwidth_gb_s = bytes_read / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    
    return 0;
}

