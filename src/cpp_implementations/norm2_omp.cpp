// norm2_omp.cpp - Native OpenMP Version für Norm² (x * x)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>
#include <omp.h>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

// OpenMP Parallel Reduction für einen Vektor (x * x)
double omp_dot_self(const std::vector<double>& x) {
    double sum = 0.0;
    const std::size_t n = x.size();
    
    #pragma omp parallel for reduction(+:sum)
    for (std::size_t i = 0; i < n; ++i) {
        sum += x[i] * x[i];
    }
    return sum;
}

int main(int argc, char* argv[]) {
    // Problemgröße aus CLI oder Fallback
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    // Anzahl Wiederholungen (Default z. B. 10)
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    // Meta-Infos
    std::cout << "Execution space: OpenMP (Native)" << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): " << omp_get_max_threads() << "\n";

    using clock = std::chrono::high_resolution_clock;
    
    // Host-Daten: reproduzierbare Zufallszahlen (nur ein Vektor)
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    
    // Allokationszeit messen
    auto t0_alloc = clock::now();
    std::vector<double> x(N);
    auto t1_alloc = clock::now();
    auto ms_alloc = std::chrono::duration_cast<std::chrono::milliseconds>(t1_alloc - t0_alloc).count();
    std::cout << "Allocation time: " << ms_alloc << " ms\n";
    
    // Initialisierungszeit messen
    auto t0_init = clock::now();
    for (std::size_t i = 0; i < N; ++i) {
        x[i] = dist(gen);
    }
    auto t1_init = clock::now();
    auto ms_init = std::chrono::duration_cast<std::chrono::milliseconds>(t1_init - t0_init).count();
    std::cout << "Initialization time: " << ms_init << " ms\n";
    
    // Kombinierte Zeit: Allocation + Initialization
    auto ms_total = ms_alloc + ms_init;
    std::cout << "Allocation + Initialization time: " << ms_total << " ms\n";

    // Optionales Warmup (nicht mitzählen, stabilisiert Caches etc.)
    double dot = omp_dot_self(x);

    double total_ms = 0.0;
    auto t0_loop = clock::now();

    // Verwende volatile, um Dead-Code-Eliminierung zu verhindern
    volatile double result_sum = 0.0;
    for (int r = 0; r < repeats; ++r) {
        result_sum += omp_dot_self(x);
    }
    
    auto t1_loop = clock::now();
    total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    std::cout << "Dot result: " << dot << "\n";
    (void)result_sum;
    std::cout << "Dot time total: " << total_ms << " ms\n";
    std::cout << "Dot time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken
    double flops = 2.0 * N * repeats;  // 2 FLOPS pro Element (mult + add)
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    // Bandbreite: nur ein Vektor wird gelesen (x * x)
    double bytes_read = 1.0 * N * sizeof(double) * repeats;
    double bandwidth_gb_s = bytes_read / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    
    return 0;
}

