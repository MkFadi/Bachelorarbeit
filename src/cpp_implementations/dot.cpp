// dot_random_c.cpp - C++ Version ohne Kokkos und ohne OpenMP
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>

// compile-time fallback
#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

// C++ Dot-Produkt Funktion (sequenziell)
double cpp_dot(const std::vector<double>& x, const std::vector<double>& y) {
    double result = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        result += x[i] * y[i];
    }
    return result;
}

int main(int argc, char* argv[]) {
    // Problemgröße aus CLI oder Fallback
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    // Anzahl Wiederholungen (Default z. B. 10)
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    // Meta-Infos
    std::cout << "Execution space: C++ Sequential (no OpenMP)" << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): 1" << "\n";

    using clock = std::chrono::high_resolution_clock;

    // Host-Daten: reproduzierbare Zufallszahlen
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);

    auto t0_alloc = clock::now();
    std::vector<double> hx(N), hy(N);
    auto t1_alloc = clock::now();
    double ms_alloc = std::chrono::duration<double, std::milli>(t1_alloc - t0_alloc).count();
    std::cout << "Allocation time: " << ms_alloc << " ms\n";

    auto t0_init = clock::now();
    for (std::size_t i = 0; i < N; ++i) {
        hx[i] = dist(gen);
        hy[i] = dist(gen);
    }
    auto t1_init = clock::now();
    double ms_init = std::chrono::duration<double, std::milli>(t1_init - t0_init).count();
    std::cout << "Initialization time: " << ms_init << " ms\n";
    std::cout << "Allocation + Initialization time: " << (ms_alloc + ms_init) << " ms\n";

    // Optionales Warmup (nicht mitzählen, stabilisiert Caches)
    double dot = cpp_dot(hx, hy);

    double total_ms = 0.0;
    auto t0_loop = clock::now();

    for (int r = 0; r < repeats; ++r) {
        dot = cpp_dot(hx, hy);
    }
    
    auto t1_loop = clock::now();
    total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    
    std::cout << "Dot result: " << dot << "\n";
    std::cout << "Dot time total: " << total_ms << " ms\n";
    std::cout << "Dot time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken
    double flops = 2.0 * N * repeats;  // 2 FLOPS pro Element (mult + add)
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    double bytes_read = 2.0 * N * sizeof(double) * repeats;  // x und y gelesen
    double bandwidth_gb_s = bytes_read / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}