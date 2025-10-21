// norm2_serial.cpp - C++ Serial Version für Norm² (x * x)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

// Serial Dot Product für einen Vektor (x * x)
double serial_dot_self(const std::vector<double>& x) {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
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
    std::cout << "Execution space: Serial C++" << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): 1" << "\n";

    auto t0_host = std::chrono::high_resolution_clock::now();
    // Host-Daten: reproduzierbare Zufallszahlen (nur ein Vektor)
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    std::vector<double> x(N);  // Nur ein Vektor
    for (std::size_t i = 0; i < N; ++i) {
        x[i] = dist(gen);
    }
    auto t1_host = std::chrono::high_resolution_clock::now();
    auto ms_host = std::chrono::duration_cast<std::chrono::milliseconds>(t1_host - t0_host).count();
    std::cout << "Host time: " << ms_host << " ms\n";

    using clock = std::chrono::high_resolution_clock;

    // Optionales Warmup (nicht mitzählen, stabilisiert Caches etc.)
    double dot = serial_dot_self(x);

    double total_ms = 0.0;
    auto t0_loop = clock::now();

    for (int r = 0; r < repeats; ++r) {
        (void)serial_dot_self(x);  // x * x (Vektor mit sich selbst)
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

    // Bandbreite: nur ein Vektor wird gelesen (x * x)
    double bytes_read = 1.0 * N * sizeof(double) * repeats;  // nur x gelesen
    double bandwidth_gb_s = bytes_read / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    
    return 0;
}
