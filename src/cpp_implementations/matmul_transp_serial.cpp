// matmul_transpose_serial.cpp - C++ Serial Version für transponierte Matrix-Vektor-Multiplikation (A^T * x)
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000
#endif

// Serial transponierte Matrix-Vektor-Multiplikation: y = A^T * x
// Statt Zeilen mit Vektor zu multiplizieren, multiplizieren wir Spalten mit Vektor
void serial_matrix_transpose_vector_mult(const std::vector<std::vector<double>>& A, 
                                       const std::vector<double>& x, 
                                       std::vector<double>& y) {
    // A^T * x: Ergebnis-Vektor hat Größe A[0].size() (Spalten der ursprünglichen Matrix)
    for (std::size_t j = 0; j < A[0].size(); ++j) {
        double sum = 0.0;
        // Für jede Spalte j der Matrix A
        for (std::size_t i = 0; i < A.size(); ++i) {
            sum += A[i][j] * x[i];  // A(i,j) ist A^T(j,i)
        }
        y[j] = sum;
    }
}

int main(int argc, char* argv[]) {
    // Problemgröße aus CLI oder Fallback
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    // Anzahl Wiederholungen (Default z. B. 10)
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    // Meta-Infos
    std::cout << "Execution space: Serial C++" << "\n";
    std::cout << "Matrix size: " << N << "x" << N << " (transposed)" << "\n";
    std::cout << "Concurrency (threads): 1" << "\n";

    auto t0_host = std::chrono::high_resolution_clock::now();
    // Host-Daten: reproduzierbare Zufallszahlen
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    
    // Matrix A (N x N) und Vektor x (N)
    std::vector<std::vector<double>> A(N, std::vector<double>(N));
    std::vector<double> x(N);
    std::vector<double> y(N);
    
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            A[i][j] = dist(gen);
        }
        x[i] = dist(gen);
    }
    
    auto t1_host = std::chrono::high_resolution_clock::now();
    auto ms_host = std::chrono::duration_cast<std::chrono::milliseconds>(t1_host - t0_host).count();
    std::cout << "Host time: " << ms_host << " ms\n";

    using clock = std::chrono::high_resolution_clock;

    // Optionales Warmup (nicht mitzählen, stabilisiert Caches etc.)
    serial_matrix_transpose_vector_mult(A, x, y);

    double total_ms = 0.0;
    auto t0_loop = clock::now();

    for (int r = 0; r < repeats; ++r) {
        serial_matrix_transpose_vector_mult(A, x, y);
    }
    
    auto t1_loop = clock::now();
    total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    
    // Ergebnis ausgeben (nur erste 5 Elemente)
    std::cout << "Result (first 5 elements): ";
    for (int i = 0; i < std::min(5, (int)N); ++i) {
        std::cout << y[i] << " ";
    }
    std::cout << "\n";
    
    std::cout << "Matrix^T-Vector time total: " << total_ms << " ms\n";
    std::cout << "Matrix^T-Vector time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken
    // A^T * x: N*N Multiplikationen + N*N Additionen = 2*N*N FLOPS
    double flops = 2.0 * N * N * repeats;
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    // Bandbreite: Matrix A (N*N) + Vektor x (N) + Ergebnis y (N) gelesen/geschrieben
    double bytes_read = (N * N + N) * sizeof(double) * repeats;  // A und x gelesen
    double bytes_written = N * sizeof(double) * repeats;  // y geschrieben
    double total_bytes = bytes_read + bytes_written;
    double bandwidth_gb_s = total_bytes / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    
    return 0;
}
