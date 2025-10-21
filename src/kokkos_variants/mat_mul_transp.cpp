// dot_matrix_transp.cpp - Kokkos Version für transponierte Matrix-Vektor-Multiplikation (A^T * x)
#include <Kokkos_Core.hpp>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>

// compile-time fallback
#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000
#endif

// Transponierte Matrix-Vektor-Multiplikation: y = A^T * x
// Statt Zeilen mit Vektor zu multiplizieren, multiplizieren wir Spalten mit Vektor
template<typename MatrixView, typename InputVectorView, typename OutputVectorView>
void matrix_transpose_vector_mult(const MatrixView& A, const InputVectorView& x, OutputVectorView& y) {
    using exec_t = Kokkos::DefaultExecutionSpace;
    using index_t = long long;
    
    // A^T * x: Ergebnis-Vektor hat Größe A.extent(1) (Spalten der ursprünglichen Matrix)
    auto policy = Kokkos::RangePolicy<exec_t, Kokkos::IndexType<index_t>>(0, (index_t)A.extent(1));
    
    Kokkos::parallel_for("matrix_transpose_vector_mult", policy,
        KOKKOS_LAMBDA(const index_t j) {
            double sum = 0.0;
            // Für jede Spalte j der Matrix A
            for (index_t i = 0; i < (index_t)A.extent(0); ++i) {
                sum += A(i, j) * x(i);  // A(i,j) ist A^T(j,i)
            }
            y(j) = sum;
        });
}

int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        // Problemgröße aus CLI oder Fallback
        std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
        // Anzahl Wiederholungen (Default z. B. 10)
        int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
        std::cout << "Repeats: " << repeats << "\n";

        // Meta-Infos
        std::cout << "Execution space: " << Kokkos::DefaultExecutionSpace::name() << "\n";
        std::cout << "Matrix size: " << N << "x" << N << " (transposed)" << "\n";
        std::cout << "Concurrency (threads): " << Kokkos::DefaultExecutionSpace::concurrency() << "\n";

        auto t0_host = std::chrono::high_resolution_clock::now();
        // Host-Daten: reproduzierbare Zufallszahlen
        std::mt19937 gen(42);
        std::uniform_real_distribution<double> dist(2.0, 5.0);
        
        // Matrix A (N x N) und Vektor x (N) - FIXED: zusammenhängender Speicher
        std::vector<double> hA(N * N);  // Flach als 1D-Array
        std::vector<double> hx(N);
        
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                hA[i * N + j] = dist(gen);  // Row-major indexing
            }
            hx[i] = dist(gen);
        }
        
        auto t1_host = std::chrono::high_resolution_clock::now();
        auto ms_host = std::chrono::duration_cast<std::chrono::milliseconds>(t1_host - t0_host).count();
        std::cout << "Host time: " << ms_host << " ms\n";

        auto t0_device_alloc = std::chrono::high_resolution_clock::now();
        // Device-Views: Matrix A (N x N), Vektor x (N), Ergebnis y (N)
        Kokkos::View<double**> A("A", N, N);
        Kokkos::View<double*> x("x", N);
        Kokkos::View<double*> y("y", N);
        auto t1_device_alloc = std::chrono::high_resolution_clock::now();
        auto ms_device_alloc = std::chrono::duration_cast<std::chrono::milliseconds>(t1_device_alloc - t0_device_alloc).count();
        std::cout << "Device alloc time: " << ms_device_alloc << " ms\n";

        // Host-Views für deep_copy
        Kokkos::View<double**, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hA_view((double*)hA.data(), N, N);
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hx_view(hx.data(), N);

        auto t0_device_copy = std::chrono::high_resolution_clock::now();
        Kokkos::deep_copy(A, hA_view);
        Kokkos::deep_copy(x, hx_view);
        Kokkos::fence(); // Kopien wirklich fertig
        auto t1_device_copy = std::chrono::high_resolution_clock::now();
        auto ms_device_copy = std::chrono::duration_cast<std::chrono::milliseconds>(t1_device_copy - t0_device_copy).count();
        std::cout << "H2D copy time: " << ms_device_copy << " ms\n";

        using clock = std::chrono::high_resolution_clock;

        Kokkos::View<const double**> cA = A;
        Kokkos::View<const double*> cx = x;

        // Optionales Warmup (nicht mitzählen, stabilisiert Caches/JIT etc.)
        matrix_transpose_vector_mult(cA, cx, y);
        Kokkos::fence();

        double total_ms = 0.0;
        auto t0_loop = clock::now();

        for (int r = 0; r < repeats; ++r) {
            matrix_transpose_vector_mult(cA, cx, y);
            Kokkos::fence(); // sicherstellen, dass der Lauf abgeschlossen ist
        }
        
        auto t1_loop = clock::now();
        total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
        double avg_ms = total_ms / repeats;
        
        // Ergebnis ausgeben (nur erste 5 Elemente)
        std::cout << "Result (first 5 elements): ";
        for (int i = 0; i < std::min(5, (int)N); ++i) {
            std::cout << y(i) << " ";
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
    }
    Kokkos::finalize();
    return 0;
}
