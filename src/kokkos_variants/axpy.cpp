// dot_addition.cpp - Kokkos Version für Axpy (y = a*x + y)
#include <Kokkos_Core.hpp>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>

// compile-time fallback - SPEICHER-OPTIMIERT für M2 Pro
#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 100000000  // 100M statt 1M für bessere DRAM-Messung
#endif

// Axpy Operation: y = a*x + y
// Vektor-Addition mit Skalierung
template<typename ScalarView, typename InputVectorView, typename OutputVectorView>
void axpy_operation(const ScalarView& a, const InputVectorView& x, OutputVectorView& y) {
    using exec_t = Kokkos::DefaultExecutionSpace;
    using index_t = long long;
    
    auto policy = Kokkos::RangePolicy<exec_t, Kokkos::IndexType<index_t>>(0, (index_t)x.extent(0));
    
    Kokkos::parallel_for("axpy_operation", policy,
        KOKKOS_LAMBDA(const index_t i) {
            y(i) = a() * x(i) + y(i);  // y = a*x + y
        });
}

int main(int argc, char* argv[]) {
    // OpenMP-Optimierung für M2 Pro
    setenv("OMP_PROC_BIND", "spread", 1);
    setenv("OMP_PLACES", "cores", 1);
    
    Kokkos::initialize(argc, argv);
    {
        // Problemgröße aus CLI oder Fallback
        std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
        // Anzahl Wiederholungen (Default optimiert für M2 Pro)
        int repeats = (argc > 2) ? std::stoi(argv[2]) : 5;  // Weniger repeats für bessere Messung
        std::cout << "Repeats: " << repeats << "\n";

        // Meta-Infos
        std::cout << "Execution space: " << Kokkos::DefaultExecutionSpace::name() << "\n";
        std::cout << "Vector size: " << N << "\n";
        std::cout << "Concurrency (threads): " << Kokkos::DefaultExecutionSpace::concurrency() << "\n";

        auto t0_host = std::chrono::high_resolution_clock::now();
        // Host-Daten: reproduzierbare Zufallszahlen
        std::mt19937 gen(42);
        std::uniform_real_distribution<double> dist(2.0, 5.0);
        
        // Skalar a und Vektoren x, y (N)
        double ha = dist(gen);
        std::vector<double> hx(N);
        std::vector<double> hy(N);
        
        for (std::size_t i = 0; i < N; ++i) {
            hx[i] = dist(gen);
            hy[i] = dist(gen);
        }
        
        auto t1_host = std::chrono::high_resolution_clock::now();
        auto ms_host = std::chrono::duration_cast<std::chrono::milliseconds>(t1_host - t0_host).count();
        std::cout << "Host time: " << ms_host << " ms\n";

        auto t0_device_alloc = std::chrono::high_resolution_clock::now();
        // Device-Views: Skalar a, Vektoren x, y (N)
        Kokkos::View<double> a("a");
        Kokkos::View<double*> x("x", N);
        Kokkos::View<double*> y("y", N);
        auto t1_device_alloc = std::chrono::high_resolution_clock::now();
        auto ms_device_alloc = std::chrono::duration_cast<std::chrono::milliseconds>(t1_device_alloc - t0_device_alloc).count();
        std::cout << "Device alloc time: " << ms_device_alloc << " ms\n";

        // Host-Views für deep_copy
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hx_view(hx.data(), N);
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hy_view(hy.data(), N);

        auto t0_device_copy = std::chrono::high_resolution_clock::now();
        // Kopiere Skalar a
        Kokkos::deep_copy(a, ha);
        Kokkos::deep_copy(x, hx_view);
        Kokkos::deep_copy(y, hy_view);
        Kokkos::fence(); // Kopien wirklich fertig
        auto t1_device_copy = std::chrono::high_resolution_clock::now();
        auto ms_device_copy = std::chrono::duration_cast<std::chrono::milliseconds>(t1_device_copy - t0_device_copy).count();
        std::cout << "H2D copy time: " << ms_device_copy << " ms\n";

        using clock = std::chrono::high_resolution_clock;

        Kokkos::View<const double> ca = a;
        Kokkos::View<const double*> cx = x;

        // WARMUP-RUN für Cache-JIT-Optimierung (nicht mitzählen)
        std::cout << "Warmup run..." << std::endl;
        axpy_operation(ca, cx, y);
        Kokkos::fence();
        std::cout << "Warmup completed." << std::endl;

        double total_ms = 0.0;
        auto t0_loop = clock::now();

        for (int r = 0; r < repeats; ++r) {
            axpy_operation(ca, cx, y);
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
        
        std::cout << "Axpy time total: " << total_ms << " ms\n";
        std::cout << "Axpy time average (" << repeats << " runs): " << avg_ms << " ms\n";

        // Performance-Metriken
        // Axpy: N Multiplikationen + N Additionen = 2*N FLOPS
        double flops = 2.0 * N * repeats;
        double gflops = flops / (total_ms / 1000.0) / 1e9;
        std::cout << "Performance: " << gflops << " GFLOP/s\n";

        // Bandbreite: Vektor x (N) + Vektor y (N) gelesen + Vektor y (N) geschrieben
        double bytes_read = 2.0 * N * sizeof(double) * repeats; 
        double bytes_written = N * sizeof(double) * repeats;  // y geschrieben
        double total_bytes = bytes_read + bytes_written;
        double bandwidth_gb_s = total_bytes / (total_ms / 1000.0) / 1e9;
        std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    }
    Kokkos::finalize();
    return 0;
}
