// axpy.cpp - Kokkos Version für Axpy (y = a*x + y)
#include <Kokkos_Core.hpp>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 100000000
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
    Kokkos::initialize(argc, argv);
    {
        // Problemgröße und Wiederholungen
        std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
        int repeats = (argc > 2) ? std::stoi(argv[2]) : 5;
        std::cout << "Repeats: " << repeats << "\n";

        std::cout << "Execution space: " << Kokkos::DefaultExecutionSpace::name() << "\n";
        std::cout << "Vector size: " << N << "\n";
        std::cout << "Concurrency (threads): " << Kokkos::DefaultExecutionSpace::concurrency() << "\n";

        using clock = std::chrono::high_resolution_clock;

        // Host-Daten vorbereiten
        std::mt19937 gen(42);
        std::uniform_real_distribution<double> dist(2.0, 5.0);
        double allocation_ms = 0.0;
        double initialization_ms = 0.0;

        auto t0 = clock::now();
        std::vector<double> hx(N);
        std::vector<double> hy(N);
        auto t1 = clock::now();
        allocation_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        double ha = 0.0;
        t0 = clock::now();
        ha = dist(gen);
        for (std::size_t i = 0; i < N; ++i) {
            hx[i] = dist(gen);
            hy[i] = dist(gen);
        }
        t1 = clock::now();
        initialization_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Device-Views: Skalar a, Vektoren x, y (N)
        t0 = clock::now();
        Kokkos::View<double> a("a");
        Kokkos::View<double*> x("x", N);
        Kokkos::View<double*> y("y", N);
        t1 = clock::now();
        allocation_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Host-Views für deep_copy
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hx_view(hx.data(), N);
        Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hy_view(hy.data(), N);

        // Kopiere Daten auf Device
        t0 = clock::now();
        Kokkos::deep_copy(a, ha);
        Kokkos::deep_copy(x, hx_view);
        Kokkos::deep_copy(y, hy_view);
        Kokkos::fence();
        t1 = clock::now();
        initialization_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "Allocation + Initialization time total: " << (allocation_ms + initialization_ms) << " ms\n";

        Kokkos::View<const double> ca = a;
        Kokkos::View<const double*> cx = x;

        // Warmup
        axpy_operation(ca, cx, y);
        Kokkos::fence();

        // Messung
        auto t0_loop = clock::now();
        for (int r = 0; r < repeats; ++r) {
            axpy_operation(ca, cx, y);
            Kokkos::fence();
        }
        auto t1_loop = clock::now();
        double total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
        double avg_ms = total_ms / repeats;

        // Ergebnis auf Host kopieren
        Kokkos::deep_copy(hy_view, y);
        Kokkos::fence();

        // Ergebnis (erste 5 Werte)
        std::cout << "Result (first 5 elements): ";
        for (int i = 0; i < std::min<std::size_t>(5, N); ++i) {
            std::cout << hy[i] << " ";
        }
        std::cout << "\n";

        std::cout << "Axpy time total: " << total_ms << " ms\n";
        std::cout << "Axpy time average (" << repeats << " runs): " << avg_ms << " ms\n";

        // Performance-Metriken (2R+1W)
        double flops = 2.0 * static_cast<double>(N) * repeats; // N mul + N add
        double gflops = flops / (total_ms / 1000.0) / 1e9;
        std::cout << "Performance: " << gflops << " GFLOP/s\n";

        double bytes_read = 2.0 * static_cast<double>(N) * sizeof(double) * repeats; // x und y gelesen
        double bytes_written = static_cast<double>(N) * sizeof(double) * repeats;     // y geschrieben
        double total_bytes = bytes_read + bytes_written;
        double bandwidth_gb_s = total_bytes / (total_ms / 1000.0) / 1e9;
        std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    }
    Kokkos::finalize();
    return 0;
}
