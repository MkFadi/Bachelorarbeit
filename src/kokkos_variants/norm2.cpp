// norm2.cpp - Kokkos Version für Norm² (x · x)
#include <Kokkos_Core.hpp>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

// compile-time fallback
#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

// Spezialisierter Kernel: pro Element einmal laden und quadrieren
inline double kokkos_norm2_squared(const Kokkos::View<const double*>& x) {
  using exec_t  = Kokkos::DefaultExecutionSpace;
  using index_t = long long; // 64-bit Index

  double result = 0.0;
  auto policy = Kokkos::RangePolicy<exec_t, Kokkos::IndexType<index_t>>(0, (index_t)x.extent(0));

  Kokkos::parallel_reduce("norm2_squared_double", policy,
    KOKKOS_LAMBDA(const index_t i, double& upd) {
      const double v = x(i);
      upd += v * v; // ein Load, dann quadrieren
    }, result);

  return result; // Summe der Quadrate (ohne sqrt)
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
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): " << Kokkos::DefaultExecutionSpace::concurrency() << "\n";

    using clock = std::chrono::high_resolution_clock;

    // Host-Daten: reproduzierbare Zufallszahlen (nur ein Vektor)
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    double allocation_ms = 0.0;
    double initialization_ms = 0.0;

    auto t0 = clock::now();
    std::vector<double> hx(N);
    auto t1 = clock::now();
    allocation_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    t0 = clock::now();
    for (std::size_t i = 0; i < N; ++i) {
      hx[i] = dist(gen);
    }
    t1 = clock::now();
    initialization_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    t0 = clock::now();
    Kokkos::View<double*> x("x", N);
    t1 = clock::now();
    allocation_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hx_view(hx.data(), N);

    t0 = clock::now();
    Kokkos::deep_copy(x, hx_view);
    Kokkos::fence(); // Kopie wirklich fertig
    t1 = clock::now();
    initialization_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "Allocation + Initialization time total: " << (allocation_ms + initialization_ms) << " ms\n";

    Kokkos::View<const double*> cx = x;

    // Optionales Warmup (nicht mitzählen, stabilisiert Caches/JIT etc.)
    double dot = kokkos_norm2_squared(cx);
    Kokkos::fence();

    double total_ms = 0.0;
    auto t0_loop = clock::now();

    for (int r = 0; r < repeats; ++r) {
        (void)kokkos_norm2_squared(cx);
    }
    
    auto t1_loop = clock::now();
    total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    std::cout << "Dot result: " << dot << "\n";
    std::cout << "Dot time total: " << total_ms << " ms\n";
    std::cout << "Dot time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // Performance-Metriken
    double flops = 2.0 * N * repeats;  // 1 mul + 1 add pro Element
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Performance: " << gflops << " GFLOP/s\n";

    // Bandbreite: nur ein Vektor wird gelesen (x * x)
    double bytes_read = 1.0 * N * sizeof(double) * repeats;  // nur x gelesen
    double bandwidth_gb_s = bytes_read / (total_ms / 1000.0) / 1e9;
    std::cout << "Bandwidth: " << bandwidth_gb_s << " GB/s\n";
  }
  Kokkos::finalize();
  return 0;
}


