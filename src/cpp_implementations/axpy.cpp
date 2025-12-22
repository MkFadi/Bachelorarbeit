// axpy.cpp - Reine C++ Implementierung (y = a*x + y), ohne Kokkos/OpenMP
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 100000000
#endif

static inline void axpy(double a, const std::vector<double>& x, std::vector<double>& y) {
  const std::size_t n = x.size();
  for (std::size_t i = 0; i < n; ++i) {
    y[i] = a * x[i] + y[i];
  }
}

int main(int argc, char* argv[]) {
  // Problemgröße und Wiederholungen
  std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
  int repeats = (argc > 2) ? std::stoi(argv[2]) : 5;
  std::cout << "Repeats: " << repeats << "\n";

  std::cout << "Execution space: C++ Sequential \n";
  std::cout << "Vector size: " << N << "\n";
  std::cout << "Concurrency (threads): 1\n";

  using high_res_clock = std::chrono::high_resolution_clock;

  // Host-Daten vorbereiten
  std::mt19937 gen(42);
  std::uniform_real_distribution<double> dist(2.0, 5.0);

  auto t0_alloc = high_res_clock::now();
  std::vector<double> x(N);
  std::vector<double> y(N);
  auto t1_alloc = high_res_clock::now();
  double ms_alloc = std::chrono::duration<double, std::milli>(t1_alloc - t0_alloc).count();
  std::cout << "Allocation time: " << ms_alloc << " ms\n";

  double a = 0.0;
  auto t0_init = high_res_clock::now();
  a = dist(gen);
  for (std::size_t i = 0; i < N; ++i) {
    x[i] = dist(gen);
    y[i] = dist(gen);
  }
  auto t1_init = high_res_clock::now();
  double ms_init = std::chrono::duration<double, std::milli>(t1_init - t0_init).count();
  std::cout << "Initialization time: " << ms_init << " ms\n";
  std::cout << "Allocation + Initialization time: " << (ms_alloc + ms_init) << " ms\n";

  // Warmup
  axpy(a, x, y);

  // Messung
  auto t0 = high_res_clock::now();
  for (int r = 0; r < repeats; ++r) {
    axpy(a, x, y);
  }
  auto t1 = high_res_clock::now();
  double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  double avg_ms = total_ms / repeats;

  // Ergebnis (erste 5 Werte)
  std::cout << "Result (first 5 elements): ";
  for (int i = 0; i < std::min<std::size_t>(5, N); ++i) {
    std::cout << y[i] << " ";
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

  return 0;
}


