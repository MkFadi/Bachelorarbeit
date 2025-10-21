// dot_pattern.cpp
#include <Kokkos_Core.hpp>
#include <chrono>
#include <iostream>
#include "dot_fun.hpp"

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  {
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;

    std::cout << "Execution space: " << Kokkos::DefaultExecutionSpace::name() << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): " << Kokkos::DefaultExecutionSpace::concurrency() << "\n";

    Kokkos::View<double*> x("x", N), y("y", N);

    // Paralleles Muster (deterministisch): x(i)=y(i)=i+1
    using exec_t  = Kokkos::DefaultExecutionSpace;
    using index_t = long long;
    auto policy = Kokkos::RangePolicy<exec_t, Kokkos::IndexType<index_t>>(0, (index_t)N);
    auto t_init0 = std::chrono::high_resolution_clock::now();

    Kokkos::parallel_for("init", policy,
    KOKKOS_LAMBDA(const index_t i) {  
        // Pattern: x(i) = y(i) = i+1
        double v = static_cast<double>(i + 1);
        x(i) = v;
        y(i) = v;
    });

    auto t0 = std::chrono::high_resolution_clock::now();
    Kokkos::View<const double*> cx = x;
    Kokkos::View<const double*> cy = y;
    double dot = kokkos_dot(cx, cy);
    auto t_init1 = std::chrono::high_resolution_clock::now();
    auto ms_init = std::chrono::duration_cast<std::chrono::milliseconds>(t_init1 - t_init0).count();
    std::cout << "Init time: " << ms_init << " ms\n";
    Kokkos::fence();

    auto t1 = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    std::cout << "Time taken: " << ms << " ms\n";
    std::cout << "Dot result: " << dot << "\n";
  }
  Kokkos::finalize();
  return 0;
}
