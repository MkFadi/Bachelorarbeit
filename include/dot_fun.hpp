#pragma once
#include <Kokkos_Core.hpp>
#include <cstdint>

// Dot-Produkt für uint8_t-Views, akkumuliert in 64 Bit
inline uint64_t kokkos_dot(const Kokkos::View<const double*>& x,
                              const Kokkos::View<const double*>& y) {
  using exec_t  = Kokkos::DefaultExecutionSpace;
  using index_t = long long; // 64-bit Index

  double result = 0;
  auto policy = Kokkos::RangePolicy<exec_t, Kokkos::IndexType<index_t>>(0, (index_t)x.extent(0));

  Kokkos::parallel_reduce("dot_u8", policy,
    KOKKOS_LAMBDA(const index_t i, double& upd) {
      // vor der Multiplikation auf 64 Bit casten -> kein Overflow
      upd += x(i) * y(i);
    }, result);

  return result;
}
