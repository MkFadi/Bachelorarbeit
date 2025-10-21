// dot_random.cpp
#include <Kokkos_Core.hpp>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>
#include <cstdint>
#include "dot_fun.hpp"

// macOS spezifische Headers für echte Hardware-Messungen
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sys/sysctl.h>
#endif

// x86_64 spezifische Headers für RDTSC
#ifdef __x86_64__
#include <immintrin.h>
static inline uint64_t rdtsc_serialized() {
    unsigned int aux;
    // serialize before & after to avoid reordering
    _mm_lfence();
    uint64_t t = __rdtsc();
    _mm_lfence();
    return t;
}
#endif

// Helper für nominale CPU-Frequenz
static inline uint64_t get_nominal_hz() {
#if defined(__APPLE__)
    uint64_t hz = 0; 
    size_t sz = sizeof(hz);
    if (sysctlbyname("hw.cpufrequency", &hz, &sz, nullptr, 0) == 0 && hz > 0) return hz;
#endif
    return 0; // unknown
}

// compile-time fallback, identisch zur Idee in deinem Beispiel
#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  {
    // Problemgröße aus CLI oder Fallback
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    // Anzahl Wiederholungen (Default z. B. 10)
    int repeats = (argc > 2) ? std::stoi(argv[2]) : 10;
    std::cout << "Repeats: " << repeats << "\n";

    // Meta-Infos wie in deinem Beispiel
    std::cout << "Execution space: " << Kokkos::DefaultExecutionSpace::name() << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): " << Kokkos::DefaultExecutionSpace::concurrency() << "\n";


    auto t0_host = std::chrono::high_resolution_clock::now();
    // Host-Daten: reproduzierbare Zufallszahlen (keine Muster-Erkennung/Optimierung)
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(2.0, 5.0);
    std::vector<double> hx(N), hy(N);
    for (std::size_t i = 0; i < N; ++i) {
      hx[i] = dist(gen);
      hy[i] = dist(gen);}
    auto t1_host = std::chrono::high_resolution_clock::now();
    auto ms_host = std::chrono::duration_cast<std::chrono::milliseconds>(t1_host - t0_host).count();
    std::cout << "Host time: " << ms_host << " ms\n";




    auto t0_device_alloc =  std::chrono::high_resolution_clock::now();
    Kokkos::View<double*> x("x", N), y("y", N);  
    auto t1_device_alloc = std::chrono::high_resolution_clock::now();
    auto ms_device_alloc = std::chrono::duration_cast<std::chrono::milliseconds>(t1_device_alloc - t0_device_alloc).count();
    std::cout << "Device view allocation time: " << ms_device_alloc << " ms\n";



    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hx_view(hx.data(), N);
    Kokkos::View<double*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hy_view(hy.data(), N);

    auto t0_device_copy = std::chrono::high_resolution_clock::now();
    Kokkos::deep_copy(x, hx_view);
    Kokkos::deep_copy(y, hy_view);
    Kokkos::fence(); // Kopien wirklich fertig
    auto t1_device_copy = std::chrono::high_resolution_clock::now();
    auto ms_device_copy = std::chrono::duration_cast<std::chrono::milliseconds>(t1_device_copy - t0_device_copy).count();
    std::cout << "H2D copy time: " << ms_device_copy << " ms\n";



    using clock = std::chrono::high_resolution_clock;

    Kokkos::View<const double*> cx = x;
    Kokkos::View<const double*> cy = y;

  // Optionales Warmup (nicht mitzählen, stabilisiert Caches/JIT etc.)
    double dot = kokkos_dot(cx, cy);
    Kokkos::fence();

    // Fix: Dead-Code-Elimination verhindern mit volatile Akkumulation
    volatile double sink = 0.0;
    auto t0_loop = clock::now();
    for (int r = 0; r < repeats; ++r) {
      sink += kokkos_dot(cx, cy);
    }
    Kokkos::fence(); // sicherstellen, dass der Lauf abgeschlossen ist
    auto t1_loop = clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1_loop - t0_loop).count();
    double avg_ms = total_ms / repeats;
    std::cout << "Dot result: " << dot << "\n";
    std::cout << "Dot time total: " << total_ms << " ms\n";
    std::cout << "Dot time average (" << repeats << " runs): " << avg_ms << " ms\n";

    // ========================================
    // KORRIGIERTE HARDWARE-MESSUNGEN (macOS/Clang)
    // ========================================
    
    std::cout << "=== KORRIGIERTE HARDWARE-MESSUNGEN ===" << std::endl;
    
    // 1. Echte CPU-Performance mit korrekter Zeitmessung
    auto start_real = std::chrono::high_resolution_clock::now();
    volatile double real_sum = 0.0;
    for (int r = 0; r < repeats; ++r) {
        real_sum += kokkos_dot(cx, cy);
    }
    auto end_real = std::chrono::high_resolution_clock::now();
    auto real_time = std::chrono::duration<double, std::milli>(end_real - start_real).count();
    double real_gflops = (2.0 * N * repeats) / (real_time / 1000.0) / 1e9;
    std::cout << "Real Performance (corrected): " << real_gflops << " GFLOP/s" << std::endl;
    
    // 2. DRAM/Real Memory Bandwidth (groß, streaming, viele Threads ok)
    Kokkos::View<double*> out("out", N);
    auto start_mem = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < repeats; ++r) {
        Kokkos::parallel_for("dram_stream", Kokkos::RangePolicy<>(0, N), KOKKOS_LAMBDA(const int i) {
            out(i) = x(i) + y(i); // 2 Reads + 1 Write pro Element
        });
        Kokkos::fence();
    }
    auto end_mem = std::chrono::high_resolution_clock::now();
    auto mem_time = std::chrono::duration<double, std::milli>(end_mem - start_mem).count();
    double dram_bandwidth = (3.0 * N * sizeof(double) * repeats) / (mem_time / 1000.0) / 1e9; // 2 Reads + 1 Write
    std::cout << "DRAM Bandwidth (streaming): " << dram_bandwidth << " GB/s" << std::endl;
    
    // 3. L1 Cache Bandwidth (Serial Execution Space, 1 Thread, kleiner Arbeitssatz)
    const std::size_t M = 2048; // ~48 KB total (sicher < L1D)
    Kokkos::View<double*> x_small("x_small", M), y_small("y_small", M), out_small("out_small", M);
    
    // Kopie des kleinen Arbeitssatzes in Serial (1 Thread)
    Kokkos::parallel_for("copy_small", Kokkos::RangePolicy<Kokkos::Serial>(0, M), KOKKOS_LAMBDA(const int i) {
        x_small(i) = x(i);
        y_small(i) = y(i);
    });
    Kokkos::fence();
    
    // Warmup (Serial, 1 Thread)
    Kokkos::parallel_for("l1_warm", Kokkos::RangePolicy<Kokkos::Serial>(0, M), KOKKOS_LAMBDA(const int i) {
        out_small(i) = x_small(i) + y_small(i);
    });
    Kokkos::fence();
    
    // L1 Messung (Serial, 1 Thread, repeats außen)
    auto start_cache = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < repeats; ++r) {
        Kokkos::parallel_for("l1_test", Kokkos::RangePolicy<Kokkos::Serial>(0, M), KOKKOS_LAMBDA(const int i) {
            // zwinge echte Loads und einen Write (damit nicht eliminiert)
            double a = x_small(i);
            double b = y_small(i);
            out_small(i) = a + b; // 2 Reads + 1 Write
        });
        Kokkos::fence();
    }
    auto end_cache = std::chrono::high_resolution_clock::now();
    auto cache_time = std::chrono::duration<double, std::milli>(end_cache - start_cache).count();
    double l1_bandwidth = (3.0 * M * sizeof(double) * repeats) / (cache_time / 1000.0) / 1e9; // 2 Reads + 1 Write
    std::cout << "L1 Cache Bandwidth (Serial, 1 thread, small WS): " << l1_bandwidth << " GB/s" << std::endl;
    
    // 4. macOS Mach Kernel Time (präzise)
    #ifdef __APPLE__
    mach_timebase_info_data_t timebase;
    mach_timebase_info(&timebase);
    uint64_t start_ns = mach_absolute_time();
    volatile double kernel_sum = 0.0;
    for (int r = 0; r < repeats; ++r) {
        kernel_sum += kokkos_dot(cx, cy);
    }
    uint64_t end_ns = mach_absolute_time();
    uint64_t elapsed_ns = (end_ns - start_ns) * timebase.numer / timebase.denom;
    double kernel_time_ms = elapsed_ns / 1e6;
    double kernel_gflops = (2.0 * N * repeats) / (kernel_time_ms / 1000.0) / 1e9;
    std::cout << "Mach Kernel Time: " << kernel_time_ms << " ms" << std::endl;
    std::cout << "Kernel Performance: " << kernel_gflops << " GFLOP/s" << std::endl;
    #endif
    
    // 5. Echte CPU-Zyklen-Messung (plattformspezifisch)
    double effective_GHz = 0.0;
    double cycles_per_elem = 0.0;

#if defined(__x86_64__)
    {
        volatile double sink = 0.0;
        auto t0_wall = std::chrono::high_resolution_clock::now();
        uint64_t c0 = rdtsc_serialized();
        for (int r = 0; r < repeats; ++r) sink += kokkos_dot(cx, cy);
        Kokkos::fence();
        uint64_t c1 = rdtsc_serialized();
        auto t1_wall = std::chrono::high_resolution_clock::now();

        double wall_s = std::chrono::duration<double>(t1_wall - t0_wall).count();
        uint64_t cycles = (c1 - c0);
        effective_GHz = cycles / wall_s / 1e9;          // echte, gemessene GHz während des Kernels
        cycles_per_elem = double(cycles) / (double(N)*repeats); // Zyklen pro Element (Dot = 2 FLOPs/Elem)

        std::cout << "Effective CPU frequency: " << effective_GHz << " GHz" << std::endl;
        std::cout << "Cycles per element: " << cycles_per_elem << std::endl;
        std::cout << "Cycles per FLOP: " << cycles_per_elem / 2.0 << std::endl;
    }
#else
    {
        // Apple Silicon / andere: nur nominale Info ausgeben (kein Schätzen!)
        uint64_t hz = get_nominal_hz();
        if (hz) std::cout << "Nominal CPU frequency: " << (hz / 1e9) << " GHz (hw.cpufrequency)" << std::endl;
        else    std::cout << "Nominal CPU frequency: unavailable on this platform" << std::endl;
        std::cout << "(Live frequency requires powermetrics with sudo on Apple Silicon.)" << std::endl;
    }
#endif
    
    std::cout << "=================================" << std::endl;
    
    // ========================================
    // GEMESSENE BERECHNUNGEN (Loop-basiert)
    // ========================================
    double flops = 2.0 * N * repeats;  // 2 FLOPS pro Element (mult + add)
    double gflops = flops / (total_ms / 1000.0) / 1e9;
    std::cout << "Measured (loop) Performance: " << gflops << " GFLOP/s" << std::endl;

    double bytes_read = 2.0 * N * sizeof(double) * repeats;  // x und y gelesen
    double bandwidth_gb_s = bytes_read / (total_ms / 1000.0) / 1e9;
    std::cout << "Measured (loop) Bandwidth: " << bandwidth_gb_s << " GB/s" << std::endl;
  }
  Kokkos::finalize();
  return 0;
}



