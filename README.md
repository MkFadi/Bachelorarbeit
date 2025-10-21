# Kokkos BLAS Performance Analysis Framework

## 🎯 Project Overview

This repository contains a comprehensive performance analysis framework for mathematical operations using the **Kokkos C++ Performance Portability Library**. The framework enables systematic performance measurements of various algorithms on different hardware architectures and execution spaces.

## 📊 Implemented Algorithms

### Mathematical Operations:
- **Dot Product (x·y)**: Random and pattern-based data
- **Dot Product (x·x)**: Norm² calculation with pattern data
- **Matrix-Vector Multiplication (A·x)**: Standard matrix-vector product
- **Transposed Matrix-Vector (A^T·x)**: Transposed matrix-vector multiplication
- **Axpy Operation (y = a*x + y)**: Scaled vector addition

### Implementation Variants:
- **Kokkos OpenMP**: Multi-threaded parallelization
- **Kokkos Serial**: Single-threaded execution
- **C++ Serial**: Native C++ implementations (without Kokkos)

## 🔧 Technical Architecture

### Code Organization:
```
src/
├── kokkos_variants/     # Kokkos implementations
│   ├── dot_random.cpp
│   ├── dot_pattern.cpp
│   ├── mat_mul.cpp
│   ├── mat_mul_transp.cpp
│   ├── norm2.cpp
│   └── axpy.cpp
└── cpp_implementations/ # Native C++ implementations
    ├── dot_random_serial.cpp
    ├── dot_pattern_serial.cpp
    ├── matmul_serial.cpp
    ├── matmul_transpose_serial.cpp
    └── norm2_serial.cpp
```

### Build System:
- **CMake-based** with separate build directories
- **OpenMP Build**: `build_openmp/` (Kokkos OpenMP + Serial)
- **Serial Build**: `build_serial/` (Kokkos Serial)
- **C++ Serial Build**: `build_cpp_serial/` (Native C++)

## 🚀 Quick Start

### Prerequisites:
- CMake 3.20+
- C++17 compatible compiler
- Kokkos library
- OpenMP (for OpenMP builds)

### Build Instructions:

#### 1. OpenMP Build (Kokkos):
```bash
mkdir build_openmp
cd build_openmp
cmake -DKOKKOS_BACKEND=OpenMP -DPROBLEM_SIZE=100000000 ..
make -j4
```

#### 2. Serial Build (Kokkos):
```bash
mkdir build_serial
cd build_serial
cmake -DKOKKOS_BACKEND=Serial -DPROBLEM_SIZE=100000000 ..
make -j4
```

#### 3. C++ Serial Build:
```bash
mkdir build_cpp_serial
cd build_cpp_serial
cmake -f ../CMakeLists_cpp_serial.txt -DPROBLEM_SIZE=100000000 ..
make -j4
```

## 📈 Performance Metrics

### Measured Metrics:
- **GFLOP/s**: Giga Floating Point Operations per Second
- **GB/s**: GigaBytes per Second (Memory Bandwidth)
- **Latency**: Execution time in milliseconds
- **Scaling**: Performance vs. thread count
- **Cache Efficiency**: L1/L2/DRAM bandwidth measurements

### Hardware-Specific Optimizations:
- **Apple Silicon M2 Pro**: Optimized compiler flags (`-mcpu=apple-m2`)
- **OpenMP Optimization**: `OMP_PROC_BIND=spread`, `OMP_PLACES=cores`
- **Memory Management**: Memory-optimized problem sizes
- **Warmup Runs**: Cache-JIT optimization

## 🧪 Usage Examples

### Basic Performance Test:
```bash
# OpenMP version
cd build_openmp
./axpy 100000000 5

# Serial version
cd build_serial
./axpy 100000000 5

# C++ Serial version
cd build_cpp_serial
./axpy_serial 100000000 5
```

### Matrix-Vector Multiplication:
```bash
# Test with 1000x1000 matrix
./mat_mul 1000 10
./mat_mul_transp 1000 10
```

## 📊 Expected Performance (M2 Pro)

### Memory-Optimized Problem Sizes:
- **Safe**: N = 50-200M elements (~1.2-4.8 GB)
- **Maximum**: N = 500M elements (~12 GB)

### Performance Expectations:
- **1 Thread**: 5-15 GB/s
- **10 Threads**: 50-100+ GB/s
- **GFLOP/s**: ~0.4-1.2 (memory-bound)

## 🔬 Scientific Methodology

### Timing Strategies:
- **High-resolution Clock**: `std::chrono::high_resolution_clock`
- **Warmup Runs**: Cache and JIT optimization
- **Multiple Repeats**: Statistical robustness
- **Dead-Code-Elimination**: `volatile` sink prevention

### Memory Accounting:
- **Dot Product**: 2 Reads (x, y) = 16 Bytes/element
- **Matrix-Vector**: N² Reads + N Writes
- **Axpy**: 2 Reads + 1 Write = 24 Bytes/element

## 📋 Research Applications

### HPC Performance Analysis:
- **Algorithm Comparison**: Kokkos vs. Native C++
- **Hardware Characterization**: M2 Pro performance profiles
- **Scaling Studies**: Thread performance analysis
- **Memory Bottleneck**: Cache hierarchy understanding

### Bachelor Thesis Focus:
- **Theoretical Foundations**: Roofline model, Amdahl's Law
- **Practical Implementation**: Kokkos framework
- **Measurement Methodology**: Scientifically robust performance analysis
- **Result Interpretation**: Hardware and algorithm-specific insights

## 🛠️ Technical Highlights

- **Memory-optimized problem sizes** for M2 Pro (16 GB RAM)
- **OpenMP thread affinity** for optimal core utilization
- **Compiler optimizations** (`-O3 -Ofast -mcpu=apple-m2`)
- **Separate build systems** for different implementation variants
- **Scientifically robust measurement methodology** with warmup and statistical validation

## 📄 License

This project is part of a Bachelor's thesis research. Please cite appropriately if used in academic work.

## 🤝 Contributing

This is a research project. For questions or suggestions, please contact the author.

---

**Framework for systematic performance analysis in HPC research, enabling deep insights into mathematical algorithm behavior on modern hardware.**
