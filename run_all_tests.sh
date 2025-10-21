#!/bin/bash

# Test-Script für alle Implementierungen aus der Tabelle
# Führt alle Tests für macOS (CPU) aus

echo "=========================================="
echo "Kokkos Performance Tests - Alle Varianten"
echo "=========================================="
echo "VECTOR_SIZE: $VECTOR_SIZE"
echo "MATRIX_SIZE: $MATRIX_SIZE"
echo "MATRIX_MATRIX_SIZE: $MATRIX_MATRIX_SIZE"
echo "REPEATS: $REPEATS"
echo ""

# Problemgrößen für verschiedene Tests (können als Parameter übergeben werden)
VECTOR_SIZE=${1:-1000000}    # 10M Elemente für Vektor-Operationen (Default)
MATRIX_SIZE=${2:-2000}        # 2000x2000 Matrix (Default)
MATRIX_MATRIX_SIZE=${3:-1000} # 1000x1000 für Matrix-Matrix (Default)
REPEATS=${4:-100}             # 100 Wiederholungen für bessere Statistik (Default)

# Funktion zum Ausführen eines Tests
run_test() {
    local test_name="$1"
    local executable="$2"
    local size="$3"
    
    echo "----------------------------------------"
    echo "Test: $test_name"
    echo "Executable: $executable"
    echo "Size: $size"
    echo "----------------------------------------"
    
    if [ -f "$executable" ]; then
        ./"$executable" "$size" "$REPEATS"
        echo ""
    else
        echo "ERROR: $executable not found!"
        echo ""
    fi
}

# Wechsle in das OpenMP Build-Verzeichnis
cd build_openmp

echo "Building OpenMP targets..."
make -j$(nproc) || make -j4

echo ""
echo "=========================================="
echo "Serial Build Tests"
echo "=========================================="

# Wechsle in das Serial Build-Verzeichnis
cd ../build_serial

echo "Building Serial targets..."
make -j$(nproc) || make -j4

echo ""
echo "=========================================="
echo "C++ Serial Tests (Serial Build)"
echo "=========================================="

# C++ Serial Tests (aus Serial Build)
run_test "C++ Serial: (x·y) Random" "dot_random_serial" "$VECTOR_SIZE"
run_test "C++ Serial: (x·x) Pattern" "dot_pattern_serial" "$VECTOR_SIZE"
run_test "C++ Serial: (A·x) Matrix-Vector" "matmul_serial" "$MATRIX_SIZE"
run_test "C++ Serial: (A^T·x) Matrix^T-Vector" "matmul_transpose_serial" "$MATRIX_SIZE"
run_test "C++ Serial: (x·x) Norm²" "norm2_serial" "$VECTOR_SIZE"

echo ""
echo "=========================================="
echo "Kokkos Serial Tests (Serial Build)"
echo "=========================================="

# Kokkos Serial Tests (aus Serial Build)
run_test "Kokkos Serial: (x·y) Random" "dot_random" "$VECTOR_SIZE"
run_test "Kokkos Serial: (x·x) Pattern" "dot_pattern" "$VECTOR_SIZE"
run_test "Kokkos Serial: (A·x) Matrix-Vector" "mat_mul" "$MATRIX_SIZE"
run_test "Kokkos Serial: (A^T·x) Matrix^T-Vector" "mat_mul_transp" "$MATRIX_SIZE"
run_test "Kokkos Serial: (x·x) Norm²" "norm2" "$VECTOR_SIZE"
run_test "Kokkos Serial: (y = a*x + y) Axpy" "axpy" "$VECTOR_SIZE"

# Zurück zu OpenMP Build für OpenMP Tests
cd ../build_openmp

echo ""
echo "=========================================="
echo "C++ SIMD Tests - AUSKOMMENTIERT (ARM64 Compiler-Fehler)"
echo "=========================================="

# C++ SIMD Tests - AUSKOMMENTIERT wegen ARM64 Compiler-Fehlern
# run_test "C++ SIMD: (x·y) Random" "dot_random_simd" "$VECTOR_SIZE"
# run_test "C++ SIMD: (x·x) Random" "dot_self_random_simd" "$VECTOR_SIZE"

echo ""
echo "=========================================="
echo "Kokkos OpenMP Tests (OpenMP Build)"
echo "=========================================="

# Kokkos OpenMP Tests (aus OpenMP Build)
run_test "Kokkos OpenMP: (x·y) Random" "dot_random" "$VECTOR_SIZE"
run_test "Kokkos OpenMP: (x·x) Pattern" "dot_pattern" "$VECTOR_SIZE"
run_test "Kokkos OpenMP: (A·x) Matrix-Vector" "mat_mul" "$MATRIX_SIZE"
run_test "Kokkos OpenMP: (A^T·x) Matrix^T-Vector" "mat_mul_transp" "$MATRIX_SIZE"
run_test "Kokkos OpenMP: (x·x) Norm²" "norm2" "$VECTOR_SIZE"
run_test "Kokkos OpenMP: (y = a*x + y) Axpy" "axpy" "$VECTOR_SIZE"

echo ""
echo "=========================================="
echo "Tests abgeschlossen!"
echo "=========================================="
