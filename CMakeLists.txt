cmake_minimum_required(VERSION 3.20)

# Project name 
project(kokkos_project)


set(PROBLEM_SIZE 100000000 CACHE STRING "Problem size for the computation")

# Set the backend to OpenMP
set(KOKKOS_BACKEND "Serial" CACHE STRING "Kokkos backend: OpenMP, Serial, or Threads")

# Configure OpenMP if using OpenMP backend
if(KOKKOS_BACKEND STREQUAL "OpenMP")
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include")
    set(OpenMP_CXX_LIB_NAMES "omp")
    set(OpenMP_omp_LIBRARY "/opt/homebrew/opt/libomp/lib/libomp.dylib")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")

endif()

# Configure based on backend choice
if(KOKKOS_BACKEND STREQUAL "OpenMP")
    set(Kokkos_ENABLE_OPENMP ON)
    set(Kokkos_ENABLE_SERIAL ON)  # Enable Serial for L1 cache tests
elseif(KOKKOS_BACKEND STREQUAL "Serial")
    set(Kokkos_ENABLE_OPENMP OFF)
    set(Kokkos_ENABLE_SERIAL ON)
endif() 


add_subdirectory(/Users/fadi/kokkos ${CMAKE_BINARY_DIR}/kokkos)

function(add_kokkos_exe name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} Kokkos::kokkos)
  target_include_directories(${name} PRIVATE include/)
  target_compile_definitions(${name} PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
endfunction()

# Kokkos Varianten (alle in src/kokkos_variants/)
add_kokkos_exe(dot_random src/kokkos_variants/dot_random.cpp)
add_kokkos_exe(dot_pattern src/kokkos_variants/dot_pattern.cpp)
add_kokkos_exe(mat_mul src/kokkos_variants/mat_mul.cpp)
add_kokkos_exe(mat_mul_transp src/kokkos_variants/mat_mul_transp.cpp)
add_kokkos_exe(norm2 src/kokkos_variants/norm2.cpp)
add_kokkos_exe(axpy src/kokkos_variants/axpy.cpp)

# C++ Serial Versionen sind jetzt in separater CMakeLists_cpp_serial.txt
# Diese werden NICHT mehr hier kompiliert

# C++ SIMD Versionen ohne Kokkos (ARM64 kompatibel) - AUSKOMMENTIERT wegen Compiler-Fehlern
# add_executable(dot_random_simd src/cpp_implementations/dot_random_simd.cpp)
# target_include_directories(dot_random_simd PRIVATE include/ src/cpp_implementations/)
# target_compile_definitions(dot_random_simd PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
# set_target_properties(dot_random_simd PROPERTIES COMPILE_FLAGS "-fno-openmp")

# add_executable(dot_self_random_simd src/cpp_implementations/dot_self_random_simd.cpp)
# target_include_directories(dot_self_random_simd PRIVATE include/ src/cpp_implementations/)
# target_compile_definitions(dot_self_random_simd PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
# set_target_properties(dot_self_random_simd PROPERTIES COMPILE_FLAGS "-fno-openmp")

# Set the build type to Release with M2 Pro optimizations
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -Ofast -mcpu=apple-m2 -DNDEBUG")
set(CMAKE_C_FLAGS_RELEASE "-O3 -Ofast -mcpu=apple-m2 -DNDEBUG")

