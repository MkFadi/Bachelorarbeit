cmake_minimum_required(VERSION 3.20)
project(kokkos_project)

# ---- Optionen/Parameter -------------------------------------------------------
# Compile-time Problemgröße (kann mit -DPROBLEM_SIZE=… überschrieben werden)
set(PROBLEM_SIZE 100000000 CACHE STRING "Problem size for the computation")

add_compile_definitions(ENABLE_OPENMP=ON)
if(NOT MSVC)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-Ofast>
    $<$<COMPILE_LANGUAGE:CXX>:-march=native>
  )
endif()

# Option zum Bauen nur der C++ Serial-Implementierungen (ohne Kokkos)
option(CPP_SERIAL_ONLY "Build only pure C++ serial implementations (no Kokkos)" OFF)

# Option zum Bauen aller nativen C++ Implementierungen (Serial, OpenMP, CUDA - ohne Kokkos)
option(CPP_NATIVE_ONLY "Build all native C++ implementations (Serial, OpenMP, CUDA - no Kokkos)" OFF)

# Kokkos-Backends (nur relevant wenn CPP_SERIAL_ONLY=OFF)
option(ENABLE_OPENMP   "Enable OpenMP backend"   ON)
option(ENABLE_SERIAL   "Enable Serial backend"   ON)
option(ENABLE_THREADS  "Enable Threads backend"  OFF)
option(ENABLE_CUDA     "Enable CUDA backend"     OFF)

# Optional: Einfache Backend-Auswahl per -DKOKKOS_BACKEND=CUDA|OPENMP|THREADS|SERIAL
set(KOKKOS_BACKEND "" CACHE STRING "Override backend (CUDA|OPENMP|THREADS|SERIAL)")
if(KOKKOS_BACKEND)
  string(TOUPPER "${KOKKOS_BACKEND}" _KB)
  if(_KB STREQUAL "CUDA")
    set(ENABLE_CUDA ON  CACHE BOOL "" FORCE)
    set(ENABLE_SERIAL ON CACHE BOOL "" FORCE)  # CUDA braucht Host-Execution-Space
    set(ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
    set(ENABLE_THREADS OFF CACHE BOOL "" FORCE)

  elseif(_KB STREQUAL "OPENMP")
    set(ENABLE_OPENMP ON  CACHE BOOL "" FORCE)
    set(ENABLE_CUDA   OFF CACHE BOOL "" FORCE)
    set(ENABLE_THREADS OFF CACHE BOOL "" FORCE)
    set(ENABLE_SERIAL OFF  CACHE BOOL "" FORCE)

  elseif(_KB STREQUAL "THREADS")
    set(ENABLE_THREADS ON  CACHE BOOL "" FORCE)
    set(ENABLE_SERIAL ON CACHE BOOL "" FORCE)
    set(ENABLE_OPENMP  OFF CACHE BOOL "" FORCE)
    set(ENABLE_CUDA    OFF CACHE BOOL "" FORCE)

  elseif(_KB STREQUAL "SERIAL")
    set(ENABLE_SERIAL ON  CACHE BOOL "" FORCE)
    set(ENABLE_OPENMP OFF CACHE BOOL "" FORCE)
    set(ENABLE_THREADS OFF CACHE BOOL "" FORCE)
    set(ENABLE_CUDA   OFF CACHE BOOL "" FORCE)
  endif()
endif()

if(CPP_NATIVE_ONLY)
  # ============================================================================
  # Alle nativen C++ Implementierungen (Serial, OpenMP, CUDA - ohne Kokkos)
  # ============================================================================
  message(STATUS "Building ALL native C++ implementations (Serial, OpenMP, CUDA - no Kokkos)")
  
  # OpenMP finden
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found: ${OpenMP_CXX_VERSION}")
  else()
    message(WARNING "OpenMP not found - OpenMP variants will not be built")
  endif()
  
  # CUDA finden - mit Clang als CUDA-Compiler (wie Kokkos es macht)
  # Clang kann CUDA direkt kompilieren, ohne nvcc!
  find_package(CUDAToolkit QUIET)
  
  if(CUDAToolkit_FOUND)
    # Verwende Clang als CUDA-Compiler (nicht nvcc!)
    set(CMAKE_CUDA_COMPILER "/usr/bin/clang++" CACHE FILEPATH "" FORCE)
    set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures")
    # Clang braucht --cuda-path und -x cuda
    set(CMAKE_CUDA_FLAGS "--cuda-path=${CUDAToolkit_BIN_DIR}/.. --cuda-gpu-arch=sm_75" CACHE STRING "" FORCE)
    
    enable_language(CUDA)
    message(STATUS "CUDA found via Clang: ${CMAKE_CUDA_COMPILER}")
    message(STATUS "CUDA Toolkit: ${CUDAToolkit_BIN_DIR}")
  else()
    message(WARNING "CUDA Toolkit not found - CUDA variants will not be built")
  endif()
  
  # 1. Serial-Varianten (ohne _omp und ohne _cuda im Namen)
  file(GLOB ALL_CPP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp_implementations/*.cpp)
  foreach(_src ${ALL_CPP_SOURCES})
    get_filename_component(_name ${_src} NAME_WE)
    # Überspringe OpenMP-Varianten hier
    if(NOT _name MATCHES "_omp$")
      add_executable(${_name} ${_src})
      target_compile_features(${_name} PRIVATE cxx_std_17)
      target_compile_definitions(${_name} PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
      target_include_directories(${_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_options(${_name} PRIVATE -fno-openmp)  # Explizit kein OpenMP für Serial
      if(NOT MSVC)
        target_compile_options(${_name} PRIVATE -Wall -Wextra -Wpedantic)
      endif()
    endif()
  endforeach()
  
  # 2. OpenMP-Varianten (Dateien mit _omp im Namen)
  if(OpenMP_CXX_FOUND)
    file(GLOB OMP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp_implementations/*_omp.cpp)
    foreach(_src ${OMP_SOURCES})
      get_filename_component(_name ${_src} NAME_WE)
      add_executable(${_name} ${_src})
      target_compile_features(${_name} PRIVATE cxx_std_17)
      target_compile_definitions(${_name} PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
      target_include_directories(${_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_link_libraries(${_name} PRIVATE OpenMP::OpenMP_CXX)
      if(NOT MSVC)
        target_compile_options(${_name} PRIVATE -Wall -Wextra -Wpedantic)
      endif()
    endforeach()
  endif()
  
  # 3. CUDA-Varianten (.cu Dateien)
  if(CMAKE_CUDA_COMPILER)
    file(GLOB CUDA_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp_implementations/*.cu)
    foreach(_src ${CUDA_SOURCES})
      get_filename_component(_name ${_src} NAME_WE)
      add_executable(${_name} ${_src})
      set_target_properties(${_name} PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
      )
      target_compile_definitions(${_name} PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
      target_include_directories(${_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      if(TARGET CUDAToolkit::cudart)
        target_link_libraries(${_name} PRIVATE CUDAToolkit::cudart)
      endif()
      # Optimierungsflags für CUDA
      target_compile_options(${_name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
    endforeach()
  endif()

elseif(CPP_SERIAL_ONLY)
  # ============================================================================
  # Nur reine C++ Serial-Implementierungen (ohne Kokkos)
  # ============================================================================
  message(STATUS "Building ONLY pure C++ serial implementations (no Kokkos)")
  
  file(GLOB SERIAL_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/cpp_implementations/*.cpp)
  foreach(_src ${SERIAL_SOURCES})
    get_filename_component(_name ${_src} NAME_WE)
    # Überspringe OpenMP-Varianten
    if(NOT _name MATCHES "_omp$")
      add_executable(${_name} ${_src})
      target_compile_features(${_name} PRIVATE cxx_std_17)
      target_compile_definitions(${_name} PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
      target_include_directories(${_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_options(${_name} PRIVATE -fno-openmp)  # Explizit kein OpenMP
      if(MSVC)
        target_compile_options(${_name} PRIVATE /W4)
      else()
        target_compile_options(${_name} PRIVATE -Wall -Wextra -Wpedantic)
      endif()
    endif()
  endforeach()
  
else()
  



  # Kokkos-Build
 

  # Host/Toolchain-Funde (für direktes Verlinken, falls verfügbar)
  if(ENABLE_OPENMP)
    find_package(OpenMP QUIET)
  endif()
  if(ENABLE_THREADS)
    find_package(Threads QUIET)
  endif()
  if(ENABLE_CUDA)
    # Für CUDA-Runtime/Toolkit-Ziele (z.B. CUDAToolkit::cudart)
    find_package(CUDAToolkit QUIET)
    # Clang kann direkt CUDA kompilieren (kein nvcc_wrapper nötig)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      message(STATUS "Using Clang for CUDA compilation")
    elseif(NOT CMAKE_CXX_COMPILER MATCHES "nvcc_wrapper")
      message(STATUS "CUDA aktiviert. Für Kokkos+CUDA empfohlen: -DCMAKE_CXX_COMPILER=/pfad/zu/nvcc_wrapper oder Clang")
    endif()
  endif()

  # Versuche zuerst, ein installiertes Kokkos zu finden
  find_package(Kokkos QUIET CONFIG)

  if(NOT Kokkos_FOUND)
    include(FetchContent)
    # Wähle hier eine Version/Tag deiner Wahl (Beispiel: 4.4.01). Stabiler als 'master'.
    FetchContent_Declare(
      kokkos
      URL https://github.com/kokkos/kokkos/archive/refs/tags/4.4.01.tar.gz
    )
    # Kokkos-CMake-Options setzen, bevor es gefetched wird
    set(Kokkos_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_TESTS    OFF CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_OPENMP   ${ENABLE_OPENMP}  CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_SERIAL   ${ENABLE_SERIAL}  CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_THREADS  ${ENABLE_THREADS} CACHE BOOL "" FORCE)
    set(Kokkos_ENABLE_CUDA     ${ENABLE_CUDA}    CACHE BOOL "" FORCE)
    if(ENABLE_CUDA)
      # Übliche Einstellung für Device-Lambdas
      set(Kokkos_ENABLE_CUDA_LAMBDA ON CACHE BOOL "" FORCE)
      # GTX 1660 ist Turing (SM_75 / Compute Capability 7.5)
      set(Kokkos_ARCH_TURING75 ON CACHE BOOL "" FORCE)
      # Explizit Compute Capability setzen, um Forward Compatibility Probleme zu vermeiden
      set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures" FORCE)
      # Für Clang als CUDA-Compiler
      if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(Kokkos_ENABLE_CUDA_CLANG ON CACHE BOOL "" FORCE)
        # Clang benötigt explizite Architektur-Angabe
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_75" CACHE STRING "" FORCE)
      endif()
    endif()

    FetchContent_MakeAvailable(kokkos)
  endif()

  # ---- Ziel definieren ----------------------------------------------------------
  # kokkos_project executable wurde entfernt (main.cpp gelöscht)

  # Release als Default, falls nichts gesetzt wurde
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()

  # ---- Zusätzliche Executables pro Quelldatei -------------------------------
  # Nur Kokkos-Varianten bauen
  file(GLOB KOKKOS_VARIANT_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/kokkos_variants/*.cpp
  )
  foreach(_src ${KOKKOS_VARIANT_SOURCES})
    get_filename_component(_name ${_src} NAME_WE)
    add_executable(${_name} ${_src})
    target_compile_features(${_name} PRIVATE cxx_std_17)
    target_compile_definitions(${_name} PRIVATE PROBLEM_SIZE=${PROBLEM_SIZE})
    target_include_directories(${_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(${_name} PRIVATE Kokkos::kokkos)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(${_name} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(TARGET Threads::Threads)
      target_link_libraries(${_name} PRIVATE Threads::Threads)
    endif()
    if(TARGET CUDAToolkit::cudart)
      target_link_libraries(${_name} PRIVATE CUDAToolkit::cudart)
    endif()
    if(MSVC)
      target_compile_options(${_name} PRIVATE /W4)
    else()
      target_compile_options(${_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
  endforeach()
  
endif()
