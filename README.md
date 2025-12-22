# Kokkos BLAS Performance-Analyse Framework

## Projektbeschreibung

Dieses Repository enthaelt ein Framework zur systematischen Performance-Analyse von mathematischen Operationen mit der Kokkos C++ Performance Portability Library. Das Framework ermoeglicht Laufzeitmessungen verschiedener Algorithmen auf unterschiedlichen Hardware-Architekturen und Execution Spaces.

Das Projekt wurde im Rahmen einer Bachelorarbeit erstellt.

---

## Verzeichnisstruktur

```
kokkos_project/
├── CMakeLists.txt                 # Haupt-Build-Konfiguration
├── README.md                      # Diese Datei
├── src/
│   ├── kokkos_variants/           # Kokkos-Implementierungen
│   │   ├── axpy.cpp               # y = a*x + y
│   │   ├── dot.cpp                # Skalarprodukt x*y
│   │   ├── norm2.cpp              # Norm^2 (Summe der Quadrate)
│   │   ├── mat_mul.cpp            # Matrix-Vektor-Produkt A*x
│   │   └── mat_mul_transp.cpp     # Transponiertes Produkt A^T*x
│   └── cpp_implementations/       # Native C++ Implementierungen (ohne Kokkos)
│       ├── axpy.cpp               # Serial
│       ├── axpy_omp.cpp           # OpenMP
│       ├── axpy_cuda.cu           # CUDA
│       ├── dot.cpp
│       ├── dot_omp.cpp
│       ├── dot_cuda.cu
│       ├── norm2.cpp
│       ├── norm2_omp.cpp
│       ├── norm2_cuda.cu
│       ├── mat_mul.cpp
│       ├── mat_mul_omp.cpp
│       ├── mat_mul_cuda.cu
│       ├── mat_mul_transp.cpp
│       ├── mat_mul_transp_omp.cpp
│       └── mat_mul_transp_cuda.cu
├── include/                       # Header-Dateien (falls vorhanden)
├── build_serial/                  # Build-Verzeichnis fuer Kokkos Serial
├── build_openmp/                  # Build-Verzeichnis fuer Kokkos OpenMP
├── build_cuda/                    # Build-Verzeichnis fuer Kokkos CUDA
├── build_cpp/                     # Build-Verzeichnis fuer natives C++ Serial
├── build_openmp_nativ/            # Build-Verzeichnis fuer natives OpenMP
└── build_cuda_nativ/              # Build-Verzeichnis fuer natives CUDA
```

---

## Implementierte Algorithmen

| Operation | Beschreibung | FLOPs | Speicherzugriff |
|-----------|--------------|-------|-----------------|
| Dot (x*y) | Skalarprodukt zweier Vektoren | 2N | 16N Bytes (2 Reads) |
| Norm2 | Summe der Quadrate eines Vektors | 2N | 8N Bytes (1 Read) |
| Axpy | y = a*x + y | 2N | 24N Bytes (2 Reads, 1 Write) |
| Mat-Vec (A*x) | Matrix-Vektor-Produkt | 2N^2 | 8N^2 + 16N Bytes |
| Mat-Vec (A^T*x) | Transponiertes Matrix-Vektor-Produkt | 2N^2 | 8N^2 + 16N Bytes |

---

## Voraussetzungen

### Benoetigte Software

| Software | Mindestversion | Zweck |
|----------|---------------|-------|
| CMake | 3.20 | Build-System |
| C++ Compiler | C++17-faehig | GCC 9+, Clang 10+ |
| OpenMP | beliebig | Fuer OpenMP-Backends |
| CUDA Toolkit | 11.0+ | Fuer CUDA-Backends (optional) |

### Benoetigte Bibliotheken

1. **Kokkos** (wird automatisch heruntergeladen falls nicht installiert)
   - Version: 4.4.01 (konfiguriert in CMakeLists.txt)
   - Wird via CMake FetchContent geholt

2. **OpenMP** (optional)
   - Fuer Multi-Threading auf CPU
   - Wird vom System bereitgestellt (Teil des Compilers)

3. **CUDA Toolkit** (optional)
   - Fuer GPU-Beschleunigung
   - Muss separat installiert werden

---

## Wichtig: Pfade in CMakeLists.txt anpassen

Vor dem Bauen muessen folgende Pfade in der CMakeLists.txt an das eigene System angepasst werden:

### 1. CUDA-Compiler-Pfad (Zeile 79)

```cmake
set(CMAKE_CUDA_COMPILER "/usr/bin/clang++" CACHE FILEPATH "" FORCE)
```

Aendern zu dem Pfad des eigenen Clang- oder nvcc-Compilers.

### 2. CUDA-Architektur (Zeilen 80, 217)

```cmake
set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures")
set(Kokkos_ARCH_TURING75 ON CACHE BOOL "" FORCE)
```

Die Architektur muss zur eigenen GPU passen:
- GTX 1660 / RTX 2000-Serie: 75 (Turing)
- RTX 3000-Serie: 86 (Ampere)
- RTX 4000-Serie: 89 (Ada Lovelace)
- Aeltere GPUs: siehe NVIDIA Dokumentation

### 3. Kokkos-Version (Zeile 202)

```cmake
URL https://github.com/kokkos/kokkos/archive/refs/tags/4.4.01.tar.gz
```

Falls eine andere Version gewuenscht ist.

---

## Build-Anleitung

### Variante 1: Kokkos mit Serial-Backend

Fuer Single-Thread-Ausfuehrung ohne Parallelisierung:

```bash
mkdir build_serial
cd build_serial
cmake -DKOKKOS_BACKEND=Serial ..
make -j$(nproc)
```

### Variante 2: Kokkos mit OpenMP-Backend

Fuer Multi-Thread-Ausfuehrung auf der CPU:

```bash
mkdir build_openmp
cd build_openmp
cmake -DKOKKOS_BACKEND=OpenMP ..
make -j$(nproc)
```

### Variante 3: Kokkos mit CUDA-Backend

Fuer GPU-Ausfuehrung (erfordert CUDA):

```bash
mkdir build_cuda
cd build_cuda
cmake -DKOKKOS_BACKEND=CUDA ..
make -j$(nproc)
```

### Variante 4: Natives C++ (ohne Kokkos)

Fuer reine C++ Serial-Implementierungen:

```bash
mkdir build_cpp
cd build_cpp
cmake -DCPP_SERIAL_ONLY=ON ..
make -j$(nproc)
```

### Variante 5: Alle nativen Implementierungen (Serial, OpenMP, CUDA ohne Kokkos)

```bash
mkdir build_native
cd build_native
cmake -DCPP_NATIVE_ONLY=ON ..
make -j$(nproc)
```

---

## CMake-Optionen

| Option | Werte | Beschreibung |
|--------|-------|--------------|
| KOKKOS_BACKEND | Serial, OpenMP, CUDA, Threads | Waehlt das Kokkos-Backend |
| CPP_SERIAL_ONLY | ON/OFF | Baut nur C++ Serial (ohne Kokkos) |
| CPP_NATIVE_ONLY | ON/OFF | Baut alle nativen Varianten (ohne Kokkos) |
| PROBLEM_SIZE | Zahl | Compile-time Problemgroesse (Standard: 100000000) |
| ENABLE_OPENMP | ON/OFF | OpenMP aktivieren |
| ENABLE_SERIAL | ON/OFF | Serial aktivieren |
| ENABLE_CUDA | ON/OFF | CUDA aktivieren |

### Beispiel mit Problemgroesse

```bash
cmake -DKOKKOS_BACKEND=OpenMP -DPROBLEM_SIZE=50000000 ..
```

---

## Ausfuehrung

### Allgemeines Format

```bash
./programmname [problemgroesse] [wiederholungen]
```

- problemgroesse: Anzahl der Elemente (Standard: PROBLEM_SIZE aus CMake)
- wiederholungen: Anzahl der Benchmark-Durchlaeufe (Standard: 10)

### Beispiele

#### Vektor-Operationen (Dot, Norm2, Axpy)

```bash
# Kokkos OpenMP mit 100 Millionen Elementen, 5 Wiederholungen
cd build_openmp
./dot 100000000 5
./norm2 100000000 5
./axpy 100000000 5

# Natives C++ Serial
cd build_cpp
./dot 100000000 5

# Natives OpenMP
cd build_openmp_nativ
./dot_omp 100000000 5
```

#### Matrix-Vektor-Operationen

```bash
# N x N Matrix (hier: 1000 x 1000), 10 Wiederholungen
cd build_openmp
./mat_mul 1000 10
./mat_mul_transp 1000 10

# Groessere Matrix (10000 x 10000)
./mat_mul 10000 100
```

### Ausgabeformat

Jedes Programm gibt folgende Informationen aus:

```
Repeats: 10
Execution space: OpenMP
Matrix size: 1000x1000
Concurrency (threads): 8
Allocation time: 5.23 ms
Initialization time: 12.45 ms
Allocation + Initialization time: 17.68 ms
Result (first 5 elements): 1234.56 2345.67 ...
Matrix-Vector time total: 1500.34 ms
Matrix-Vector time average (10 runs): 150.034 ms
Performance: 13.33 GFLOP/s
Bandwidth: 53.32 GB/s
```

---

## OpenMP-Umgebungsvariablen

Fuer optimale OpenMP-Performance:

```bash
# Thread-Anzahl festlegen
export OMP_NUM_THREADS=8

# Thread-Affinitaet fuer bessere Cache-Nutzung
export OMP_PROC_BIND=spread
export OMP_PLACES=cores

# Dann ausfuehren
./dot 100000000 5
```

---

## Erzeugte Executables

### Nach Kokkos-Build (build_serial, build_openmp, build_cuda)

- axpy
- dot
- norm2
- mat_mul
- mat_mul_transp

### Nach nativem C++-Build (build_cpp)

- axpy
- dot
- norm2
- mat_mul
- mat_mul_transp

### Nach nativem OpenMP-Build (build_openmp_nativ)

- axpy_omp
- dot_omp
- norm2_omp
- mat_mul_omp
- mat_mul_transp_omp

### Nach nativem CUDA-Build (build_cuda_nativ)

- axpy_cuda
- dot_cuda
- norm2_cuda
- mat_mul_cuda
- mat_mul_transp_cuda

---

## Performance-Metriken

### Berechnete Metriken

| Metrik | Einheit | Beschreibung |
|--------|---------|--------------|
| Laufzeit | ms | Durchschnittliche Zeit pro Ausfuehrung |
| Performance | GFLOP/s | Milliarden Gleitkommaoperationen pro Sekunde |
| Bandbreite | GB/s | Datendurchsatz in Gigabyte pro Sekunde |

### Bandbreiten-Berechnung

Die Bandbreite wird wie folgt berechnet:

```
Bytes = (gelesene Bytes + geschriebene Bytes) * Wiederholungen
Bandbreite = Bytes / Zeit / 10^9  [GB/s]
```

---

## Compiler-Flags

Die CMakeLists.txt verwendet folgende Optimierungsflags:

```cmake
-O3          # Maximale Optimierung
-Ofast       # Aggressive Optimierungen (inkl. fast-math)
-march=native # Nutzt alle CPU-Features des Host-Systems
```

---

## Bekannte Einschraenkungen

1. CUDA-Builds erfordern kompatible GPU und installiertes CUDA Toolkit
2. Bei grossen Matrizen (N > 30000) kann der GPU-Speicher nicht ausreichen
3. Die Matrix-Vektor-CUDA-Implementierung ist nicht optimal (nur ein Thread pro Zeile)
4. Kokkos wird bei jedem Build neu heruntergeladen, falls nicht lokal installiert

---

## Fehlerbehebung

### Kokkos wird nicht gefunden

```bash
# Option 1: Kokkos lokal installieren
git clone https://github.com/kokkos/kokkos.git
cd kokkos
mkdir build && cd build
cmake -DCMAKE_INSTALL_PREFIX=/opt/kokkos -DKokkos_ENABLE_OPENMP=ON ..
make install

# Dann beim Build angeben:
cmake -DKokkos_ROOT=/opt/kokkos ..
```

### OpenMP nicht verfuegbar

```bash
# GCC
sudo apt install libomp-dev

# Clang
sudo apt install libomp-dev
```

### CUDA-Fehler

- Pruefe CUDA-Installation: `nvcc --version`
- Pruefe GPU-Treiber: `nvidia-smi`
- Passe CUDA-Architektur in CMakeLists.txt an

---

## Lizenz und Urheberrecht

Copyright (c) 2025 Fadi Mekdad - Alle Rechte vorbehalten.

Dieses Projekt ist Teil einer Bachelorarbeit.

### Nutzungsbedingungen

- Der Quellcode darf ohne ausdrueckliche schriftliche Genehmigung des Autors NICHT kopiert, modifiziert, verteilt oder anderweitig verwendet werden.
- Das Ansehen des Codes zu Lernzwecken ist gestattet.
- Fuer jegliche Nutzung, die ueber das reine Ansehen hinausgeht, ist eine Genehmigung erforderlich.

### Kontakt

Bei Interesse an der Nutzung dieses Codes oder bei Fragen zur Bachelorarbeit:
- GitHub: [@MkFadi](https://github.com/MkFadi)

### Akademische Zitierung

Bei Referenzierung in akademischen Arbeiten bitte wie folgt zitieren:

```
Kokkos BLAS Performance-Analyse Framework (2025)
GitHub: https://github.com/MkFadi/Bachelorarbeit
```
