// dot_pattern_serial.cpp - C++ Serial Version für Pattern-basierte Dot-Product
#include <chrono>
#include <iostream>
#include <vector>
#include <cstdint>

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 1000000
#endif

// Serial Dot Product für double Vektoren
double serial_dot_double(const std::vector<double>& x, const std::vector<double>& y) {
    double sum = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        sum += x[i] * y[i];
    }
    return sum;
}

int main(int argc, char* argv[]) {
    // Problemgröße aus CLI oder Fallback
    std::size_t N = (argc > 1) ? std::stoull(argv[1]) : PROBLEM_SIZE;
    std::cout << "Execution space: Serial C++" << "\n";
    std::cout << "Problem size: " << N << "\n";
    std::cout << "Concurrency (threads): 1" << "\n";

    auto t_init0 = std::chrono::high_resolution_clock::now();
    
    // Pattern-basierte Initialisierung (deterministisch): x(i)=y(i)=i+1
    std::vector<double> x(N), y(N);
    for (std::size_t i = 0; i < N; ++i) {
        // Pattern: x(i) = y(i) = i+1
        double v = static_cast<double>(i + 1);
        x[i] = v;
        y[i] = v;
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    double dot = serial_dot_double(x, y);
    auto t_init1 = std::chrono::high_resolution_clock::now();
    auto ms_init = std::chrono::duration_cast<std::chrono::milliseconds>(t_init1 - t_init0).count();
    std::cout << "Init time: " << ms_init << " ms\n";

    auto t1 = std::chrono::high_resolution_clock::now();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();

    std::cout << "Time taken: " << ms << " ms\n";
    std::cout << "Dot result: " << dot << "\n";
    
    return 0;
}
