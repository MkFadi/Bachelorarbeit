#include <Kokkos_Core.hpp>
#include <iostream>
#include <chrono>
#include <cmath>

// compile_time congigurable problem size 

#ifndef PROBLEM_SIZE
#define PROBLEM_SIZE 123456
#endif

// complex_work which can't be optimzed by the compiler 
KOKKOS_INLINE_FUNCTION
double complex_work(int i ) {
    double result = 0.0;
    // extra hard work for the compiler 
    for (int j = 0; j < 100; j++) {
        result += std::sin(i*0.1 + j*0.01) * std::cos(i*0.05+ j*0.02);
        }
    return result;
}

int main(int argc, char* argv[]) {
    
    // Initialize Kokkos 
    Kokkos::initialize(argc, argv);

    // printing which execution space is being used 
    std::cout << "Execution space: " << Kokkos::DefaultExecutionSpace::name() << std::endl;
    // print the problem size 
    std::cout << "Problem size: " << PROBLEM_SIZE << std::endl;

    // printing the number of threads 
    std::cout << "Number of threads: " << Kokkos::DefaultExecutionSpace::concurrency() << std::endl;

    // printing the number of cores 
    std::cout << "Number of cores: " << Kokkos::DefaultExecutionSpace::concurrency() << std::endl;
    

    // start timer 
    auto start_time = std::chrono::high_resolution_clock::now();

    // TODO; my parallel Code 
    double sum = 0.0;
    Kokkos::parallel_reduce ("complex_work", PROBLEM_SIZE, KOKKOS_LAMBDA(const int i, double& local_sum){
        local_sum += complex_work(i);
    }, sum);

    // Kokkos::fence() ensures that all previously launched Kokkos operations (such as parallel kernels)
    // have completed before proceeding. This is important for accurate timing and correctness,
    // as it acts as a synchronization point between the host and device.
    Kokkos::fence();

    
    // stop timer 
    auto end_time = std::chrono::high_resolution_clock::now();

    // calculate the time taken 
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    // print the time taken 
    std::cout << "Time taken: " << duration.count() << " milliseconds" << std::endl;
    std::cout << "Sum result: " << sum << std::endl;

    // Finalize Kokkos 
    Kokkos::finalize();

    return 0;
}
