#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <cuda_runtime.h>
#include <fstream>

#define DEBUG (0)

/**
 * @brief Times the execution of thrust::sort using a given execution policy.
 *
 * This function uses CUDA events to measure the elapsed time of a thrust sort
 * operation on the provided vector using the specified execution policy.
 *
 * @tparam ExecutionPolicy The thrust execution policy (e.g., thrust::seq, thrust::device, thrust::cuda::par).
 * @tparam VectorType A thrust-compatible vector type (e.g., thrust::device_vector or thrust::host_vector).
 * @param policy The execution policy to use for sorting.
 * @param d_vec The vector to sort.
 * @param label A label for logging the sort timing.
 * @return The elapsed time in milliseconds.
 */
template <typename ExecutionPolicy, typename VectorType>
float time_thrust_sort(ExecutionPolicy&& policy, VectorType& d_vec, const std::string& label) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    thrust::sort(std::forward<ExecutionPolicy>(policy), d_vec.begin(), d_vec.end());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << label << " sort time: " << milliseconds << " ms\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return milliseconds;
}

/**
 * @brief Verifies if a sorted device vector matches a sorted host vector.
 *
 * This function copies the sorted device vector back to host memory and compares
 * it with a reference sorted host vector to check correctness.
 *
 * @tparam VectorType A thrust-compatible device vector type (e.g., thrust::device_vector).
 * @param sorted_host The expected sorted result on the host.
 * @param sorted_device The sorted vector on the device.
 * @return true if the vectors match, false otherwise.
 */
template <typename VectorType>
bool verify_sort(const std::vector<int>& sorted_host, VectorType& sorted_device) {
    std::vector<int> device_result(sorted_device.size());
    thrust::copy(sorted_device.begin(), sorted_device.end(), device_result.begin());
    return std::equal(sorted_host.begin(), sorted_host.end(), device_result.begin());
}

/**
 * @brief Reads integers from a file into a std::vector.
 *
 * This function reads up to `size` integers from the specified file into the
 * provided vector. It returns an error code if reading fails.
 *
 * @param filename The path to the input file.
 * @param data The vector to store the integers.
 * @param size The number of integers to read.
 * @return 0 on success, -1 on failure.
 */
int readIntegersFromFile(const std::string& filename, std::vector<int>& data, int size)
{
    std::ifstream infile(filename);

    if (!infile.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return -1;
    }

    int value;
    for (int i = 0; i < size; i++) {
        if (infile >> value) {
            data[i] = value;
        } else {
            return -1;
        }
    }

    return 0;
}

/**
 * @brief Appends a floating-point value to a file depending on the active policy.
 *
 * The output file path is determined by which `POLICY_X` macro is defined at compile time.
 * Used to log timing results for performance comparison across different policies.
 *
 * @param value The value (e.g., sort time) to append.
 */
void append_to_file(float value) {
#if defined(POLICY_1)
    const char* filename = "measurements/policy1_result.txt";
#elif defined(POLICY_2)
    const char* filename = "measurements/policy2_result.txt";
#else
    const char* filename = "measurements/policy3_result.txt";
#endif
    FILE* file = fopen(filename, "a");  // Open in append mode
    if (file == nullptr) {
        fprintf(stderr, "Error: Cannot open file %s\n", filename);
        return;
    }
    fprintf(file, "%.3f\n", value);
    fclose(file);
}

/**
 * @brief Main entry point for benchmarking Thrust sort with various execution policies.
 *
 * This program reads integer data from a file (or generates random data if DEBUG is enabled),
 * sorts the data using Thrust with a selected execution policy (e.g., thrust::seq, thrust::host,
 * thrust::device) verifies correctness, and logs the execution time.
 *
 * Usage:
 * @code
 * ./program <filename> <input_size_power>
 * @endcode
 * where the input size is 2^<input_size_power>.
 *
 * Compile with one of the following macros to select a policy:
 * - POLICY_1: `thrust::seq` (sequential on host)
 * - POLICY_2: `thrust::host` (parallel on host)
 * - POLICY_3: `thrust::device` (GPU device)
 *
 * @param argc Number of command-line arguments.
 * @param argv Command-line argument values.
 * @return 0 on success, 1 on failure.
 */
int main(int argc, char* argv[])
{

    if (argc != 3) {
        printf("Usage: %s <filename> <input_size_power>\n", argv[0]);
        return 1;
    }
    
    const char* filename = argv[1];
    const int N = 1 << atoi(argv[2]);
    
    srand(1); // Seed random number generator for reproducibility

    std::vector<int> h_vec(N);

#if DEBUG
    std::srand(static_cast<unsigned>(std::time(nullptr)));
    for (int i = 0; i < N; ++i) {
        h_vec[i] = std::rand() % 1000000;
    }
#else
    readIntegersFromFile(filename, h_vec, N);
#endif

    // Create reference sorted host vector for correctness checking
    std::vector<int> h_vec_sorted = h_vec;
    std::sort(h_vec_sorted.begin(), h_vec_sorted.end());

    // 1. Sequential (single-threaded on host)
#if defined(POLICY_1)
    thrust::host_vector<int> d_vec = h_vec;
    float time = time_thrust_sort(thrust::seq, d_vec, "thrust::seq");
    std::cout << "POL1 Correct: " << (verify_sort(h_vec_sorted, d_vec) ? "yes" : "no") << "\n\n";
    // 2. Host parallel (TBB/OpenMP if available)
#elif defined(POLICY_2)
    thrust::host_vector<int> d_vec = h_vec;
    float time = time_thrust_sort(thrust::host, d_vec, "thrust::host");
    std::cout << "POL2 Correct: " << (verify_sort(h_vec_sorted, d_vec) ? "yes" : "no") << "\n\n";
#else
    // 3. GPU device
    thrust::device_vector<int> d_vec = h_vec;
    float time = time_thrust_sort(thrust::device, d_vec, "thrust::device");
    std::cout << "POL3 Correct: " << (verify_sort(h_vec_sorted, d_vec) ? "yes" : "no") << "\n\n";
#endif

#if DEBUG
    // Show a few sorted results
    std::cout << "First 10 sorted values from GPU sort:\n";
    thrust::copy(d_vec.begin(), d_vec.begin() + 10, std::ostream_iterator<int>(std::cout, " "));
    std::cout << "\n";
#endif

    append_to_file(time);

    return 0;
}