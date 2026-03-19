#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>
#include <thrust/reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <fstream>

#include "../histogram.h"

#define DEBUG (0)

/**
 * @brief Fills the input vector with random integers up to maxValue.
 *
 * @param input Vector to fill with random integers.
 * @param maxValue Maximum value (exclusive) for random integers.
 *
 * If DEBUG is enabled, prints the first few generated values.
 */
void generateInput(std::vector<int>& input, int maxValue) {
    int length = input.size();
    for (int i = 0; i < length; ++i) {
        input[i] = rand() % maxValue;
    }
#if DEBUG
    int printLen = length < 20 ? length : 20;
    std::cout << "Generated input (first " << printLen << " elements): ";
    for (int i = 0; i < printLen; ++i)
        std::cout << input[i] << " ";
    std::cout << std::endl;
#endif
}

/**
 * @brief Computes histogram on the CPU.
 *
 * @param data Input data vector.
 * @param N_data Number of data elements.
 * @param histogram Output histogram array to be filled.
 *
 * The histogram bins are determined by dividing each data element by BIN_SEP.
 */
void cpu_histogram(std::vector<int>& data, int N_data, int* histogram)
{
    for(int i = 0; i < BIN_NUMBER; i++) {
        histogram[i] = 0;
    }
    
    for(int i = 0; i < N_data; i++) {
        histogram[data[i] / BIN_SEP]++; 
    }
}

/**
 * @brief Compares elements of a std::vector<int> with an integer array.
 *
 * @param a1 Vector to compare.
 * @param a2 Array to compare.
 * @param size Number of elements to compare.
 * @return 0 if all elements are equal, 1 otherwise.
 */
int compare_arrays(std::vector<int>& a1, int* a2, int size)
{
    for (int i = 0; i < size; i++)
    {
        if (a1[i] != a2[i]) return 1;
    }
    return 0;
}

/**
 * @brief Reads integers from a file into a vector.
 *
 * @param filename Path to the input file.
 * @param data Vector to store the integers.
 * @param size Number of integers to read.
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
 * @brief Saves a vector of integers to a text file.
 *
 * @param filename Output file path.
 * @param vec Vector of integers to save.
 * @return 0 on success, 1 on failure.
 */
int saveArrayToFile(const std::string& filename, const std::vector<int>& vec) {
    std::ofstream outFile(filename);
    if (!outFile) {
        std::cerr << "Error opening file for writing: " << filename << std::endl;
        return 1;
    }

    for (int value : vec) {

        outFile << value << "\n";
    }

    outFile.close();
    return 0;
}

/**
 * @brief Appends a float value (e.g., elapsed time) to a results file.
 *
 * @param value Time to log.
 */
void append_to_file(float value)
{
    const char* filename = "measurements/thrust_result.txt";

    FILE* file = fopen(filename, "a");  // Open in append mode
    if (file == nullptr) {
        fprintf(stderr, "Error: Cannot open file %s\n", filename);
        return;
    }
    fprintf(file, "%.3f\n", value);
    fclose(file);
}

/**
 * @brief Main function: reads input, sorts on GPU, computes histogram via reduce_by_key,
 *        and verifies the result against CPU histogram.
 *
 * Usage:
 * @code
 * ./program <filename> <input_size_power>
 * @endcode
 *
 * - Reads 2^<input_size_power> integers from the specified file.
 * - Copies data to device, sorts with Thrust.
 * - Performs reduce_by_key to count occurrences (histogram).
 * - Compares with CPU histogram for correctness.
 *
 * @param argc Argument count.
 * @param argv Argument vector.
 * @return 0 on success, 1 on error.
 */
int main(int argc, char* argv[])
{

    if (argc != 3) {
        printf("Usage: %s <filename> <input_size_power>\n", argv[0]);
        return 1;
    }

    srand(SEED);

    const char* filename = argv[1];
    int INPUT_NUMBER = 1 << atoi(argv[2]);

    std::vector<int> hostInput(INPUT_NUMBER);
    //generateInput(hostInput, VALUE_RANGE);
    readIntegersFromFile(filename, hostInput, INPUT_NUMBER);

    // Copy input to device
    thrust::device_vector<int> d_input = hostInput;

    // Measure time
    cudaEvent_t start, stop;
    float milliseconds = 0;

    // Create CUDA events
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record start event
    cudaEventRecord(start);

    // Sort the input array
    thrust::sort(d_input.begin(), d_input.end());

    // Prepare output vectors for keys and counts
    thrust::device_vector<int> d_keys(INPUT_NUMBER);
    thrust::device_vector<int> d_counts(INPUT_NUMBER);

    // Create a counting iterator for values = 1s (for counting occurrences)
    auto ones_begin = thrust::make_constant_iterator(1);
    
    // Perform reduce_by_key: keys = d_input, values = ones (counting each occurrence)
    auto new_end = thrust::reduce_by_key (
        d_input.begin(), d_input.end(),
        ones_begin,
        d_keys.begin(),
        d_counts.begin()
    );

    int num_bins = new_end.first - d_keys.begin();

    // Record stop event
    cudaEventRecord(stop);

    // Wait for kernel to finish
    cudaEventSynchronize(stop);

    // Calculate elapsed time in milliseconds
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Copy results back to host
    std::vector<int> hostKeys(num_bins);
    std::vector<int> hostCounts(num_bins);
    thrust::copy(d_keys.begin(), d_keys.begin() + num_bins, hostKeys.begin());
    thrust::copy(d_counts.begin(), d_counts.begin() + num_bins, hostCounts.begin());
    
    // Verify result
    std::vector<int> bins(BIN_NUMBER);
    thrust::fill(bins.begin(), bins.end(), 0);
    thrust::scatter(thrust::host,
                hostCounts.begin(), hostCounts.end(),
                hostKeys.begin(), bins.begin());
    int* cpu_reference;
    cudaMallocHost(&cpu_reference, BIN_NUMBER * sizeof(int));
    cpu_histogram(hostInput, INPUT_NUMBER, cpu_reference);
    printf("Running check ... %s, time ... %fms\n", (compare_arrays(bins, cpu_reference, BIN_NUMBER) ? "FAILED" : "PASSED"), milliseconds);

#if DEBUG
    // Print histogram bins and counts (first 20 bins)
    std::cout << "Histogram (first 20 bins):" << std::endl;
    for (int i = 0; i < std::min(num_bins, 20); ++i) {
        std::cout << "Value " << hostKeys[i] << " : Count = " << hostCounts[i] << std::endl;
    }

    for (int i = 0; i < BIN_NUMBER; i++) {
        printf("Ref: %d\n", cpu_reference[i]);
    }
#endif

    // Append measurement value to file
    append_to_file(milliseconds);

    //saveArrayToFile("result.txt", bins);

    return 0;
}
