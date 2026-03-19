#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <stdlib.h>
#include <stdio.h>
#include <fstream>

#include "../histogram.h"

/**
 * @brief CUDA kernel that computes per-block histograms using shared memory atomics.
 *
 * @param data Input data array on device.
 * @param N_data Number of elements in the input data.
 * @param histogram Output histogram array on device.
 *
 * Each thread block accumulates a local histogram in shared memory using atomicAdd,
 * then merges the results atomically into the global histogram.
 */
__global__ void histogram_shared_atomic(int* data, int N_data, int* histogram)
{
    __shared__ int smem[BIN_NUMBER];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int nx = blockDim.x * gridDim.x;

    // Initialize shared histogram bins to zero
    for (int bin = threadIdx.x; bin < BIN_NUMBER; bin += blockDim.x) {
        smem[bin] = 0;
    }
    __syncthreads();

    // Process input data with atomicAdd to shared memory histogram
    for (int i = x; i < N_data; i += nx) {
        atomicAdd(&smem[data[i] / BIN_SEP], 1);
    }
    __syncthreads();

    // Write shared histogram to global memory per block
    for (int bin = threadIdx.x; bin < BIN_NUMBER; bin += blockDim.x) {
        atomicAdd(&histogram[bin], smem[bin]);
    }
}

/**
 * @brief Computes histogram on CPU for verification.
 *
 * @param data Input data array.
 * @param N_data Number of elements in data.
 * @param histogram Output histogram array to be filled.
 *
 * Bins are calculated by integer division of data elements by BIN_SEP.
 */
void cpu_histogram(int* data, int N_data, int* histogram)
{
    for(int i = 0; i < BIN_NUMBER; i++) {
        histogram[i] = 0;
    }

    for(int i = 0; i < N_data; i++) {
        histogram[data[i] / BIN_SEP]++; 
    }
}

/**
 * @brief Initializes an integer array with random values in [0, range).
 *
 * @param array Array to initialize.
 * @param size Number of elements.
 * @param range Exclusive upper bound for random values.
 */
void initialize_data(int* array, int size, int range)
{
    for (int i = 0; i < size; i++) {
        array[i] = rand() % range;
    }
}

/**
 * @brief Prints the contents of an integer array to standard output.
 *
 * @param array Array to print.
 * @param size Number of elements.
 */
void print_array(int* array, int size)
{
    printf("-----\n");
    for (int i = 0; i < size; i++) {
        printf("%d\n", array[i]);
    }
    printf("-----\n");
}

/**
 * @brief Compares two integer arrays element-wise.
 *
 * @param a1 First array.
 * @param a2 Second array.
 * @param size Number of elements to compare.
 * @return 0 if arrays are equal, 1 otherwise.
 */
int compare_arrays(int* a1, int* a2, int size)
{
    for (int i = 0; i < size; i++)
    {
        if (a1[i] != a2[i]) return 1;
    }
    return 0;
}

/**
 * @brief Reads integers from a file into a preallocated array.
 *
 * @param filename Input file name.
 * @param data Preallocated array to store integers.
 * @param size Number of integers to read.
 * @return 0 on success, -1 if file can't be opened or reading fails.
 */
int readIntegersFromFile(const std::string& filename, int* data, int size) {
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
 * @brief Writes an integer array to a text file, one element per line.
 *
 * @param filename Output file name.
 * @param h_arr Array to write.
 * @param size Number of elements.
 * @return 0 on success, 1 on failure to open file.
 */
int saveArrayToFile(const char* filename, int* h_arr, int size)
{
    FILE* file = fopen(filename, "w");
    if (!file) {
        printf("Error opening file for writing: %s\n", filename);
        return 1;
    }

    for (int i = 0; i < size; ++i) {
        fprintf(file, "%d\n", h_arr[i]);
    }

    fclose(file);
    return 0;
}

/**
 * @brief Appends a float value (e.g., elapsed time) to a results file.
 *
 * @param value Time to log.
 */
void append_to_file(float value)
{
    const char* filename = "measurements/cuda_result.txt";

    FILE* file = fopen(filename, "a");  // Open in append mode
    if (file == nullptr) {
        fprintf(stderr, "Error: Cannot open file %s\n", filename);
        return;
    }
    fprintf(file, "%.3f\n", value);
    fclose(file);
}

/**
 * @brief Program entry point.
 *
 * Reads integer input from file, copies it to device, computes histogram using
 * the CUDA kernel, compares result with CPU histogram, and measures kernel time.
 *
 * Usage:
 * @code
 * ./program <filename> <input_size_power>
 * @endcode
 *
 * - <filename>: file containing input integers.
 * - <input_size_power>: input size = 2^input_size_power.
 *
 * @param argc Number of command line arguments.
 * @param argv Command line argument array.
 * @return 0 on success, 1 on invalid usage.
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

    int* h_data, *h_bins, *cpu_reference;
    cudaMallocHost(&h_data, INPUT_NUMBER * sizeof(int));
    cudaMallocHost(&h_bins, BIN_NUMBER * sizeof(int));
    cudaMallocHost(&cpu_reference, BIN_NUMBER * sizeof(int));   // For correctness verification

    //initialize_data(h_data, INPUT_NUMBER, VALUE_RANGE);
    readIntegersFromFile(filename, h_data, INPUT_NUMBER);

    int* d_data, *d_bins;
    cudaMalloc(&d_data, INPUT_NUMBER * sizeof(int));
    cudaMalloc(&d_bins, BIN_NUMBER * sizeof(int));

    cudaMemcpy(d_data, h_data, INPUT_NUMBER * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bins, h_bins, BIN_NUMBER * sizeof(int), cudaMemcpyHostToDevice);
    
    // Measure time
    cudaEvent_t start, stop;
    float milliseconds = 0;

    // Create CUDA events
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record start event
    cudaEventRecord(start);

    histogram_shared_atomic<<<BLOCKS, THREADS_PER_BLOCK>>>(d_data, INPUT_NUMBER, d_bins);
    cudaDeviceSynchronize();

    // Record stop event
    cudaEventRecord(stop);

    // Wait for kernel to finish
    cudaEventSynchronize(stop);

    // Calculate elapsed time in milliseconds
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaMemcpy(h_bins, d_bins, BIN_NUMBER * sizeof(int), cudaMemcpyDeviceToHost);

    //print_array(h_data, INPUT_NUMBER);
    //print_array(h_bins, BIN_NUMBER);

    cpu_histogram(h_data, INPUT_NUMBER, cpu_reference);
    //print_array(cpu_reference, BIN_NUMBER);
    
    printf("Running check ... %s, time ... %fms\n", (compare_arrays(h_bins, cpu_reference, BIN_NUMBER) ? "FAILED" : "PASSED"), milliseconds);

    // Append measurement value to file
    append_to_file(milliseconds);

    //saveArrayToFile("result.txt", h_bins, BIN_NUMBER);

    cudaFree(h_data);
    cudaFree(h_bins);
    cudaFree(d_data);
    cudaFree(d_bins);
    cudaFree(cpu_reference);
}