#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <stdio.h>
#include <stdlib.h>
#include <fstream>


#include "chag/pp/prefix.cuh" 
// Library chag is used for prefix sum and reduce operations

#define DEBUG 0

namespace pp = chag::pp;

#if DEBUG
const int MAX_ARRAY_SIZE = 600000000;
#endif

const int NUM_DATA_SIZES = 13;
const int DataSizes[NUM_DATA_SIZES] = {
    10000,       // 10K
     50000,         // 50K
     100000,        // 100K
     200000,        // 200K
     500000,        // 500K
     1000000,        // 1M
     5000000,        // 5M
     10000000,       // 10M
     20000000,       // 20M
     50000000,       // 50M
     100000000,      // 100M
     200000000,      // 200M
     300000000      // 300M

};
const int NUM_PROFILE_ITER = 10;


// Host memory arrays
int* hostSymbols;
int* hostCounts;
int* hostInput;
int* hostDecompressed;

// Device memory arrays
int* deviceSymbols;
int* deviceCounts;
int* deviceInput;
int* deviceRunCount;
int* deviceRunStartFlags;
int* deviceScannedFlags;
int* deviceRunBoundaries;

/**
 * @brief Kernel to mark the start of runs in the input data.
 *
 * Sets a flag to 1 at the start of each new run and 0 otherwise.
 *
 * @param input Input array.
 * @param runStartFlags Output flags marking the start of runs.
 * @param length Length of the input array.
 */
__global__ void mapMarkRunStartsKernel(int* input, int* runStartFlags, int length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < length; i += stride) {
        if (i == 0)
            runStartFlags[i] = 1;
        else
            runStartFlags[i] = (input[i] != input[i - 1]);
    }
}

/**
 * @brief Kernel to compute run boundaries based on scanned flags.
 *
 * Writes the start and end indices of each run and updates the run count.
 *
 * @param input Input array.
 * @param scannedFlags Flags after inclusive scan.
 * @param runBoundaries Output array containing the indices of run boundaries.
 * @param runCount Output number of detected runs.
 * @param length Length of the input array.
 */
__global__ void scatterFindRunBoundariesKernel(int* input, int* scannedFlags, int* runBoundaries, int* runCount, int length) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < length; i += stride) {
        if (i == (length - 1)) {
            runBoundaries[scannedFlags[i] + 0] = i + 1;
            *runCount = scannedFlags[i];
        }
        if (i == 0) {
            runBoundaries[0] = 0;
        } else if (scannedFlags[i] != scannedFlags[i - 1]) {
            runBoundaries[scannedFlags[i] - 1] = i;
        }
    }
}

/**
 * @brief Kernel to extract run symbols and their counts.
 *
 * Uses run boundaries to extract representative symbols and run lengths.
 *
 * @param runBoundaries Input run boundary indices.
 * @param runCount Number of detected runs.
 * @param input Input data array.
 * @param symbols Output array of run symbols.
 * @param counts Output array of run counts.
 */
__global__ void scatterExtractRunsKernel(int* runBoundaries, int* runCount, int* input, int* symbols, int* counts) {
    int numRuns = *runCount;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (; i < numRuns; i += stride) {
        int start = runBoundaries[i];
        int end = runBoundaries[i + 1];
        symbols[i] = input[start];
        counts[i] = end - start;
    }
}

/**
 * @brief Performs an inclusive prefix scan on device input.
 *
 * @param deviceInput Input device array.
 * @param deviceOutput Output device array for scan result.
 * @param length Length of the array.
 */
void scanInclusive(int* deviceInput, int* deviceOutput, int length) {
    pp::prefix_inclusive(deviceInput, deviceInput + length, deviceOutput);
}

/**
 * @brief Performs run-length encoding (RLE) on the GPU.
 *
 * Executes kernel functions to identify, count, and extract runs.
 *
 * @param deviceInput Input device array.
 * @param length Length of the input array.
 * @param deviceSymbols Output device array for run symbols.
 * @param deviceCounts Output device array for run counts.
 * @param deviceRunCount Output run count on device.
 */
void runLengthEncodeGPU(int* deviceInput, int length,
                        int* deviceSymbols, int* deviceCounts, int* deviceRunCount) {
    int blockSize = 256;
    int numBlocks = (length + blockSize - 1) / blockSize;

    mapMarkRunStartsKernel<<<numBlocks, blockSize>>>(deviceInput, deviceRunStartFlags, length);
    scanInclusive(deviceRunStartFlags, deviceScannedFlags, length);
    scatterFindRunBoundariesKernel<<<numBlocks, blockSize>>>(deviceInput, deviceScannedFlags, deviceRunBoundaries, deviceRunCount, length);

    int numRuns;
    cudaMemcpy(&numRuns, deviceRunCount, sizeof(int), cudaMemcpyDeviceToHost);
    int runBlocks = (numRuns + blockSize - 1) / blockSize;

    scatterExtractRunsKernel<<<runBlocks, blockSize>>>(deviceRunBoundaries, deviceRunCount, deviceInput, deviceSymbols, deviceCounts);
}

/**
 * @brief Host-side function to initiate GPU RLE and retrieve results.
 *
 * Transfers data between host and device and returns run count.
 *
 * @param hostInput Host input array.
 * @param length Length of the input.
 * @param hostSymbols Output symbols.
 * @param hostCounts Output counts.
 * @return int Number of runs encoded.
 */
int runLengthEncodeHost(int* hostInput, int length, int* hostSymbols, int* hostCounts) {
    int numRuns;

    cudaMemcpy(deviceInput, hostInput, length * sizeof(int), cudaMemcpyHostToDevice);
    runLengthEncodeGPU(deviceInput, length, deviceSymbols, deviceCounts, deviceRunCount);
    cudaMemcpy(hostSymbols, deviceSymbols, length * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hostCounts, deviceCounts, length * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&numRuns, deviceRunCount, sizeof(int), cudaMemcpyDeviceToHost);

    return numRuns;
}

/**
 * @brief Validates RLE encoding by reconstructing and comparing with original input.
 *
 * @param original Original input array.
 * @param length Length of the input.
 * @param encodedSymbols Encoded run symbols.
 * @param encodedCounts Encoded run counts.
 * @param numRuns Number of encoded runs.
 * @return true If validation succeeds.
 * @return false If any mismatch is found.
 */
bool validateRunLengthEncoding(int* original, int length, int* encodedSymbols, int* encodedCounts, int numRuns) {
    int j = 0;
    int totalDecoded = 0;
    for (int i = 0; i < numRuns; ++i)
        totalDecoded += encodedCounts[i];

    if (totalDecoded != length)
        return false;

    for (int i = 0; i < numRuns; ++i) {
        int symbol = encodedSymbols[i];
        int count = encodedCounts[i];
        for (int k = 0; k < count; ++k)
            hostDecompressed[j++] = symbol;
    }

    for (int i = 0; i < length; ++i)
        if (original[i] != hostDecompressed[i])
            return false;

    return true;
}

/**
 * @brief Generates random, compressible input for testing.
 *
 * @param length Length of the array to generate.
 * @return int* Pointer to the generated host input array.
 */
int* generateCompressibleInput(int length) {
    int value = rand() % 10;
    for (int i = 0; i < length; ++i) {
        hostInput[i] = value;
        if (rand() % 6 == 0)
            value = rand() % 10;
    }

        // Print only the first 20 elements of the generated input array
    int printLen = length < 20 ? length : 20;
    printf("Generated input (first %d elements): ", printLen);
    for (int i = 0; i < printLen; ++i) {
        printf("%d ", hostInput[i]);
    }
    printf("\n");
    return hostInput;
}

/**
 * @brief Profiles the GPU RLE performance for different input sizes.
 *
 * Repeats encoding multiple times and prints average time for each size.
 */
void profileGPU() {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    for (int i = 0; i < NUM_DATA_SIZES; ++i) {
        int length = DataSizes[i];
        int* input = generateCompressibleInput(length);

        cudaMemcpy(deviceInput, input, length * sizeof(int), cudaMemcpyHostToDevice);

        cudaEventRecord(start);
        for (int j = 0; j < NUM_PROFILE_ITER; ++j) {
            runLengthEncodeGPU(deviceInput, length, deviceSymbols, deviceCounts, deviceRunCount);
        }
        cudaEventRecord(stop);
        cudaDeviceSynchronize();

        int numRuns = runLengthEncodeHost(input, length, hostSymbols, hostCounts);

        if (!validateRunLengthEncoding(input, length, hostSymbols, hostCounts, numRuns)) {
            printf("Validation failed!\n");
            exit(1);
        }

        float ms;
        cudaEventElapsedTime(&ms, start, stop);

        printf("Length = %d | Avg time: %.3f us\n", length, (ms / NUM_PROFILE_ITER) * 1000.0f);
    }
}

/**
 * @brief Reads ASCII characters from a file and stores them as integers.
 *
 * @param filename Path to input file.
 * @param data Output buffer to hold ASCII values.
 * @param size Expected number of characters to read.
 * @return int 0 if success, -1 on failure.
 */
int readAsciiCharsFromFile(const std::string& filename, int* data, int size)
{
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        printf("Error: Could not open file.\n");
        return -1;
    }

    std::string line;
    for (int i = 0; i < size; ++i) {
        if (std::getline(infile, line)) {
            if (line.empty()) {
                printf("Error: Empty line at index %d\n", i);
                return -1;
            }
            data[i] = static_cast<int>(line[0]); // take ASCII value of first character
        } else {
            printf("Error: Could not read line %d\n", i);
            return -1;
        }
    }

    return 0;
}

/**
 * @brief Saves RLE output (symbols and counts) to a file.
 *
 * @param filename Original input filename (used to generate result filename).
 * @param symbols Encoded symbols.
 * @param counts Encoded counts.
 * @param count Number of runs.
 * @return int 0 on success, 1 on failure.
 */
int saveEncodingToFile(const std::string& filename, int* symbols, int* counts, int count)
{
    // Strip directory and prepend "result_"
    size_t lastSlash = filename.find_last_of("/\\");
    std::string baseName = (lastSlash == std::string::npos) ? filename : filename.substr(lastSlash + 1);
    std::string resultFilename = "measurements/cuda_result_" + baseName;

    std::ofstream outFile(resultFilename.c_str());
    if (!outFile) {
        printf("Error opening file for writing.\n");
        return 1;
    }

    for (size_t i = 0; i < count; ++i) {
        outFile << static_cast<char>(symbols[i]) << " " << counts[i] << "\n";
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
 * @brief Main function that handles I/O, memory allocation, and GPU execution.
 *
 * Accepts a filename and input size exponent as command-line arguments. Reads input,
 * performs GPU RLE, validates result, and logs performance metrics.
 *
 * @param argc Number of command-line arguments.
 * @param argv Argument list: [0] executable, [1] input filename, [2] log2(input size)
 * @return int 0 on success, 1 on error.
 */
int main(int argc, char* argv[]) {

    if (argc != 3) {
        printf("Usage: %s <filename> <input_size_power>\n", argv[0]);
        return 1;
    }

    srand(1000); // For reproducibility

    const char* filename = argv[1];
    int INPUT_NUMBER = 1 << atoi(argv[2]);

    cudaSetDevice(0);

    // DEBUG flag was used during development to initially test functionality
#if DEBUG
    cudaMalloc((void**)&deviceRunStartFlags, MAX_ARRAY_SIZE * sizeof(int));
    cudaMalloc((void**)&deviceScannedFlags, MAX_ARRAY_SIZE * sizeof(int));
    cudaMalloc((void**)&deviceRunBoundaries, (MAX_ARRAY_SIZE + 1) * sizeof(int));
    cudaMalloc((void**)&deviceInput, MAX_ARRAY_SIZE * sizeof(int));
    cudaMalloc((void**)&deviceCounts, MAX_ARRAY_SIZE * sizeof(int));
    cudaMalloc((void**)&deviceSymbols, MAX_ARRAY_SIZE * sizeof(int));
    cudaMalloc((void**)&deviceRunCount, sizeof(int));

    hostInput = new int[MAX_ARRAY_SIZE];
    hostDecompressed = new int[MAX_ARRAY_SIZE];
    hostSymbols = new int[MAX_ARRAY_SIZE];
    hostCounts = new int[MAX_ARRAY_SIZE];
    profileGPU();
#else
    // Running the implementation on the input vector that is read from given file
    cudaMalloc((void**)&deviceRunStartFlags, INPUT_NUMBER * sizeof(int));
    cudaMalloc((void**)&deviceScannedFlags, INPUT_NUMBER * sizeof(int));
    cudaMalloc((void**)&deviceRunBoundaries, (INPUT_NUMBER + 1) * sizeof(int));
    cudaMalloc((void**)&deviceInput, INPUT_NUMBER * sizeof(int));
    cudaMalloc((void**)&deviceCounts, INPUT_NUMBER * sizeof(int));
    cudaMalloc((void**)&deviceSymbols, INPUT_NUMBER * sizeof(int));
    cudaMalloc((void**)&deviceRunCount, sizeof(int));

    hostInput = new int[INPUT_NUMBER];
    hostSymbols = new int[INPUT_NUMBER];
    hostCounts = new int[INPUT_NUMBER];
    int numRuns = 0;

    // Read input vector
    if (readAsciiCharsFromFile(filename, hostInput, INPUT_NUMBER) != 0)
    {
        printf("Error reading input file.\n");
        exit(1);
    }

    cudaMemcpy(deviceInput, hostInput, INPUT_NUMBER * sizeof(int), cudaMemcpyHostToDevice);

    // Perform RLE and track time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    runLengthEncodeGPU(deviceInput, INPUT_NUMBER, deviceSymbols, deviceCounts, deviceRunCount);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(hostSymbols, deviceSymbols, INPUT_NUMBER * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(hostCounts, deviceCounts, INPUT_NUMBER * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&numRuns, deviceRunCount, sizeof(int), cudaMemcpyDeviceToHost);

    printf("Length = %d | Time: %.3f ms\n", INPUT_NUMBER, ms);

    // Save encoding to file for external validation
    saveEncodingToFile(filename, hostSymbols, hostCounts, numRuns);

    // Log time measurement
    append_to_file(ms);
#endif

    cudaFree(deviceRunStartFlags);
    cudaFree(deviceScannedFlags);
    cudaFree(deviceRunBoundaries);
    cudaFree(deviceInput);
    cudaFree(deviceCounts);
    cudaFree(deviceSymbols);
    cudaFree(deviceRunCount);

    delete[] hostInput;
    delete[] hostDecompressed;
    delete[] hostSymbols;
    delete[] hostCounts;

    return 0;
}
