#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <algorithm>
#include <iostream>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <fstream>

#define DEBUG (0)

// ==================== ERROR HANDLING ====================
// Macro and function to check CUDA API calls for errors and print diagnostics.
#define CUDA_SAFE_CALL(call) HandleCudaError((call), #call, __FILE__, __LINE__)

/**
 * @brief Handles CUDA API errors by printing error details and exiting.
 * 
 * @param error The CUDA error code returned by the API.
 * @param func The function call string that caused the error.
 * @param file The file where the error occurred.
 * @param line The line number of the error.
 */
void HandleCudaError(cudaError_t error, const char* func, const char* file, int line) {
    if (error) {
        std::cerr << "CUDA error " << static_cast<unsigned int>(error)
                  << " at " << file << ":" << line << " '" << func << "'\n";
        cudaDeviceReset();
        exit(99);
    }
}

// ==================== CUSTOM BLELLOCH SCAN ====================
// Constants for block size and shared memory bank conflict avoidance.
constexpr unsigned int BLOCK_LIMIT = 128;
constexpr unsigned int BANKS = 32;
constexpr unsigned int BANK_SHIFT = 5;
#define BANK_CONFLICT_OFFSET(idx) ((idx) >> BANK_SHIFT)

/**
 * @brief Kernel to add per-block totals to each scanned output element.
 * 
 * @param output The final output array with block totals added.
 * @param input The scanned input array from previous step.
 * @param blockTotals The scanned totals for each block.
 * @param totalCount Total number of elements in the input array.
 */
__global__
void AddBlockTotalsKernel(unsigned int* output,
                          const unsigned int* input,
                          const unsigned int* blockTotals,
                          size_t totalCount)
{
    unsigned int blockSum = blockTotals[blockIdx.x];
    unsigned int idx = 2 * blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalCount) {
        output[idx] = input[idx] + blockSum;
        if (idx + blockDim.x < totalCount)
            output[idx + blockDim.x] = input[idx + blockDim.x] + blockSum;
    }
}

/**
 * @brief Performs a Blelloch exclusive scan in shared memory for a single block.
 * 
 * @param scanResult The global output array to store scanned results.
 * @param scanInput The global input array for scan.
 * @param blockSums The output block-wise sum array.
 * @param count Total number of input elements.
 * @param sharedCount Number of shared memory elements needed (with padding).
 * @param elementsPerBlock Number of elements processed per block.
 */
__global__
void BlockScanKernel(unsigned int* scanResult,
                     const unsigned int* scanInput,
                     unsigned int* blockSums,
                     unsigned int count,
                     unsigned int sharedCount,
                     unsigned int elementsPerBlock)
{
    extern __shared__ unsigned int sharedScan[];

    int tid = threadIdx.x;
    int aIdx = tid;
    int bIdx = tid + blockDim.x;

    // Initialize shared memory to zero to avoid garbage values.
    sharedScan[tid] = 0;
    sharedScan[tid + blockDim.x] = 0;
    sharedScan[tid + blockDim.x + (blockDim.x >> BANK_SHIFT)] = 0;
    __syncthreads();

    // Load input into shared memory with padding to avoid bank conflicts.
    unsigned int globalIdx = elementsPerBlock * blockIdx.x + threadIdx.x;
    if (globalIdx < count) {
        sharedScan[aIdx + BANK_CONFLICT_OFFSET(aIdx)] = scanInput[globalIdx];
        if (globalIdx + blockDim.x < count)
            sharedScan[bIdx + BANK_CONFLICT_OFFSET(bIdx)] = scanInput[globalIdx + blockDim.x];
    }

    // Up-sweep (reduce) phase of Blelloch scan.
    int stride = 1;
    for (int d = elementsPerBlock >> 1; d > 0; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            int left = stride * ((tid << 1) + 1) - 1;
            int right = stride * ((tid << 1) + 2) - 1;
            left += BANK_CONFLICT_OFFSET(left);
            right += BANK_CONFLICT_OFFSET(right);
            sharedScan[right] += sharedScan[left];
        }
        stride <<= 1;
    }

    // Save the total sum for this block and set the last element to zero for down-sweep.
    if (tid == 0) {
        blockSums[blockIdx.x] = sharedScan[elementsPerBlock - 1 + BANK_CONFLICT_OFFSET(elementsPerBlock - 1)];
        sharedScan[elementsPerBlock - 1 + BANK_CONFLICT_OFFSET(elementsPerBlock - 1)] = 0;
    }

    // Down-sweep phase of Blelloch scan.
    for (int d = 1; d < elementsPerBlock; d <<= 1) {
        stride >>= 1;
        __syncthreads();
        if (tid < d) {
            int left = stride * ((tid << 1) + 1) - 1;
            int right = stride * ((tid << 1) + 2) - 1;
            left += BANK_CONFLICT_OFFSET(left);
            right += BANK_CONFLICT_OFFSET(right);
            unsigned int temp = sharedScan[left];
            sharedScan[left] = sharedScan[right];
            sharedScan[right] += temp;
        }
    }
    __syncthreads();

    // Write the scanned results back to global memory.
    if (globalIdx < count) {
        scanResult[aIdx + elementsPerBlock * blockIdx.x] = sharedScan[aIdx + BANK_CONFLICT_OFFSET(aIdx)];
        if (globalIdx + blockDim.x < count)
            scanResult[bIdx + elementsPerBlock * blockIdx.x] = sharedScan[bIdx + BANK_CONFLICT_OFFSET(bIdx)];
    }
}

/**
 * @brief Recursively performs a hierarchical exclusive Blelloch scan on device arrays.
 * 
 * @param deviceOutput Output array that will contain the scan result.
 * @param deviceInput Input array to scan.
 * @param numItems Total number of elements to scan.
 */
void HierarchicalScan(unsigned int* deviceOutput,
                      const unsigned int* deviceInput,
                      size_t numItems)
{
    CUDA_SAFE_CALL(cudaMemset(deviceOutput, 0, numItems * sizeof(unsigned int)));

    unsigned int blockSize = BLOCK_LIMIT / 2;
    unsigned int elementsPerBlock = 2 * blockSize;
    unsigned int gridCount = (numItems + elementsPerBlock - 1) / elementsPerBlock;
    unsigned int sharedCount = elementsPerBlock + (elementsPerBlock >> BANK_SHIFT);

    unsigned int* deviceBlockSums;
    CUDA_SAFE_CALL(cudaMalloc(&deviceBlockSums, sizeof(unsigned int) * gridCount));
    CUDA_SAFE_CALL(cudaMemset(deviceBlockSums, 0, sizeof(unsigned int) * gridCount));

    BlockScanKernel<<<gridCount, blockSize, sizeof(unsigned int) * sharedCount>>>(
        deviceOutput, deviceInput, deviceBlockSums, numItems, sharedCount, elementsPerBlock);

    // If more than one block, recursively scan the block sums.
    if (gridCount <= elementsPerBlock) {
        unsigned int* dummyBlockSums;
        CUDA_SAFE_CALL(cudaMalloc(&dummyBlockSums, sizeof(unsigned int)));
        CUDA_SAFE_CALL(cudaMemset(dummyBlockSums, 0, sizeof(unsigned int)));
        BlockScanKernel<<<1, blockSize, sizeof(unsigned int) * sharedCount>>>(
            deviceBlockSums, deviceBlockSums, dummyBlockSums, gridCount, sharedCount, elementsPerBlock);
        CUDA_SAFE_CALL(cudaFree(dummyBlockSums));
    } else {
        unsigned int* inputBlockSums;
        CUDA_SAFE_CALL(cudaMalloc(&inputBlockSums, sizeof(unsigned int) * gridCount));
        CUDA_SAFE_CALL(cudaMemcpy(inputBlockSums, deviceBlockSums, sizeof(unsigned int) * gridCount, cudaMemcpyDeviceToDevice));
        HierarchicalScan(deviceBlockSums, inputBlockSums, gridCount);
        CUDA_SAFE_CALL(cudaFree(inputBlockSums));
    }

    // Add the scanned block sums to the output.
    AddBlockTotalsKernel<<<gridCount, blockSize>>>(
        deviceOutput, deviceOutput, deviceBlockSums, numItems);
    CUDA_SAFE_CALL(cudaFree(deviceBlockSums));
}

// ==================== RADIX SORT ====================

/**
 * @brief Computes predicate array for a given radix bit (1 if bit is 0, else 0).
 * 
 * @param inputVals Input array.
 * @param predicate Output predicate array.
 * @param bitPosition Bit position to test.
 * @param totalCount Total number of elements.
 */
__global__
void ComputeBitPredicateKernel(const unsigned int* inputVals,
                               unsigned int* predicate,
                               unsigned int bitPosition,
                               unsigned int totalCount)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalCount)
        predicate[idx] = ((inputVals[idx] >> bitPosition) & 1) == 0 ? 1 : 0;
}

/**
 * @brief Rearranges input values based on predicate and scan results.
 * 
 * @param outputVals Output array to hold rearranged values.
 * @param inputVals Input array.
 * @param scanVals Exclusive scan of the predicate array.
 * @param predicate Predicate array.
 * @param falseCount Number of elements with bit = 0.
 * @param bitPosition Bit position used for partitioning.
 * @param totalCount Total number of elements.
 */
__global__
void ScatterByBitKernel(unsigned int* outputVals,
                        const unsigned int* inputVals,
                        const unsigned int* scanVals,
                        const unsigned int* predicate,
                        unsigned int falseCount,
                        unsigned int bitPosition,
                        unsigned int totalCount)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalCount) {
        unsigned int bit = (inputVals[idx] >> bitPosition) & 1;
        if (bit == 0)
            outputVals[scanVals[idx]] = inputVals[idx];
        else
            outputVals[falseCount + idx - scanVals[idx]] = inputVals[idx];
    }
}

/**
 * @brief Performs an in-place radix sort on the GPU using Blelloch scan.
 * 
 * @param deviceSorted Output sorted array on device.
 * @param deviceInput Input array on device.
 * @param numItems Total number of elements to sort.
 */
void DeviceRadixSort(unsigned int* deviceSorted,
                     unsigned int* deviceInput,
                     size_t numItems)
{
    unsigned int* deviceTemp;
    CUDA_SAFE_CALL(cudaMalloc(&deviceTemp, sizeof(unsigned int) * numItems));
    unsigned int* devicePredicate;
    CUDA_SAFE_CALL(cudaMalloc(&devicePredicate, sizeof(unsigned int) * numItems));
    unsigned int* deviceScan;
    CUDA_SAFE_CALL(cudaMalloc(&deviceScan, sizeof(unsigned int) * numItems));
    unsigned int* deviceLastElement;
    CUDA_SAFE_CALL(cudaMalloc(&deviceLastElement, sizeof(unsigned int)));

    int blockSize = 128;
    int gridSize = (numItems + blockSize - 1) / blockSize;

    // Iterate over each bit position (LSB to MSB)
    for (unsigned int bit = 0; bit < 32; ++bit) {
        // Compute predicate array for current bit
        ComputeBitPredicateKernel<<<gridSize, blockSize>>>(
            deviceInput, devicePredicate, bit, numItems);

        // Perform exclusive scan on predicate array
        HierarchicalScan(deviceScan, devicePredicate, numItems);

        // Calculate total number of zeros (falseCount) for this bit
        unsigned int falseCount;
        CUDA_SAFE_CALL(cudaMemcpy(&falseCount, deviceScan + numItems - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost));
        unsigned int lastPredicate;
        CUDA_SAFE_CALL(cudaMemcpy(&lastPredicate, devicePredicate + numItems - 1, sizeof(unsigned int), cudaMemcpyDeviceToHost));
        falseCount += lastPredicate;

        // Scatter elements into output array based on predicate and scan
        ScatterByBitKernel<<<gridSize, blockSize>>>(
            deviceTemp, deviceInput, deviceScan, devicePredicate, falseCount, bit, numItems);

        // Swap input and output pointers for next iteration
        std::swap(deviceInput, deviceTemp);
    }
    // Copy sorted result to output array
    CUDA_SAFE_CALL(cudaMemcpy(deviceSorted, deviceInput, sizeof(unsigned int) * numItems, cudaMemcpyDeviceToDevice));
    CUDA_SAFE_CALL(cudaFree(deviceTemp));
    CUDA_SAFE_CALL(cudaFree(devicePredicate));
    CUDA_SAFE_CALL(cudaFree(deviceScan));
    CUDA_SAFE_CALL(cudaFree(deviceLastElement));
}

/**
 * @brief Reads integers from a file into a host array.
 * 
 * @param filename Path to the input file.
 * @param data Output array to store read integers.
 * @param size Number of integers to read.
 * @return int Returns 0 on success, -1 on failure.
 */
int readIntegersFromFile(const std::string& filename, unsigned int* data, int size)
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
 * @brief Appends a float value to a file for timing results.
 * 
 * @param value Time in milliseconds to append.
 */
void append_to_file(float value) {
    const char* filename = "measurements/cuda_result.txt";
    FILE* file = fopen(filename, "a");  // Open in append mode
    if (file == nullptr) {
        fprintf(stderr, "Error: Cannot open file %s\n", filename);
        return;
    }
    fprintf(file, "%.3f\n", value);
    fclose(file);
}

// ==================== TESTING AND MAIN ====================

/**
 * @brief Validates radix sort result and prints performance timing.
 * 
 * @param hostInput Input array on host.
 * @param numItems Number of items in the input array.
 */
void ValidateAndTimeSort(unsigned int* hostInput, unsigned int numItems)
{
    unsigned int* hostSorted = new unsigned int[numItems];

    unsigned int* deviceInput;
    unsigned int* deviceSorted;
    CUDA_SAFE_CALL(cudaMalloc(&deviceInput, sizeof(unsigned int) * numItems));
    CUDA_SAFE_CALL(cudaMalloc(&deviceSorted, sizeof(unsigned int) * numItems));
    CUDA_SAFE_CALL(cudaMemcpy(deviceInput, hostInput, sizeof(unsigned int) * numItems, cudaMemcpyHostToDevice));

    // Time the GPU radix sort
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    DeviceRadixSort(deviceSorted, deviceInput, numItems);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    std::cout << "GPU sort time: " << milliseconds << " ms" << std::endl;

    // Copy sorted result back to host
    CUDA_SAFE_CALL(cudaMemcpy(hostSorted, deviceSorted, sizeof(unsigned int) * numItems, cudaMemcpyDeviceToHost));


    // Validate correctness by comparing to std::sort
    unsigned int* hostReference = new unsigned int[numItems];
    memcpy(hostReference, hostInput, sizeof(unsigned int) * numItems);
    std::sort(hostReference, hostReference + numItems);

    bool isCorrect = true;
    for (size_t i = 0; i < numItems; ++i) {
        if (hostSorted[i] != hostReference[i]) {
            std::cout << "Mismatch at " << i << ": expected " << hostReference[i]
                      << ", got " << hostSorted[i] << std::endl;
            isCorrect = false;
            break;
        }
    }
    std::cout << (isCorrect ? "Sort correct!" : "Sort incorrect!") << std::endl;
    
#if (!DEBUG)
    append_to_file(milliseconds);
#endif

    // Free host and device memory for this test
    delete[] hostSorted;
    delete[] hostReference;
    CUDA_SAFE_CALL(cudaFree(deviceSorted));
    CUDA_SAFE_CALL(cudaFree(deviceInput));
}

/**
 * @brief Main function. Reads input, performs GPU radix sort, and validates result.
 * 
 * @param argc Number of command-line arguments.
 * @param argv Command-line arguments.
 * @return int Program exit code.
 */
int main(int argc, char* argv[]) {

    if (argc != 3) {
        printf("Usage: %s <filename> <input_size_power>\n", argv[0]);
        return 1;
    }
    
    const char* filename = argv[1];
    const int N = 1 << atoi(argv[2]);

    srand(1); // Seed random number generator for reproducibility

    // DEBUG Flag for testing during development
#if DEBUG
    // Loop over different input sizes (here, only 2^20 elements)
    for (int exp = 20; exp < 21; ++exp) {
        unsigned int numItems = (1 << exp);
        std::cout << "Input size: " << numItems << std::endl;

        // Allocate and initialize input arrays
        unsigned int* descendingInput = new unsigned int[numItems];
        unsigned int* randomInput = new unsigned int[numItems];
        for (unsigned int i = 0; i < numItems; i++) {
            descendingInput[i] = (numItems - 1) - i;      // Descending order
            randomInput[i] = rand() % numItems;           // Random values
        }

        std::cout << "*** exp: " << exp << " ***" << std::endl;
        for (int trial = 0; trial < 2; ++trial) {
            std::cout << "*****Descending order*****" << std::endl;
            ValidateAndTimeSort(descendingInput, numItems); // Test with descending input

            std::cout << "*****Random order*****" << std::endl;
            ValidateAndTimeSort(randomInput, numItems);     // Test with random input

            std::cout << std::endl;
        }

        // Free input arrays for this size
        delete[] descendingInput;
        delete[] randomInput;
        std::cout << std::endl;
    }
#else
    // Running the application on the input vector from file
    unsigned int* input = new unsigned int[N];

    readIntegersFromFile(filename, input, N);

    ValidateAndTimeSort(input, N);
    
    delete[] input;
#endif

    return 0;
}
