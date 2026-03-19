#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/reduce.h>
#include <thrust/unique.h>
#include <thrust/execution_policy.h>
#include <thrust/copy.h>
#include <iostream>
#include <vector>
#include <cstdlib>
#include <fstream>
#include <string>

#define DEBUG (0)

/**
 * @brief Generates compressible input data with repeating integer values.
 *
 * Fills the provided vector with a sequence of integers where values are likely to repeat,
 * making the data suitable for compression via run-length encoding.
 *
 * @param hostInput A reference to the host vector to be filled with input data.
 */
void generateCompressibleInput(std::vector<int>& hostInput) {
    int length = hostInput.size();
    int value = rand() % 10;
    for (int i = 0; i < length; ++i) {
        hostInput[i] = value;
        if (rand() % 6 == 0)
            value = rand() % 10;
    }

    int printLen = length < 20 ? length : 20;
    std::cout << "Generated input (first " << printLen << " elements): ";
    for (int i = 0; i < printLen; ++i)
        std::cout << hostInput[i] << " ";
    std::cout << std::endl;
}

/**
 * @brief Reads ASCII characters from a file into a vector of integers.
 *
 * Opens a text file and reads the first character of each line, converting it to its
 * ASCII integer value and storing it in the given vector.
 *
 * @param filename The name of the file to read from.
 * @param data A reference to the vector to store ASCII values.
 * @param size The number of lines (characters) to read from the file.
 * @return int Returns 0 on success, or -1 on failure (e.g., file read error, empty line).
 */
int readAsciiCharsFromFile(const std::string& filename, std::vector<int>& data, int size)
{
    std::ifstream infile(filename);
    if (!infile.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return -1;
    }

    std::string line;
    for (int i = 0; i < size; ++i) {
        if (std::getline(infile, line)) {
            if (line.empty()) {
                std::cerr << "Error: Empty line at index " << i << std::endl;
                return -1;
            }
            data[i] = static_cast<int>(line[0]); // take ASCII value of first character
        } else {
            std::cerr << "Error: Could not read line " << i << std::endl;
            return -1;
        }
    }

    return 0;
}

/**
 * @brief Saves the run-length encoded data to an output file.
 *
 * The output filename is constructed by prefixing "thrust_result_" to the input filename
 * and storing it in the "measurements" directory. Each line contains a character and its count.
 *
 * @param filename The original input filename, used to generate the output file name.
 * @param symbols A vector of encoded symbols (ASCII values).
 * @param counts A vector of run-length counts corresponding to each symbol.
 * @return int Returns 0 on success, or 1 if the file cannot be opened for writing.
 */
int saveEncodingToFile(const std::string& filename, const std::vector<int>& symbols, const std::vector<int>& counts)
{
    // Strip directory and prepend "result_"
    size_t lastSlash = filename.find_last_of("/\\");
    std::string baseName = (lastSlash == std::string::npos) ? filename : filename.substr(lastSlash + 1);
    std::string resultFilename = "measurements/thrust_result_" + baseName;

    std::ofstream outFile(resultFilename.c_str());
    if (!outFile) {
        std::cerr << "Error opening file for writing: " << resultFilename << std::endl;
        return 1;
    }

    for (size_t i = 0; i < symbols.size(); ++i) {
        outFile << static_cast<char>(symbols[i]) << " " << counts[i] << "\n";
    }

    outFile.close();
    return 0;
}

/**
 * @brief Appends a floating-point value to a result file.
 *
 * Used to log performance measurements (e.g., kernel execution time) into a file.
 *
 * @param value The floating-point value to append to the result file.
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
 * @brief Entry point for the run-length encoding (RLE) program using Thrust on the GPU.
 *
 * This function performs RLE on input data either generated programmatically (in debug mode)
 * or read from a text file. The encoded result (symbols and counts) is written to an output file,
 * and the GPU execution time is recorded. RLE is implemented using `thrust::reduce_by_key`.
 *
 * @param argc Number of command-line arguments.
 * @param argv Command-line arguments. Expects:
 *             - argv[1]: Input filename (used when not in debug mode).
 *             - argv[2]: Power of 2 to determine the input size (e.g., "10" => 1024 elements).
 * @return int Returns 0 on success, or 1 on argument or file errors.
 */
int main(int argc, char* argv[])
{

    if (argc != 3) {
        printf("Usage: %s <filename> <input_size_power>\n", argv[0]);
        return 1;
    }

    srand(1000);

    const char* filename = argv[1];
    int INPUT_NUMBER = 1 << atoi(argv[2]);
    
    std::vector<int> hostInput(INPUT_NUMBER);

#if DEBUG
    generateCompressibleInput(hostInput);
#else
    readAsciiCharsFromFile(filename, hostInput, INPUT_NUMBER);
#endif

    // Copy input to device
    thrust::device_vector<int> d_input = hostInput;

    // Output vectors for RLE results
    thrust::device_vector<int> d_symbols(INPUT_NUMBER);
    thrust::device_vector<int> d_counts(INPUT_NUMBER);

    // Temporary vector of ones for counting runs
    thrust::device_vector<int> d_ones(INPUT_NUMBER, 1);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Run reduce_by_key: keys = d_input, values = d_ones
    // The keys are the input values, values count occurrences (run lengths)
    auto new_end = thrust::reduce_by_key(
        d_input.begin(), d_input.end(),
        d_ones.begin(),
        d_symbols.begin(),
        d_counts.begin()
    );

    int num_runs = new_end.first - d_symbols.begin();

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // Copy back results to host
    std::vector<int> hostSymbols(num_runs);
    std::vector<int> hostCounts(num_runs);

    thrust::copy(d_symbols.begin(), d_symbols.begin() + num_runs, hostSymbols.begin());
    thrust::copy(d_counts.begin(), d_counts.begin() + num_runs, hostCounts.begin());

#if DEBUG
    // Print first few runs for verification
    std::cout << "RLE output (first 20 runs):" << std::endl;
    for (int i = 0; i < std::min(num_runs, 20); ++i) {
        std::cout << "Symbol: " << hostSymbols[i] << ", Count: " << hostCounts[i] << std::endl;
    }
#else
    std::cout << "RLE encoding for " << filename << " with " << INPUT_NUMBER << " inputs." << std::endl;
    saveEncodingToFile(filename, hostSymbols, hostCounts);
    append_to_file(milliseconds);
#endif

    return 0;
}