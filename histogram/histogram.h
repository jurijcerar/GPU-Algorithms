// Application parameters

//#define INPUT_NUMBER (1 << 20)
#define VALUE_RANGE (256)           // Use 0 - 255 (simulate real image RGB range)
#define BIN_NUMBER (VALUE_RANGE)
#define THREADS_PER_BLOCK 512

// Only for reproducability
#define SEED (12345)

// Derived, do not change
#define BLOCKS ((INPUT_NUMBER + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK)
#define BIN_SEP ((VALUE_RANGE + BIN_NUMBER - 1) / BIN_NUMBER)