# Script for plotting time measurement results

import matplotlib.pyplot as plt

labels = ["2^16", "2^18", "2^20", "2^22", "2^24", "2^26", "2^28"]

cuda_gauss_v10_times = []
cuda_gauss_v50_times = []
cuda_random_times = []

thrust_gauss_v10_times = []
thrust_gauss_v50_times = []
thrust_random_times = []


def read_measurements(filename, *measurements):
    n = len(measurements)
    with open(filename, 'r') as f:
        while True:
            lines = [f.readline().strip() for _ in range(n)]
            if all(line == '' for line in lines):
                break
            for i, line in enumerate(lines):
                if line:
                    try:
                        measurements[i].append(float(line))
                    except ValueError:
                        print(f"Warning: Could not convert '{line}' to float")

def plot_measurements():

    x = list(range(len(labels)))

    max_len = len(labels)

    plt.figure(figsize=(10, 6))
    plt.plot(x, cuda_gauss_v10_times, label='CUDA Gaussian Variance=10', marker='x')
    plt.plot(x, cuda_gauss_v50_times, label='CUDA Gaussian Variance=50', marker='x')
    plt.plot(x, cuda_random_times, label='CUDA Random', marker='x')
    plt.plot(x, thrust_gauss_v10_times, label='THRUST Gaussian Variance=10', marker='x')
    plt.plot(x, thrust_gauss_v50_times, label='THRUST Gaussian Variance=50', marker='x')
    plt.plot(x, thrust_random_times, label='THRUST Random', marker='x')
    

    plt.xticks(x, labels)
    plt.xlabel('Input Size (Integers)')
    plt.ylabel('Time [ms]')
    plt.yscale("log")
    plt.title('Histogram Performance: CUDA vs. Thrust')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    read_measurements('../measurements/thrust_result.txt',
                      thrust_gauss_v10_times,
                      thrust_gauss_v50_times,
                      thrust_random_times)

    read_measurements('../measurements/cuda_result.txt',
                      cuda_gauss_v10_times,
                      cuda_gauss_v50_times,
                      cuda_random_times)
    
    plot_measurements()