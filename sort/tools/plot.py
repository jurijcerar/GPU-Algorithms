import matplotlib.pyplot as plt
import numpy as np

labels = ["2^16", "2^18", "2^20", "2^22", "2^24", "2^26", "2^28"]
measurement_thrust_1_random = []
measurement_thrust_1_sorted_asc = []
measurement_thrust_1_sorted_desc = []
measurement_thrust_1_few_unique = []
measurement_thrust_2_random = []
measurement_thrust_2_sorted_asc = []
measurement_thrust_2_sorted_desc = []
measurement_thrust_2_few_unique = []
measurement_thrust_3_random = []
measurement_thrust_3_sorted_asc = []
measurement_thrust_3_sorted_desc = []
measurement_thrust_3_few_unique = []
measurement_cuda_random = []
measurement_cuda_sorted_asc = []
measurement_cuda_sorted_desc = []
measurement_cuda_few_unique = []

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
    plt.plot(x, measurement_thrust_1_random, marker='o', label=f'Thrust seq Random')
    plt.plot(x, measurement_thrust_1_sorted_asc, marker='o', label=f'Thrust seq Sorted ASC')
    plt.plot(x, measurement_thrust_1_sorted_desc, marker='o', label=f'Thrust seq Sorted DESC')
    plt.plot(x, measurement_thrust_1_few_unique, marker='o', label=f'Thrust seq Few Unique')

    plt.plot(x, measurement_thrust_2_random, marker='x', label=f'Thrust host Random')
    plt.plot(x, measurement_thrust_2_sorted_asc, marker='x', label=f'Thrust host Sorted ASC')
    plt.plot(x, measurement_thrust_2_sorted_desc, marker='x', label=f'Thrust host Sorted DESC')
    plt.plot(x, measurement_thrust_2_few_unique, marker='x', label=f'Thrust host Few Unique')

    plt.plot(x, measurement_thrust_3_random, marker='v', label=f'Thrust device Random')
    plt.plot(x, measurement_thrust_3_sorted_asc, marker='v', label=f'Thrust device Sorted ASC')
    plt.plot(x, measurement_thrust_3_sorted_desc, marker='v', label=f'Thrust device Sorted DESC')
    plt.plot(x, measurement_thrust_3_few_unique, marker='v', label=f'Thrust device Few Unique')

    plt.plot(x, measurement_cuda_random, marker='*', label=f'CUDA Random')
    plt.plot(x, measurement_cuda_sorted_asc, marker='*', label=f'CUDA Sorted ASC')
    plt.plot(x, measurement_cuda_sorted_desc, marker='*', label=f'CUDA Sorted DESC')
    plt.plot(x, measurement_cuda_few_unique, marker='*', label=f'CUDA Few Unique')

    plt.xticks(x, labels)
    plt.xlabel('Input Size (Integers)')
    plt.ylabel('Time [ms]')
    plt.yscale("log")
    plt.title('Sort Performance: CUDA vs. Thrust')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    read_measurements('../measurements/policy1_result.txt',
                      measurement_thrust_1_random,
                      measurement_thrust_1_sorted_asc,
                      measurement_thrust_1_sorted_desc,
                      measurement_thrust_1_few_unique)
    read_measurements('../measurements/policy2_result.txt',
                      measurement_thrust_2_random,
                      measurement_thrust_2_sorted_asc,
                      measurement_thrust_2_sorted_desc,
                      measurement_thrust_2_few_unique)
    read_measurements('../measurements/policy3_result.txt',
                      measurement_thrust_3_random,
                      measurement_thrust_3_sorted_asc,
                      measurement_thrust_3_sorted_desc,
                      measurement_thrust_3_few_unique)
    read_measurements('../measurements/cuda_result.txt',
                      measurement_cuda_random,
                      measurement_cuda_sorted_asc,
                      measurement_cuda_sorted_desc,
                      measurement_cuda_few_unique)
    
    plot_measurements()
