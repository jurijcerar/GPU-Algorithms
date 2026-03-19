import matplotlib.pyplot as plt
import numpy as np

labels = ["2^16", "2^18", "2^20", "2^22", "2^24", "2^26", "2^28"]
measurement_thrust_all_same = []
measurement_thrust_no_repeats = []
measurement_thrust_mixed_runs = []
measurement_thrust_varied_long_runs = []
measurement_cuda_all_same = []
measurement_cuda_no_repeats = []
measurement_cuda_mixed_runs = []
measurement_cuda_varied_long_runs = []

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
    plt.plot(x, measurement_thrust_all_same, marker='o', label=f'Thrust All Same')
    plt.plot(x, measurement_thrust_no_repeats, marker='o', label=f'Thrust No Repeats')
    plt.plot(x, measurement_thrust_mixed_runs, marker='o', label=f'Thrust Mixed Runs')
    plt.plot(x, measurement_thrust_varied_long_runs, marker='o', label=f'Thrust Long Runs')
    
    plt.plot(x, measurement_cuda_all_same, marker='*', label=f'CUDA All Same')
    plt.plot(x, measurement_cuda_no_repeats, marker='*', label=f'CUDA No Repeats')
    plt.plot(x, measurement_cuda_mixed_runs, marker='*', label=f'CUDA Mixed Runs')
    plt.plot(x, measurement_cuda_varied_long_runs, marker='*', label=f'CUDA Long Runs')
    

    plt.xticks(x, labels)
    plt.xlabel('Input Size (Characters)')
    plt.ylabel('Time [ms]')
    plt.yscale("log")
    plt.title('RLE Performance: CUDA vs. Thrust')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    read_measurements('../measurements/thrust_result.txt',
                      measurement_thrust_all_same,
                      measurement_thrust_no_repeats,
                      measurement_thrust_mixed_runs,
                      measurement_thrust_varied_long_runs)

    read_measurements('../measurements/cuda_result.txt',
                      measurement_cuda_all_same,
                      measurement_cuda_no_repeats,
                      measurement_cuda_mixed_runs,
                      measurement_cuda_varied_long_runs)
    
    plot_measurements()
