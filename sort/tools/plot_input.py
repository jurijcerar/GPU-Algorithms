import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
import sys

def read_values(filename):
    values = []
    with open(filename, 'r') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    values.append(int(line))
                except ValueError:
                    print(f"Warning: Skipping invalid integer on line {line_num} in {filename}: '{line}'")
    return values

if __name__ == '__main__':

    data1 = read_values("../test/random_s16.txt")
    data2 = read_values("../test/sorted_asc_s16.txt")
    data3 = read_values("../test/sorted_desc_s16.txt")
    data4 = read_values("../test/few_unique_s16.txt")

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 12), sharex=True)

    x1 = np.arange(len(data1))
    ax1.plot(x1, data1, marker='o', linestyle='none', label='Random', markersize=1)
    ax1.set_title('Input vectors used for benchmarking (in this case 2^16 integers)')
    ax1.set_ylabel('Random')

    x2 = np.arange(len(data2))
    ax2.plot(x2, data2, marker='o', linestyle='none', label='Sorted ASC', markersize=1)
    ax2.set_ylabel('Sorted ASC')

    x3 = np.arange(len(data3))
    ax3.plot(x3, data3, marker='o', linestyle='none', label='Sorted DESC', markersize=1)
    ax3.set_ylabel('Sorted DESC')

    x4 = np.arange(len(data4))
    ax4.plot(x4, data4, marker='o', linestyle='none', label='Few Unique Values', markersize=1)
    ax4.set_ylabel('Few Unique Values')
    ax4.set_xlabel('Input Array Index')

    plt.tight_layout()
    plt.show()
