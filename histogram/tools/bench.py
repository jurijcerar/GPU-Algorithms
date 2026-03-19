# Script for generating input vectors


import numpy as np
import matplotlib.pyplot as plt

def generate_gaussian_integers(size, mean, variance, range_max, output_file):
    std_dev = np.sqrt(variance)
    values = []

    print("Generating values...")

    while len(values) < size:
        needed = size - len(values)
        samples = np.random.normal(loc=mean, scale=std_dev, size=needed * 2)  # oversample a bit
        valid = samples[(samples >= 0) & (samples <= range_max)]
        values.extend(valid[:needed])

    # Convert to integers
    values = np.round(values).astype(int)

    # Write to file
    with open(output_file, 'w') as f:
        for val in values:
            f.write(f"{val}\n")

    print(f"Wrote {size} values to {output_file} (range: 0 to {range_max})")

def generate_uniform_integers(size, range_max, output_file):
    print("Generating uniform random integers...")

    # Generate random integers in [0, range_max] inclusive
    values = np.random.randint(0, range_max + 1, size=size)

    # Write to file
    with open(output_file, 'w') as f:
        for val in values:
            f.write(f"{val}\n")

    print(f"Wrote {size} uniform random values to {output_file} (range: 0 to {range_max})")

def plot_histogram_from_file(filename, bins=20, min_val=None, max_val=None):
    # Read integers from file
    with open(filename, 'r') as f:
        data = [int(line.strip()) for line in f if line.strip().isdigit()]

    if not data:
        print("No valid integer data found in the file.")
        return

    # Determine min and max values to cover the full range
    actual_min = min(data)
    actual_max = max(data)
    
    plot_min = min_val if min_val is not None else actual_min
    plot_max = max_val if max_val is not None else actual_max

    # Ensure plot_max > plot_min
    if plot_max <= plot_min:
        print("Error: max_val must be greater than min_val.")
        return

    # Create equally spaced bin edges
    bin_edges = list(range(plot_min, plot_max + 2))  # +2 ensures inclusive upper bound

    # Plot histogram
    plt.figure(figsize=(12, 6))
    plt.hist(data, bins=bin_edges, edgecolor='black', align='left', rwidth=0.9)
    plt.title("Histogram of Integer Values")
    plt.xlabel("Value")
    plt.ylabel("Frequency")

    # Show fewer x-axis ticks for readability
    tick_step = max((plot_max - plot_min) // 20, 1)  # 20 max ticks
    xticks = list(range(plot_min, plot_max + 1, tick_step))
    plt.xticks(xticks)

    plt.grid(True, axis='y')
    plt.tight_layout()
    plt.show()

def generate_bench():
    for size_power in [12, 14, 16, 18, 20, 22, 24, 26, 28]:
        generate_gaussian_integers(
            size=2**size_power,
            mean=100,
            variance=2500,
            range_max=255,
            output_file=f"gaussian_v50_s{size_power}.txt"
        )
        generate_gaussian_integers(
            size=2**size_power,
            mean=150,
            variance=100,
            range_max=255,
            output_file=f"gaussian_v10_s{size_power}.txt"
        )
        generate_uniform_integers(
            size=2**size_power,
            range_max=255,
            output_file=f"random_s{size_power}.txt"
        )

if __name__ == "__main__":
    
    generate_bench()
