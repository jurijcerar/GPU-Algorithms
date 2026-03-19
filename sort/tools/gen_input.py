import numpy as np
import os
import argparse

MAX_24BIT = 2**24 - 1

def save(filename, data):
    with open(filename, "w") as f:
        f.writelines(f"{v}\n" for v in data)

def generate_vectors(size_power):

    size = 2**size_power

    # Random 24-bit integers
    random_data = np.random.randint(0, MAX_24BIT + 1, size, dtype=np.uint32)
    save(f"random_s{size_power}.txt", random_data)

    # Sorted ascending
    sorted_asc = np.sort(random_data.copy())
    save(f"sorted_asc_s{size_power}.txt", sorted_asc)

    # Sorted descending
    save(f"sorted_desc_s{size_power}.txt", sorted_asc[::-1])

    # Few unique values
    few_unique = np.random.choice([1, 10, 100, 1000, 10000], size=size).astype(np.uint32)
    save(f"few_unique_s{size_power}.txt", few_unique)

def generate_bench():
    for size_power in [12, 14, 16, 18, 20, 22, 24, 26, 28]:
        generate_vectors(size_power=size_power)

if __name__ == "__main__":

    generate_bench()
