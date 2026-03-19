# Script for plotting a histogram, used for report images

import matplotlib.pyplot as plt
import numpy as np

# Helper function to load a histogram from file
def load_histogram(filename):
    with open(filename, 'r') as f:
        return np.array([int(line.strip()) for line in f])

# Load data from files
hist1 = load_histogram('result_gaussian_v50_s16.txt')
hist2 = load_histogram('result_gaussian_v10_s16.txt')
hist3 = load_histogram('result_random_s16.txt')

bins = np.arange(256)

# Create subplots (3 rows, 1 column)
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

# Plot each histogram
axs[0].bar(bins, hist1)
axs[0].set_ylabel('Gaussian (mean=100, variance=50)')
axs[0].set_title('Distributions used for benchmarking (in this case 2^16 integers)')

axs[1].bar(bins, hist2)
axs[1].set_ylabel('Gaussian (mean=150, variance=10)')

axs[2].bar(bins, hist3)
axs[2].set_ylabel('Random')
axs[2].set_xlabel('Frequency')

plt.tight_layout()
plt.show()