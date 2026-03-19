import numpy as np

def save_ascii_per_line(data, testtype, size):
    filename = f"{testtype}_s{size}.txt"
    with open(filename, "w", encoding="ascii") as f:
        for byte in data:
            f.write(chr(byte) + "\n")
    print(f"Saved {filename} with {len(data)} lines (printable ASCII one per line)")

def generate_all_same(size):
    length = 2 ** size
    # Pick a printable ASCII character, e.g., 'A' (65)
    data = np.full(length, 65, dtype=np.uint8)
    return data

def generate_no_repeats(size):
    length = 2 ** size
    # Generate unique values from the printable ASCII range cycling through 32 to 126
    ascii_range = np.arange(32, 127, dtype=np.uint8)
    repeats = length // len(ascii_range)
    remainder = length % len(ascii_range)
    data = np.tile(ascii_range, repeats)
    if remainder > 0:
        data = np.concatenate([data, ascii_range[:remainder]])
    return data

def generate_mixed_runs(size):
    length = 2 ** size
    data = []
    i = 0
    ascii_min = 32
    ascii_max = 126
    while i < length:
        run_length = np.random.choice([1, 2, 3, 5, 10], p=[0.5, 0.2, 0.15, 0.1, 0.05])
        run_length = min(run_length, length - i)
        if run_length == 1:
            data.append(np.random.randint(ascii_min, ascii_max + 1))
        else:
            val = np.random.randint(ascii_min, ascii_max + 1)
            data.extend([val] * run_length)
        i += run_length
    return np.array(data, dtype=np.uint8)

def generate_varied_long_runs(size):
    length = 2 ** size
    data = []
    i = 0
    ascii_min = 32
    ascii_max = 126
    while i < length:
        run_length = np.random.randint(10, 100)
        run_length = min(run_length, length - i)
        val = np.random.randint(ascii_min, ascii_max + 1)
        data.extend([val] * run_length)
        i += run_length
    return np.array(data, dtype=np.uint8)

def main(size):
    np.random.seed(42)

    all_same = generate_all_same(size)
    save_ascii_per_line(all_same, "all_same", size)

    no_repeats = generate_no_repeats(size)
    save_ascii_per_line(no_repeats, "no_repeats", size)

    mixed_runs = generate_mixed_runs(size)
    save_ascii_per_line(mixed_runs, "mixed_runs", size)

    varied_long_runs = generate_varied_long_runs(size)
    save_ascii_per_line(varied_long_runs, "varied_long_runs", size)

if __name__ == "__main__":
    main(16)
    main(18)
    main(20)
    main(22)
    main(24)
    main(26)
    main(28)
