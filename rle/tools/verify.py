def read_original_file(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        # Each line is one character
        chars = [line.strip() for line in f if line.strip()]
    return "".join(chars)

def read_encoded_file(filename):
    encoded = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            char = parts[0]
            count = int(parts[1])
            encoded.append((char, count))
    return encoded

def decode_rle(encoded_data):
    decoded_chars = []
    for char, count in encoded_data:
        decoded_chars.extend([char] * count)
    return "".join(decoded_chars)

def check_encoding(original_file, encoded_file):
    original_string = read_original_file(original_file)
    encoded_data = read_encoded_file(encoded_file)
    decoded_string = decode_rle(encoded_data)

    if original_string == decoded_string:
        print("Encoding is correct!")
    else:
        print("Encoding is NOT correct!")
        print(f"Original length: {len(original_string)} vs Decoded length: {len(decoded_string)}")
        min_len = min(len(original_string), len(decoded_string))
        for i in range(min_len):
            if original_string[i] != decoded_string[i]:
                print(f"Mismatch at pos {i}: original '{original_string[i]}' vs decoded '{decoded_string[i]}'")
        if len(original_string) != len(decoded_string):
            print("Length mismatch detected.")

if __name__ == "__main__":
    
    for size in [16, 18, 20, 22]:
        for filename in [f"all_same_s{size}.txt",
                         f"no_repeats_s{size}.txt", 
                         f"mixed_runs_s{size}.txt", 
                         f"varied_long_runs_s{size}.txt"
                        ]:
            check_encoding("../test/" + filename, "../measurements/thrust_result_" + filename)
            #check_encoding("../test/" +filename, "../measurements/cuda_result_" + filename)
