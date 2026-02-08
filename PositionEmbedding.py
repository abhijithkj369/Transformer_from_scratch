import numpy as np
import matplotlib.pyplot as plt # Just to visualize, if you want

def get_positional_encoding(seq_len, d_model):
    # seq_len: How long is the sentence? (e.g., 10 words)
    # d_model: How big is the vector? (e.g., 4 numbers)
    
    # 1. Initialize an empty matrix (The "Blank Tickets")
    PE = np.zeros((seq_len, d_model))
    
    # 2. Loop through every position (The "Seat Number")
    for pos in range(seq_len):
        
        # 3. Loop through every dimension (The "Barcode Lines")
        for i in range(0, d_model, 2):
            # The "Frequency" math (Don't worry too much about the 10000)
            # It just ensures every position gets a unique wave pattern.
            denominator = 10000 ** (2 * i / d_model)
            
            # Apply Sine to even indices (0, 2, 4...)
            PE[pos, i] = np.sin(pos / denominator)
            
            # Apply Cosine to odd indices (1, 3, 5...)
            if i + 1 < d_model:
                PE[pos, i + 1] = np.cos(pos / denominator)
                
    return PE

# --- LET'S TEST IT ---

# Create embeddings for 2 words, size 4 (like before)
input_embeddings = np.array([
    [1.0, 0.0, 1.0, 0.0],  # "Hello"
    [0.0, 1.0, 0.0, 1.0]   # "World"
])

# Generate the Time Stamps
positional_encodings = get_positional_encoding(seq_len=2, d_model=4)

print("--- The Time Stamps (Positional Encodings) ---")
print(positional_encodings)

# ADD THEM TOGETHER
# Final Input = Word Meaning + Position
final_input = input_embeddings + positional_encodings

print("\n--- The Final Input to the Model ---")
print(final_input)