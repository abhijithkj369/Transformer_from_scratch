import numpy as np
# --- 1. THE TOOLS (Math Functions) ---
def softmax(x):
    # Formula: e^x / sum(e^x)
    # We subtract max(x) for numerical stability (prevents explosions), a common trick.
    exps = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exps / np.sum(exps, axis=-1, keepdims=True)

# --- 2. THE SETUP (Initializing Weights) ---
def selfattention(input_vectors,W_q,W_k,W_v):
    # input_vectors shape: [seq_len, embed_dim] (e.g., 3 words, size 4)
    
    # Step A: Create Q, K, V
    # In PyTorch, nn.Linear did this. Here, we do the Dot Product manually.
    # Logic: Query = Input @ Weight_Query
    Q = np.dot(input_vectors,W_q)
    K = np.dot(input_vectors,W_k)
    V = np.dot(input_vectors,W_v)
    
    # Step B: Calculate Scores (Dot Product of Q and K)
    # This measures how much each word "looks at" every other word.
    # Logic: Scores = Q @ K.T
    scores = np.dot(Q, K.T)
    
    # Step C: Scale (Divide by sqrt(d_k))
    # This is the "magic" that stabilizes training.
    # d_k is the dimension of the Key vectors.
    d_k = K.shape[-1]
    scaled_scores = scores / np.sqrt(d_k)
    
    # Step D: Softmax
    # Convert raw scores into probabilities (sum to 1).
    attention_weights = softmax(scaled_scores)
    
    # Step E: Weighted Sum (Multiply weights by V)
    # The final output is the sum of Value vectors, weighted by attention scores.
    output = np.dot(attention_weights, V)
    
    return output, attention_weights
    
# --- 3. LET'S RUN IT ---
# IMAGINE: 2 words ("Hello", "World"), each has 4 numbers (Embed Size = 4)
input_sentence = np.array([
    [1.0, 0.0, 1.0, 0.0],  # Word 1: "Hello"
    [0.0, 1.0, 0.0, 1.0]   # Word 2: "World"
])

# We need Weight Matrices. 
# In a real model, these are learned. Here, we define them randomly.
# Rule: They must have the same dimension as the input (4).
np.random.seed(42) # for reproducibility
W_q = np.random.rand(4, 2)
W_k = np.random.rand(4, 2)
W_v = np.random.rand(4, 2)

# Run the function
output_vectors, weights = selfattention(input_sentence, W_q, W_k, W_v)

print("Input Shape:", input_sentence.shape)
print("\nAttention Weights (How much each word looks at others):")
print(weights)
print("\nOutput Shape:", output_vectors.shape)
print("\nOutput Vectors (Contextualized):")
print(output_vectors)   