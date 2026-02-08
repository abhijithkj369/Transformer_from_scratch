import numpy as np 

# --- 1. THE ACTIVATION FUNCTION (ReLU) ---
def relu(X):
    # logic: If number is negative, make it 0. If positive, keep it.
    # reason: This adds "non-linearity," allowing the model to learn complex patterns.
    return np.maximum(0,X)

# --- 2. THE BRAIN (Feed-Forward) ---
def feed_forward(x, W1, b1, W2, b2):
    # x shape: [2, 2] (The output from Attention)
    # Step 1: Linear Transformation (Expand the vector)
    # Logic: Input @ Weight + Bias
    # Reason: The model "thinks" about the input in a higher-dimensional space.
    layer1 = np.dot(x, W1) + b1
    
    # Step 2: Apply ReLU
    # Logic: Kill the negative signals.
    # Reason: Focus on the important features.
    activated = relu(layer1)
    
    # Step 3: Linear Transformation (Shrink back down)
    # Logic: Activated @ Weight + Bias
    # Reason: Return to the original dimension size.
    output = np.dot(activated, W2) + b2
    
    return output

# --- 3. LET'S RUN IT ---

# We need Weight Matrices and Biases.
# Rule: W1 must match input size (2). W2 must match output size (2).
np.random.seed(42)
W1 = np.random.rand(2, 4) # Input 2 -> Hidden 4
b1 = np.random.rand(4)     # Bias for Hidden Layer
W2 = np.random.rand(4, 2) # Hidden 4 -> Output 2
b2 = np.random.rand(2)     # Bias for Output Layer

# Input is the output from the previous Self-Attention step
input_to_ffn = np.array([
    [0.5, 0.5],  # Word 1
    [0.2, 0.8]   # Word 2
])

final_output = feed_forward(input_to_ffn, W1, b1, W2, b2)

print("Input Shape:", input_to_ffn.shape)
print("\nOutput Shape:", final_output.shape)
print("\nFinal Output (After FFN):")
print(final_output)

