import numpy as np

# --- 1. HELPER FUNCTIONS (The Math Tools) ---

def softmax(x):
    # Standard Softmax: e^x / sum(e^x)
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def d_softmax(x):
    # Derivative of Softmax (needed for Backprop)
    # Note: This is a simplified version for our specific use case
    s = softmax(x)
    return s * (1 - s)

def relu(x):
    return np.maximum(0, x)

def d_relu(x):
    # Derivative of ReLU: 1 if x>0, else 0
    return (x > 0).astype(float)

def get_positional_encoding(seq_len, d_model):
    # (Same function we wrote before)
    PE = np.zeros((seq_len, d_model))
    for pos in range(seq_len):
        for i in range(0, d_model, 2):
            PE[pos, i] = np.sin(pos / (10000 ** (2 * i / d_model)))
            if i + 1 < d_model:
                PE[pos, i + 1] = np.cos(pos / (10000 ** (2 * i / d_model)))
    return PE

# --- 2. THE TRANSFORMER CLASS ---

class TransformerFromScratch:
    def __init__(self, vocab_size, d_model, seq_len):
        self.d_model = d_model
        self.seq_len = seq_len
        
        # A. Initialize Weights (Random Gaussian Noise)
        # 1. Embeddings
        self.W_embed = np.random.randn(vocab_size, d_model) * 0.01
        
        # 2. Attention Weights (Query, Key, Value)
        self.W_q = np.random.randn(d_model, d_model) * 0.01
        self.W_k = np.random.randn(d_model, d_model) * 0.01
        self.W_v = np.random.randn(d_model, d_model) * 0.01
        
        # 3. Output Projection (after Attention)
        self.W_o = np.random.randn(d_model, d_model) * 0.01
        
        # 4. Feed Forward Weights (Expansion & Contraction)
        self.W1 = np.random.randn(d_model, d_model * 4) * 0.01  # Expand 4x
        self.W2 = np.random.randn(d_model * 4, d_model) * 0.01  # Shrink back

    def forward(self, inputs):
        """
        The Forward Pass: Prediction
        """
        # 1. Embeddings + Positional Encoding
        self.inputs = inputs # Save for backprop
        self.embedded = self.W_embed[inputs] + get_positional_encoding(self.seq_len, self.d_model)
        
        # 2. Self-Attention
        # Calculate Q, K, V
        self.Q = np.dot(self.embedded, self.W_q)
        self.K = np.dot(self.embedded, self.W_k)
        self.V = np.dot(self.embedded, self.W_v)
        
        # Attention Scores (Scaled Dot Product)
        self.scores = np.dot(self.Q, self.K.T) / np.sqrt(self.d_model)
        self.attn_weights = softmax(self.scores)
        
        # Weighted Sum
        self.attn_output = np.dot(self.attn_weights, self.V)
        
        # Output Projection (The "Merge" step)
        self.attn_proj = np.dot(self.attn_output, self.W_o)
        
        # Residual Connection (Add & Skip)
        self.resid1 = self.attn_proj + self.embedded
        
        # 3. Feed-Forward Network
        # Layer 1 (Expand)
        self.z1 = np.dot(self.resid1, self.W1)
        self.a1 = relu(self.z1)
        
        # Layer 2 (Shrink)
        self.final_output = np.dot(self.a1, self.W2)
        
        # Residual Connection 2
        self.final_output = self.final_output + self.resid1
        
        return self.final_output

    def backward(self, d_output, learning_rate=0.01):
        """
        The Backward Pass: Learning (Calculating Gradients manually)
        d_output: The error from the Loss function.
        """
        
        # --- Backprop through Feed-Forward ---
        
        # Gradient for W2
        dW2 = np.dot(self.a1.T, d_output)
        
        # Backprop through ReLU
        da1 = np.dot(d_output, self.W2.T)
        dz1 = da1 * d_relu(self.z1)
        
        # Gradient for W1
        dW1 = np.dot(self.resid1.T, dz1)
        
        # Gradient passed to Residual Block
        d_resid1 = np.dot(dz1, self.W1.T) + d_output # Add d_output because of skip connection
        
        # --- Backprop through Attention ---
        
        # Gradient for Output Projection (W_o)
        dW_o = np.dot(self.attn_output.T, d_resid1)
        d_attn_output = np.dot(d_resid1, self.W_o.T)
        
        # Gradient for Values (V)
        dV = np.dot(self.attn_weights.T, d_attn_output)
        dW_v = np.dot(self.embedded.T, dV)
        
        # Gradient for Attention Weights (Softmax)
        d_weights = np.dot(d_attn_output, self.V.T)
        
        # Gradient for Scores (Pre-Softmax)
        # (Simplified Softmax derivative for demonstration)
        d_scores = d_weights * self.attn_weights * (1 - self.attn_weights)
        d_scores = d_scores / np.sqrt(self.d_model) # Remember scaling!
        
        # Gradients for Q and K
        dQ = np.dot(d_scores, self.K)
        dK = np.dot(d_scores.T, self.Q)
        
        dW_q = np.dot(self.embedded.T, dQ)
        dW_k = np.dot(self.embedded.T, dK)
        
        # --- The Update Step (Optimization) ---
        # "Archer, adjust your aim!"
        # New Weight = Old Weight - (Learning Rate * Gradient)
        
        self.W_q -= learning_rate * dW_q
        self.W_k -= learning_rate * dW_k
        self.W_v -= learning_rate * dW_v
        self.W_o -= learning_rate * dW_o
        self.W1  -= learning_rate * dW1
        self.W2  -= learning_rate * dW2
        
        # We don't update embeddings in this simple example to keep it stable,
        # but normally you would update self.W_embed too.

# --- 3. THE TRAINING LOOP (Run the Experiment) ---

# A. Setup Data
vocab_size = 10
seq_len = 5
d_model = 16

# Create the Model
model = TransformerFromScratch(vocab_size, d_model, seq_len)

# Create Dummy Data
# Input: [1, 2, 3, 4, 5]
inputs = np.array([0, 1, 2, 3, 4]) 
# Target: We want the model to output a vector of all 1s (just a dummy goal)
target_vector = np.ones((seq_len, d_model)) 

print(f"--- Starting Training (Target Loss: 0.0) ---")

# B. Run Loop
for epoch in range(500):
    
    # 1. Forward (Take Shot)
    output = model.forward(inputs)
    
    # 2. Loss Calculation (Mean Squared Error)
    # Loss = (Prediction - Target)^2
    loss = np.mean((output - target_vector) ** 2)
    
    # 3. Backward Prep (Calculate initial error signal)
    # Derivative of MSE: 2 * (Prediction - Target) / N
    d_output = 2 * (output - target_vector) / output.size
    
    # 4. Backward (Learn)
    model.backward(d_output, learning_rate=0.005)
    
    if epoch % 50 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.6f}")

print("\n--- Final Prediction vs Target ---")
print("Target (First 3 nums):", target_vector[0, :3])
print("Output (First 3 nums):", output[0, :3])