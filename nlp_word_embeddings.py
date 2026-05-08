import torch
import torch.nn as nn
import torch.optim as optim

# 1.Create a Mini Vocabulary and Dataset
# In the real world, this vocabulary would contain 50,000+ words.
vocab = {"<PAD>": 0, "good": 1, "great": 2, "awesome": 3, "bad": 4, "terrible": 5, "awful": 6, "product": 7, "movie": 8}

# Let's create some encoded sentences.
X_data = torch.tensor([
    [1, 7, 0], # good product <PAD>
    [2, 8, 0], # great movie <PAD>
    [3, 7, 0], # awesome product <PAD>
    [4, 8, 0], # bad movie <PAD>
    [5, 7, 0], # terrible product <PAD>
    [6, 8, 0]  # awful movie <PAD>
], dtype=torch.long)

y_data = torch.tensor([[1], [1], [1], [0], [0], [0]], dtype=torch.float32)

# 2.Build the NLP Neural Network Architecture
class TextClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(TextClassifier, self).__init__()
        # The Magic Layer: Converts word indexes into dense mathematical vectors
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)
        # Flatten the vectors to feed into the linear layer
        self.flatten = nn.Flatten()
        # Hidden layer and Output layer
        self.fc1 = nn.Linear(embedding_dim * 3, 4) # 3 is the sequence length
        self.relu = nn.ReLU()
        self.output = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.embedding(x) # Words become vectors
        x = self.flatten(x)   # Flatten for the standard neural network
        x = self.fc1(x)
        x = self.relu(x)
        x = self.output(x)
        x = self.sigmoid(x)   # Output probability (0 to 1)
        return x

# 3. Initialize Model, Loss, and Optimizer
vocab_size = len(vocab)
embedding_dim = 4 # We represent each word with 4 numbers
model = TextClassifier(vocab_size, embedding_dim)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.05)

# 4. Training Loop
epochs = 100
print("Training the NLP Model with Word Embeddings...\n")
for epoch in range(epochs):
    optimizer.zero_grad()
    predictions = model(X_data)
    loss = criterion(predictions, y_data)
    loss.backward()
    optimizer.step()

print("Training Complete!")

# 5. Look inside the AI's Brain
good_idx = torch.tensor([vocab["good"]])
bad_idx = torch.tensor([vocab["bad"]])

print("\nAI's Internal Representation (Embedding Vector) for 'good':")
print(model.embedding(good_idx).detach().numpy())

print("AI's Internal Representation (Embedding Vector) for 'bad':")
print(model.embedding(bad_idx).detach().numpy())