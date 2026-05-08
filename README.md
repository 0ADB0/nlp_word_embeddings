# NLP Basics: Word Embeddings with PyTorch

This project is my entry into Natural Language Processing (NLP) and the fundamental concepts behind Large Language Models (LLMs). Instead of using sparse One-Hot Encoding, this model uses **Dense Word Embeddings** to understand semantic relationships between words.

## 🚀 Overview
I built a text classification Artificial Neural Network using PyTorch. The model takes sequences of word indices, passes them through an `nn.Embedding` layer to retrieve their dense vector representations, and predicts whether the sentiment of the phrase is Positive or Negative.

## 🛠️ Technologies Used
- **Python**
- **PyTorch** (`nn.Embedding`, `nn.Module`)

## 🧠 Core Concept: nn.Embedding
Unlike basic encoding where "good" and "bad" are just isolated 1s and 0s, the `nn.Embedding` layer assigns a set of trainable mathematical coordinates (a vector) to each word in the vocabulary. 
- During training via Backpropagation, the AI automatically adjusts these coordinates. 
- Words with similar meanings (e.g., "great", "awesome") end up mathematically closer to each other in the vector space, allowing the AI to actually *understand* context and semantic similarity.

---
*Developed as a foundational step toward understanding Transformers and LLMs.*