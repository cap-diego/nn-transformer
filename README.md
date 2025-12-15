# Transformer Attention PoC (Go)

[cite_start]A bare-metal implementation of the **Scaled Dot-Product Attention** mechanism described in the paper *"Attention Is All You Need"* (Vaswani et al., 2017)[cite: 4, 5].

This project demonstrates the mathematical engine behind modern LLMs (like GPT, Claude, and Gemini) using pure Go, with zero external dependencies. It focuses on clarity and understanding rather than production-level optimization.

## 📄 The Concept

[cite_start]The core innovation of the Transformer is replacing Recurrent Neural Networks (RNNs) with **Self-Attention**[cite: 17]. [cite_start]Instead of processing tokens sequentially (which prevents parallelization), the Transformer processes the entire sequence at once[cite: 37].

This PoC implements **Equation (1)** from Section 3.2.1 of the paper:

$$Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$$

[cite_start][cite: 115]

## 🛠 Features

* **Pure Go:** No `gonum` or `tensorflow`, just native slices.
* [cite_start]**Scaled Dot-Product:** Implements the scaling factor $\frac{1}{\sqrt{d_k}}$ to prevent vanishing gradients in high-dimensional spaces[cite: 121].
* **Softmax:** Row-wise probability normalization.
* **Matrix Operations:** Custom implementations of `MatMul`, `Transpose`, and `Scale`.

## 🚀 How to Run

1.  Clone this repository.
2.  Run the simplified `main.go`:

<!-- end list -->

```bash
go run main.go
```

### Expected Output

The program simulates a sequence of 3 tokens (e.g., "Law", "is", "just") with an embedding dimension of 4. It outputs the context-aware vectors for each word after the attention mechanism has allowed them to "attend" to each other.

```text
Word 0 Context: [0.73 0.26 0.73 0.26]
Word 1 Context: [0.55 0.55 0.55 0.55]
Word 2 Context: [0.88 0.45 0.88 0.45]
```

## 🧠 Code Breakdown

### `AttentionHead`

Represents a single "head" of attention. [cite_start]In the paper's base model, there are $h=8$ parallel heads[cite: 132]. This PoC simulates the logic of just one.

### The Algorithm (Step-by-Step)

1.  **MatMul ($QK^T$):** We compute the dot product of the Query with the Transpose of the Key. [cite_start]This calculates a "similarity score" between every pair of words in the sequence[cite: 113].
2.  **Scale ($\sqrt{d_k}$):** We divide the scores by the square root of the dimension. [cite_start]Without this, large dot products push the Softmax function into regions with extremely small gradients[cite: 121].
3.  **Softmax:** We turn the scores into probabilities (0.0 to 1.0) so they sum to 1.
4.  [cite_start]**MatMul ($* V$):** We multiply the probabilities by the Value matrix to get the final weighted sum[cite: 115].

## 📚 References

* [cite_start]**Paper:** [Attention Is All You Need (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762) [cite: 1]
* [cite_start]**Section 3.2.1:** Scaled Dot-Product Attention[cite: 110].