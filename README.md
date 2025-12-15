# Transformer Attention PoC (Go)

A bare-metal implementation of the **Scaled Dot-Product Attention** mechanism described in the paper *"Attention Is All You Need"* (Vaswani et al., 2017).

This project demonstrates the mathematical engine behind modern LLMs (like GPT, Claude, and Gemini) using pure Go, with zero external dependencies. It focuses on clarity and understanding rather than production-level optimization.

## Context 

The core innovation of the Transformer is replacing Recurrent Neural Networks (RNNs) with **Self-Attention**. Instead of processing tokens sequentially (which prevents parallelization), the Transformer processes the entire sequence at once.

This PoC implements **Equation (1)** from Section 3.2.1 of the paper:

$$Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$$


**The Law will never be perfect, but its application should be just**

### Expected Output

The program simulates a sequence of 3 tokens (e.g., "Law", "is", "just") with an embedding dimension of 4. It outputs the context-aware vectors for each word after the attention mechanism has allowed them to "attend" to each other.

```text
Word 0 Context: [0.73 0.26 0.73 0.26]
Word 1 Context: [0.55 0.55 0.55 0.55]
Word 2 Context: [0.88 0.45 0.88 0.45]
```


### `AttentionHead`

Represents a single "head" of attention. In the paper's base model, there are $h=8$ parallel heads. This PoC simulates the logic of just one.

### The Algorithm

1.  **MatMul ($QK^T$):** We compute the dot product of the Query with the Transpose of the Key. This calculates a "similarity score" between every pair of words in the sequence.
2.  **Scale ($\sqrt{d_k}$):** We divide the scores by the square root of the dimension. Without this, large dot products push the Softmax function into regions with extremely small gradients.
3.  **Softmax:** We turn the scores into probabilities (0.0 to 1.0) so they sum to 1.
4.  **MatMul ($* V$):** We multiply the probabilities by the Value matrix to get the final weighted sum.

## References

* **Paper:** [Attention Is All You Need (arXiv:1706.03762)](https://arxiv.org/abs/1706.03762)
