package main

import (
	"fmt"
	"math"
	"sync"
)

type Matrix [][]float64

type MultiHeadAttention struct {
	NumHeads int
	DModel   int
	DHead    int
}

func NewMultiHeadAttention(dModel, numHeads int) *MultiHeadAttention {
	if dModel%numHeads != 0 {
		panic("dModel must be divisible by numHeads")
	}
	return &MultiHeadAttention{
		NumHeads: numHeads,
		DModel:   dModel,
		DHead:    dModel / numHeads, // dimension per head (d_k)
	}
}

func (mha *MultiHeadAttention) Forward(Q, K, V Matrix) Matrix {
	batchSize := len(Q)
	headOutputs := make([]Matrix, mha.NumHeads)

	var wg sync.WaitGroup
	wg.Add(mha.NumHeads)

	// Parallelize computation across heads
	for i := 0; i < mha.NumHeads; i++ {
		headID := i // Capture loop variable for closure

		go func(id int) {
			defer wg.Done()

			// 1. Linear Projection (Simulated via slicing)
			// Each head operates on a specific subspace of d_model
			startCol := id * mha.DHead
			endCol := startCol + mha.DHead

			qProj := sliceCols(Q, startCol, endCol)
			kProj := sliceCols(K, startCol, endCol)
			vProj := sliceCols(V, startCol, endCol)

			// 2. Scaled Dot-Product Attention
			headOutputs[id] = scaledDotProductAttention(qProj, kProj, vProj)
		}(headID)
	}

	wg.Wait()

	// 3. Concatenate heads back to d_model
	return concatHeads(headOutputs, batchSize)
}

// Core implementation of Equation (1): Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
func scaledDotProductAttention(Q, K, V Matrix) Matrix {
	dK := float64(len(Q[0]))

	// Q * K^T
	scores := matMul(Q, transpose(K))

	// Scale by sqrt(d_k) to prevent softmax saturation in high dimensions
	scaleFactor := math.Sqrt(dK)
	scores = scale(scores, 1.0/scaleFactor)

	// Softmax to normalize probability distribution
	probs := softmax(scores)

	// Weighted sum of Values
	return matMul(probs, V)
}

// --- Matrix Helpers ---

func sliceCols(M Matrix, start, end int) Matrix {
	rows := len(M)
	out := make(Matrix, rows)
	for i := 0; i < rows; i++ {
		out[i] = make([]float64, end-start)
		copy(out[i], M[i][start:end])
	}
	return out
}

func concatHeads(heads []Matrix, rows int) Matrix {
	out := make(Matrix, rows)
	for i := 0; i < rows; i++ {
		var fullRow []float64
		for _, h := range heads {
			fullRow = append(fullRow, h[i]...)
		}
		out[i] = fullRow
	}
	return out
}

// Dummy implementations for compilation (assume optimized BLAS in prod)
func matMul(A, B Matrix) Matrix        { return A }
func transpose(M Matrix) Matrix        { return M }
func scale(M Matrix, f float64) Matrix { return M }
func softmax(M Matrix) Matrix          { return M }

func main() {
	dModel := 8
	numHeads := 2

	mha := NewMultiHeadAttention(dModel, numHeads)

	// Mock input: 2 tokens, embedding size 8
	inputs := Matrix{
		{1, 1, 1, 1, 2, 2, 2, 2},
		{3, 3, 3, 3, 4, 4, 4, 4},
	}

	output := mha.Forward(inputs, inputs, inputs)
	fmt.Printf("Output Shape: %dx%d\n", len(output), len(output[0]))
}
