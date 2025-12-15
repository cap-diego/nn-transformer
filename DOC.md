# 📚 Documentación Visual - Multi-Head Attention en Go

## 🎯 Visión General del Proyecto

Este proyecto implementa el mecanismo de **Multi-Head Attention**, el componente fundamental de la arquitectura Transformer que revolucionó el procesamiento de lenguaje natural.

```
┌─────────────────────────────────────────────────────────────┐
│                   TRANSFORMER ARCHITECTURE                   │
│                                                              │
│  ┌────────────┐     ┌────────────┐     ┌────────────┐      │
│  │  Embedding │ →   │ Multi-Head │ →   │    FFN     │  →   │
│  │  + Pos.Enc │     │ Attention  │     │  Network   │      │
│  └────────────┘     └────────────┘     └────────────┘      │
│                           ▲                                  │
│                           │                                  │
│                    [ESTE PROYECTO]                          │
└─────────────────────────────────────────────────────────────┘
```

---

## 🧠 Arquitectura del Multi-Head Attention

### Diagrama de Alto Nivel

```
                         INPUT SEQUENCE
                      [Token1, Token2, ..., TokenN]
                               │
                               ▼
                     ┌──────────────────┐
                     │  Linear Proj.    │
                     │  Q = W_Q × Input │
                     │  K = W_K × Input │
                     │  V = W_V × Input │
                     └──────────────────┘
                               │
                   ┌───────────┴────────────┐
                   │    Split into Heads    │
                   │   (Parallel Compute)   │
                   └───────────┬────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
        ▼                      ▼                      ▼
   ┌────────┐            ┌────────┐            ┌────────┐
   │ Head 1 │            │ Head 2 │    ...     │ Head N │
   │ Attn() │            │ Attn() │            │ Attn() │
   └────────┘            └────────┘            └────────┘
        │                      │                      │
        └──────────────────────┼──────────────────────┘
                               │
                         ┌─────▼──────┐
                         │  Concat    │
                         │  Heads     │
                         └─────┬──────┘
                               │
                               ▼
                      ┌─────────────────┐
                      │ Linear Proj. W_O│
                      └─────────────────┘
                               │
                               ▼
                          OUTPUT
```

### Dimensiones del Tensor

```
d_model = 512         # Dimensión del embedding
num_heads = 8         # Número de cabezas de atención
d_k = d_v = 64        # d_model / num_heads

Input:  [batch_size, seq_len, d_model]       → [32, 100, 512]
Q,K,V:  [batch_size, seq_len, d_model]       → [32, 100, 512]
Split:  [batch_size, num_heads, seq_len, d_k] → [32, 8, 100, 64]
Output: [batch_size, seq_len, d_model]       → [32, 100, 512]
```

---

## ⚙️ Scaled Dot-Product Attention (Algoritmo Core)

### Ecuación Matemática

```
                    QK^T
Attention(Q,K,V) = softmax(─────) V
                    √d_k
```

### Flujo de Computación Paso a Paso

```
PASO 1: Matriz de Scores
┌─────────────────────────────────────────────────┐
│  Q × K^T  →  Similarity Matrix                  │
│                                                  │
│      k1   k2   k3   k4                          │
│  q1 [0.8, 0.2, 0.5, 0.1]   ← Token 1 vs todos  │
│  q2 [0.3, 0.9, 0.4, 0.2]   ← Token 2 vs todos  │
│  q3 [0.1, 0.4, 0.7, 0.6]   ← Token 3 vs todos  │
│  q4 [0.2, 0.1, 0.3, 0.9]   ← Token 4 vs todos  │
│                                                  │
│  Shape: [seq_len, seq_len]                      │
└─────────────────────────────────────────────────┘

PASO 2: Scaling
┌─────────────────────────────────────────────────┐
│  Scores / √d_k                                   │
│  (Previene gradientes que desaparecen)          │
│                                                  │
│  Si d_k = 64  →  √64 = 8                        │
│  Cada score se divide por 8                     │
└─────────────────────────────────────────────────┘

PASO 3: Softmax (Normalización)
┌─────────────────────────────────────────────────┐
│  Convierte scores en probabilidades              │
│                                                  │
│      k1    k2    k3    k4   (Suma = 1.0)        │
│  q1 [0.45, 0.15, 0.30, 0.10]  ← Pesos de atención│
│  q2 [0.10, 0.60, 0.20, 0.10]                    │
│  q3 [0.05, 0.20, 0.40, 0.35]                    │
│  q4 [0.15, 0.10, 0.20, 0.55]                    │
└─────────────────────────────────────────────────┘

PASO 4: Weighted Sum con Values
┌─────────────────────────────────────────────────┐
│  Attention_Weights × V  →  Output               │
│                                                  │
│  Para cada query (fila):                        │
│    output[i] = Σ (attention[i,j] × V[j])       │
│                                                  │
│  Resultado: Representación contextual           │
│  Shape: [seq_len, d_v]                          │
└─────────────────────────────────────────────────┘
```

### Visualización de Atención

```
Ejemplo: "The cat sat on the mat"

Matriz de Atención (después de softmax):
                 The   cat   sat   on   the   mat
           The  [0.1, 0.2, 0.1, 0.1, 0.3, 0.2]
           cat  [0.2, 0.4, 0.1, 0.1, 0.1, 0.1]  ← "cat" atiende más a "cat" y "The"
           sat  [0.1, 0.2, 0.3, 0.2, 0.1, 0.1]
            on  [0.1, 0.1, 0.2, 0.2, 0.2, 0.2]
           the  [0.3, 0.1, 0.1, 0.1, 0.2, 0.2]
           mat  [0.1, 0.2, 0.1, 0.1, 0.2, 0.3]  ← "mat" atiende más a sí mismo

█ = Alta atención (0.3-0.4)
▓ = Media atención (0.2-0.3)
░ = Baja atención (0.1)

Visual:
        The cat sat on the mat
    The  ░  ▓  ░  ░  █  ▓
    cat  ▓  █  ░  ░  ░  ░
    sat  ░  ▓  █  ▓  ░  ░
     on  ░  ░  ▓  ▓  ▓  ▓
    the  █  ░  ░  ░  ▓  ▓
    mat  ░  ▓  ░  ░  ▓  █
```

---

## 🔀 Multi-Head Attention: ¿Por qué múltiples cabezas?

### Intuición

Cada cabeza aprende diferentes tipos de relaciones:

```
┌─────────────────────────────────────────────────────────┐
│  HEAD 1: Sintaxis (relaciones gramaticales)             │
│  "The [cat] sat"  →  Sujeto-Verbo                       │
│                                                          │
│  HEAD 2: Semántica (significado)                        │
│  "[cat]" ← "mat"  →  Relación espacial                  │
│                                                          │
│  HEAD 3: Posición (distancia)                           │
│  Tokens cercanos tienen más peso                        │
│                                                          │
│  HEAD 4-8: Otras relaciones latentes                    │
└─────────────────────────────────────────────────────────┘
```

### Paralelización en el Código

```go
// Cada cabeza procesa en paralelo (goroutines)

     CPU Core 1          CPU Core 2          CPU Core 3
         │                   │                   │
         ▼                   ▼                   ▼
    ┌────────┐          ┌────────┐          ┌────────┐
    │ Head 1 │          │ Head 2 │          │ Head 3 │
    │ Attn() │          │ Attn() │          │ Attn() │
    └────────┘          └────────┘          └────────┘
         │                   │                   │
         └───────────────────┴───────────────────┘
                           │
                    sync.WaitGroup
                      (Sincroniza)
                           │
                           ▼
                   Concatenar Outputs
```

---

## 📊 Estructura del Código

### Jerarquía de Funciones

```
main()
  │
  ├─ NewMultiHeadAttention(dModel, numHeads)
  │    │
  │    └─ Valida: dModel % numHeads == 0
  │
  └─ mha.Forward(Q, K, V)
       │
       ├─ Para cada head (en paralelo):
       │   │
       │   ├─ sliceCols(matrix, start, end)
       │   │    └─ Extrae columnas [start:end]
       │   │
       │   └─ scaledDotProductAttention(Q_head, K_head, V_head)
       │        │
       │        ├─ scores = matMul(Q, transpose(K))
       │        ├─ scores = scale(scores, 1/√d_k)
       │        ├─ attention = softmax(scores)
       │        └─ output = matMul(attention, V)
       │
       └─ concatHeads(headOutputs...)
            └─ Concatena todas las salidas
```

### Diagrama de Clases

```
┌──────────────────────────────────────┐
│      MultiHeadAttention              │
├──────────────────────────────────────┤
│  - NumHeads: int                     │
│  - DModel: int                       │
│  - DHead: int (computed)             │
├──────────────────────────────────────┤
│  + Forward(Q, K, V): Matrix          │
│  - scaledDotProductAttention(...)    │
│  - sliceCols(...)                    │
│  - concatHeads(...)                  │
└──────────────────────────────────────┘
         │
         │ usa
         ▼
┌──────────────────────────────────────┐
│        Matrix Operations             │
├──────────────────────────────────────┤
│  + matMul(A, B): Matrix              │
│  + transpose(M): Matrix              │
│  + scale(M, factor): Matrix          │
│  + softmax(M): Matrix                │
└──────────────────────────────────────┘
```

---

## 🚀 Ejemplo de Ejecución

### Input

```go
dModel = 8       // Dimensión del embedding
numHeads = 2     // Dividir en 2 cabezas

// Secuencia de 2 tokens, cada uno con embedding de tamaño 8
inputs := Matrix{
    {1, 1, 1, 1, 2, 2, 2, 2},  // Token 0
    {3, 3, 3, 3, 4, 4, 4, 4},  // Token 1
}
```

### Procesamiento

```
TOKEN 0: [1, 1, 1, 1, 2, 2, 2, 2]
         └─────┬─────┘ └─────┬─────┘
            Head 1        Head 2
           [1,1,1,1]     [2,2,2,2]

TOKEN 1: [3, 3, 3, 3, 4, 4, 4, 4]
         └─────┬─────┘ └─────┬─────┘
            Head 1        Head 2
           [3,3,3,3]     [4,4,4,4]

┌─────────────────────────────────────────┐
│ HEAD 1 (procesa dims 0-3)               │
│                                          │
│  Q_1 = [[1,1,1,1], [3,3,3,3]]          │
│  K_1 = [[1,1,1,1], [3,3,3,3]]          │
│  V_1 = [[1,1,1,1], [3,3,3,3]]          │
│                                          │
│  → Attn(Q_1, K_1, V_1) → Out_1          │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ HEAD 2 (procesa dims 4-7)               │
│                                          │
│  Q_2 = [[2,2,2,2], [4,4,4,4]]          │
│  K_2 = [[2,2,2,2], [4,4,4,4]]          │
│  V_2 = [[2,2,2,2], [4,4,4,4]]          │
│                                          │
│  → Attn(Q_2, K_2, V_2) → Out_2          │
└─────────────────────────────────────────┘

Concatenar: [Out_1 || Out_2]
  → Shape: [2 tokens, 8 dims]
```

### Output Esperado

```
Output Shape: 2x8
(Mismo tamaño que el input)

Nota: Con las funciones matemáticas implementadas,
cada token tendría una representación contextual
que considera la atención a todos los otros tokens.
```

---

## 🔧 Implementación de Operaciones Matriciales

### Estado Actual vs Necesario

```
┌──────────────────────────────────────────────────────────┐
│ FUNCIÓN         │ ACTUAL    │ NECESARIO                  │
├──────────────────────────────────────────────────────────┤
│ matMul(A, B)    │ return A  │ Multiplicación A × B       │
│                 │           │ Complexity: O(n³)          │
│                 │           │                            │
│ transpose(M)    │ return M  │ M^T (flip dims)            │
│                 │           │ Complexity: O(n²)          │
│                 │           │                            │
│ scale(M, f)     │ return M  │ M × f (elemento a elem.)   │
│                 │           │ Complexity: O(n²)          │
│                 │           │                            │
│ softmax(M)      │ return M  │ exp(m_i) / Σ exp(m_j)     │
│                 │           │ Complexity: O(n²)          │
│                 │           │ + numerical stability!     │
└──────────────────────────────────────────────────────────┘
```

### Ejemplo: Softmax con Numerical Stability

```go
// ❌ INCORRECTO (overflow risk)
func softmax(M Matrix) Matrix {
    for i := range M {
        sum := 0.0
        for j := range M[i] {
            M[i][j] = math.Exp(M[i][j])  // Puede dar Inf si M[i][j] > 700
            sum += M[i][j]
        }
        for j := range M[i] {
            M[i][j] /= sum
        }
    }
    return M
}

// ✅ CORRECTO (numerically stable)
func softmax(M Matrix) Matrix {
    for i := range M {
        // 1. Encontrar el máximo de la fila
        maxVal := M[i][0]
        for j := 1; j < len(M[i]); j++ {
            if M[i][j] > maxVal {
                maxVal = M[i][j]
            }
        }

        // 2. Exp con shift (x - max)
        sum := 0.0
        for j := range M[i] {
            M[i][j] = math.Exp(M[i][j] - maxVal)  // Previene overflow
            sum += M[i][j]
        }

        // 3. Normalizar
        for j := range M[i] {
            M[i][j] /= sum
        }
    }
    return M
}
```

---

## 🎓 Conceptos Clave

### Self-Attention vs Cross-Attention

```
SELF-ATTENTION (este proyecto):
┌──────────────────────────────────┐
│  Input Sequence                   │
│  ┌────────────────────────┐      │
│  │ Token1, Token2, Token3 │      │
│  └────────────────────────┘      │
│           │  │  │                 │
│           ▼  ▼  ▼                 │
│    Q = K = V = Input              │
│    (Misma fuente)                 │
│                                   │
│  Uso: Codificar relaciones        │
│       dentro de una secuencia     │
└──────────────────────────────────┘

CROSS-ATTENTION (encoder-decoder):
┌──────────────────────────────────┐
│  Q viene de Decoder               │
│  ┌────────────────────────┐      │
│  │ "Le chat"              │      │
│  └────────────────────────┘      │
│           │                       │
│           ▼                       │
│          Query                    │
│                                   │
│  K, V vienen de Encoder           │
│  ┌────────────────────────┐      │
│  │ "The cat sits"         │      │
│  └────────────────────────┘      │
│           │                       │
│           ▼                       │
│        Key, Value                 │
│                                   │
│  Uso: Traducción, Q&A             │
└──────────────────────────────────┘
```

### Causal Masking (para GPT-style models)

```
SIN MASKING (BERT-style, bidireccional):
Cada token puede ver todos los otros tokens

    Token:    The   cat   sat   on   mat
    The       ✓     ✓     ✓     ✓    ✓
    cat       ✓     ✓     ✓     ✓    ✓
    sat       ✓     ✓     ✓     ✓    ✓
    on        ✓     ✓     ✓     ✓    ✓
    mat       ✓     ✓     ✓     ✓    ✓

CON CAUSAL MASKING (GPT-style, autorregresivo):
Cada token solo ve tokens pasados (+ sí mismo)

    Token:    The   cat   sat   on   mat
    The       ✓     ✗     ✗     ✗    ✗
    cat       ✓     ✓     ✗     ✗    ✗
    sat       ✓     ✓     ✓     ✗    ✗
    on        ✓     ✓     ✓     ✓    ✗
    mat       ✓     ✓     ✓     ✓    ✓

Implementación:
┌────────────────────────────────────────┐
│ scores = matMul(Q, transpose(K))       │
│                                        │
│ // Crear máscara triangular superior   │
│ mask := createCausalMask(seq_len)     │
│ // [[0, -∞, -∞],                      │
│ //  [0,  0, -∞],                      │
│ //  [0,  0,  0]]                      │
│                                        │
│ scores = scores + mask                │
│ // -∞ se vuelve 0 después de softmax  │
│                                        │
│ attention = softmax(scores)           │
└────────────────────────────────────────┘
```

---

## 📈 Complejidad Computacional

```
┌────────────────────────────────────────────────────────┐
│ OPERACIÓN                    │ COMPLEJIDAD             │
├────────────────────────────────────────────────────────┤
│ Q × K^T                      │ O(n² × d_k)            │
│   n = seq_len, d_k = dim     │                         │
│                              │                         │
│ Softmax                      │ O(n²)                  │
│                              │                         │
│ Attention × V                │ O(n² × d_v)            │
│                              │                         │
│ TOTAL por cabeza             │ O(n² × d_model)        │
│                              │                         │
│ Multi-Head (h cabezas)       │ O(h × n² × d_k)        │
│   d_k = d_model / h          │ = O(n² × d_model)      │
│                              │                         │
│ ⚠️  BOTTLENECK: n²           │ Crece cuadráticamente  │
│    con longitud de secuencia │ con el contexto        │
└────────────────────────────────────────────────────────┘

Ejemplos prácticos:
┌──────────────┬─────────────┬──────────────┐
│ Seq Length   │ Operations  │ Memory       │
├──────────────┼─────────────┼──────────────┤
│    512       │    262K     │    2 MB      │
│   1024       │    1M       │    8 MB      │
│   2048       │    4M       │   32 MB      │
│   4096       │   16M       │  128 MB      │
│   8192       │   67M       │  512 MB      │
└──────────────┴─────────────┴──────────────┘
(Para d_model=512, batch=1)
```

---

## 🔬 Optimizaciones Avanzadas

### Flash Attention (Dao et al., 2022)

```
PROBLEMA: Attention estándar
┌─────────────────────────────────────────┐
│ 1. Compute S = QK^T      → O(n²) memory │
│ 2. Compute P = softmax(S) → Materializa │
│ 3. Compute O = PV         → toda la     │
│                              matriz     │
│                                         │
│ Para n=8192, d=64:                      │
│   Memory: 512 MB solo para S!           │
└─────────────────────────────────────────┘

SOLUCIÓN: Flash Attention
┌─────────────────────────────────────────┐
│ - Tiling: Divide Q,K,V en bloques       │
│ - Recompute: Calcula on-the-fly         │
│ - Fused kernels: Menos memory I/O       │
│                                         │
│ Resultado:                              │
│   ✓ Complexity sigue O(n²)              │
│   ✓ Pero memory: O(n) en vez de O(n²)  │
│   ✓ 2-4x speedup en práctica            │
└─────────────────────────────────────────┘

┌─────────────────────────────────────────┐
│ STANDARD ATTENTION (materializa todo)   │
│                                         │
│  GPU Memory: [████████████████████]     │
│              [████████████████████]     │
│              [████████████████████]     │
│         ▲                               │
│         │ Limita seq_len                │
│                                         │
│ FLASH ATTENTION (streaming compute)     │
│                                         │
│  GPU Memory: [████░░░░░░░░░░░░░░░░]     │
│              [░░░░░░░░░░░░░░░░░░░░]     │
│         ▲                               │
│         │ Menos memoria = seq_len mayor │
└─────────────────────────────────────────┘
```

### KV Cache para Inferencia

```
GENERACIÓN AUTORREGRESIVA:

Sin KV Cache (ineficiente):
┌──────────────────────────────────────────┐
│ Step 1: "The"                            │
│   Q,K,V = ["The"]                        │
│   → Output: "cat"                        │
│                                          │
│ Step 2: "The cat"                        │
│   Q,K,V = ["The", "cat"]  ← Recomputa   │
│   → Output: "sat"                        │
│                                          │
│ Step 3: "The cat sat"                    │
│   Q,K,V = ["The","cat","sat"] ← Recomp. │
│   → Output: "on"                         │
│                                          │
│ ⚠️  Complejidad: O(n²) para cada token  │
└──────────────────────────────────────────┘

Con KV Cache (eficiente):
┌──────────────────────────────────────────┐
│ Step 1: "The"                            │
│   Q,K,V = ["The"]                        │
│   Cache: K_1, V_1  ← GUARDAR             │
│   → Output: "cat"                        │
│                                          │
│ Step 2: "cat" (solo nuevo token)         │
│   Q = ["cat"]                            │
│   K,V = [K_1, K_2]  ← Recupera K_1,V_1  │
│   Cache: K_1, K_2, V_1, V_2              │
│   → Output: "sat"                        │
│                                          │
│ Step 3: "sat" (solo nuevo token)         │
│   Q = ["sat"]                            │
│   K,V = [K_1, K_2, K_3] ← Usa cache     │
│   → Output: "on"                         │
│                                          │
│ ✓ Complejidad: O(n) para cada nuevo     │
│   token (solo calcula K,V del nuevo)    │
└──────────────────────────────────────────┘

Memory tradeoff:
┌──────────────────────────────────────────┐
│ Cache size = 2 × seq_len × d_model       │
│             (K + V)                      │
│                                          │
│ Ejemplo: seq=2048, d=4096, layers=32     │
│   Cache ≈ 2 × 2048 × 4096 × 32 × 2 bytes│
│        = 1 GB por secuencia              │
│                                          │
│ → Limita batch size en inferencia        │
└──────────────────────────────────────────┘
```

---

## 📚 Referencias y Papers Clave

```
┌─────────────────────────────────────────────────────────┐
│ 📄 PAPERS FUNDAMENTALES                                 │
├─────────────────────────────────────────────────────────┤
│                                                         │
│ [1] Attention Is All You Need (Vaswani et al., 2017)   │
│     → Paper original de Transformers                    │
│     → Introduce Multi-Head Attention                    │
│     → Base de GPT, BERT, T5, etc.                       │
│                                                         │
│ [2] BERT (Devlin et al., 2018)                          │
│     → Bidirectional Encoder Representations             │
│     → Masked Language Modeling                          │
│                                                         │
│ [3] GPT-2/3 (Radford et al., 2019/Brown et al., 2020)  │
│     → Causal (decoder-only) architecture                │
│     → Scaling laws                                      │
│                                                         │
│ [4] Flash Attention (Dao et al., 2022)                  │
│     → IO-aware algorithm                                │
│     → 2-4x speedup, reduced memory                      │
│                                                         │
│ [5] Multi-Query Attention (Shazeer, 2019)              │
│     → Reduce KV cache for faster inference              │
│                                                         │
│ [6] Grouped-Query Attention (Ainslie et al., 2023)     │
│     → Balance between MHA and MQA                       │
│     → Used in LLaMA 2, Mistral                          │
│                                                         │
│ [7] RoFormer (Su et al., 2021)                          │
│     → Rotary Position Embeddings (RoPE)                 │
│     → Better length extrapolation                       │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ Próximos Pasos de Desarrollo

```
FASE 1: Funcionalidad Básica  [Actual: PoC]
  ├─ ✓ Estructura de Multi-Head Attention
  ├─ ✓ Paralelización con goroutines
  ├─ ✗ Implementar matMul, transpose, scale
  └─ ✗ Implementar softmax (con numerical stability)

FASE 2: Testing & Validación
  ├─ ✗ Unit tests contra PyTorch/JAX
  ├─ ✗ Benchmarks de performance
  ├─ ✗ Validación numérica (gradientes)
  └─ ✗ Memory profiling

FASE 3: Optimizaciones
  ├─ ✗ BLAS integration (cgo + OpenBLAS/MKL)
  ├─ ✗ Memory pooling (reducir GC pressure)
  ├─ ✗ SIMD operations (assembly)
  └─ ✗ KV cache para inferencia

FASE 4: Extensiones
  ├─ ✗ Causal masking
  ├─ ✗ Positional encodings (sinusoidal/learned)
  ├─ ✗ Full transformer block (+ FFN, LayerNorm)
  ├─ ✗ Multi-Query / Grouped-Query Attention
  └─ ✗ Rotary Position Embeddings (RoPE)

FASE 5: Aplicación End-to-End
  ├─ ✗ Tokenizer
  ├─ ✗ Training loop
  ├─ ✗ Gradient computation (backprop)
  └─ ✗ Mini language model (PoC)
```

---

## 🎯 Métricas de Éxito

```
┌──────────────────────────────────────────────────────┐
│ BENCHMARK TARGETS                                    │
├──────────────────────────────────────────────────────┤
│                                                      │
│ Correctness:                                         │
│   • Numerical accuracy vs PyTorch: < 1e-5 diff       │
│   • Gradients match (when implemented)               │
│                                                      │
│ Performance (seq_len=512, d_model=512, batch=32):    │
│   • Throughput: > 1000 tokens/sec (CPU)              │
│   • Latency: < 100ms per forward pass                │
│   • Memory: < 500 MB                                 │
│                                                      │
│ Code Quality:                                        │
│   • Test coverage: > 80%                             │
│   • No memory leaks                                  │
│   • Clear documentation                              │
└──────────────────────────────────────────────────────┘
```

---

## 🌐 Recursos Adicionales

### Implementaciones de Referencia

```
Python (PyTorch):
  • transformers library (Hugging Face)
  • torch.nn.MultiheadAttention
  • minGPT (Karpathy)

Go:
  • github.com/nlpodyssey/spago
  • github.com/sugarme/transformer

Visualizaciones:
  • https://jalammar.github.io/illustrated-transformer/
  • https://transformer-circuits.pub/
  • https://bbycroft.net/llm (3D visualization)
```

### Cursos Recomendados

```
• Stanford CS224N: NLP with Deep Learning
• Andrej Karpathy: Neural Networks Zero to Hero
• Fast.ai: Practical Deep Learning for Coders
• DeepLearning.AI: Transformers Specialization
```

---

## 📝 Notas del Autor

```
Este proyecto es una implementación educativa diseñada
para entender el mecanismo de atención desde primeros
principios. No está optimizado para producción, pero
sirve como base sólida para:

  1. Aprender cómo funcionan los transformers internamente
  2. Experimentar con variantes de attention
  3. Implementar modelos pequeños desde cero
  4. Base para optimizaciones (CUDA, TPU, etc.)

El código prioriza CLARIDAD sobre PERFORMANCE.
Para uso en producción, considere librerías maduras
como PyTorch, JAX, o TensorFlow.
```

---

**Creado:** 2025-12-14
**Versión:** 1.0
**Licencia:** [Según repositorio]
