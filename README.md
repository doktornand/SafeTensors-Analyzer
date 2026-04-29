# SafeTensors Analyzer 🔬

> Deep inspection of HuggingFace SafeTensors models — architecture reconstruction, weight statistics, anomaly detection, shard analysis, and security audit.

SafeTensors Analyzer is a Python tool for thoroughly inspecting model directories using the [SafeTensors](https://github.com/huggingface/safetensors) format. It parses `.safetensors` files without loading full weights into memory, reconstructs the model architecture from tensor names and `config.json`, performs statistical analysis on weight distributions, detects anomalies, and highlights the security and performance advantages of the SafeTensors format over `.bin` / pickle-based alternatives.

---

## ✨ Features

### 🔍 Level 1 — Structural Analysis
- Discovers all `.safetensors` files in a model directory
- Reads the binary header of each shard to extract tensor names and shapes **without loading weights**
- Parses embedded `__metadata__` fields from SafeTensors headers
- Loads `config.json`, `tokenizer_config.json`, and `model.safetensors.index.json` if present
- Reports total file count, total model size (MB), and per-shard tensor inventory

### 🔬 Level 2 — Tensor Analysis
- Classifies all tensors by role: `embedding`, `attention`, `mlp`, `normalization`, `output`, `other`
- Builds dtype distribution, device distribution, and size distribution across all tensors
- Identifies the 10 largest tensors by size
- Per-tensor deep analysis (on a configurable sample):
  - Shape, dtype, total parameters, memory footprint (MB)
  - Statistics: mean, std, min, max, zero percentage
  - Sparsity detection (ratio of zero values)
  - Quantization pattern detection (number of unique values vs total)
  - Zero-copy compatibility check (contiguous memory layout)
- SafeTensors format benefits analysis: lazy loading, memory mapping, security flags

### 🏗️ Level 3 — Architecture Reconstruction
- Reconstructs model architecture from tensor names using regex patterns supporting Llama, Mistral, GPT-2, BERT, Falcon, and other naming conventions
- Detects: number of layers, hidden size, number of attention heads, intermediate size, vocab size
- Cross-validates inferred values against `config.json` fields (`hidden_size`, `num_attention_heads`, `num_hidden_layers`, `vocab_size`, etc.)
- Per-layer breakdown: component list (attention / MLP / normalization) and shard distribution
- Attention layer analysis: tensor classification (Q/K/V/output), per-head analysis, memory-mapping compatibility
- Parameter distribution by component, by layer, by shard — with coefficient of variation for shard balance
- Embedding analysis: word embeddings, positional embeddings, token type embeddings
- Architectural pattern detection: Standard Transformer, GPT-like, BERT-like, Quantized, Multi-shard
- Model topology graph (via NetworkX): nodes, edges, density, sequential flow analysis
- Shard topology map: which layers live in which shard file

### 🔬 Level 4 — Advanced Patterns
- **Weight distribution analysis**: global statistics (mean, std, skewness, kurtosis, entropy), per-layer comparisons, distribution type classification, outlier detection via Z-score (threshold = 3σ)
- **Anomaly detection**: dead neurons, saturated weights, irregular patterns, suspicious tensors
- **Performance estimation**: loading speed vs `.bin`, memory peak reduction, streaming capability
- **Optimization suggestions**: ranked actionable recommendations
- **SafeTensors-specific benefits scoring**: memory efficiency score (0–1), performance score, deployment score, security score

### 🔒 Security Analysis
- Confirms absence of arbitrary code execution risk (no pickle)
- Validates format structure and safe deserialization
- Supply chain security assessment
- Regulatory compliance notes (enterprise-ready, sandbox-compatible)
- Overall security risk level rating

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/doktornand/SafeTensors-Analyzer.git
cd SafeTensors-Analyzer
```

### 2. Install dependencies

```bash
pip install numpy torch safetensors matplotlib seaborn scipy scikit-learn networkx
```

> Python 3.8+ required. A CUDA-capable GPU is not needed — all analysis runs on CPU.

### 3. Run the analyzer

```python
from safetensors_analyzer2a import SafeTensorsAnalyzer

analyzer = SafeTensorsAnalyzer("/path/to/model/directory")

# Run all four levels
structure  = analyzer.analyze_structure()
tensors    = analyzer.analyze_tensors(sample_size=5)
arch       = analyzer.analyze_architecture()
advanced   = analyzer.analyze_advanced_patterns()

# Full results dict
print(analyzer.analysis_results)
```

---

## 📁 Expected Model Directory Layout

The analyzer works with any standard HuggingFace model directory:

```
my-model/
├── config.json                        # Model config (optional but recommended)
├── tokenizer_config.json              # Tokenizer config (optional)
├── model.safetensors.index.json       # Shard index for multi-file models (optional)
├── model.safetensors                  # Single-file model
│   — or —
├── model-00001-of-00003.safetensors   # Multi-shard model
├── model-00002-of-00003.safetensors
└── model-00003-of-00003.safetensors
```

Single-file and multi-shard models are both fully supported.

---

## 📊 Analysis Levels in Detail

### `analyze_structure()`
Returns file inventory, total size, model type from config, per-shard tensor lists (first 10), and any `__metadata__` embedded in SafeTensors headers.

### `analyze_tensors(sample_size=5)`
Returns layer type distribution, dtype/device distribution, size distribution, top 10 largest tensors, and detailed per-tensor stats for the first `sample_size` tensors.

### `analyze_architecture()`
Returns reconstructed architecture dict, per-layer structure with shard distribution, attention layer breakdown, parameter distribution by component / layer / shard, embedding analysis, detected architectural patterns, model topology graph, and shard topology map.

### `analyze_advanced_patterns()`
Returns weight distribution statistics, anomaly flags, performance estimates, optimization suggestions, pattern correlations, advanced SafeTensors benefit scores, and a full security audit.

---

## 🔒 Why SafeTensors?

| Feature | SafeTensors | pickle / `.bin` |
|---|---|---|
| Arbitrary code execution risk | ✅ None | ❌ Yes |
| Memory-mapped loading | ✅ Native | ❌ No |
| Lazy / partial tensor loading | ✅ Yes | ❌ No |
| Zero-copy compatible | ✅ Yes | ❌ No |
| Loading speed | ✅ 2–10× faster | — |
| Multi-shard parallel loading | ✅ Yes | ❌ No |
| Embedded metadata | ✅ `__metadata__` field | ❌ No |
| Enterprise / sandbox safe | ✅ Yes | ❌ Risky |

---

## 🛠️ Tech Stack

- **Python 3.8+**
- [safetensors](https://github.com/huggingface/safetensors) — format parsing and lazy tensor loading
- [PyTorch](https://pytorch.org/) — tensor operations and dtype handling
- [NumPy](https://numpy.org/) — numerical analysis
- [SciPy](https://scipy.org/) — statistical analysis (skewness, kurtosis, Z-score, cosine distance)
- [scikit-learn](https://scikit-learn.org/) — PCA, t-SNE for weight space analysis
- [Matplotlib](https://matplotlib.org/) + [Seaborn](https://seaborn.pydata.org/) — visualizations
- [NetworkX](https://networkx.org/) — model topology graph

---

## 🏗️ Supported Naming Conventions

The architecture reconstructor handles tensor name patterns from all major model families:

| Pattern | Frameworks / Models |
|---|---|
| `model.layers.N.*` | Llama, Mistral, Qwen, DeepSeek |
| `transformer.h.N.*` | GPT-2, Falcon, BLOOM |
| `h.N.*` | GPT-2 (short form) |
| `encoder.layer.N.*` | BERT, RoBERTa, DeBERTa |
| `layers.N.*` | Generic Transformer |

---

## 🤝 Contributing

Contributions are welcome!

1. Fork the project
2. Create a branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## 📄 License

MIT — free to use, modify, and distribute.

---

## 👤 Author

**doktornand** — [github.com/doktornand](https://github.com/doktornand)

---

⭐ If this tool is useful to you, a star on the repo is appreciated!
