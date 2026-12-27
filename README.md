<div align="center">

```
                ██████╗  █████╗ ██╗    ██╗███████╗ ██████╗ ██████╗ ███╗   ███╗███████╗██████╗
                ██╔══██╗██╔══██╗██║    ██║██╔════╝██╔═══██╗██╔══██╗████╗ ████║██╔════╝██╔══██╗
                ██████╔╝███████║██║ █╗ ██║█████╗  ██║   ██║██████╔╝██╔████╔██║█████╗  ██████╔╝
                ██╔══██╗██╔══██║██║███╗██║██╔══╝  ██║   ██║██╔══██╗██║╚██╔╝██║██╔══╝  ██╔══██╗
                ██║  ██║██║  ██║╚███╔███╔╝██║     ╚██████╔╝██║  ██║██║ ╚═╝ ██║███████╗██║  ██║
                ╚═╝  ╚═╝╚═╝  ╚═╝ ╚══╝╚══╝ ╚═╝      ╚═════╝ ╚═╝  ╚═╝╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝
```

### *Building GPT-style Transformers from scratch*

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://python.org)
[![CuPy](https://img.shields.io/badge/CuPy-GPU--native-green?style=flat-square)](https://cupy.dev)
[![Framework](https://img.shields.io/badge/Framework-None-red?style=flat-square)]()

</div>

---

> **"Throw away every framework and build on concepts directly."**

RawFormer is a fully working **decoder-only transformer** trained on GPU, with zero dependency on PyTorch, TensorFlow, or any DL framework. You can access each backward pass, gradient update, optimizer step, etc. inside the codebase written in CuPy and experiment with low-level details of transformer decoders.

This is an educational repository made for exploratory and learning purposes.

---

## 🔬 Purpose

Purpose of this repo is for anyone with a keen interest in LLM fundamentals who wants to experiment on high-scale Transformer models. This project gives you full control: down to the lowest-level math, to debug, modify, and extend the model.

---

## 🧠 The Architecture

```
                                    Input Token IDs  (B, T)
                                           │
                                           ▼
                                     ┌─────────────────────────────────────────────┐
                                     │          Token Embeddings  (B, T, D)         │
                                     │       + Sinusoidal Positional Encoding       │
                                     └─────────────────────┬───────────────────────┘
                                                           │
                                              ┌────────────▼────────────┐
                                              │                         │  × N layers
                                              │     DecoderBlock        │
                                              │                         │
                                              │  ┌─────────────────┐    │
                                              │  │  LayerNorm      │    │
                                              │  │  ↓              │    │
                                              │  │  QKV Attention  │    │  ← Fused matmul
                                              │  │  (causal mask)  │    │
                                              │  │  ↓              │    │
                                              │  │  + Residual     │    │  ← Pre-LN style
                                              │  └─────────────────┘    │
                                              │  ┌─────────────────┐    │
                                              │  │  LayerNorm      │    │
                                              │  │  ↓              │    │
                                              │  │  FFN (4x dim)   │    │
                                              │  │  ↓              │    │
                                              │  │  + Residual     │    │
                                              │  └─────────────────┘    │
                                              └────────────┬────────────┘
                                                           │
                                                   Final LayerNorm
                                                           │
                                                        LM Head
                                                   (weight-tied ↕)
                                                           │
                                                       Softmax
                                                           │
                                                 Token Probabilities  (B, T, V)
```

---

## ✍️ Debug gradient flow

Getting to debug gradients open up many architectural issues and might foster model development at scale. This is what the attention backward pass looks like as an example:

```python
def backward(self, dvalues):
    if self.debug : 
        np.cuda.Stream.null.synchronize()
        self.start = perf_counter()
    B, T, _ = dvalues.shape

    dvalues = (dvalues.reshape((B, T, self.n_heads, self.embd_dim // self.n_heads))).transpose(0,2,1,3) # (B, T, D) -> (B, T, H, Dh) -> (B, H, T, Dh)

    # Gradient w.r.t V
    # attn_out = softmax_weights @ V  →  dV = softmax_weights.T @ d_attn_out
    dV = np.matmul(self.attn_weights.transpose(0, 1, 3, 2), dvalues)  # (B, H, T, Dh)

    # Gradient w.r.t attention weights
    # d_attn_weights = d_attn_out @ V.T
    d_attn_weights = np.matmul(dvalues, self.V.transpose(0, 1, 3, 2)) # (B, H, T, T)

    # Backprop through softmax
    self.softmax.backward(d_attn_weights)
    d_scores = self.softmax.dinputs                                  # (B, H, T, T)

    # Zero out gradients at masked positions
    d_scores *= (self.mask[:, :, :T, :T] > -1e8)

    # Gradients w.r.t Q and K
    # scores = Q @ K.T * scale  →  dQ = d_scores @ K * scale
    #                               dK = d_scores.T @ Q * scale
    dQ = np.matmul(d_scores, self.K) * self.scale                   # (B, H, T, Dh)
    dK = np.matmul(d_scores.transpose(0, 1, 3, 2 ), self.Q) * self.scale # (B, H, T, Dh)

    # Concatenate dQ, dK, dV back to single matrix
    d_qkv = np.concatenate([dQ, dK, dV], axis=-1)                  # (B, H, T, 3*Dh)

    d_qkv = (d_qkv.transpose(0,2,1,3)).reshape((B, T, 3*self.embd_dim))

    # Backprop through fused QKV layer
    self.qkv_layer.backward(d_qkv)

    if self.debug : 
        np.cuda.Stream.null.synchronize()
        print(f"ATTN : Backward time : {perf_counter() - self.start}")

    return self.qkv_layer.dinputs                                    # (B, T, D)
```

---

## 📁 Project Structure

```
RawFormer/
│
├── rawformer/                  # 🧱 Core model package
│   ├── layers.py               #    Linear layer + LayerNorm (+ backward)
│   ├── activations.py          #    ReLU, Leaky ReLU, Softmax (+ backward)
│   ├── loss.py                 #    Cross-entropy loss (+ backward)
│   ├── optimizer.py            #    Adam with warmup, SGD
│   ├── attention.py            #    Fused QKV causal self-attention
│   ├── feedforward.py          #    FFN block (4× expansion)
│   ├── blocks.py               #    DecoderBlock (Pre-LN residuals)
│   ├── decoder.py              #    Full Decoder model
│   └── __init__.py             #    Clean public API
│
├── data/
│   └── dataloader.py           # 📦 PTB loader, windowing, flatten
│
├── config.py                   # ⚙️  All hyperparameters in one place
├── train.py                    # 🏋️  Training loop + early stopping
├── evaluate.py                 # 📊  Test perplexity
├── generate.py                 # 💬  Autoregressive text generation
├── checkpoint.py               # 💾  Save / load weights (.pkl)
├── pytorch_std.py              #      Baseline comparison: Custom Transformer implementation
└── .gitignore
```

---

## 🚀 Quickstart

### 1. Install
```bash
pip install cupy-cuda12x nltk gensim scikit-learn
pip install tiktoken
python -c "import nltk; nltk.download('punkt_tab')"
```
> Change `cupy-cuda12x` to match your CUDA version: `cupy-cuda11x`, `cupy-cuda117`, etc.
>
> 'nltk' is no more required in current implementation, you can explore it's word_tokenise function if desired.

### 2. Dataset
Download the Penn Treebank and place files here:
```
ptbdataset/
    ptb.train.txt
    ptb.test.txt
    ptb.valid.txt
```

### 3. Configure
Open `config.py` and set your model size and training config. Check the "Recommended Config" section to see the preferred settings.

### 4. Train
```bash
python train.py
```

### 5. Evaluate
```bash
python evaluate.py
```

### 6. Generate text
```bash
python generate.py --prompt "the stock market" --max_len 30
```

---

## ⚙️ Recommended Config

Check `config.py` file to view all recommended settings

```python
# config.py — tuned for PTB 64k sentences
  
# ---- Model ----
EMBD_DIM   = 512     # embedding / hidden dimension
NUM_LAYERS = 4       # number of transformer blocks
N_HEADS    = 4       # number of attention heads
CONTEXT    = 128     # sequence length / context window

# ---- Training ----
EPOCHS       = 10
BATCH_SIZE   = 64
LEARNING_RATE = 0.0003
WARMUP_STEPS  = 200    # linear LR warmup steps
DTYPE = np.float32     # Used for faster lower precision training instead of np.float32/np.float64
```

---

## 🔧 Learning Highlights

**1. Fused QKV Projection:**
Instead of 3 separate matmuls for Q, K, V — one single projection then split.
Fewer GPU kernel launches = faster training.

**2. Pre-LN Residual Connections (GPT-2 style):**
```
x = x + Attention(LayerNorm(x))   ← norm before, not after
x = x + FFN(LayerNorm(x))
```
Focused on stabilizing training

**3. Weight Tying:**
The LM head shares weights with the token embedding matrix.
Fewer parameters, better generalization, standard in modern LMs.

**4. GPU-native Embedding Gradients:**
```python
cupyx.scatter_add(self.dembeddings, flat_ids, flat_grads)
```
Avoids slow unbuffered `np.add.at`, stays entirely on GPU.

**5. Adam with Linear Warmup:**
LR ramps from 0 → peak over the first N steps, then stays constant.
Prevents early large gradient updates from corrupting random initialization.

**6. Adam Update:**
Unifying multiple Kernel launches in ADAM; configured to avoid invoking multiple kernel calls: refer to PR https://github.com/Aryan-1-6/RawFormer/pull/6 for details

**7. Hidden datatype escalations in Attention:**
Transient matrices inside each attention module escalated from float32 to float64 due to inconsistent configuration of floating-point operations: Refer to PR https://github.com/Aryan-1-6/RawFormer/pull/4 for details.

**8. Tracking GPU VRAM spillage using memtrace:**
Resolved a ~1.4s/batch latency in model training by using memtrace to profile memory usage, leading to isolating sub-optimal implementations of activation functions and removal of redundant transient matrices: Refer to PR https://github.com/Aryan-1-6/RawFormer/pull/6 for details.

**NOTE:** Memtrace logs and debugging statements have not yet been made available in the repository; future commits will focus on them. Additionally, a separate document will be released with a detailed explanation of the process along with code files. 

---

## ⚠️ Limitations

RawFormer is an educational and experimental implementation designed to study inner workings of decoder-only Transformer training. While it supports end-to-end GPU training and inference, it currently has the following limitations:

- **Model Scale:** Currently designed for relatively small Transformer configurations and datasets. It has not been optimized or validated for large-scale language model training.
- **GPU Memory & Performance:** GPU memory consumption and computational efficiency are constrained by the current implementation. It does not yet incorporate advanced optimizations like FlashAttention or custom CUDA kernels.
- **Training Capabilities:** Primarily supports simple and fast conventional next-token prediction and autoregressive training. Advanced capabilities such as distributed training, mixed-precision optimization, and large-scale training orchestration are not yet implemented.
- **Framework Compatibility:** RawFormer is intentionally implemented using CuPy rather than a deep learning framework. Consequently, it does not directly benefit from the ecosystem of pretrained models, automatic differentiation (Autograd), and optimized training utilities available in PyTorch or TensorFlow.
- **PyTorch comparison:** Performance benchmarking against an equivalent PyTorch implementation is still in progress. Current measurements do not yet demonstrate performance parity with PyTorch implementations.

## 📦 Dependencies

```
cupy       — GPU array library (drop-in NumPy for CUDA)
tiktoken   — tokenization & vocabulary
gensim     — optional Word2Vec embeddings
sklearn    — metrics utilities (perplexity)
```
---

## 🗺️ Roadmap

- [✅] Custom PyTorch implementation
- [ ] Comparative analysis between RawFormer & PyTorch performance
- [✅] Multi-head attention
- [ ] Implement RoPE: Rotary Position Embeddings
- [ ] KV Cache implementation for model inference
- [ ] Top-k / nucleus sampling in generation
- [ ] Gradient norm clipping
- [✅] BPE tokenizer support (Tiktoken)
- [ ] Mixed precision / lower precision (bfloat16 instead of float32/float64)
- [ ] Learning rate decay schedule
- [ ] Multi-GPU training (data parallelism)

---

## 🤝 Collab

Any type of contribution or suggestion is welcomed.

---

## 📄 License

MIT License

<div align="center">

**Built without frameworks. Understood from first principles.**

*If you found this useful, consider starring the repo ⭐*

</div>
