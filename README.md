# LLM Inference Engine

### A Custom GPU Inference Engine with Continuous Batching, Paged KV Cache, FlashInfer & Custom CUDA Kernels

A from-scratch LLM inference engine built to explore, understand, and optimize the low-level systems behind modern LLM serving frameworks such as **vLLM** and **TensorRT-LLM**.

Rather than relying on `model.generate()` or wrapping an existing inference framework, this project implements its own request scheduler, continuous batching mechanism, block-based KV cache, decode execution path, and GPU memory management. It integrates FlashInfer for paged attention and introduces custom CUDA kernels to optimize GPU execution.

The engine currently runs **TinyLlama 1.1B** on an NVIDIA Tesla T4, achieving approximately **2,904 tokens/sec overall throughput** and approximately **75% of vLLM's throughput** in the matched benchmark configuration.

---

## Performance at a Glance

| Metric                       |      Latest Result |
| :--------------------------- | -----------------: |
| Overall throughput           | **2,904.09 tok/s** |
| Decode throughput            | **2,875.05 tok/s** |
| Average decode-step latency  |      **22.533 ms** |
| P50 decode latency           |          22.300 ms |
| P90 decode latency           |          23.698 ms |
| P95 decode latency           |          24.274 ms |
| Minimum decode latency       |          20.856 ms |
| Maximum decode latency       |          26.298 ms |
| Average active requests/step |          **75.38** |
| Total decode steps           |                104 |
| Total tokens processed       |              8,000 |

### Latest Benchmark Configuration

| Configuration         |               Value |
| :-------------------- | ------------------: |
| Model                 | TinyLlama 1.1B Chat |
| GPU                   |     NVIDIA Tesla T4 |
| Maximum batch size    |                  80 |
| Total KV cache blocks |               1,024 |
| KV block size         |           16 tokens |
| Total requests        |                  80 |
| Total benchmark time  |      2.7547 seconds |

The engine sustains an average of more than 75 active requests per decode step, demonstrating the ability to keep a substantially larger batch in flight.

---

## Key Features

- **Continuous Batching:** Dynamically schedules incoming requests and continuously replaces completed requests without waiting for the entire batch to finish.
- **Paged KV Cache:** Implements block-based KV memory management using a shared block pool, avoiding the need to reserve contiguous maximum-length KV tensors for every request.
- **Custom Request Scheduler:** Manages waiting, active, and completed requests, along with request admission and KV block allocation and deallocation.
- **FlashInfer Integration:** Uses FlashInfer's `BatchDecodeWithPagedKVCacheWrapper` to execute attention directly against paged KV cache storage.
- **Custom Decode Execution:** Manually implements the Transformer decode path, providing control over projections, normalization, positional embeddings, KV writes, attention, and MLP execution.
- **Custom CUDA RoPE Kernel:** Implements a fused Q/K rotary positional embedding kernel optimized for TinyLlama's FP16 execution path and NVIDIA Turing architecture.
- **GPU-Level Profiling:** Uses PyTorch Profiler, CUDA Events, and NVIDIA Nsight Compute to identify execution bottlenecks and guide optimization.

---

## System Architecture

The engine is organized around three major components:

### 1. Request Scheduling and Continuous Batching

A custom scheduler manages the lifecycle of inference requests.

Each request moves through the following states:

`WAITING → ACTIVE → COMPLETED`

The scheduler:

- Maintains waiting, active, and completed request collections.
- Admits new requests when active batch capacity becomes available.
- Removes completed requests dynamically.
- Releases KV cache blocks when requests finish.
- Maintains the active batch across decode iterations.

Unlike static batching, continuous batching allows the engine to maintain GPU utilization even when requests have different generation lengths.

### 2. Paged KV Cache Management

The engine implements its own block-based KV cache inspired by the memory-management approach used in vLLM.

Instead of allocating one large contiguous KV tensor per request, memory is divided into fixed-size blocks.

**Current configuration:**

- Block size: 16 tokens.
- Total blocks: 1,024.
- Shared block pool.
- Per-request block tracking.
- Dynamic allocation and deallocation.

The KV cache uses the following conceptual layout:

`[num_layers, total_blocks, num_kv_heads, block_size, head_dim]`

For each request, logical token positions are mapped to physical cache blocks.

This enables requests to use available GPU memory more efficiently without requiring contiguous memory allocation for their entire expected sequence length.

### 3. Transformer Decode Execution

The decode path is manually implemented instead of calling the model's standard `forward()` method.

Each Transformer layer executes:

```text
Input
  |
  v
Input RMSNorm
  |
  v
QKV Projection (Fused)
  |
  v
Rotary Positional Embedding (RoPE)
  |
  v
Paged KV Cache Write
  |
  v
FlashInfer Paged Attention
  |
  v
Output Projection
  |
  v
Residual Connection
  |
  v
Post-Attention RMSNorm
  |
  v
MLP Block
  |
  v
Residual Connection
  |
  v
Next Transformer Layer
```

The final hidden representation is passed through the language-model head to generate the next token.

Having direct control over the decode path makes it possible to investigate and optimize individual GPU operations rather than treating the model as a black box.

---

## Optimization Journey

This project has evolved through multiple rounds of correctness fixes, profiling, memory-management improvements, and GPU kernel optimization.

### 1. Correctness Before Performance

One of the earliest problems was an incomplete KV cache path.

The prompt's cached key/value blocks were not correctly included in the decode attention operation. Consequently, the model was attending only to the most recent token instead of the full available context.

Although generation appeared fluent, the underlying autoregressive execution was incorrect.

Fixing the issue caused a significant throughput regression, exposing the actual performance cost of correct KV cache handling.

This became the starting point for systematic optimization.

### 2. Profiling Infrastructure and Bottleneck Identification

Before making further performance changes, the profiling infrastructure itself needed correction.

Several instrumentation problems were identified:

- FlashInfer execution time was not properly attributed to the attention phase.
- CUDA synchronization caused execution time to be incorrectly assigned to unrelated timing intervals.
- MLP execution was counted both as a complete operation and as individual sub-operations.

These issues were corrected to obtain more reliable phase-level measurements.

The profiling infrastructure now uses:

- CUDA Events for operation-level timing.
- PyTorch Profiler for operator and kernel analysis.
- NVIDIA Nsight Compute for GPU-level kernel investigation.

### 3. KV Cache Write Optimization

The original implementation performed KV cache writes through a Python loop, issuing individual GPU scatter-write operations for each request.

This introduced substantial kernel-launch overhead.

The implementation was replaced with vectorized index-based writes, allowing multiple requests' key/value data to be written through a single vectorized operation per layer.

**Measured improvement:**

| Implementation         | KV write latency |
| :--------------------- | ---------------: |
| Original scalar writes |    \~8.2 ms/step |
| Vectorized writes      |    \~1.8 ms/step |

This reduced the KV write overhead substantially.

### 4. Fused QKV Projection

The original decode path executed query, key, and value projections as three separate matrix multiplications.

Since all three operations share the same input activation, their weight matrices were concatenated during initialization.

The decode path now performs one combined projection followed by splitting the resulting tensor into Q, K, and V.

This reduces the number of separate projection operations and associated kernel launches.

### 5. FlashInfer Paged Attention

The initial attention implementation required additional KV cache gathering and tensor reconstruction before attention execution.

This was replaced with FlashInfer's paged decode attention interface:

`BatchDecodeWithPagedKVCacheWrapper`

The wrapper directly accesses the block-based KV cache using its page metadata.

The integration uses:

- HND KV layout.
- A reusable workspace.
- Explicit RoPE application before attention.
- `pos_encoding_mode="NONE"` to prevent duplicate positional encoding.

This eliminated the need to reconstruct a padded KV tensor for every decode step.

### 6. Custom Fused CUDA RoPE Kernel

One of the major low-level optimization milestones was implementing a custom CUDA kernel for rotary positional embeddings.

**Kernel:** `fused_qk_rope_v1.cu`

The kernel fuses the rotary transformation of query and key tensors into one CUDA operation.

Key implementation details:

- Fused Q and K processing.
- FP16 input and output.
- In-place transformation.
- NeoX-style half-split rotary layout.
- TinyLlama-compatible positional embeddings.
- Optimized for NVIDIA Turing architecture (SM 7.5).

**Validation and benchmark results:**

| Test                      |                     Result |
| :------------------------ | -------------------------: |
| Standalone median latency |                  \~6.62 μs |
| Batch sizes tested        |         1, 2, 4, 8, 16, 32 |
| Maximum observed error    |                          0 |
| Stress testing            | 100 iterations at batch 32 |

The kernel was validated against the reference implementation and integrated into the inference engine.

This optimization also provided hands-on experience with CUDA kernel development, memory access patterns, GPU launch overhead, and architecture-specific execution.

---

## MLP Profiling and Kernel Optimization Research

After optimizing the KV cache, attention, projections, and RoPE, the MLP block became an important target for further investigation.

Rather than profiling random tensors in isolation, the MLP profiler was built around the actual pretrained TinyLlama layer weights and execution path.

The investigated operations include:

- Gate and up projections.
- SiLU activation.
- Element-wise multiplication.
- Down projection.
- Residual addition.

### Fused Gate + Up Projection

The gate and up projections were investigated as a potential fusion opportunity.

The combined operation uses the following matrix dimensions:

```text
Input:   [32, 2048]
Weights: [2048, 11264]
Output:  [32, 11264]
```

The official cuBLAS implementation was benchmarked against a custom WMMA implementation.

| Implementation      | Median latency |
| :------------------ | -------------: |
| cuBLAS (eager)      |     306.369 μs |
| cuBLAS (CUDA Graph) |     271.532 μs |
| Custom WMMA V1      |     780.729 μs |

The custom WMMA implementation passed correctness validation, with a maximum observed error of 0.00048828125, but did not outperform cuBLAS.

This investigation highlighted the importance of Tensor Core utilization, tiling strategies, memory access patterns, occupancy, and architecture-specific kernel design.

### Nsight Compute Investigation

The GEMM kernels were also investigated using NVIDIA Nsight Compute.

The analysis examined:

- Tensor Core instruction execution.
- Memory throughput and utilization.
- Warp stall reasons.
- Register and local-memory usage.
- Kernel occupancy and execution behavior.

This profiling work provides a foundation for future MLP kernel optimization rather than relying on theoretical FLOP counts alone.

---

## Performance Scaling Through Continuous Batching

An important discovery during optimization was that increasing batch size could deliver much greater throughput than further reducing individual operation latency.

At smaller batch sizes, decode execution was significantly affected by GPU kernel-launch overhead.

Increasing the number of concurrently active requests allowed the engine to perform more useful work during each decode iteration without proportionally increasing step latency.

The following results illustrate the progression:

| Optimization milestone                    |         Throughput |
| :---------------------------------------- | -----------------: |
| Early custom engine                       |     \~538.62 tok/s |
| Initial profiling and optimization rounds |     \~631.31 tok/s |
| Custom RoPE integration                   |   \~1,124.32 tok/s |
| Latest larger-batch configuration         | **2,904.09 tok/s** |

The latest configuration increased maximum batch capacity from 32 to 80 and expanded the KV block pool from 256 to 1,024 blocks.

The result was an average of 75.38 active requests per decode step.

This demonstrates an important inference-engine optimization principle:

**Kernel-level optimization and batching efficiency must be considered together. Reducing per-operation overhead matters, but maintaining a sufficiently large active batch is equally important for achieving high aggregate throughput.**

---

## Technology Stack

| Technology                | Purpose                                 |
| :------------------------ | :-------------------------------------- |
| Python                    | Engine implementation and orchestration |
| PyTorch                   | Tensor operations and model execution   |
| CUDA C++                  | Custom GPU kernel development           |
| FlashInfer                | Paged attention execution               |
| NVIDIA Nsight Compute     | GPU kernel profiling                    |
| PyTorch Profiler          | Operator-level profiling                |
| CUDA Events               | Latency measurement                     |
| Hugging Face Transformers | Model and tokenizer loading             |

---

## Hardware and Model Configuration

**Hardware**

- GPU: NVIDIA Tesla T4
- GPU Architecture: NVIDIA Turing
- Compute Capability: 7.5
- VRAM: 16 GB class GPU (14.56 GiB reported available in the benchmark environment)

**Model**

- Model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Hidden dimension: 2,048
- Intermediate dimension: 5,632
- Transformer layers: 22
- Attention heads: 32
- KV heads: 4
- Head dimension: 64
- Execution precision: FP16

---

## Project Structure

The project is developed and benchmarked in a notebook-oriented workflow.

The primary components are organized around:

```text
LLM-Inference-Engine/
│
├── engine/
│   ├── request.py
│   ├── scheduler.py
│   ├── block_pool.py
│   └── continuous_engine.py
│
├── kernels/
│   └── fused_qk_rope_v1.cu
│
├── benchmarks/
│   ├── inference_benchmark.ipynb
│   └── mlp_benchmark.ipynb
│
├── profiling/
│   └── profiler.ipynb
│
└── README.md
```

*Note: This is a conceptual organization of the project's major components. Adjust the paths to match the actual repository layout.*

---

## Running the Engine

The current implementation uses a notebook-based workflow.

The general execution sequence is:

1. Set up the CUDA-enabled PyTorch environment.
2. Install the compatible FlashInfer version.
3. Load the TinyLlama model and tokenizer.
4. Initialize the custom KV cache block pool.
5. Initialize the request scheduler and continuous inference engine.
6. Load or compile the custom CUDA RoPE kernel.
7. Submit the request workload.
8. Run warmup iterations before collecting benchmark measurements.

The maximum batch size, KV cache capacity, and workload size should be configured together. Increasing batch capacity without providing sufficient KV blocks can limit request admission and reduce effective concurrency.

For reproducible performance measurements, use the same model, GPU, precision, workload, warmup procedure, and benchmark configuration across runs.

---

## Roadmap

The engine already has its core scheduling, memory-management, attention, and custom CUDA execution components. The next phase focuses on reducing the remaining execution bottlenecks.

- [x] Custom request lifecycle management.
- [x] Continuous batching.
- [x] Block-based paged KV cache.
- [x] Dynamic KV block allocation and deallocation.
- [x] FlashInfer paged attention integration.
- [x] Manual Transformer decode execution.
- [x] Vectorized KV cache writes.
- [x] Fused QKV projection.
- [x] Custom fused Q/K RoPE CUDA kernel.
- [x] CUDA and GPU-level profiling infrastructure.
- [x] Actual-weight TinyLlama MLP profiling.
- [ ] Faster custom fused Gate + Up GEMM.
- [ ] Further MLP kernel optimization.
- [ ] CUDA Graph integration and execution-path optimization.
- [ ] Prefix caching.
- [ ] Quantization support.
- [ ] Speculative decoding.

---

## Motivation

The motivation behind this project is to understand what actually happens between a user's inference request and GPU execution.

Modern inference frameworks abstract away much of the complexity involved in request scheduling, memory allocation, attention execution, and kernel dispatch.

Building these components independently provides a deeper understanding of:

- GPU memory management.
- Transformer inference architecture.
- CUDA kernel development.
- Tensor Core execution.
- GPU performance profiling.
- High-throughput LLM serving systems.

The goal is not simply to reproduce an existing inference framework, but to understand its engineering decisions, identify performance bottlenecks, and experiment with alternative implementations at both the systems and kernel levels.

**Built from scratch. Profiled at the GPU level. Optimized one bottleneck at a time.**
