%%writefile fused_qk_rope_v1.cu

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

// ------------------------------------------------------------
// Apply one NeoX-style rotary pair.
// All calculations are performed in FP32.
// ------------------------------------------------------------


__device__ __forceinline__
  void rotate_pair(
  __half* tensor,
  int64_t base,
  int pair,
  float cos_val,
  float sin_val
){
  //conver the fp16 into fp32 for better precision computation
  float x0 = __half2float(tensor[base + pair]);
  float x1 = __half2float(tensor[base + pair + 32]);

  // now actual rotation calculations formula
  float y0 = x0 * cos_val - x1 * sin_val;
  float y1 = x1 * cos_val + x0 * sin_val;

  //convert the fp32 back to fp16 and update in-place
  tensor[base + pair] = __float2half_rn(y0);
  tensor[base + pair + 32] = __float2half_rn(y1);
}


// ------------------------------------------------------------
// Fused Q + K RoPE kernel
//
// Q: [B, 32, 64]
// K: [B,  4, 64]
//
// cos_cache: [MAX_SEQ, 32]
// sin_cache: [MAX_SEQ, 32]
//
// positions: [B]
//
// One thread processes one rotary pair.
// ------------------------------------------------------------

__global__ void fused_qk_rope_kernel(
    __half* __restrict__ Q,
    __half* __restrict__ K,
    const __half* __restrict__ cos_cache,
    const __half* __restrict__ sin_cache,
    const int64_t* __restrict__ positions,
    int batch_size
) {

    constexpr int Q_HEADS = 32;
    constexpr int K_HEADS = 4;
    constexpr int HEAD_DIM = 64;
    constexpr int HALF_DIM = 32;

    constexpr int Q_PAIRS = Q_HEADS * HALF_DIM;
    constexpr int K_PAIRS = K_HEADS * HALF_DIM;

    constexpr int PAIRS_PER_BATCH = Q_PAIRS + K_PAIRS;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total_pairs = batch_size * PAIRS_PER_BATCH;

    if (idx >= total_pairs)
        return;

    // Identify sequence.
    int batch_idx = idx / PAIRS_PER_BATCH;

    // Local pair index within the sequence.
    int local_idx = idx % PAIRS_PER_BATCH;

    // Position of this sequence.
    int position = static_cast<int>(positions[batch_idx]);

    // Identify rotary pair.
    int pair;

    // Select Q or K.
    __half* target;
    int64_t base;

    if (local_idx < Q_PAIRS) {

        // Q path.
        int head = local_idx / HALF_DIM;
        pair = local_idx % HALF_DIM;

        base =
            (static_cast<int64_t>(batch_idx) * Q_HEADS + head)
            * HEAD_DIM;

        target = Q;

    } else {

        // K path.
        int k_idx = local_idx - Q_PAIRS;

        int head = k_idx / HALF_DIM;
        pair = k_idx % HALF_DIM;

        base =
            (static_cast<int64_t>(batch_idx) * K_HEADS + head)
            * HEAD_DIM;

        target = K;
    }

    // Load precomputed rotary coefficients.
    int64_t cache_offset =
        static_cast<int64_t>(position) * HALF_DIM + pair;

    float c = __half2float(cos_cache[cache_offset]);
    float s = __half2float(sin_cache[cache_offset]);

    // Perform rotation in place.
    rotate_pair(target, base, pair, c, s);
}


// ------------------------------------------------------------
// PyTorch binding and validation
// ------------------------------------------------------------

void fused_rope_v1(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor cos_cache,
    torch::Tensor sin_cache,
    torch::Tensor positions
) {

    TORCH_CHECK(Q.is_cuda(), "Q must be CUDA");
    TORCH_CHECK(K.is_cuda(), "K must be CUDA");

    TORCH_CHECK(cos_cache.is_cuda(), "cos_cache must be CUDA");
    TORCH_CHECK(sin_cache.is_cuda(), "sin_cache must be CUDA");
    TORCH_CHECK(positions.is_cuda(), "positions must be CUDA");

    TORCH_CHECK(Q.device() == K.device(), "Q/K device mismatch");
    TORCH_CHECK(Q.device() == cos_cache.device(), "Q/cos device mismatch");
    TORCH_CHECK(Q.device() == sin_cache.device(), "Q/sin device mismatch");
    TORCH_CHECK(Q.device() == positions.device(), "Q/positions device mismatch");

    TORCH_CHECK(Q.scalar_type() == torch::kFloat16, "Q must be FP16");
    TORCH_CHECK(K.scalar_type() == torch::kFloat16, "K must be FP16");

    TORCH_CHECK(cos_cache.scalar_type() == torch::kFloat16, "cos must be FP16");
    TORCH_CHECK(sin_cache.scalar_type() == torch::kFloat16, "sin must be FP16");

    TORCH_CHECK(positions.scalar_type() == torch::kInt64, "positions must be int64");

    TORCH_CHECK(Q.is_contiguous(), "Q must be contiguous");
    TORCH_CHECK(K.is_contiguous(), "K must be contiguous");

    TORCH_CHECK(cos_cache.is_contiguous(), "cos must be contiguous");
    TORCH_CHECK(sin_cache.is_contiguous(), "sin must be contiguous");
    TORCH_CHECK(positions.is_contiguous(), "positions must be contiguous");

    TORCH_CHECK(Q.dim() == 3, "Q must be [B,32,64]");
    TORCH_CHECK(K.dim() == 3, "K must be [B,4,64]");

    TORCH_CHECK(Q.size(0) == K.size(0), "Batch mismatch");

    TORCH_CHECK(Q.size(1) == 32 && Q.size(2) == 64,
                "Expected Q shape [B,32,64]");

    TORCH_CHECK(K.size(1) == 4 && K.size(2) == 64,
                "Expected K shape [B,4,64]");

    TORCH_CHECK(cos_cache.dim() == 2 &&
                cos_cache.size(1) == 32,
                "cos must be [MAX_SEQ,32]");

    TORCH_CHECK(sin_cache.sizes() == cos_cache.sizes(),
                "cos/sin shape mismatch");

    TORCH_CHECK(positions.dim() == 1 &&
                positions.size(0) == Q.size(0),
                "positions must be [B]");

    int B = static_cast<int>(Q.size(0));

    TORCH_CHECK(B > 0, "Batch must be positive");

    // 36 heads * 32 rotary pairs per sequence.
    constexpr int PAIRS_PER_BATCH = 36 * 32;

    constexpr int THREADS = 256;

    int total_pairs = B * PAIRS_PER_BATCH;

    int blocks = (total_pairs + THREADS - 1) / THREADS;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    fused_qk_rope_kernel<<<blocks, THREADS, 0, stream>>>(
        reinterpret_cast<__half*>(Q.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(K.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(cos_cache.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(sin_cache.data_ptr<at::Half>()),
        positions.data_ptr<int64_t>(),
        B
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "fused_rope_",
        &fused_rope_v1,
        "Fused QK RoPE V1 (FP16, NeoX, in-place)"
    );
}
