#pragma once

#include "../ops/common.hpp"

// Mistral 5 3-stream FP32 wide residual and vocab-sharded embedding helpers.

namespace {

constexpr int kM5Threads = 256;
constexpr int kM5Waves = kM5Threads / 32;

__device__ __forceinline__ float m5_block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    if (lane == 0) scratch[wave] = v;
    __syncthreads();
    if (wave == 0) {
        float w = lane < kM5Waves ? scratch[lane] : 0.f;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) w += __shfl_xor(w, mask, 32);
        if (lane == 0) scratch[0] = w;
    }
    __syncthreads();
    return scratch[0];
}

// Vocab-sharded BF16 embedding lookup: out[r, c] = embed[id - vocab_start, c] if local, else 0.
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_embed_partial(const uint16_t* embed, const int* ids, uint16_t* out, int rows, int dim,
                    int vocab_start, int vocab_len) {
    const long long i = gid();
    const long long total = static_cast<long long>(rows) * dim;
    if (i >= total) return;
    const int r = static_cast<int>(i / dim);
    const int c = static_cast<int>(i % dim);
    const int id = ids[r];
    if (id >= vocab_start && id < vocab_start + vocab_len) {
        out[i] = embed[static_cast<long long>(id - vocab_start) * dim + c];
    } else {
        out[i] = 0;
    }
}

// Repeat BF16 hidden [rows, dim] into n_streams FP32 wide residual streams [rows, n_streams * dim].
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_repeat_wide(const uint16_t* x, float* streams, int rows, int dim, int n_streams) {
    const long long i = gid();
    const long long total = static_cast<long long>(rows) * dim;
    if (i >= total) return;
    const int r = static_cast<int>(i / dim);
    const int c = static_cast<int>(i % dim);
    const float v = bf16_to_float(x[i]);
    for (int s = 0; s < n_streams; ++s) {
        streams[(static_cast<long long>(r) * n_streams + s) * dim + c] = v;
    }
}

// Read weighted sum of n_streams FP32 wide residual streams (sigmoid(read_logit[s])) and apply RMSNorm -> BF16.
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_wide_read_norm(const float* streams, const uint16_t* read_logit, const uint16_t* weight,
                     uint16_t* out, int rows, int dim, int n_streams, float eps) {
    __shared__ float scratch[kM5Waves];
    __shared__ float factors[8];
    const int r = blockIdx.x;
    if (r >= rows) return;
    if (static_cast<int>(threadIdx.x) < n_streams) {
        const float lg = bf16_to_float(read_logit[threadIdx.x]);
        factors[threadIdx.x] = sigmoid(lg);
    }
    __syncthreads();
    const float* base = streams + static_cast<long long>(r) * n_streams * dim;
    float ss = 0.f;
    for (int c = threadIdx.x; c < dim; c += kM5Threads) {
        float mix = 0.f;
        for (int s = 0; s < n_streams; ++s) mix += factors[s] * base[static_cast<long long>(s) * dim + c];
        const float x = rounded(mix, 2);
        ss += x * x;
    }
    const float rinv = rsqrtf(m5_block_sum(ss, scratch) / static_cast<float>(dim) + eps);
    uint16_t* dst = out + static_cast<long long>(r) * dim;
    for (int c = threadIdx.x; c < dim; c += kM5Threads) {
        float mix = 0.f;
        for (int s = 0; s < n_streams; ++s) mix += factors[s] * base[static_cast<long long>(s) * dim + c];
        const float x = rounded(mix, 2);
        dst[c] = float_to_bf16(x * rinv * bf16_to_float(weight[c]));
    }
}

// Update n_streams FP32 wide residual streams in-place with upd (+ optional extra_upd).
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_wide_write(float* streams, const uint16_t* upd, const uint16_t* extra_upd,
                 const uint16_t* write_logit, const uint16_t* retention_logit,
                 int rows, int dim, int n_streams, float max_forget) {
    const long long i = gid();
    const long long total = static_cast<long long>(rows) * dim;
    if (i >= total) return;
    const int r = static_cast<int>(i / dim);
    const int c = static_cast<int>(i % dim);
    float u = bf16_to_float(upd[i]);
    if (extra_upd != nullptr) u += bf16_to_float(extra_upd[i]);
    float* base = streams + static_cast<long long>(r) * n_streams * dim;
    for (int s = 0; s < n_streams; ++s) {
        const float w = sigmoid(bf16_to_float(write_logit[s])) * 2.f;
        const float ret = 1.f - max_forget * sigmoid(-bf16_to_float(retention_logit[s]));
        const long long idx = static_cast<long long>(s) * dim + c;
        base[idx] = base[idx] * ret + u * w;
    }
}

// Standard BF16 RMSNorm (FP32 variance + weight multiply), also used by MTP and latent MoE norm.
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_rms_norm_bf16(const uint16_t* x, const uint16_t* weight, uint16_t* out, int rows, int dim, float eps) {
    __shared__ float scratch[kM5Waves];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* src = x + static_cast<long long>(r) * dim;
    uint16_t* dst = out + static_cast<long long>(r) * dim;
    float ss = 0.f;
    for (int c = threadIdx.x; c < dim; c += kM5Threads) {
        const float v = bf16_to_float(src[c]);
        ss += v * v;
    }
    const float rinv = rsqrtf(m5_block_sum(ss, scratch) / static_cast<float>(dim) + eps);
    for (int c = threadIdx.x; c < dim; c += kM5Threads) {
        dst[c] = float_to_bf16(bf16_to_float(src[c]) * rinv * bf16_to_float(weight[c]));
    }
}

// Elementwise BF16 add: out[i] = a[i] + b[i].
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_add_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, long long n) {
    const long long i = gid();
    if (i >= n) return;
    out[i] = float_to_bf16(bf16_to_float(a[i]) + bf16_to_float(b[i]));
}

// Concat [a (rows, dim), b (rows, dim)] -> out (rows, 2 * dim) for MTP eagle_linear input.
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_concat2_bf16(const uint16_t* a, const uint16_t* b, uint16_t* out, int rows, int dim) {
    const long long i = gid();
    const long long total = static_cast<long long>(rows) * 2 * dim;
    if (i >= total) return;
    const int r = static_cast<int>(i / (2 * dim));
    const int c = static_cast<int>(i % (2 * dim));
    out[i] = c < dim ? a[static_cast<long long>(r) * dim + c] : b[static_cast<long long>(r) * dim + (c - dim)];
}

// Convert BF16 tensor [n] to FP32 tensor [n] (or vice versa) for TP all-reduce / FP32 logits.
extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_bf16_to_f32(const uint16_t* src, float* dst, long long n) {
    const long long i = gid();
    if (i < n) dst[i] = bf16_to_float(src[i]);
}

extern "C" __global__ void __launch_bounds__(kM5Threads)
tf_m5_f32_to_bf16(const float* src, uint16_t* dst, long long n) {
    const long long i = gid();
    if (i < n) dst[i] = float_to_bf16(src[i]);
}

}  // namespace
