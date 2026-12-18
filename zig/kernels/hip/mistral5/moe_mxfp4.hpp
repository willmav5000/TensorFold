#pragma once

#include "../ops/common.hpp"

// Mistral 5 clamped ReLU^2, score-space normalized-sigmoid top-k router, and packed MXFP4 latent MoE kernels.

namespace {

// Clamped squared ReLU: out = max(0, scale * tanh(x / scale))^2 in FP32 -> BF16.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_clamped_relu2(const uint16_t* x, uint16_t* out, long long n, float scale) {
    const long long i = gid();
    if (i >= n) return;
    const float v = scale * tanhf(bf16_to_float(x[i]) / scale);
    const float r = v > 0.f ? v : 0.f;
    out[i] = float_to_bf16(r * r);
}

// Score-space (or logit-space) normalized-sigmoid top-k router (E <= 512, topk <= 16).
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_m5_route_sigmoid_topk(const uint16_t* logits, const float* bias, int* topk_ids, float* topk_weights,
                         int rows, int n_experts, int topk, float routed_scale, int bias_on_logits) {
    __shared__ float score_s[512];
    __shared__ float raw_s[512];
    __shared__ int picked_id[16];
    __shared__ float picked_w[16];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* row = logits + static_cast<long long>(r) * n_experts;
    for (int e = threadIdx.x; e < n_experts; e += 256) {
        const float l = bf16_to_float(row[e]);
        const float b = bias != nullptr ? bias[e] : 0.f;
        raw_s[e] = l;
        score_s[e] = bias_on_logits ? (l + b) : (sigmoid(l) + b);
    }
    __syncthreads();

    // Thread 0 performs exact deterministic selection with NaN-safe lower-index tie break (fast for E=512, K=10).
    if (threadIdx.x == 0) {
        float wsum = 0.f;
        for (int k = 0; k < topk; ++k) {
            float best = -3.402823466e+38f;
            int best_e = -1;
            for (int e = 0; e < n_experts; ++e) {
                const float sc = score_s[e];
                if (best_e < 0 || argmaxBetter(sc, e, best, best_e)) {
                    best = sc;
                    best_e = e;
                }
            }
            score_s[best_e] = -3.402823466e+38f;
            picked_id[k] = best_e;
            const float w = sigmoid(raw_s[best_e]);
            picked_w[k] = w;
            wsum += w;
        }
        const float inv = wsum > 0.f ? (routed_scale / wsum) : 0.f;
        for (int k = 0; k < topk; ++k) {
            topk_ids[static_cast<long long>(r) * topk + k] = picked_id[k];
            topk_weights[static_cast<long long>(r) * topk + k] = picked_w[k] * inv;
        }
    }
}

// Decode OCP E2M1 4-bit code to float.
__device__ __forceinline__ float mxfp4_nibble(uint32_t code) {
    constexpr float kLut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float mag = kLut[code & 7u];
    return (code & 8u) ? -mag : mag;
}

// Decode UE8M0 scale byte (2^(s-127); 255 is NaN/zero).
__device__ __forceinline__ float ue8m0_scale(uint32_t s) {
    if (s == 255u) return 0.f;
    if (s == 0u) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float(s << 23);
}

// Fused MXFP4 up-projection + clamped ReLU^2 for routed experts.
// w1_all: [E, n_local, k_dim/2] U8 (low_first), s1_all: [E, n_local, k_dim/32] U8.
// x: [rows, k_dim] BF16, topk_ids: [rows, topk], h_out: [rows, topk, n_local] BF16.
// Grid: ((n_local + 7) / 8, rows * topk, 1), Block: (256, 1, 1) -> 8 waves, 1 wave per output row n.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_mxfp4_moe_up(const uint16_t* x, const uint8_t* w1_all, const uint8_t* s1_all,
                   const int* topk_ids, uint16_t* h_out,
                   int rows, int topk, int n_local, int k_dim, float clamp_scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wave;
    const int rt = blockIdx.y;
    if (rt >= rows * topk) return;
    const int r = rt / topk;
    const int e = topk_ids[rt];

    // Stage x[r, 0..k_dim-1] in LDS once per block (k_dim = 768 -> 3 KiB!).
    __shared__ float x_s[1024];
    const uint16_t* x_row = x + static_cast<long long>(r) * k_dim;
    for (int i = threadIdx.x; i < k_dim; i += 256) x_s[i] = bf16_to_float(x_row[i]);
    __syncthreads();

    if (n >= n_local || e < 0) return;
    const int groups = k_dim >> 5;  // 24 for k_dim=768
    const uint8_t* w_row = w1_all + (static_cast<long long>(e) * n_local + n) * (k_dim >> 1);
    const uint8_t* s_row = s1_all + (static_cast<long long>(e) * n_local + n) * groups;

    float acc = 0.f;
    // Each lane processes 1 element of every 32-element MXFP4 group.
    const int byte_in_grp = lane >> 1;
    const int shift = (lane & 1) << 2;
    for (int g = 0; g < groups; ++g) {
        const float sc = ue8m0_scale(s_row[g]);
        const uint32_t packed = w_row[g * 16 + byte_in_grp];
        const float wv = mxfp4_nibble((packed >> shift) & 0xfu) * sc;
        acc += wv * x_s[(g << 5) + lane];
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor(acc, m, 32);
    if (lane == 0) {
        const float cl = clamp_scale * tanhf(acc / clamp_scale);
        const float rl = cl > 0.f ? cl : 0.f;
        h_out[static_cast<long long>(rt) * n_local + n] = float_to_bf16(rl * rl);
    }
}

// Fused MXFP4 down-projection + weighted sum over topk routed experts -> [rows, out_dim] BF16.
// w2_all: [E, out_dim, n_local/2] U8, s2_all: [E, out_dim, n_local/32] U8.
// h_in: [rows, topk, n_local] BF16.
// Grid: ((out_dim + 7) / 8, rows, 1), Block: (256, 1, 1) -> 8 waves, 1 wave per output dim d.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_mxfp4_moe_down(const uint16_t* h_in, const uint8_t* w2_all, const uint8_t* s2_all,
                     const int* topk_ids, const float* topk_weights, uint16_t* out,
                     int rows, int topk, int out_dim, int n_local) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * 8 + wave;
    const int r = blockIdx.y;
    if (r >= rows || d >= out_dim) return;

    const int groups = n_local >> 5;  // 64 for n_local=2048
    const int byte_in_grp = lane >> 1;
    const int shift = (lane & 1) << 2;
    float total = 0.f;
    for (int k = 0; k < topk; ++k) {
        const int rt = r * topk + k;
        const int e = topk_ids[rt];
        if (e < 0) continue;
        const float wt = topk_weights[rt];
        const uint16_t* h_row = h_in + static_cast<long long>(rt) * n_local;
        const uint8_t* w_row = w2_all + (static_cast<long long>(e) * out_dim + d) * (n_local >> 1);
        const uint8_t* s_row = s2_all + (static_cast<long long>(e) * out_dim + d) * groups;
        float acc = 0.f;
        for (int g = 0; g < groups; ++g) {
            const float sc = ue8m0_scale(s_row[g]);
            const uint32_t packed = w_row[g * 16 + byte_in_grp];
            const float wv = mxfp4_nibble((packed >> shift) & 0xfu) * sc;
            acc += wv * bf16_to_float(h_row[(g << 5) + lane]);
        }
        total += acc * wt;
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) total += __shfl_xor(total, m, 32);
    if (lane == 0) {
        out[static_cast<long long>(r) * out_dim + d] = float_to_bf16(total);
    }
}

}  // namespace
