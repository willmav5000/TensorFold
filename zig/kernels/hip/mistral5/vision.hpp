#pragma once

#include "../ops/common.hpp"

// Mistral 5 Pixtral vision helpers: 2D RoPE (head_dim=128), full bidirectional attention (head_dim=128),
// 2x2 patch merger gather, tanh-GELU, and [IMG] token embedding splice.

namespace {

// 2D Pixtral RoPE cos/sin tables for grid (gh, gw), head_dim (128), theta (10000).
// First half of freqs (0..dim/4-1) encode row y using even inv_freq; second half (dim/4..dim/2-1) encode col x using odd inv_freq.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_vis_rope_tables(float* cs, float* sn, int gh, int gw, int head_dim, float theta) {
    const int half = head_dim >> 1;    // 64
    const int quarter = head_dim >> 2; // 32
    const long long i = gid();
    const long long total = static_cast<long long>(gh) * gw * half;
    if (i >= total) return;
    const int p = static_cast<int>(i / half);
    const int f = static_cast<int>(i % half);
    const int y = p / gw;
    const int x = p % gw;
    const bool is_y = f < quarter;
    const int freq_idx = is_y ? (2 * f) : (2 * (f - quarter) + 1);
    const float freq = 1.f / powf(theta, static_cast<float>(2 * freq_idx) / static_cast<float>(head_dim));
    const float ang = static_cast<float>(is_y ? y : x) * freq;
    cs[i] = cosf(ang);
    sn[i] = sinf(ang);
}

// Apply native Mistral Pixtral interleaved 2D RoPE in-place to Q or K [tokens, heads, head_dim] BF16.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_vis_rope(uint16_t* x, const float* cs, const float* sn, int tokens, int heads, int head_dim) {
    const int half = head_dim >> 1;
    const long long i = gid();
    const long long total = static_cast<long long>(tokens) * heads * half;
    if (i >= total) return;
    const int th = static_cast<int>(i / half);
    const int f = static_cast<int>(i % half);
    const int t = th / heads;
    const long long base = static_cast<long long>(th) * head_dim;
    const float a = bf16_to_float(x[base + 2 * f]);
    const float b = bf16_to_float(x[base + 2 * f + 1]);
    const float c = cs[static_cast<long long>(t) * half + f];
    const float s = sn[static_cast<long long>(t) * half + f];
    x[base + 2 * f] = float_to_bf16(a * c - b * s);
    x[base + 2 * f + 1] = float_to_bf16(a * s + b * c);
}

// Bidirectional Pixtral vision attention for head_dim=128: Q, K, V, Out all [tokens, heads, 128] BF16.
// Grid: (heads, tokens, 1), Block: (128, 1, 1).
extern "C" __global__ void __launch_bounds__(128)
tf_m5_vis_attn128(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                  int tokens, int heads, int head_dim, float scale) {
    __shared__ float wsum[4];
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31, wave = d >> 5;
    if (h >= heads || r >= tokens) return;
    const float qv = d < head_dim ? bf16_to_float(q[(static_cast<long long>(r) * heads + h) * head_dim + d]) : 0.f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    float acc = 0.f;
    for (int t = 0; t < tokens; ++t) {
        const long long off = (static_cast<long long>(t) * heads + h) * head_dim + d;
        const float kv = d < head_dim ? bf16_to_float(k[off]) : 0.f;
        float dot = qv * kv;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor(dot, mask, 32);
        if (lane == 0) wsum[wave] = dot;
        __syncthreads();
        if (d == 0) wsum[0] = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale;
        __syncthreads();
        const float s = wsum[0];
        __syncthreads();
        const float new_m = fmaxf(m_max, s);
        const float alpha = expf(m_max - new_m);
        const float beta = expf(s - new_m);
        const float vv = d < head_dim ? bf16_to_float(v[off]) : 0.f;
        acc = acc * alpha + beta * vv;
        l_sum = l_sum * alpha + beta;
        m_max = new_m;
    }
    if (d < head_dim) {
        out[(static_cast<long long>(r) * heads + h) * head_dim + d] =
            float_to_bf16(l_sum > 0.f ? (acc / l_sum) : 0.f);
    }
}

// Pixtral 2x2 patch merger gather (channel-first unfold): channel c at c * 4 + (2 * dy + dx).
extern "C" __global__ void __launch_bounds__(256)
tf_m5_vis_merge2x2(const uint16_t* src, uint16_t* dst, int gh, int gw, int dim) {
    const int mh = gh >> 1, mw = gw >> 1;
    const long long i = gid();
    const long long total = static_cast<long long>(mh) * mw * 4 * dim;
    if (i >= total) return;
    const int cell = static_cast<int>(i / (4 * dim));
    const int rem = static_cast<int>(i % (4 * dim));
    const int c = rem >> 2;
    const int sub = rem & 3;
    const int y = (cell / mw) * 2 + (sub >> 1);
    const int x = (cell % mw) * 2 + (sub & 1);
    dst[i] = src[(static_cast<long long>(y) * gw + x) * dim + c];
}

// SwiGLU activation for Pixtral vision FFN: out = silu(gate) * up.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_swiglu_bf16(const uint16_t* gate, const uint16_t* up, uint16_t* out, long long n) {
    const long long i = gid();
    if (i >= n) return;
    out[i] = float_to_bf16(silu(bf16_to_float(gate[i])) * bf16_to_float(up[i]));
}

// Tanh-approximate GELU for Mistral 5 vision_language_adapter (projector_gelu_tanh_approximate=true).
extern "C" __global__ void __launch_bounds__(256)
tf_m5_gelu_tanh_bf16(const uint16_t* x, uint16_t* out, long long n) {
    const long long i = gid();
    if (i >= n) return;
    const float v = bf16_to_float(x[i]);
    const float k = 0.7978845608028654f;  // sqrt(2 / pi)
    const float y = 0.5f * v * (1.f + tanhf(k * (v + 0.044715f * v * v * v)));
    out[i] = float_to_bf16(y);
}

// Splice vision features [n_vis, dim] into BF16 token embeddings [rows, dim] at positions where src[pos + r] >= 0.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_vis_splice(const uint16_t* features, const int* src, uint16_t* embed,
                 int pos, int n_prompt, int rows, int dim) {
    const long long i = gid();
    const long long total = static_cast<long long>(rows) * dim;
    if (i >= total) return;
    const int r = static_cast<int>(i / dim);
    const int c = static_cast<int>(i % dim);
    const int p = pos + r;
    if (p >= n_prompt) return;
    const int frow = src[p];
    if (frow >= 0) embed[i] = features[static_cast<long long>(frow) * dim + c];
}

}  // namespace
