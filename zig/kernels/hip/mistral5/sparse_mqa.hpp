#pragma once

#include "../ops/common.hpp"

// Mistral 5 LayerNorm, NoPE DSA lightning indexer + top-2048 selection, and NoPE Sparse MQA attention.

namespace {

// Standard LayerNorm (mean + variance, weight + bias) for DSA q_input_norm (3072) and k_norm (128).
extern "C" __global__ void __launch_bounds__(256)
tf_m5_layernorm(const uint16_t* x, const uint16_t* weight, const uint16_t* bias, uint16_t* out,
                int rows, int dim, float eps) {
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t* src = x + static_cast<long long>(r) * dim;
    uint16_t* dst = out + static_cast<long long>(r) * dim;
    float sum = 0.f;
    for (int c = threadIdx.x; c < dim; c += 256) sum += bf16_to_float(src[c]);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor(sum, m, 32);
    if (lane == 0) s_sum[wave] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += s_sum[w];
        s_sum[0] = tot / static_cast<float>(dim);
    }
    __syncthreads();
    const float mean = s_sum[0];
    float sq = 0.f;
    for (int c = threadIdx.x; c < dim; c += 256) {
        const float d = bf16_to_float(src[c]) - mean;
        sq += d * d;
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if (lane == 0) s_sq[wave] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += s_sq[w];
        s_sq[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float rinv = s_sq[0];
    for (int c = threadIdx.x; c < dim; c += 256) {
        const float v = (bf16_to_float(src[c]) - mean) * rinv * bf16_to_float(weight[c]) + bf16_to_float(bias[c]);
        dst[c] = float_to_bf16(v);
    }
}

// Write rows of MQA K, V ([rows, head_dim]) and Indexer K ([rows, idx_dim]) into caches at [pos .. pos + rows).
extern "C" __global__ void __launch_bounds__(256)
tf_m5_kv_write(const uint16_t* k_src, const uint16_t* v_src, const uint16_t* ik_src,
               uint16_t* k_cache, uint16_t* v_cache, uint16_t* ik_cache,
               int pos, int rows, int head_dim, int idx_dim) {
    const long long i = gid();
    const long long kv_n = static_cast<long long>(rows) * head_dim;
    if (i < kv_n) {
        const int r = static_cast<int>(i / head_dim);
        const int d = static_cast<int>(i % head_dim);
        const long long dst_i = static_cast<long long>(pos + r) * head_dim + d;
        k_cache[dst_i] = k_src[i];
        v_cache[dst_i] = v_src[i];
    }
    const long long ik_n = static_cast<long long>(rows) * idx_dim;
    if (i < ik_n) {
        const int r = static_cast<int>(i / idx_dim);
        const int d = static_cast<int>(i % idx_dim);
        ik_cache[static_cast<long long>(pos + r) * idx_dim + d] = ik_src[i];
    }
}

// Compute DSA indexer scores for rows [0..rows-1] over keys [0..pos+r]:
// score[r, t] = sum_{h=0..n_heads-1} (iweights[r, h] * weights_scale) * max(0, dot(iq[r, h], ik_cache[t])).
// Grid: ((max_len + 7) / 8, rows, 1), Block: (256, 1, 1) -> 8 waves, 1 key t per wave.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_dsa_scores(const uint16_t* iq, const uint16_t* iweights, const uint16_t* ik_cache,
                 float* scores, int pos, int rows, int n_heads, int idx_dim, int stride, int topk,
                 float weights_scale) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + wave;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int end = pos + r + 1;
    if (end <= topk || t >= end) return;
    const uint16_t* k_row = ik_cache + static_cast<long long>(t) * idx_dim;
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        kv[j] = d < idx_dim ? bf16_to_float(k_row[d]) : 0.f;
    }
    float total = 0.f;
    for (int h = 0; h < n_heads; ++h) {
        const uint16_t* q_row = iq + (static_cast<long long>(r) * n_heads + h) * idx_dim;
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            if (d < idx_dim) dot += bf16_to_float(q_row[d]) * kv[j];
        }
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor(dot, m, 32);
        const float w = bf16_to_float(iweights[static_cast<long long>(r) * n_heads + h]) * weights_scale;
        total += w * (dot > 0.f ? dot : 0.f);
    }
    if (lane == 0) scores[static_cast<long long>(r) * stride + t] = total;
}

__device__ __forceinline__ unsigned m5_order(float v) {
    const unsigned u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Select top-k indices for row r when end = pos + r + 1 > topk using exact 4-pass radix cut; else dense count = end.
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_m5_dsa_select(const float* scores, int* topk_ids, int* topk_count,
                 int pos, int rows, int stride, int topk) {
    __shared__ int hist[256];
    __shared__ int waves[8];
    __shared__ unsigned cut_s;
    __shared__ int need_s;
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, wave = t >> 5;
    if (r >= rows) return;
    const int end = pos + r + 1;
    if (end <= topk) {
        if (t == 0) topk_count[r] = end;
        return;
    }
    const float* sc = scores + static_cast<long long>(r) * stride;
    unsigned prefix = 0u, mask = 0u;
    int need = topk;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        for (int i = t; i < end; i += 256) {
            const unsigned k = m5_order(sc[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (t == 0) {
            int acc = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = hist[b];
                if (acc + c >= need) {
                    cut_s = prefix | (static_cast<unsigned>(b) << shift);
                    need_s = need - acc;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();
        prefix = cut_s;
        need = need_s;
        mask |= 255u << shift;
    }
    // Emit indices with key > prefix, plus first `need` ties with key == prefix (exact lower-index tie-break).
    const int chunk = (end + 255) / 256;
    const int lo = min(end, t * chunk), hi = min(end, lo + chunk);
    int above = 0, equal = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned k = m5_order(sc[i]);
        above += k > prefix;
        equal += k == prefix;
    }
    // Exclusive block scan over `above` and `equal`.
    auto scan = [&](int v, int* total_out) -> int {
        int x = v;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up(x, off, 32);
            if (lane >= off) x += y;
        }
        __syncthreads();
        if (lane == 31) waves[wave] = x;
        __syncthreads();
        if (wave == 0) {
            int w = lane < 8 ? waves[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int y = __shfl_up(w, off, 8);
                if (lane >= off) w += y;
            }
            if (lane < 8) waves[lane] = w;
        }
        __syncthreads();
        *total_out = waves[7];
        return x - v + (wave > 0 ? waves[wave - 1] : 0);
    };
    int above_tot = 0, eq_tot = 0;
    const int pa = scan(above, &above_tot);
    int pe = scan(equal, &eq_tot);
    int out_pos = pa + min(pe, need);
    int* dst = topk_ids + static_cast<long long>(r) * topk;
    for (int i = lo; i < hi; ++i) {
        const unsigned k = m5_order(sc[i]);
        bool take = k > prefix;
        if (k == prefix) take = pe++ < need;
        if (take) dst[out_pos++] = i;
    }
    if (t == 0) topk_count[r] = topk;
}

// NoPE Sparse MQA attention (n_kv_heads=1, head_dim=256, scale=1/sqrt(256)).
// Grid: (n_heads, rows, 1), Block: (256, 1, 1) -> 1 thread per head_dim element d in 0..255!
extern "C" __global__ void __launch_bounds__(256)
tf_m5_sparse_mqa(const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
                 const int* topk_ids, const int* topk_count, uint16_t* out,
                 int pos, int rows, int n_heads, int head_dim, int topk, float scale) {
    __shared__ float wsum[8];
    const int h = blockIdx.x;
    const int r = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31, wave = d >> 5;
    if (h >= n_heads || r >= rows) return;

    const int end = pos + r + 1;
    const bool sparse = end > topk;
    const int n_keys = sparse ? topk_count[r] : end;
    const int* idx_row = sparse ? (topk_ids + static_cast<long long>(r) * topk) : nullptr;
    const float qv = d < head_dim ? bf16_to_float(q[(static_cast<long long>(r) * n_heads + h) * head_dim + d]) : 0.f;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.f;
    float acc = 0.f;
    for (int j = 0; j < n_keys; ++j) {
        const int t = sparse ? idx_row[j] : j;
        const long long off = static_cast<long long>(t) * head_dim + d;
        const float kv = d < head_dim ? bf16_to_float(k_cache[off]) : 0.f;
        float dot = qv * kv;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) dot += __shfl_xor(dot, mask, 32);
        if (lane == 0) wsum[wave] = dot;
        __syncthreads();
        if (d == 0) {
            float tot = 0.f;
            for (int w = 0; w < 8; ++w) tot += wsum[w];
            wsum[0] = tot * scale;
        }
        __syncthreads();
        const float s = wsum[0];
        __syncthreads();
        const float new_m = fmaxf(m_max, s);
        const float alpha = expf(m_max - new_m);
        const float beta = expf(s - new_m);
        const float vv = d < head_dim ? bf16_to_float(v_cache[off]) : 0.f;
        acc = acc * alpha + beta * vv;
        l_sum = l_sum * alpha + beta;
        m_max = new_m;
    }
    if (d < head_dim) {
        out[(static_cast<long long>(r) * n_heads + h) * head_dim + d] =
            float_to_bf16(l_sum > 0.f ? (acc / l_sum) : 0.f);
    }
}

}  // namespace
