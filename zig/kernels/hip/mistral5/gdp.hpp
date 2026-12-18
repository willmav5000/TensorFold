#pragma once

#include "../ops/common.hpp"

// Mistral 5 Gated DeltaProduct (GDP, num_householder=3) conv1d, decay/beta, recurrence, and gated RMSNorm.

namespace {

// Causal depthwise Conv1D (kernel=4) + SiLU over [rows, channels] BF16 -> FP32; updates state [channels, k-1] FP32.
// Optional snaps [rows, channels, k-1] stores state after each row for speculative window rollback.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_conv1d_silu(const uint16_t* x, const uint16_t* weight, float* state, float* out, float* snaps,
                  int rows, int channels, int kernel) {
    const int c = static_cast<int>(gid());
    if (c >= channels) return;
    const int hist = kernel - 1;  // 3 for kernel=4
    float h0 = state[static_cast<long long>(c) * hist + 0];
    float h1 = hist > 1 ? state[static_cast<long long>(c) * hist + 1] : 0.f;
    float h2 = hist > 2 ? state[static_cast<long long>(c) * hist + 2] : 0.f;
    const float w0 = bf16_to_float(weight[static_cast<long long>(c) * kernel + 0]);
    const float w1 = bf16_to_float(weight[static_cast<long long>(c) * kernel + 1]);
    const float w2 = bf16_to_float(weight[static_cast<long long>(c) * kernel + 2]);
    const float w3 = bf16_to_float(weight[static_cast<long long>(c) * kernel + 3]);
    for (int r = 0; r < rows; ++r) {
        const float cur = bf16_to_float(x[static_cast<long long>(r) * channels + c]);
        const float sum = h0 * w0 + h1 * w1 + h2 * w2 + cur * w3;
        out[static_cast<long long>(r) * channels + c] = silu(sum);
        h0 = h1;
        h1 = h2;
        h2 = cur;
        if (snaps != nullptr) {
            float* sp = snaps + (static_cast<long long>(r) * channels + c) * hist;
            sp[0] = h0;
            if (hist > 1) sp[1] = h1;
            if (hist > 2) sp[2] = h2;
        }
    }
    state[static_cast<long long>(c) * hist + 0] = h0;
    if (hist > 1) state[static_cast<long long>(c) * hist + 1] = h1;
    if (hist > 2) state[static_cast<long long>(c) * hist + 2] = h2;
}

// Compute GDP log-decay g = -exp(A_log) * softplus(decay + dt_bias) and beta = sigmoid(beta_in) in FP32.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_gdp_decay_beta(const uint16_t* decay_in, const uint16_t* a_log, const uint16_t* dt_bias,
                     const uint16_t* beta_in, float* g_out, float* beta_out,
                     int rows, int heads, int nh) {
    const long long i = gid();
    const long long n_g = static_cast<long long>(rows) * heads;
    if (i < n_g) {
        const int h = static_cast<int>(i % heads);
        const float x = bf16_to_float(decay_in[i]) + bf16_to_float(dt_bias[h]);
        const float sp = x <= 20.f ? logf(1.f + expf(x)) : x;
        g_out[i] = -expf(bf16_to_float(a_log[h])) * sp;
    }
    const long long n_b = n_g * nh;
    for (long long j = i; j < n_b; j += static_cast<long long>(gridDim.x) * blockDim.x) {
        beta_out[j] = sigmoid(bf16_to_float(beta_in[j]));
    }
}

// Exact 3-Householder Gated DeltaProduct recurrence for dk=128, dv=64.
// Grid: (heads, 1, 1), Block: (64, 4, 1) -> tx=v_idx (0..63), ty=k_chunk (0..3, 32 elems each).
// Layouts: q[rows, heads, 128], k[rows, heads, nh, 128], v[rows, heads, nh, 64],
// g[rows, heads], beta[rows, heads, nh], state[heads, 128, 64] FP32, out[rows, heads, 64] FP32.
extern "C" __global__ void __launch_bounds__(256)
tf_m5_gdp_recur(const float* q, const float* k, const float* v, const float* g, const float* beta,
                float* state, float* out, float* snaps, int rows, int heads, int dk, int dv, int nh) {
    const int h = blockIdx.x;
    if (h >= heads) return;
    const int tx = threadIdx.x;  // 0..63 (v col)
    const int ty = threadIdx.y;  // 0..3  (k block of 32)
    const int tid = ty * 64 + tx;
    __shared__ float k_s[128];
    __shared__ float q_s[128];
    __shared__ float v_s[64];
    __shared__ float red[4][64];
    __shared__ float norm_buf[8];

    const int k_per = dk / 4;  // 32 when dk=128
    float s[32];
    const long long head_state_off = static_cast<long long>(h) * dk * dv;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const int ki = ty * 32 + j;
        s[j] = (ki < dk && tx < dv) ? state[head_state_off + ki * dv + tx] : 0.f;
    }

    const float q_scale = rsqrtf(static_cast<float>(dk));
    for (int r = 0; r < rows; ++r) {
        const float dec = expf(g[static_cast<long long>(r) * heads + h]);
        for (int hh = 0; hh < nh; ++hh) {
            // Load k[r, h, hh, 0..dk-1] and L2-normalize (eps=1e-6).
            if (tid < dk) {
                k_s[tid] = k[((static_cast<long long>(r) * heads + h) * nh + hh) * dk + tid];
            }
            if (tid < dv) {
                v_s[tid] = v[((static_cast<long long>(r) * heads + h) * nh + hh) * dv + tid];
            }
            __syncthreads();
            float k2 = tid < dk ? k_s[tid] * k_s[tid] : 0.f;
            const int lane = tid & 31, wave = tid >> 5;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) k2 += __shfl_xor(k2, m, 32);
            if (lane == 0) norm_buf[wave] = k2;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                for (int w = 0; w < 8; ++w) tot += norm_buf[w];
                norm_buf[0] = rsqrtf(tot + 1e-6f);
            }
            __syncthreads();
            const float k_inv = norm_buf[0];
            if (tid < dk) k_s[tid] *= k_inv;
            __syncthreads();

            // Apply decay on first Householder step only, then dot(S[:, tx], k_norm).
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (hh == 0) s[j] *= dec;
                dot += s[j] * k_s[ty * 32 + j];
            }
            red[ty][tx] = dot;
            __syncthreads();
            const float kv_dot = red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
            const float b_val = beta[(static_cast<long long>(r) * heads + h) * nh + hh];
            const float delta = b_val * (v_s[tx] - kv_dot);
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                s[j] += k_s[ty * 32 + j] * delta;
            }
            __syncthreads();
        }

        // Readout after all nh Householder updates: y = S^T @ (l2norm(q) * rsqrt(dk)).
        if (tid < dk) {
            q_s[tid] = q[(static_cast<long long>(r) * heads + h) * dk + tid];
        }
        __syncthreads();
        float q2 = tid < dk ? q_s[tid] * q_s[tid] : 0.f;
        const int lane = tid & 31, wave = tid >> 5;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) q2 += __shfl_xor(q2, m, 32);
        if (lane == 0) norm_buf[wave] = q2;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.f;
            for (int w = 0; w < 8; ++w) tot += norm_buf[w];
            norm_buf[0] = rsqrtf(tot + 1e-6f) * q_scale;
        }
        __syncthreads();
        const float q_inv = norm_buf[0];
        if (tid < dk) q_s[tid] *= q_inv;
        __syncthreads();

        float ypart = 0.f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            ypart += s[j] * q_s[ty * 32 + j];
        }
        red[ty][tx] = ypart;
        __syncthreads();
        if (ty == 0 && tx < dv) {
            out[(static_cast<long long>(r) * heads + h) * dv + tx] =
                red[0][tx] + red[1][tx] + red[2][tx] + red[3][tx];
        }
        if (snaps != nullptr && tx < dv) {
            const long long snap_off = (static_cast<long long>(r) * heads + h) * dk * dv;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const int ki = ty * 32 + j;
                if (ki < dk) snaps[snap_off + ki * dv + tx] = s[j];
            }
        }
        __syncthreads();
    }

    if (tx < dv) {
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const int ki = ty * 32 + j;
            if (ki < dk) state[head_state_off + ki * dv + tx] = s[j];
        }
    }
    (void)k_per;
}

// Gated RMSNorm with norm_before_gate=False (Mamba2 output gate): RMSNorm(y * silu(gate)) * weight, group_size=dv (64).
// Grid: (rows * heads, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void __launch_bounds__(64)
tf_m5_gated_rms_norm(const float* y, const uint16_t* gate, const uint16_t* weight, uint16_t* out,
                     int rows, int heads, int dv, float eps) {
    const int rh = blockIdx.x;
    if (rh >= rows * heads) return;
    const int h = rh % heads;
    const int d = threadIdx.x;
    __shared__ float wave_sum[2];
    const long long idx = static_cast<long long>(rh) * dv + d;
    const float z = d < dv ? y[idx] * silu(bf16_to_float(gate[idx])) : 0.f;
    float s = z * z;
    const int lane = d & 31, wave = d >> 5;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) s += __shfl_xor(s, m, 32);
    if (lane == 0) wave_sum[wave] = s;
    __syncthreads();
    const float tot = wave_sum[0] + wave_sum[1];
    const float rinv = rsqrtf(tot / static_cast<float>(dv) + eps);
    if (d < dv) {
        out[idx] = float_to_bf16(z * rinv * bf16_to_float(weight[h * dv + d]));
    }
}

}  // namespace
