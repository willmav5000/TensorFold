//! GPU weight descriptors for Mistral 5 (NemoChonk) on HIP (BF16 dense + MXFP4 routed experts).
const std = @import("std");
const hip = @import("hip");
const cfg = @import("../config.zig");

/// Row-major BF16 weight matrix `[n, k]` on device (16-byte aligned, `k % 128 == 0` for denseGemm).
pub const Mat = struct {
    ptr: u64 = 0,
    n: usize = 0,
    k: usize = 0,

    pub fn bytes(m: Mat) usize {
        return m.n * m.k * 2;
    }
};

/// Wide residual reader logits (FP32 `[n_streams]`) + RMSNorm weight (FP32 `[dim]`).
pub const WideRead = struct {
    read_logit: u64 = 0,
    norm_w: u64 = 0,
};

/// Wide residual writer logits (FP32 `[n_streams]`) + retention logits (FP32 `[n_streams]`).
pub const WideWrite = struct {
    write_logit: u64 = 0,
    retention_logit: u64 = 0,
};

/// Gated Delta Product (3-Householder) weights for one rank (`local_heads = n_heads / world`).
pub const GdpWeights = struct {
    wq: Mat = .{},
    wk: Mat = .{},
    wv: Mat = .{},
    wo_gate: Mat = .{},
    w_decay: Mat = .{},
    w_beta: Mat = .{},
    wo: Mat = .{},
    q_conv_w: u64 = 0, // FP32 [q_local, 4]
    k_conv_w: u64 = 0, // FP32 [k_local, 4]
    v_conv_w: u64 = 0, // FP32 [v_local, 4]
    a_log: u64 = 0, // FP32 [local_heads]
    dt_bias: u64 = 0, // FP32 [local_heads]
    o_norm_w: u64 = 0, // FP32 [out_local]
};

/// DeepSeek Sparse Attention (DSA) indexer weights (replicated across ranks).
pub const IndexerWeights = struct {
    q_norm_w: u64 = 0, // FP32 [dim]
    q_norm_b: u64 = 0, // FP32 [dim]
    k_norm_w: u64 = 0, // FP32 [idx_dim]
    k_norm_b: u64 = 0, // FP32 [idx_dim]
    wq_b: Mat = .{}, // BF16 [idx_heads * idx_dim, dim]
    wk: Mat = .{}, // BF16 [idx_dim, dim]
    weights_proj: Mat = .{}, // BF16 [idx_heads, dim]
};

/// Sparse MQA weights for one rank (`local_heads = n_heads / world`; K/V single head replicated).
pub const SparseWeights = struct {
    wq: Mat = .{}, // BF16 [local_heads * head_dim, dim]
    wk: Mat = .{}, // BF16 [head_dim, dim]
    wv: Mat = .{}, // BF16 [head_dim, dim]
    wo: Mat = .{}, // BF16 [dim, local_heads * head_dim]
    indexer: IndexerWeights = .{},
};

/// Shortcut Latent MoE weights: MXFP4 routed experts (TP-sharded on intermediate) + shared BF16 FFN.
pub const MoeWeights = struct {
    shortcut_read: WideRead = .{},
    ffn_read: WideRead = .{},
    ffn_write: WideWrite = .{},
    gate: Mat = .{}, // BF16 [num_experts, dim]
    router_biases: u64 = 0, // FP32 [num_experts]
    down_proj: Mat = .{}, // BF16 [latent_dim, dim]
    expert_norm_w: u64 = 0, // FP32 [latent_dim]
    up_proj: Mat = .{}, // BF16 [dim, latent_dim]
    /// Stacked across all `num_experts`: w1 `[E, inter_local, latent/2]`, s1 `[E, inter_local, latent/32]`.
    w1_codes: u64 = 0,
    w1_scales: u64 = 0,
    /// Stacked across all `num_experts`: w2 `[E, latent, inter_local/2]`, s2 `[E, latent, inter_local/32]`.
    w2_codes: u64 = 0,
    w2_scales: u64 = 0,
    shared_w1: Mat = .{}, // BF16 [inter_local, dim]
    shared_w2: Mat = .{}, // BF16 [dim, inter_local]
};

/// Standalone dense FFN block (`layers.{1,3,69,71}`).
pub const DenseWeights = struct {
    ffn_read: WideRead = .{},
    ffn_write: WideWrite = .{},
    w1: Mat = .{}, // BF16 [hidden_local, dim]
    w2: Mat = .{}, // BF16 [dim, hidden_local]
};

/// One checkpoint block (up to 44 per model).
pub const BlockWeights = struct {
    desc: cfg.Block,
    attn_read: WideRead = .{},
    attn_write: WideWrite = .{},
    gdp: ?GdpWeights = null,
    sparse: ?SparseWeights = null,
    moe: ?MoeWeights = null,
    dense: ?DenseWeights = null,
};

/// Single-layer Sparse MQA + Shortcut Latent MoE MTP speculative head.
pub const MtpWeights = struct {
    norm_e_w: u64 = 0, // FP32 [dim]
    norm_h_w: u64 = 0, // FP32 [dim]
    linear: Mat = .{}, // BF16 [dim, 2 * dim] (replicated)
    attn_norm_w: u64 = 0, // FP32 [dim]
    sparse: SparseWeights = .{},
    shortcut_norm_w: u64 = 0, // FP32 [dim]
    ffn_norm_w: u64 = 0, // FP32 [dim]
    moe: MoeWeights = .{},
    out_norm_w: u64 = 0, // FP32 [dim]
};

/// One Pixtral vision transformer block (TP-sharded on heads and intermediate).
pub const VisionLayerWeights = struct {
    attn_norm_w: u64 = 0, // FP32 [v_dim]
    ffn_norm_w: u64 = 0, // FP32 [v_dim]
    wq: Mat = .{}, // BF16 [v_local_dim, v_dim]
    wk: Mat = .{}, // BF16 [v_local_dim, v_dim]
    wv: Mat = .{}, // BF16 [v_local_dim, v_dim]
    wo: Mat = .{}, // BF16 [v_dim, v_local_dim]
    w1: Mat = .{}, // BF16 [v_inter_local, v_dim]
    w3: Mat = .{}, // BF16 [v_inter_local, v_dim]
    w2: Mat = .{}, // BF16 [v_dim, v_inter_local]
};

/// Pixtral vision encoder + patch merger + vision-language adapter.
pub const VisionWeights = struct {
    /// Zero-padded from `k=588` to `k=640` (`5 * 128`) so `denseGemm` runs directly.
    patch_conv: Mat = .{}, // BF16 [v_dim, 640]
    ln_pre_w: u64 = 0, // FP32 [v_dim]
    layers: []VisionLayerWeights = &.{},
    pre_proj_norm_w: u64 = 0, // FP32 [v_dim]
    patch_merger: Mat = .{}, // BF16 [v_dim, v_dim * 4]
    adapter_w_in: Mat = .{}, // BF16 [dim, v_dim]
    adapter_w_out: Mat = .{}, // BF16 [dim, dim]
};

/// Full rank-sharded Mistral 5 model weights backed by contiguous device slabs.
pub const Model = struct {
    cfg: cfg.Config,
    rank: usize,
    world: usize,
    vocab_start: usize,
    local_vocab: usize,
    local_gdp_heads: usize,
    local_attn_heads: usize,
    local_expert_inter: usize,
    local_dense_inter: usize,
    local_vis_heads: usize,
    local_vis_inter: usize,

    tok_embeddings: u64 = 0, // BF16 [local_vocab, dim]
    readout: WideRead = .{},
    output: Mat = .{}, // BF16 [local_vocab, dim]
    blocks: [cfg.max_blocks]BlockWeights = undefined,
    n_blocks: usize = 0,
    mtp: ?MtpWeights = null,
    vision: ?VisionWeights = null,

    tp: ?hip.collective.Comm = null,
    slabs: std.ArrayList(hip.DeviceBuffer) = .empty,

    pub fn blockSlice(m: *const Model) []const BlockWeights {
        return m.blocks[0..m.n_blocks];
    }

    pub fn deinit(m: *Model, gpa: std.mem.Allocator) void {
        for (m.slabs.items) |*s| s.free();
        m.slabs.deinit(gpa);
        if (m.vision) |v| gpa.free(v.layers);
        m.* = undefined;
    }

    pub fn deviceBytes(m: *const Model) u64 {
        var total: u64 = 0;
        for (m.slabs.items) |s| total += s.len;
        return total;
    }
};
