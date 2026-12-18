//! Loads Mistral 5 (NemoChonk) safetensors into rank-sharded HIP device slabs.
const std = @import("std");
const core = @import("core");
const hip = @import("hip");
const cfg = @import("../config.zig");
const model = @import("model.zig");

const Allocator = std.mem.Allocator;
const Checkpoint = core.checkpoint.Checkpoint;
const DType = core.checkpoint.DType;
const Mat = model.Mat;

pub const LoadOptions = struct {
    rank: usize = 0,
    world: usize = 1,
    load_mtp: bool = true,
    load_vision: bool = false,
};

/// Tracks exact aligned byte offsets in a dry run, then uploads tensors into one device slab.
const SlabBuilder = struct {
    r: *const hip.Runtime,
    buf: ?hip.DeviceBuffer = null,
    used: usize = 0,

    fn align256(n: usize) usize {
        return std.mem.alignForward(usize, n, 256);
    }

    fn reserve(b: *SlabBuilder, bytes: usize) u64 {
        const at = align256(b.used);
        b.used = at + bytes;
        return if (b.buf) |db| db.base() + at else 0;
    }

    fn alloc(b: *SlabBuilder) !hip.DeviceBuffer {
        const db = try hip.DeviceBuffer.alloc(b.r, align256(b.used));
        b.buf = db;
        b.used = 0;
        return db;
    }

    fn putBytes(b: *SlabBuilder, bytes: []const u8) !u64 {
        const at = align256(b.used);
        b.used = at + bytes.len;
        if (b.buf) |db| {
            try db.upload(at, bytes);
            return db.base() + at;
        }
        return 0;
    }
};

/// Expected device bytes per rank before allocating any GPU memory (for admission).
pub fn estimateWeightBytes(c: *const cfg.Config, world: usize, with_mtp: bool, with_vision: bool) !u64 {
    try checkSharding(c, world);
    const dim = c.dim;
    const lv = c.vocab_size / world;
    const lg = c.gdp.n_qk_heads / world;
    const la = c.n_heads / world;
    const le = c.moe.expert_hidden_dim / world;
    const ld = c.hidden_dim / world;
    var total: u64 = 0;
    // tok_embeddings + output + readout
    total += 2 * lv * dim * 2 + dim * 4 + 4096;
    // GDP blocks
    const gdp_one: u64 = 2 * ((lg * c.gdp.qk_head_dim * dim) +
        (lg * c.gdp.num_householder * c.gdp.qk_head_dim * dim) +
        (lg * c.gdp.num_householder * c.gdp.v_head_dim * dim) +
        (lg * c.gdp.v_head_dim * dim) +
        (lg * dim) +
        (lg * c.gdp.num_householder * dim) +
        (dim * lg * c.gdp.v_head_dim)) + 256 * 1024;
    total += c.n_gdp * gdp_one;
    // Sparse MQA blocks (including replicated indexer)
    const idx_one: u64 = 2 * ((c.dsa.n_heads * c.dsa.head_dim * dim) + (c.dsa.head_dim * dim) + (c.dsa.n_heads * dim)) + 64 * 1024;
    const sp_one: u64 = 2 * (2 * la * c.head_dim * dim + 2 * c.head_dim * dim) + idx_one + 64 * 1024;
    total += c.n_sparse * sp_one;
    // Dense FFN blocks
    total += c.n_dense * (2 * (2 * ld * dim) + 64 * 1024);
    // MoE blocks (MXFP4 experts + shared BF16 + router/latent)
    const exp_w1: u64 = c.moe.num_experts * le * (c.moe.expert_latent_dim / 2 + c.moe.expert_latent_dim / 32);
    const exp_w2: u64 = c.moe.num_experts * c.moe.expert_latent_dim * (le / 2 + le / 32);
    const moe_bf16: u64 = 2 * (c.moe.num_experts * dim + 2 * c.moe.expert_latent_dim * dim + 2 * le * dim) + 128 * 1024;
    total += c.n_moe * (exp_w1 + exp_w2 + moe_bf16);
    if (with_mtp and c.mtp != null) {
        total += 2 * (dim * 2 * dim) + sp_one + exp_w1 + exp_w2 + moe_bf16 + 128 * 1024;
    }
    if (with_vision) if (c.vision) |v| {
        const vlh = v.num_attention_heads / world;
        const vld = vlh * v.headDim();
        const vli = v.intermediate_size / world;
        const v_layer: u64 = 2 * (4 * vld * v.hidden_size + 3 * vli * v.hidden_size) + 64 * 1024;
        const v_proj: u64 = 2 * (v.hidden_size * 640 + v.hidden_size * v.hidden_size * 4 + dim * v.hidden_size + dim * dim) + 64 * 1024;
        total += v.num_hidden_layers * v_layer + v_proj;
    };
    return total;
}

pub fn checkSharding(c: *const cfg.Config, world: usize) !void {
    if (world == 0) return error.InvalidWorldSize;
    if (c.vocab_size % world != 0) return error.BadTensorParallelSplit;
    if (c.n_heads % world != 0) return error.BadTensorParallelSplit;
    if (c.gdp.n_qk_heads % world != 0 or c.gdp.n_v_heads % world != 0) return error.BadTensorParallelSplit;
    if (c.hidden_dim % world != 0 or (c.hidden_dim / world) % 128 != 0) return error.BadTensorParallelSplit;
    if (c.moe.expert_hidden_dim % world != 0 or (c.moe.expert_hidden_dim / world) % 128 != 0) return error.BadTensorParallelSplit;
    if (((c.gdp.n_v_heads / world) * c.gdp.v_head_dim) % 128 != 0) return error.BadTensorParallelSplit;
    if (((c.n_heads / world) * c.head_dim) % 128 != 0) return error.BadTensorParallelSplit;
    if (c.vision) |v| {
        if (v.num_attention_heads % world != 0 or v.intermediate_size % world != 0) return error.BadTensorParallelSplit;
        if (((v.num_attention_heads / world) * v.headDim()) % 128 != 0) return error.BadTensorParallelSplit;
        if ((v.intermediate_size / world) % 128 != 0) return error.BadTensorParallelSplit;
    }
}

pub fn load(gpa: Allocator, r: *const hip.Runtime, ck: *Checkpoint, c: *const cfg.Config, opt: LoadOptions) !model.Model {
    try checkSharding(c, opt.world);
    if (opt.rank >= opt.world) return error.InvalidRank;

    var m: model.Model = .{
        .cfg = c.*,
        .rank = opt.rank,
        .world = opt.world,
        .vocab_start = opt.rank * (c.vocab_size / opt.world),
        .local_vocab = c.vocab_size / opt.world,
        .local_gdp_heads = c.gdp.n_qk_heads / opt.world,
        .local_attn_heads = c.n_heads / opt.world,
        .local_expert_inter = c.moe.expert_hidden_dim / opt.world,
        .local_dense_inter = c.hidden_dim / opt.world,
        .local_vis_heads = if (c.vision) |v| v.num_attention_heads / opt.world else 0,
        .local_vis_inter = if (c.vision) |v| v.intermediate_size / opt.world else 0,
        .n_blocks = c.n_blocks,
    };
    errdefer m.deinit(gpa);

    const has_mtp = opt.load_mtp and c.mtp != null and ck.has("mtp_linear.weight");
    const has_vis = opt.load_vision and c.vision != null and ck.has("vision_encoder.patch_conv.weight");

    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(gpa);

    // Slab 0: All BF16 + FP32 text & MTP weights (exact 2-pass sizing then upload).
    var dense_slab: SlabBuilder = .{ .r = r };
    try walkDense(gpa, ck, &m, has_mtp, &dense_slab, &scratch, false);
    const db_dense = try dense_slab.alloc();
    try m.slabs.append(gpa, db_dense);
    try walkDense(gpa, ck, &m, has_mtp, &dense_slab, &scratch, true);

    // Slab 1: All MXFP4 routed experts (text + optional MTP), packed contiguously per layer.
    var moe_slab: SlabBuilder = .{ .r = r };
    try walkExperts(gpa, ck, &m, has_mtp, &moe_slab, &scratch, false);
    const db_moe = try moe_slab.alloc();
    try m.slabs.append(gpa, db_moe);
    try walkExperts(gpa, ck, &m, has_mtp, &moe_slab, &scratch, true);

    // Slab 2 (optional): Pixtral vision encoder + patch merger + adapter.
    if (has_vis) {
        const v = c.vision.?;
        const vlayers = try gpa.alloc(model.VisionLayerWeights, v.num_hidden_layers);
        m.vision = .{ .layers = vlayers };
        var vis_slab: SlabBuilder = .{ .r = r };
        try walkVision(gpa, ck, &m, &vis_slab, &scratch, false);
        const db_vis = try vis_slab.alloc();
        try m.slabs.append(gpa, db_vis);
        try walkVision(gpa, ck, &m, &vis_slab, &scratch, true);
    }

    ck.release();
    return m;
}

/// Uploads a 1D/2D BF16 tensor as raw BF16 bytes, optionally slicing `[start_elem .. start_elem + count_elem]`.
fn loadVecBf16(
    ck: *Checkpoint,
    sb: *SlabBuilder,
    name: []const u8,
    total_elems: usize,
    start_elem: usize,
    count_elem: usize,
    upload: bool,
) !u64 {
    if (!upload) return sb.reserve(count_elem * 2);
    const t = try ck.get(name);
    if (t.dtype != .bf16 or t.bytes.len != total_elems * 2) return error.UnexpectedTensor;
    return sb.putBytes(t.bytes[start_elem * 2 ..][0 .. count_elem * 2]);
}

/// Uploads a 1D F32 tensor as raw FP32 bytes (used for `router_biases`).
fn loadVecF32(
    ck: *Checkpoint,
    sb: *SlabBuilder,
    name: []const u8,
    total_elems: usize,
    upload: bool,
) !u64 {
    if (!upload) return sb.reserve(total_elems * 4);
    const t = try ck.get(name);
    if (t.dtype != .f32 or t.bytes.len != total_elems * 4) return error.UnexpectedTensor;
    return sb.putBytes(t.bytes);
}

/// Uploads a BF16 matrix `[n, k]` full, row-sharded (axis 0), or col-sharded (axis 1).
const Shard = enum { full, rows, cols };

fn loadMat(
    gpa: Allocator,
    ck: *Checkpoint,
    sb: *SlabBuilder,
    scratch: *std.ArrayList(u8),
    name: []const u8,
    full_n: usize,
    full_k: usize,
    shard: Shard,
    rank: usize,
    world: usize,
    upload: bool,
) !Mat {
    const ln = if (shard == .rows) full_n / world else full_n;
    const lk = if (shard == .cols) full_k / world else full_k;
    if (!upload) return .{ .ptr = sb.reserve(ln * lk * 2), .n = ln, .k = lk };
    const t = try ck.expect(name, .bf16, &.{ full_n, full_k });
    const ptr = switch (shard) {
        .full => try sb.putBytes(t.bytes),
        .rows => blk: {
            const row_bytes = full_k * 2;
            const off = rank * ln * row_bytes;
            break :blk try sb.putBytes(t.bytes[off..][0 .. ln * row_bytes]);
        },
        .cols => blk: {
            scratch.clearRetainingCapacity();
            try scratch.resize(gpa, ln * lk * 2);
            const src_stride = full_k * 2;
            const dst_stride = lk * 2;
            const col_off = rank * dst_stride;
            for (0..ln) |row| {
                @memcpy(
                    scratch.items[row * dst_stride ..][0..dst_stride],
                    t.bytes[row * src_stride + col_off ..][0..dst_stride],
                );
            }
            break :blk try sb.putBytes(scratch.items);
        },
    };
    return .{ .ptr = ptr, .n = ln, .k = lk };
}

fn loadWideRead(
    ck: *Checkpoint,
    sb: *SlabBuilder,
    logit_name: []const u8,
    norm_name: []const u8,
    n_streams: usize,
    dim: usize,
    upload: bool,
) !model.WideRead {
    return .{
        .read_logit = try loadVecBf16(ck, sb, logit_name, n_streams, 0, n_streams, upload),
        .norm_w = try loadVecBf16(ck, sb, norm_name, dim, 0, dim, upload),
    };
}

fn loadWideWrite(
    ck: *Checkpoint,
    sb: *SlabBuilder,
    write_name: []const u8,
    ret_name: []const u8,
    n_streams: usize,
    upload: bool,
) !model.WideWrite {
    return .{
        .write_logit = try loadVecBf16(ck, sb, write_name, n_streams, 0, n_streams, upload),
        .retention_logit = try loadVecBf16(ck, sb, ret_name, n_streams, 0, n_streams, upload),
    };
}

fn loadIndexer(
    gpa: Allocator,
    ck: *Checkpoint,
    sb: *SlabBuilder,
    scratch: *std.ArrayList(u8),
    prefix: []const u8,
    dim: usize,
    dsa: cfg.Dsa,
    upload: bool,
) !model.IndexerWeights {
    var nb: [256]u8 = undefined;
    return .{
        .q_norm_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.indexer.q_input_norm.weight", .{prefix}), dim, 0, dim, upload),
        .q_norm_b = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.indexer.q_input_norm.bias", .{prefix}), dim, 0, dim, upload),
        .k_norm_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.indexer.k_norm.weight", .{prefix}), dsa.head_dim, 0, dsa.head_dim, upload),
        .k_norm_b = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.indexer.k_norm.bias", .{prefix}), dsa.head_dim, 0, dsa.head_dim, upload),
        .wq_b = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.indexer.wq_b.weight", .{prefix}), dsa.n_heads * dsa.head_dim, dim, .full, 0, 1, upload),
        .wk = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.indexer.wk.weight", .{prefix}), dsa.head_dim, dim, .full, 0, 1, upload),
        .weights_proj = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.indexer.weights_proj.weight", .{prefix}), dsa.n_heads, dim, .full, 0, 1, upload),
    };
}

fn loadSparse(
    gpa: Allocator,
    ck: *Checkpoint,
    sb: *SlabBuilder,
    scratch: *std.ArrayList(u8),
    prefix: []const u8,
    c: *const cfg.Config,
    dsa: cfg.Dsa,
    rank: usize,
    world: usize,
    upload: bool,
) !model.SparseWeights {
    var nb: [256]u8 = undefined;
    const q_full = c.n_heads * c.head_dim;
    const kv_dim = c.n_kv_heads * c.head_dim;
    return .{
        .wq = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wq.weight", .{prefix}), q_full, c.dim, .rows, rank, world, upload),
        .wk = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wk.weight", .{prefix}), kv_dim, c.dim, .full, 0, 1, upload),
        .wv = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wv.weight", .{prefix}), kv_dim, c.dim, .full, 0, 1, upload),
        .wo = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wo.weight", .{prefix}), c.dim, q_full, .cols, rank, world, upload),
        .indexer = try loadIndexer(gpa, ck, sb, scratch, prefix, c.dim, dsa, upload),
    };
}

fn loadMoeDense(
    gpa: Allocator,
    ck: *Checkpoint,
    sb: *SlabBuilder,
    scratch: *std.ArrayList(u8),
    prefix: []const u8,
    c: *const cfg.Config,
    wide: bool,
    rank: usize,
    world: usize,
    upload: bool,
) !model.MoeWeights {
    var nb: [256]u8 = undefined;
    var nb2: [256]u8 = undefined;
    var moe: model.MoeWeights = .{};
    if (wide) {
        moe.shortcut_read = try loadWideRead(ck, sb, try std.fmt.bufPrint(&nb, "{s}.shortcut_moe_reader.read_logit", .{prefix}), try std.fmt.bufPrint(&nb2, "{s}.shortcut_moe_pre_norm.weight", .{prefix}), c.wide.num_residuals, c.dim, upload);
        moe.ffn_read = try loadWideRead(ck, sb, try std.fmt.bufPrint(&nb, "{s}.ffn_connection.reader.read_logit", .{prefix}), try std.fmt.bufPrint(&nb2, "{s}.ffn_norm.weight", .{prefix}), c.wide.num_residuals, c.dim, upload);
        moe.ffn_write = try loadWideWrite(ck, sb, try std.fmt.bufPrint(&nb, "{s}.ffn_connection.writer.write_logit", .{prefix}), try std.fmt.bufPrint(&nb2, "{s}.ffn_connection.writer.discount.retention_logit", .{prefix}), c.wide.num_residuals, upload);
    }
    moe.gate = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.gate.weight", .{prefix}), c.moe.num_experts, c.dim, .full, 0, 1, upload);
    moe.router_biases = try loadVecF32(ck, sb, try std.fmt.bufPrint(&nb, "{s}.router_biases", .{prefix}), c.moe.num_experts, upload);
    moe.down_proj = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.routed_expert_down_proj.weight", .{prefix}), c.moe.expert_latent_dim, c.dim, .full, 0, 1, upload);
    moe.expert_norm_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.routed_expert_norm.weight", .{prefix}), c.moe.expert_latent_dim, 0, c.moe.expert_latent_dim, upload);
    moe.up_proj = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.routed_expert_up_proj.weight", .{prefix}), c.dim, c.moe.expert_latent_dim, .full, 0, 1, upload);
    moe.shared_w1 = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.shared_experts.w1.weight", .{prefix}), c.moe.expert_hidden_dim, c.dim, .rows, rank, world, upload);
    moe.shared_w2 = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.shared_experts.w2.weight", .{prefix}), c.dim, c.moe.expert_hidden_dim, .cols, rank, world, upload);
    return moe;
}

fn walkDense(gpa: Allocator, ck: *Checkpoint, m: *model.Model, has_mtp: bool, sb: *SlabBuilder, scratch: *std.ArrayList(u8), upload: bool) !void {
    const c = &m.cfg;
    const rank = m.rank;
    const world = m.world;
    const ns = c.wide.num_residuals;
    const emb = try loadMat(gpa, ck, sb, scratch, "tok_embeddings.weight", c.vocab_size, c.dim, .rows, rank, world, upload);
    m.tok_embeddings = emb.ptr;
    m.readout = try loadWideRead(ck, sb, "wide_residual_readout.read_logit", "norm.weight", ns, c.dim, upload);
    m.output = try loadMat(gpa, ck, sb, scratch, "output.weight", c.vocab_size, c.dim, .rows, rank, world, upload);

    var nb: [256]u8 = undefined;
    var nb2: [256]u8 = undefined;
    var pref: [64]u8 = undefined;

    for (c.blockSlice(), 0..) |desc, bi| {
        var bw: model.BlockWeights = .{ .desc = desc };
        const lp = try std.fmt.bufPrint(&pref, "layers.{d}", .{desc.ckpt_idx});
        if (desc.mixer != .none) {
            bw.attn_read = try loadWideRead(ck, sb, try std.fmt.bufPrint(&nb, "{s}.attention_connection.reader.read_logit", .{lp}), try std.fmt.bufPrint(&nb2, "{s}.attention_norm.weight", .{lp}), ns, c.dim, upload);
            bw.attn_write = try loadWideWrite(ck, sb, try std.fmt.bufPrint(&nb, "{s}.attention_connection.writer.write_logit", .{lp}), try std.fmt.bufPrint(&nb2, "{s}.attention_connection.writer.discount.retention_logit", .{lp}), ns, upload);
        }
        if (desc.mixer == .gdp) {
            const g = c.gdp;
            const lh = m.local_gdp_heads;
            const ql = lh * g.qk_head_dim;
            const kl = lh * g.num_householder * g.qk_head_dim;
            const vl = lh * g.num_householder * g.v_head_dim;
            const ol = lh * g.v_head_dim;
            const ap = try std.fmt.bufPrint(&nb2, "{s}.attention", .{lp});
            bw.gdp = .{
                .wq = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wq.weight", .{ap}), g.qWidth(), c.dim, .rows, rank, world, upload),
                .wk = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wk.weight", .{ap}), g.kWidth(), c.dim, .rows, rank, world, upload),
                .wv = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wv.weight", .{ap}), g.vWidth(), c.dim, .rows, rank, world, upload),
                .wo_gate = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wo_gate.weight", .{ap}), g.outWidth(), c.dim, .rows, rank, world, upload),
                .w_decay = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.w_decay.weight", .{ap}), g.n_v_heads, c.dim, .rows, rank, world, upload),
                .w_beta = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.w_beta.weight", .{ap}), g.n_v_heads * g.num_householder, c.dim, .rows, rank, world, upload),
                .wo = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.wo.weight", .{ap}), c.dim, g.outWidth(), .cols, rank, world, upload),
                .q_conv_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.q_conv1d.weight", .{ap}), g.qWidth() * g.conv_kernel_size, rank * ql * g.conv_kernel_size, ql * g.conv_kernel_size, upload),
                .k_conv_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.k_conv1d.weight", .{ap}), g.kWidth() * g.conv_kernel_size, rank * kl * g.conv_kernel_size, kl * g.conv_kernel_size, upload),
                .v_conv_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.v_conv1d.weight", .{ap}), g.vWidth() * g.conv_kernel_size, rank * vl * g.conv_kernel_size, vl * g.conv_kernel_size, upload),
                .a_log = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.decay.A_log", .{ap}), g.n_v_heads, rank * lh, lh, upload),
                .dt_bias = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.decay.dt_bias", .{ap}), g.n_v_heads, rank * lh, lh, upload),
                .o_norm_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "{s}.o_norm.weight", .{ap}), g.outWidth(), rank * ol, ol, upload),
            };
        } else if (desc.mixer == .sparse_mqa) {
            const ap = try std.fmt.bufPrint(&nb2, "{s}.attention", .{lp});
            bw.sparse = try loadSparse(gpa, ck, sb, scratch, ap, c, c.dsa, rank, world, upload);
        }
        if (desc.ffn == .dense) {
            bw.dense = .{
                .ffn_read = try loadWideRead(ck, sb, try std.fmt.bufPrint(&nb, "{s}.ffn_connection.reader.read_logit", .{lp}), try std.fmt.bufPrint(&nb2, "{s}.ffn_norm.weight", .{lp}), ns, c.dim, upload),
                .ffn_write = try loadWideWrite(ck, sb, try std.fmt.bufPrint(&nb, "{s}.ffn_connection.writer.write_logit", .{lp}), try std.fmt.bufPrint(&nb2, "{s}.ffn_connection.writer.discount.retention_logit", .{lp}), ns, upload),
                .w1 = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.ffn.ffn.w1.weight", .{lp}), c.hidden_dim, c.dim, .rows, rank, world, upload),
                .w2 = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "{s}.ffn.ffn.w2.weight", .{lp}), c.dim, c.hidden_dim, .cols, rank, world, upload),
            };
        } else if (desc.ffn == .shortcut_moe) {
            bw.moe = try loadMoeDense(gpa, ck, sb, scratch, lp, c, true, rank, world, upload);
        }
        m.blocks[bi] = bw;
    }

    if (has_mtp) {
        const mc = c.mtp.?;
        m.mtp = .{
            .norm_e_w = try loadVecBf16(ck, sb, "mtp_norm_e.weight", c.dim, 0, c.dim, upload),
            .norm_h_w = try loadVecBf16(ck, sb, "mtp_norm_h.weight", c.dim, 0, c.dim, upload),
            .linear = try loadMat(gpa, ck, sb, scratch, "mtp_linear.weight", c.dim, 2 * c.dim, .full, 0, 1, upload),
            .attn_norm_w = try loadVecBf16(ck, sb, "mtp_layers.0.attention_norm.weight", c.dim, 0, c.dim, upload),
            .sparse = try loadSparse(gpa, ck, sb, scratch, "mtp_layers.0.attention", c, mc.dsa, rank, world, upload),
            .shortcut_norm_w = try loadVecBf16(ck, sb, "mtp_layers.0.shortcut_moe_pre_norm.weight", c.dim, 0, c.dim, upload),
            .ffn_norm_w = try loadVecBf16(ck, sb, "mtp_layers.0.ffn_norm.weight", c.dim, 0, c.dim, upload),
            .moe = try loadMoeDense(gpa, ck, sb, scratch, "mtp_layers.0", c, false, rank, world, upload),
            .out_norm_w = try loadVecBf16(ck, sb, "mtp_norm.weight", c.dim, 0, c.dim, upload),
        };
    }
}

/// Packs all `num_experts` MXFP4 weights & scales of one MoE layer into 4 contiguous device arrays.
fn loadExpertStack(
    gpa: Allocator,
    ck: *Checkpoint,
    sb: *SlabBuilder,
    scratch: *std.ArrayList(u8),
    prefix: []const u8,
    c: *const cfg.Config,
    rank: usize,
    world: usize,
    moe: *model.MoeWeights,
    upload: bool,
) !void {
    const n_exp = c.moe.num_experts;
    const inter_full = c.moe.expert_hidden_dim;
    const inter_loc = inter_full / world;
    const lat = c.moe.expert_latent_dim;

    const w1_row_bytes = lat / 2;
    const s1_row_bytes = lat / 32;
    const w1_exp_bytes = inter_loc * w1_row_bytes;
    const s1_exp_bytes = inter_loc * s1_row_bytes;

    const w2_full_row = inter_full / 2;
    const w2_loc_row = inter_loc / 2;
    const s2_full_row = inter_full / 32;
    const s2_loc_row = inter_loc / 32;
    const w2_exp_bytes = lat * w2_loc_row;
    const s2_exp_bytes = lat * s2_loc_row;

    if (!upload) {
        moe.w1_codes = sb.reserve(n_exp * w1_exp_bytes);
        moe.w1_scales = sb.reserve(n_exp * s1_exp_bytes);
        moe.w2_codes = sb.reserve(n_exp * w2_exp_bytes);
        moe.w2_scales = sb.reserve(n_exp * s2_exp_bytes);
        return;
    }

    var nb: [256]u8 = undefined;
    // 1. w1 codes: row-sharded along inter_full.
    scratch.clearRetainingCapacity();
    try scratch.resize(gpa, n_exp * w1_exp_bytes);
    for (0..n_exp) |e| {
        const t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1.weight", .{ prefix, e }), .u8, &.{ inter_full, w1_row_bytes });
        @memcpy(scratch.items[e * w1_exp_bytes ..][0..w1_exp_bytes], t.bytes[rank * w1_exp_bytes ..][0..w1_exp_bytes]);
    }
    moe.w1_codes = try sb.putBytes(scratch.items);

    // 2. w1 scales: row-sharded along inter_full.
    scratch.clearRetainingCapacity();
    try scratch.resize(gpa, n_exp * s1_exp_bytes);
    for (0..n_exp) |e| {
        const t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1.weight_scale", .{ prefix, e }), .u8, &.{ inter_full, s1_row_bytes });
        @memcpy(scratch.items[e * s1_exp_bytes ..][0..s1_exp_bytes], t.bytes[rank * s1_exp_bytes ..][0..s1_exp_bytes]);
    }
    moe.w1_scales = try sb.putBytes(scratch.items);

    // 3. w2 codes: col-sharded along inter_full/2.
    scratch.clearRetainingCapacity();
    try scratch.resize(gpa, n_exp * w2_exp_bytes);
    for (0..n_exp) |e| {
        const t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2.weight", .{ prefix, e }), .u8, &.{ lat, w2_full_row });
        const dst_e = scratch.items[e * w2_exp_bytes ..][0..w2_exp_bytes];
        for (0..lat) |row| {
            @memcpy(dst_e[row * w2_loc_row ..][0..w2_loc_row], t.bytes[row * w2_full_row + rank * w2_loc_row ..][0..w2_loc_row]);
        }
    }
    moe.w2_codes = try sb.putBytes(scratch.items);

    // 4. w2 scales: col-sharded along inter_full/32.
    scratch.clearRetainingCapacity();
    try scratch.resize(gpa, n_exp * s2_exp_bytes);
    for (0..n_exp) |e| {
        const t = try ck.expect(try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2.weight_scale", .{ prefix, e }), .u8, &.{ lat, s2_full_row });
        const dst_e = scratch.items[e * s2_exp_bytes ..][0..s2_exp_bytes];
        for (0..lat) |row| {
            @memcpy(dst_e[row * s2_loc_row ..][0..s2_loc_row], t.bytes[row * s2_full_row + rank * s2_loc_row ..][0..s2_loc_row]);
        }
    }
    moe.w2_scales = try sb.putBytes(scratch.items);
}

fn walkExperts(gpa: Allocator, ck: *Checkpoint, m: *model.Model, has_mtp: bool, sb: *SlabBuilder, scratch: *std.ArrayList(u8), upload: bool) !void {
    var pref: [64]u8 = undefined;
    for (m.blocks[0..m.n_blocks]) |*bw| {
        if (bw.moe) |*moe| {
            const lp = try std.fmt.bufPrint(&pref, "layers.{d}", .{bw.desc.ckpt_idx});
            try loadExpertStack(gpa, ck, sb, scratch, lp, &m.cfg, m.rank, m.world, moe, upload);
        }
    }
    if (has_mtp) if (m.mtp) |*mtp| {
        try loadExpertStack(gpa, ck, sb, scratch, "mtp_layers.0", &m.cfg, m.rank, m.world, &mtp.moe, upload);
    };
}

fn walkVision(gpa: Allocator, ck: *Checkpoint, m: *model.Model, sb: *SlabBuilder, scratch: *std.ArrayList(u8), upload: bool) !void {
    const v = m.cfg.vision orelse return;
    const vw = &(m.vision orelse return);
    const rank = m.rank;
    const world = m.world;
    const raw_k = v.num_channels * v.patch_size * v.patch_size; // 588
    const pad_k: usize = 640; // 5 * 128 for denseGemm

    if (!upload) {
        vw.patch_conv = .{ .ptr = sb.reserve(v.hidden_size * pad_k * 2), .n = v.hidden_size, .k = pad_k };
    } else {
        const t = try ck.expect("vision_encoder.patch_conv.weight", .bf16, &.{ v.hidden_size, v.num_channels, v.patch_size, v.patch_size });
        scratch.clearRetainingCapacity();
        try scratch.resize(gpa, v.hidden_size * pad_k * 2);
        @memset(scratch.items, 0);
        for (0..v.hidden_size) |row| {
            @memcpy(scratch.items[row * pad_k * 2 ..][0 .. raw_k * 2], t.bytes[row * raw_k * 2 ..][0 .. raw_k * 2]);
        }
        vw.patch_conv = .{ .ptr = try sb.putBytes(scratch.items), .n = v.hidden_size, .k = pad_k };
    }

    vw.ln_pre_w = try loadVecBf16(ck, sb, "vision_encoder.ln_pre.weight", v.hidden_size, 0, v.hidden_size, upload);

    var nb: [256]u8 = undefined;
    for (vw.layers, 0..) |*ly, i| {
        ly.* = .{
            .attn_norm_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.attention_norm.weight", .{i}), v.hidden_size, 0, v.hidden_size, upload),
            .ffn_norm_w = try loadVecBf16(ck, sb, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.ffn_norm.weight", .{i}), v.hidden_size, 0, v.hidden_size, upload),
            .wq = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.attention.wq.weight", .{i}), v.hidden_size, v.hidden_size, .rows, rank, world, upload),
            .wk = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.attention.wk.weight", .{i}), v.hidden_size, v.hidden_size, .rows, rank, world, upload),
            .wv = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.attention.wv.weight", .{i}), v.hidden_size, v.hidden_size, .rows, rank, world, upload),
            .wo = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.attention.wo.weight", .{i}), v.hidden_size, v.hidden_size, .cols, rank, world, upload),
            .w1 = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.feed_forward.w1.weight", .{i}), v.intermediate_size, v.hidden_size, .rows, rank, world, upload),
            .w3 = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.feed_forward.w3.weight", .{i}), v.intermediate_size, v.hidden_size, .rows, rank, world, upload),
            .w2 = try loadMat(gpa, ck, sb, scratch, try std.fmt.bufPrint(&nb, "vision_encoder.transformer.layers.{d}.feed_forward.w2.weight", .{i}), v.hidden_size, v.intermediate_size, .cols, rank, world, upload),
        };
    }

    vw.pre_proj_norm_w = try loadVecBf16(ck, sb, "pre_mm_projector_norm.weight", v.hidden_size, 0, v.hidden_size, upload);
    const merge_in = v.hidden_size * v.spatial_merge_size * v.spatial_merge_size;
    vw.patch_merger = try loadMat(gpa, ck, sb, scratch, "patch_merger.merging_layer.weight", v.hidden_size, merge_in, .full, 0, 1, upload);
    vw.adapter_w_in = try loadMat(gpa, ck, sb, scratch, "vision_language_adapter.w_in.weight", m.cfg.dim, v.hidden_size, .full, 0, 1, upload);
    vw.adapter_w_out = try loadMat(gpa, ck, sb, scratch, "vision_language_adapter.w_out.weight", m.cfg.dim, m.cfg.dim, .full, 0, 1, upload);
}
