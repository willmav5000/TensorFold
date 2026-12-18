//! Mistral 5 (NemoChonk) params.json configuration, 44-block hybrid layout, and admission geometry.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_layers = 128;
pub const max_blocks = 96;

pub const MixerKind = enum { none, gdp, sparse_mqa };
pub const FfnKind = enum { none, dense, shortcut_moe };

/// One checkpoint layer entry in `layers.{ckpt_idx}.*` (40 mixer blocks + 4 standalone dense FFN blocks = 44).
pub const Block = struct {
    /// Sublayer index in `layers.{ckpt_idx}.*` (0..71).
    ckpt_idx: u32,
    mixer: MixerKind,
    ffn: FfnKind,
    /// Dense slot index within its category (0..31 for GDP, 0..7 for Sparse MQA, 0..27 for MoE, 0..3 for Dense).
    mixer_slot: u32 = 0,
    ffn_slot: u32 = 0,
    has_indexer: bool = false,
};

pub const Dsa = struct {
    topk: usize = 2048,
    n_heads: usize = 4,
    head_dim: usize = 128,
    norm_eps: f32 = 1e-6,
    fp8_indexer: bool = true,
    fp8_kv_cache: bool = true,
};

pub const Moe = struct {
    num_experts: usize = 512,
    topk: usize = 10,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: usize = 4096,
    expert_latent_dim: usize = 768,
    num_shared_experts: usize = 1,
    shortcut_moe_pos1: bool = true,
    mxfp4_routed: bool = true,
    bias_on_logits: bool = false,
};

pub const Gdp = struct {
    n_qk_heads: usize = 24,
    n_v_heads: usize = 24,
    qk_head_dim: usize = 128,
    v_head_dim: usize = 64,
    conv_kernel_size: usize = 4,
    num_householder: usize = 3,

    pub fn qWidth(g: Gdp) usize {
        return g.n_qk_heads * g.qk_head_dim;
    }

    pub fn kWidth(g: Gdp) usize {
        return g.n_qk_heads * g.num_householder * g.qk_head_dim;
    }

    pub fn vWidth(g: Gdp) usize {
        return g.n_v_heads * g.num_householder * g.v_head_dim;
    }

    pub fn outWidth(g: Gdp) usize {
        return g.n_v_heads * g.v_head_dim;
    }
};

pub const WideResidual = struct {
    num_residuals: usize = 3,
    max_forget: f32 = 0.1,
};

pub const Mtp = struct {
    n_layers: usize = 1,
    depth: usize = 3,
    is_moe: bool = true,
    shortcut_moe: bool = true,
    dsa: Dsa = .{},
};

pub const Vision = struct {
    image_token_id: u32 = 10,
    image_break_token_id: u32 = 12,
    image_end_token_id: u32 = 13,
    hidden_size: usize = 2048,
    intermediate_size: usize = 6144,
    num_hidden_layers: usize = 30,
    num_attention_heads: usize = 16,
    spatial_merge_size: usize = 2,
    num_channels: usize = 3,
    image_size: usize = 1540,
    max_image_size: usize = 1540,
    patch_size: usize = 14,
    rope_theta: f32 = 10000.0,
    pre_norm: bool = true,
    gelu_tanh: bool = true,

    pub fn headDim(v: Vision) usize {
        return v.hidden_size / v.num_attention_heads;
    }
};

pub const Config = struct {
    dim: usize,
    n_layers: usize,
    head_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    norm_eps: f32,
    vocab_size: usize,
    max_position_embeddings: usize,
    clamp_scale: f32,
    unemb_logits_in_fp32: bool,
    dsa: Dsa,
    moe: Moe,
    gdp: Gdp,
    wide: WideResidual,
    mtp: ?Mtp = null,
    vision: ?Vision = null,
    blocks: [max_blocks]Block = undefined,
    n_blocks: usize = 0,
    n_gdp: usize = 0,
    n_sparse: usize = 0,
    n_moe: usize = 0,
    n_dense: usize = 0,

    pub fn blockSlice(c: *const Config) []const Block {
        return c.blocks[0..c.n_blocks];
    }

    pub fn read(gpa: Allocator, io: std.Io, dir: []const u8) !Config {
        const path = try std.fs.path.join(gpa, &.{ dir, "params.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(16 << 20));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }

    pub fn parse(gpa: Allocator, bytes: []const u8) !Config {
        var doc = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer doc.deinit();
        if (doc.value != .object) return error.BadMistral5Config;
        const root = doc.value.object;
        const pat_v = root.get("hybrid_layer_pattern") orelse return error.NotMistral5;
        if (pat_v != .string or pat_v.string.len == 0 or pat_v.string.len > max_layers) return error.BadMistral5Config;
        const pat = pat_v.string;
        const gdp_v = root.get("gdp") orelse return error.NotMistral5;
        if (gdp_v != .object) return error.BadMistral5Config;
        const res_v = root.get("residual") orelse return error.NotMistral5;
        if (res_v != .object) return error.BadMistral5Config;
        const wide_v = res_v.object.get("wide_residual") orelse return error.NotMistral5;
        if (wide_v != .object) return error.BadMistral5Config;

        var c: Config = .{
            .dim = try reqUsize(root, "dim"),
            .n_layers = try reqUsize(root, "n_layers"),
            .head_dim = try reqUsize(root, "head_dim"),
            .hidden_dim = try reqUsize(root, "hidden_dim"),
            .n_heads = try reqUsize(root, "n_heads"),
            .n_kv_heads = try reqUsize(root, "n_kv_heads"),
            .norm_eps = optF32(root, "norm_eps", 1e-5),
            .vocab_size = try reqUsize(root, "vocab_size"),
            .max_position_embeddings = optUsize(root, "max_position_embeddings", 1048576),
            .clamp_scale = optF32(root, "squared_relu_tanh_clamp_scale", 16.0),
            .unemb_logits_in_fp32 = optBool(root, "unemb_logits_in_fp32", true),
            .dsa = parseDsa(root.get("dsa")),
            .moe = parseMoe(root.get("moe"), root.get("converted")),
            .gdp = parseGdp(gdp_v.object),
            .wide = parseWide(wide_v.object),
            .mtp = parseMtp(root.get("mtp")),
            .vision = parseVision(root.get("vision_encoder")),
        };
        if (c.n_layers != pat.len) return error.BadMistral5Config;
        try buildBlocks(&c, pat);
        return c;
    }
};

/// Fast directory probe: true when `dir/params.json` declares a Mistral 5 (NemoChonk) hybrid GDP + wide_residual model.
pub fn isMistral5Dir(a: Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, "params.json" }) catch return false;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(2 << 20)) catch return false;
    defer a.free(bytes);
    var cfg = Config.parse(a, bytes) catch return false;
    _ = &cfg;
    return true;
}

/// Reads `max_position_embeddings` from `dir/params.json` when present (0 otherwise).
pub fn paramsContext(a: Allocator, io: std.Io, dir: []const u8) i64 {
    const path = std.fs.path.join(a, &.{ dir, "params.json" }) catch return 0;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(2 << 20)) catch return 0;
    defer a.free(bytes);
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return 0;
    if (doc != .object) return 0;
    const lim = doc.object.get("max_position_embeddings") orelse return 0;
    return if (lim == .integer and lim.integer > 0) lim.integer else 0;
}

fn buildBlocks(c: *Config, pat: []const u8) !void {
    var i: usize = 0;
    while (i < pat.len) : (i += 1) {
        const ch = pat[i];
        if (c.n_blocks >= max_blocks) return error.BadMistral5Config;
        switch (ch) {
            'M', '*' => {
                const is_gdp = ch == 'M';
                var b: Block = .{
                    .ckpt_idx = @intCast(i),
                    .mixer = if (is_gdp) .gdp else .sparse_mqa,
                    .ffn = .none,
                    .mixer_slot = @intCast(if (is_gdp) c.n_gdp else c.n_sparse),
                    .has_indexer = !is_gdp,
                };
                if (is_gdp) c.n_gdp += 1 else c.n_sparse += 1;
                // Shortcut MoE ('E') immediately following a mixer shares its checkpoint index `i`.
                if (i + 1 < pat.len and pat[i + 1] == 'E') {
                    b.ffn = .shortcut_moe;
                    b.ffn_slot = @intCast(c.n_moe);
                    c.n_moe += 1;
                    i += 1;
                }
                c.blocks[c.n_blocks] = b;
                c.n_blocks += 1;
            },
            '-' => {
                // Standalone dense FFN sublayer at its own checkpoint index `i`.
                c.blocks[c.n_blocks] = .{
                    .ckpt_idx = @intCast(i),
                    .mixer = .none,
                    .ffn = .dense,
                    .ffn_slot = @intCast(c.n_dense),
                };
                c.n_dense += 1;
                c.n_blocks += 1;
            },
            else => return error.BadMistral5Config,
        }
    }
    if (c.n_gdp == 0 or c.n_sparse == 0) return error.BadMistral5Config;
}

fn reqUsize(o: std.json.ObjectMap, key: []const u8) !usize {
    const v = o.get(key) orelse return error.BadMistral5Config;
    if (v != .integer or v.integer <= 0) return error.BadMistral5Config;
    return @intCast(v.integer);
}

fn optUsize(o: std.json.ObjectMap, key: []const u8, def: usize) usize {
    const v = o.get(key) orelse return def;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else def;
}

fn optF32(o: std.json.ObjectMap, key: []const u8, def: f32) f32 {
    const v = o.get(key) orelse return def;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |n| @floatFromInt(n),
        else => def,
    };
}

fn optBool(o: std.json.ObjectMap, key: []const u8, def: bool) bool {
    const v = o.get(key) orelse return def;
    return if (v == .bool) v.bool else def;
}

fn parseDsa(v: ?std.json.Value) Dsa {
    const o = if (v != null and v.? == .object) v.?.object else return .{};
    return .{
        .topk = optUsize(o, "topk", 2048),
        .n_heads = optUsize(o, "n_heads", 4),
        .head_dim = optUsize(o, "head_dim", 128),
        .norm_eps = optF32(o, "norm_eps", 1e-6),
        .fp8_indexer = optBool(o, "fp8_indexer", true),
        .fp8_kv_cache = optBool(o, "fp8_kv_cache", true),
    };
}

fn parseMoe(v: ?std.json.Value, conv: ?std.json.Value) Moe {
    const o = if (v != null and v.? == .object) v.?.object else return .{};
    const packed_mxfp4 = if (conv != null and conv.? == .object) optBool(conv.?.object, "PackMxfp4RoutedExperts", true) else true;
    const bias_logits = if (o.get("router_bias_space")) |b| (b == .string and std.mem.eql(u8, b.string, "logit")) else false;
    return .{
        .num_experts = optUsize(o, "num_experts", 512),
        .topk = optUsize(o, "num_experts_per_tok", 10),
        .routed_scale = optF32(o, "routed_scale", 3.16),
        .expert_hidden_dim = optUsize(o, "expert_hidden_dim", 4096),
        .expert_latent_dim = optUsize(o, "expert_latent_dim", 768),
        .num_shared_experts = optUsize(o, "num_shared_experts", 1),
        .shortcut_moe_pos1 = optBool(o, "shortcut_moe_pos1", true),
        .mxfp4_routed = packed_mxfp4,
        .bias_on_logits = bias_logits,
    };
}

fn parseGdp(o: std.json.ObjectMap) Gdp {
    return .{
        .n_qk_heads = optUsize(o, "n_qk_heads", 24),
        .n_v_heads = optUsize(o, "n_v_heads", 24),
        .qk_head_dim = optUsize(o, "qk_head_dim", 128),
        .v_head_dim = optUsize(o, "v_head_dim", 64),
        .conv_kernel_size = optUsize(o, "conv_kernel_size", 4),
        .num_householder = optUsize(o, "num_householder", 3),
    };
}

fn parseWide(o: std.json.ObjectMap) WideResidual {
    const ret = o.get("retention");
    const mf = if (ret != null and ret.? == .object) optF32(ret.?.object, "max_forget", 0.1) else 0.1;
    return .{
        .num_residuals = optUsize(o, "num_residuals", 3),
        .max_forget = mf,
    };
}

fn parseMtp(v: ?std.json.Value) ?Mtp {
    const o = if (v != null and v.? == .object) v.?.object else return null;
    return .{
        .n_layers = optUsize(o, "n_layers", 1),
        .depth = optUsize(o, "depth", 3),
        .is_moe = optBool(o, "is_moe", true),
        .shortcut_moe = optBool(o, "shortcut_moe", true),
        .dsa = parseDsa(o.get("dsa")),
    };
}

fn parseVision(v: ?std.json.Value) ?Vision {
    const o = if (v != null and v.? == .object) v.?.object else return null;
    return .{
        .image_token_id = @intCast(optUsize(o, "image_token_id", 10)),
        .image_break_token_id = @intCast(optUsize(o, "image_break_token_id", 12)),
        .image_end_token_id = @intCast(optUsize(o, "image_end_token_id", 13)),
        .hidden_size = optUsize(o, "hidden_size", 2048),
        .intermediate_size = optUsize(o, "intermediate_size", 6144),
        .num_hidden_layers = optUsize(o, "num_hidden_layers", 30),
        .num_attention_heads = optUsize(o, "num_attention_heads", 16),
        .spatial_merge_size = optUsize(o, "spatial_merge_size", 2),
        .num_channels = optUsize(o, "num_channels", 3),
        .image_size = optUsize(o, "image_size", 1540),
        .max_image_size = optUsize(o, "max_image_size", 1540),
        .patch_size = optUsize(o, "patch_size", 14),
        .rope_theta = optF32(o, "rope_theta", 10000.0),
        .pre_norm = optBool(o, "add_pre_mm_projector_layer_norm", true),
        .gelu_tanh = optBool(o, "projector_gelu_tanh_approximate", true),
    };
}

test "Mistral 5 params.json parses the 72-sublayer pattern into 44 checkpoint blocks" {
    const sample =
        \\{"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,
        \\"norm_eps":1e-5,"vocab_size":262144,"max_position_embeddings":1048576,
        \\"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\"squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
        \\"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"norm_eps":1e-6},
        \\"moe":{"num_experts":512,"num_experts_per_tok":10,"routed_scale":3.16,"expert_hidden_dim":4096,"expert_latent_dim":768,"num_shared_experts":1,"router_bias_space":"score"},
        \\"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},
        \\"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}},
        \\"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true},
        \\"vision_encoder":{"image_token_id":10,"image_break_token_id":12,"image_end_token_id":13,"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":30,"num_attention_heads":16,"patch_size":14,"spatial_merge_size":2}}
    ;
    const c = try Config.parse(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(usize, 44), c.n_blocks);
    try std.testing.expectEqual(@as(usize, 32), c.n_gdp);
    try std.testing.expectEqual(@as(usize, 8), c.n_sparse);
    try std.testing.expectEqual(@as(usize, 28), c.n_moe);
    try std.testing.expectEqual(@as(usize, 4), c.n_dense);
    try std.testing.expectEqual(@as(u32, 0), c.blocks[0].ckpt_idx);
    try std.testing.expectEqual(MixerKind.gdp, c.blocks[0].mixer);
    try std.testing.expectEqual(FfnKind.none, c.blocks[0].ffn);
    try std.testing.expectEqual(@as(u32, 1), c.blocks[1].ckpt_idx);
    try std.testing.expectEqual(FfnKind.dense, c.blocks[1].ffn);
    try std.testing.expectEqual(@as(u32, 5), c.blocks[5].ckpt_idx);
    try std.testing.expectEqual(MixerKind.sparse_mqa, c.blocks[5].mixer);
    try std.testing.expectEqual(FfnKind.shortcut_moe, c.blocks[5].ffn);
    try std.testing.expectEqual(@as(u32, 71), c.blocks[43].ckpt_idx);
    try std.testing.expect(c.mtp != null);
    try std.testing.expect(c.vision != null);
}
