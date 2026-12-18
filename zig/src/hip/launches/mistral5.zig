//! Launch wrappers for Mistral 5 (NemoChonk) HIP kernels (`zig/kernels/hip/mistral5/mistral5.hip`).
const abi = @import("../abi.zig");
const args_mod = @import("../args.zig");
const launch = @import("../launch.zig");
const module = @import("../module.zig");
const util = @import("util.zig");

const Function = module.Function;
const Module = module.Module;
const Args = args_mod.Args;
const Dim3 = launch.Dim3;
const S = abi.Stream;
const Error = util.Error;
const dim = util.dim;

fn ceilDiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn go(f: Function, grid: Dim3, block: Dim3, shared: u32, s: S, a: *Args) Error!void {
    if (s == util.counting) return;
    try launch.launch(f, .{ .grid = grid, .block = block, .shared = shared }, .{ .r = f.r, .handle = s }, a);
}

pub const Fns = struct {
    embed_partial: Function,
    repeat_wide: Function,
    wide_read_norm: Function,
    wide_write: Function,
    rms_norm_bf16: Function,
    add_bf16: Function,
    concat2_bf16: Function,
    bf16_to_f32: Function,
    f32_to_bf16: Function,
    conv1d_silu: Function,
    gdp_decay_beta: Function,
    gdp_recur: Function,
    gated_rms_norm: Function,
    clamped_relu2: Function,
    route_sigmoid_topk: Function,
    mxfp4_moe_up: Function,
    mxfp4_moe_down: Function,
    layer_norm: Function,
    kv_write: Function,
    dsa_scores: Function,
    dsa_select: Function,
    sparse_mqa: Function,
    vis_rope_tables: Function,
    vis_rope: Function,
    vis_attn128: Function,
    vis_merge2x2: Function,
    swiglu_bf16: Function,
    gelu_tanh_bf16: Function,
    vis_splice: Function,

    pub fn load(m: Module) !Fns {
        return .{
            .embed_partial = try m.function("tf_m5_embed_partial"),
            .repeat_wide = try m.function("tf_m5_repeat_wide"),
            .wide_read_norm = try m.function("tf_m5_wide_read_norm"),
            .wide_write = try m.function("tf_m5_wide_write"),
            .rms_norm_bf16 = try m.function("tf_m5_rms_norm_bf16"),
            .add_bf16 = try m.function("tf_m5_add_bf16"),
            .concat2_bf16 = try m.function("tf_m5_concat2_bf16"),
            .bf16_to_f32 = try m.function("tf_m5_bf16_to_f32"),
            .f32_to_bf16 = try m.function("tf_m5_f32_to_bf16"),
            .conv1d_silu = try m.function("tf_m5_conv1d_silu"),
            .gdp_decay_beta = try m.function("tf_m5_gdp_decay_beta"),
            .gdp_recur = try m.function("tf_m5_gdp_recur"),
            .gated_rms_norm = try m.function("tf_m5_gated_rms_norm"),
            .clamped_relu2 = try m.function("tf_m5_clamped_relu2"),
            .route_sigmoid_topk = try m.function("tf_m5_route_sigmoid_topk"),
            .mxfp4_moe_up = try m.function("tf_m5_mxfp4_moe_up"),
            .mxfp4_moe_down = try m.function("tf_m5_mxfp4_moe_down"),
            .layer_norm = try m.function("tf_m5_layernorm"),
            .kv_write = try m.function("tf_m5_kv_write"),
            .dsa_scores = try m.function("tf_m5_dsa_scores"),
            .dsa_select = try m.function("tf_m5_dsa_select"),
            .sparse_mqa = try m.function("tf_m5_sparse_mqa"),
            .vis_rope_tables = try m.function("tf_m5_vis_rope_tables"),
            .vis_rope = try m.function("tf_m5_vis_rope"),
            .vis_attn128 = try m.function("tf_m5_vis_attn128"),
            .vis_merge2x2 = try m.function("tf_m5_vis_merge2x2"),
            .swiglu_bf16 = try m.function("tf_m5_swiglu_bf16"),
            .gelu_tanh_bf16 = try m.function("tf_m5_gelu_tanh_bf16"),
            .vis_splice = try m.function("tf_m5_vis_splice"),
        };
    }

    pub fn embedPartial(f: *const Fns, embed: u64, ids: u64, out: u64, rows: usize, d: usize, vstart: usize, vlen: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ embed, ids, out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)), @as(c_int, @intCast(vstart)), @as(c_int, @intCast(vlen)) }) |v| try a.add(v);
        try go(f.embed_partial, dim(ceilDiv(rows * d, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn repeatWide(f: *const Fns, x: u64, streams: u64, rows: usize, d: usize, ns: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ x, streams, @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)), @as(c_int, @intCast(ns)) }) |v| try a.add(v);
        try go(f.repeat_wide, dim(ceilDiv(rows * d, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn wideReadNorm(f: *const Fns, streams: u64, read_logit: u64, weight: u64, out: u64, rows: usize, d: usize, ns: usize, eps: f32, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ streams, read_logit, weight, out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)), @as(c_int, @intCast(ns)), eps }) |v| try a.add(v);
        try go(f.wide_read_norm, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn wideWrite(f: *const Fns, streams: u64, upd: u64, extra: u64, w_logit: u64, r_logit: u64, rows: usize, d: usize, ns: usize, mf: f32, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ streams, upd, extra, w_logit, r_logit, @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)), @as(c_int, @intCast(ns)), mf }) |v| try a.add(v);
        try go(f.wide_write, dim(ceilDiv(rows * d, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn rmsNormBf16(f: *const Fns, x: u64, w: u64, out: u64, rows: usize, d: usize, eps: f32, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ x, w, out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)), eps }) |v| try a.add(v);
        try go(f.rms_norm_bf16, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn addBf16(f: *const Fns, a_ptr: u64, b_ptr: u64, out: u64, n: usize, s: S) Error!void {
        if (n == 0) return;
        var a: Args = .{};
        inline for (.{ a_ptr, b_ptr, out, @as(c_longlong, @intCast(n)) }) |v| try a.add(v);
        try go(f.add_bf16, dim(ceilDiv(n, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn concat2Bf16(f: *const Fns, a_ptr: u64, b_ptr: u64, out: u64, rows: usize, d: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ a_ptr, b_ptr, out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)) }) |v| try a.add(v);
        try go(f.concat2_bf16, dim(ceilDiv(rows * 2 * d, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn bf16ToF32(f: *const Fns, src: u64, dst: u64, n: usize, s: S) Error!void {
        if (n == 0) return;
        var a: Args = .{};
        inline for (.{ src, dst, @as(c_longlong, @intCast(n)) }) |v| try a.add(v);
        try go(f.bf16_to_f32, dim(ceilDiv(n, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn f32ToBf16(f: *const Fns, src: u64, dst: u64, n: usize, s: S) Error!void {
        if (n == 0) return;
        var a: Args = .{};
        inline for (.{ src, dst, @as(c_longlong, @intCast(n)) }) |v| try a.add(v);
        try go(f.f32_to_bf16, dim(ceilDiv(n, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn conv1dSilu(f: *const Fns, x: u64, w: u64, state: u64, out: u64, snaps: u64, rows: usize, ch: usize, k: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ x, w, state, out, snaps, @as(c_int, @intCast(rows)), @as(c_int, @intCast(ch)), @as(c_int, @intCast(k)) }) |v| try a.add(v);
        try go(f.conv1d_silu, dim(ceilDiv(ch, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn gdpDecayBeta(f: *const Fns, dec: u64, alog: u64, dtb: u64, beta_in: u64, g_out: u64, b_out: u64, rows: usize, heads: usize, nh: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ dec, alog, dtb, beta_in, g_out, b_out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(heads)), @as(c_int, @intCast(nh)) }) |v| try a.add(v);
        try go(f.gdp_decay_beta, dim(ceilDiv(rows * heads * nh, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn gdpRecur(f: *const Fns, q: u64, k: u64, v: u64, g: u64, beta: u64, state: u64, out: u64, snaps: u64, rows: usize, heads: usize, dk: usize, dv: usize, nh: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ q, k, v, g, beta, state, out, snaps, @as(c_int, @intCast(rows)), @as(c_int, @intCast(heads)), @as(c_int, @intCast(dk)), @as(c_int, @intCast(dv)), @as(c_int, @intCast(nh)) }) |val| try a.add(val);
        try go(f.gdp_recur, dim(heads, 1, 1), dim(64, 4, 1), 0, s, &a);
    }

    pub fn gatedRmsNorm(f: *const Fns, y: u64, gate: u64, w: u64, out: u64, rows: usize, heads: usize, dv: usize, eps: f32, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ y, gate, w, out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(heads)), @as(c_int, @intCast(dv)), eps }) |val| try a.add(val);
        try go(f.gated_rms_norm, dim(rows * heads, 1, 1), dim(64, 1, 1), 0, s, &a);
    }

    pub fn clampedRelu2(f: *const Fns, x: u64, out: u64, n: usize, scale: f32, s: S) Error!void {
        if (n == 0) return;
        var a: Args = .{};
        inline for (.{ x, out, @as(c_longlong, @intCast(n)), scale }) |v| try a.add(v);
        try go(f.clamped_relu2, dim(ceilDiv(n, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn routeSigmoidTopk(f: *const Fns, logits: u64, bias: u64, ids: u64, weights: u64, rows: usize, n_exp: usize, topk: usize, scale: f32, bias_logits: bool, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ logits, bias, ids, weights, @as(c_int, @intCast(rows)), @as(c_int, @intCast(n_exp)), @as(c_int, @intCast(topk)), scale, @as(c_int, @intFromBool(bias_logits)) }) |v| try a.add(v);
        try go(f.route_sigmoid_topk, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn mxfp4MoeUp(f: *const Fns, x: u64, w1: u64, s1: u64, ids: u64, h_out: u64, rows: usize, topk: usize, n_local: usize, k_dim: usize, clamp: f32, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ x, w1, s1, ids, h_out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(topk)), @as(c_int, @intCast(n_local)), @as(c_int, @intCast(k_dim)), clamp }) |v| try a.add(v);
        try go(f.mxfp4_moe_up, dim(ceilDiv(n_local, 8), rows * topk, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn mxfp4MoeDown(f: *const Fns, h_in: u64, w2: u64, s2: u64, ids: u64, weights: u64, out: u64, rows: usize, topk: usize, out_dim: usize, n_local: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ h_in, w2, s2, ids, weights, out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(topk)), @as(c_int, @intCast(out_dim)), @as(c_int, @intCast(n_local)) }) |v| try a.add(v);
        try go(f.mxfp4_moe_down, dim(ceilDiv(out_dim, 8), rows, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn layernorm(f: *const Fns, x: u64, w: u64, b: u64, out: u64, rows: usize, d: usize, eps: f32, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ x, w, b, out, @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)), eps }) |v| try a.add(v);
        try go(f.layer_norm, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn kvWrite(f: *const Fns, k_src: u64, v_src: u64, ik_src: u64, k_c: u64, v_c: u64, ik_c: u64, pos: usize, rows: usize, hd: usize, id: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ k_src, v_src, ik_src, k_c, v_c, ik_c, @as(c_int, @intCast(pos)), @as(c_int, @intCast(rows)), @as(c_int, @intCast(hd)), @as(c_int, @intCast(id)) }) |v| try a.add(v);
        try go(f.kv_write, dim(ceilDiv(rows * @max(hd, id), 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn dsaScores(f: *const Fns, iq: u64, iw: u64, ik_c: u64, scores: u64, pos: usize, rows: usize, nh: usize, id: usize, stride: usize, topk: usize, wscale: f32, s: S) Error!void {
        if (rows == 0 or pos + rows <= topk) return;
        var a: Args = .{};
        inline for (.{ iq, iw, ik_c, scores, @as(c_int, @intCast(pos)), @as(c_int, @intCast(rows)), @as(c_int, @intCast(nh)), @as(c_int, @intCast(id)), @as(c_int, @intCast(stride)), @as(c_int, @intCast(topk)), wscale }) |v| try a.add(v);
        try go(f.dsa_scores, dim(ceilDiv(pos + rows, 8), rows, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn dsaSelect(f: *const Fns, scores: u64, ids: u64, cnt: u64, pos: usize, rows: usize, stride: usize, topk: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ scores, ids, cnt, @as(c_int, @intCast(pos)), @as(c_int, @intCast(rows)), @as(c_int, @intCast(stride)), @as(c_int, @intCast(topk)) }) |v| try a.add(v);
        try go(f.dsa_select, dim(rows, 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn sparseMqa(f: *const Fns, q: u64, k_c: u64, v_c: u64, ids: u64, cnt: u64, out: u64, pos: usize, rows: usize, nh: usize, hd: usize, topk: usize, scale: f32, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ q, k_c, v_c, ids, cnt, out, @as(c_int, @intCast(pos)), @as(c_int, @intCast(rows)), @as(c_int, @intCast(nh)), @as(c_int, @intCast(hd)), @as(c_int, @intCast(topk)), scale }) |v| try a.add(v);
        try go(f.sparse_mqa, dim(nh, rows, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn visRopeTables(f: *const Fns, cs: u64, sn: u64, gh: usize, gw: usize, hd: usize, theta: f32, s: S) Error!void {
        var a: Args = .{};
        inline for (.{ cs, sn, @as(c_int, @intCast(gh)), @as(c_int, @intCast(gw)), @as(c_int, @intCast(hd)), theta }) |v| try a.add(v);
        try go(f.vis_rope_tables, dim(ceilDiv(gh * gw * (hd / 2), 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn visRope(f: *const Fns, x: u64, cs: u64, sn: u64, toks: usize, heads: usize, hd: usize, s: S) Error!void {
        var a: Args = .{};
        inline for (.{ x, cs, sn, @as(c_int, @intCast(toks)), @as(c_int, @intCast(heads)), @as(c_int, @intCast(hd)) }) |v| try a.add(v);
        try go(f.vis_rope, dim(ceilDiv(toks * heads * (hd / 2), 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn visAttn128(f: *const Fns, q: u64, k: u64, v: u64, out: u64, toks: usize, heads: usize, hd: usize, scale: f32, s: S) Error!void {
        var a: Args = .{};
        inline for (.{ q, k, v, out, @as(c_int, @intCast(toks)), @as(c_int, @intCast(heads)), @as(c_int, @intCast(hd)), scale }) |val| try a.add(val);
        try go(f.vis_attn128, dim(heads, toks, 1), dim(128, 1, 1), 0, s, &a);
    }

    pub fn visMerge2x2(f: *const Fns, src: u64, dst: u64, gh: usize, gw: usize, d: usize, s: S) Error!void {
        var a: Args = .{};
        inline for (.{ src, dst, @as(c_int, @intCast(gh)), @as(c_int, @intCast(gw)), @as(c_int, @intCast(d)) }) |v| try a.add(v);
        try go(f.vis_merge2x2, dim(ceilDiv((gh / 2) * (gw / 2) * 4 * d, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn swigluBf16(f: *const Fns, gate: u64, up: u64, out: u64, n: usize, s: S) Error!void {
        if (n == 0) return;
        var a: Args = .{};
        inline for (.{ gate, up, out, @as(c_longlong, @intCast(n)) }) |v| try a.add(v);
        try go(f.swiglu_bf16, dim(ceilDiv(n, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn geluTanhBf16(f: *const Fns, x: u64, out: u64, n: usize, s: S) Error!void {
        if (n == 0) return;
        var a: Args = .{};
        inline for (.{ x, out, @as(c_longlong, @intCast(n)) }) |v| try a.add(v);
        try go(f.gelu_tanh_bf16, dim(ceilDiv(n, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }

    pub fn visSplice(f: *const Fns, feats: u64, src: u64, emb: u64, pos: usize, n_prompt: usize, rows: usize, d: usize, s: S) Error!void {
        if (rows == 0) return;
        var a: Args = .{};
        inline for (.{ feats, src, emb, @as(c_int, @intCast(pos)), @as(c_int, @intCast(n_prompt)), @as(c_int, @intCast(rows)), @as(c_int, @intCast(d)) }) |v| try a.add(v);
        try go(f.vis_splice, dim(ceilDiv(rows * d, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
    }
};
