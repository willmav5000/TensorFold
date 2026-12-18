//! Mistral 5 Pixtral vision encoder on HIP: TP-sharded 30-layer ViT + 2x2 patch merger + adapter.
const std = @import("std");
const hip = @import("hip");
const api = @import("engine_api");
const lanes = @import("lanes");
const cfg = @import("../config.zig");
const image = @import("../image.zig");
const model = @import("model.zig");
const forward = @import("forward.zig");

const Allocator = std.mem.Allocator;
const Ops = hip.ops.Ops;

/// One contiguous range of `[IMG]` rows in a prompt and its device BF16 features `[tokens, dim]`.
pub const Span = struct {
    at: u32,
    tokens: u32,
    features: u64,
};

pub const Limits = struct {
    image_tokens: u32,
    max_images: u32,
    image_share: api.ImageShare = .request,
};

/// Intersects a vision span with a prompt chunk `[first..end)` and returns the splice descriptor if non-empty.
pub fn intersect(span: Span, first: usize, end: usize, dim: usize) ?forward.VisionSplice {
    const lo = @max(@as(usize, span.at), first);
    const hi = @min(@as(usize, span.at) + span.tokens, end);
    if (lo >= hi) return null;
    return .{
        .first_row = lo - first,
        .rows = hi - lo,
        .features = span.features + (lo - span.at) * dim * 2,
    };
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    const round = u +% 0x7fff +% ((u >> 16) & 1);
    return @truncate(round >> 16);
}

/// Packs `[gh * gw, 588]` FP32 patches into zero-padded `[gh * gw, 640]` BF16 for `denseGemm`.
pub fn packPatchesBf16(gpa: Allocator, pixels: []const f32, gh: u32, gw: u32) ![]u16 {
    const n_patches: usize = @as(usize, gh) * gw;
    const raw_k: usize = image.patch_width; // 588
    const pad_k: usize = 640;
    if (pixels.len != n_patches * raw_k) return error.BadImagePatches;
    const out = try gpa.alloc(u16, n_patches * pad_k);
    @memset(out, 0);
    for (0..n_patches) |p| {
        const src = pixels[p * raw_k ..][0..raw_k];
        const dst = out[p * pad_k ..][0..raw_k];
        for (0..raw_k) |j| dst[j] = f32ToBf16(src[j]);
    }
    return out;
}

/// Runs the TP-sharded 30-layer Pixtral vision tower + 2x2 patch merger + adapter on device `patches_bf16`.
/// Writes `(gh/2) * (gw/2)` BF16 vectors of width `m.cfg.dim` into `out_features`.
pub fn runTower(
    o: Ops,
    m: *const model.Model,
    patches_bf16: u64,
    gh: usize,
    gw: usize,
    out_features: u64,
) forward.Error!void {
    const v = m.cfg.vision orelse return error.BadShape;
    const vw = &(m.vision orelse return error.BadShape);
    const n_patches = gh * gw;
    const v_dim = v.hidden_size;
    const head_dim = v.headDim(); // 128
    const lh = m.local_vis_heads;
    const inter_loc = m.local_vis_inter;
    const eps: f32 = 1e-5;

    // Persistent within tower: hidden state x [n_patches, v_dim] and 2D RoPE cos/sin tables [n_patches, head_dim/2].
    const x = try o.arena.of(u16, n_patches * v_dim);
    {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const conv = try forward.matMul(o, patches_bf16, vw.patch_conv, n_patches, false);
        try o.l.m5.rmsNormBf16(conv, vw.ln_pre_w, x, n_patches, v_dim, eps, o.stream);
    }

    const half = head_dim / 2;
    const cos_tab = try o.arena.of(f32, n_patches * half);
    const sin_tab = try o.arena.of(f32, n_patches * half);
    try o.l.m5.visRopeTables(cos_tab, sin_tab, gh, gw, head_dim, v.rope_theta, o.stream);

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    for (vw.layers) |*ly| {
        // 1. Bidirectional self-attention with 2D Pixtral RoPE.
        {
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const xn = try o.arena.of(u16, n_patches * v_dim);
            try o.l.m5.rmsNormBf16(x, ly.attn_norm_w, xn, n_patches, v_dim, eps, o.stream);
            const q = try forward.matMul(o, xn, ly.wq, n_patches, false);
            const k = try forward.matMul(o, xn, ly.wk, n_patches, false);
            const vv = try forward.matMul(o, xn, ly.wv, n_patches, false);
            try o.l.m5.visRope(q, cos_tab, sin_tab, n_patches, lh, head_dim, o.stream);
            try o.l.m5.visRope(k, cos_tab, sin_tab, n_patches, lh, head_dim, o.stream);
            const attn_out = try o.arena.of(u16, n_patches * lh * head_dim);
            try o.l.m5.visAttn128(q, k, vv, attn_out, n_patches, lh, head_dim, attn_scale, o.stream);
            const proj = try forward.matMulReduceBf16(o, m.tp, attn_out, ly.wo, n_patches);
            try o.l.m5.addBf16(x, proj, x, n_patches * v_dim, o.stream);
        }
        // 2. SwiGLU FFN.
        {
            const mark = o.arena.mark();
            defer o.arena.release(mark);
            const xf = try o.arena.of(u16, n_patches * v_dim);
            try o.l.m5.rmsNormBf16(x, ly.ffn_norm_w, xf, n_patches, v_dim, eps, o.stream);
            const g = try forward.matMul(o, xf, ly.w1, n_patches, false);
            const u = try forward.matMul(o, xf, ly.w3, n_patches, false);
            try o.l.m5.swigluBf16(g, u, g, n_patches * inter_loc, o.stream);
            const ffn_out = try forward.matMulReduceBf16(o, m.tp, g, ly.w2, n_patches);
            try o.l.m5.addBf16(x, ffn_out, x, n_patches * v_dim, o.stream);
        }
    }

    // 3. Pre-projector RMSNorm -> 2x2 channel-first spatial merge -> PatchMerger -> GELU-tanh Adapter.
    {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        try o.l.m5.rmsNormBf16(x, vw.pre_proj_norm_w, x, n_patches, v_dim, eps, o.stream);
        const n_tok = (gh / 2) * (gw / 2);
        const merged = try o.arena.of(u16, n_tok * v_dim * 4);
        try o.l.m5.visMerge2x2(x, merged, gh, gw, v_dim, o.stream);
        const pm = try forward.matMul(o, merged, vw.patch_merger, n_tok, false);
        const a1 = try forward.matMul(o, pm, vw.adapter_w_in, n_tok, false);
        try o.l.m5.geluTanhBf16(a1, a1, n_tok * m.cfg.dim, o.stream);
        const a2 = try forward.matMul(o, a1, vw.adapter_w_out, n_tok, false);
        if (o.stream != hip.counting) {
            try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
                @ptrFromInt(out_features),
                @ptrFromInt(a2),
                n_tok * m.cfg.dim * 2,
                o.stream,
            ));
        }
    }
}

/// Server-facing `api.Vision` bridge for Mistral 5 (emits Pixtral row pieces with `[IMG_BREAK]`/`[IMG_END]`).
pub const Offer = struct {
    io: std.Io,
    v: cfg.Vision,
    limits: Limits,
    markers: [3]u32,

    pub fn init(io: std.Io, v: cfg.Vision, limits: Limits) Offer {
        return .{
            .io = io,
            .v = v,
            .limits = limits,
            .markers = .{ v.image_token_id, v.image_break_token_id, v.image_end_token_id },
        };
    }

    pub fn asApi(self: *Offer) api.Vision {
        return .{
            .ctx = self,
            .prepare = prepareFn,
            .image_token = self.v.image_token_id,
            .markers = &self.markers,
            .part_type = "image",
            .image_tokens = self.limits.image_tokens,
            .max_images = self.limits.max_images,
            .image_share = self.limits.image_share,
            .explain = image.explain,
        };
    }

    fn prepareFn(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
        const self: *Offer = @ptrCast(@alignCast(ctx));
        return image.prepare(self.io, a, bytes, self.v, @min(max_tokens, self.limits.image_tokens));
    }
};

/// Validates image piece spans before encoding and returns total visual tokens.
pub fn validatePieces(limits: Limits, images: []const lanes.stream.Image, prompt_len: usize) !usize {
    var total_tokens: usize = 0;
    var n_whole: usize = 0;
    var rem_rows: usize = 0;
    var end: usize = 0;
    for (images) |im| {
        if (im.at < end or im.at > prompt_len or im.tokens > prompt_len - im.at) return error.BadImageSpan;
        end = @as(usize, im.at) + im.tokens;
        if (im.pixels.len > 0) {
            if (rem_rows != 0) return error.BadImagePatches;
            if (im.gh < 2 or im.gw < 2 or im.gh > 110 or im.gw > 110 or im.gh % 2 != 0 or im.gw % 2 != 0) return error.BadImagePatches;
            if (im.pixels.len != @as(usize, im.gh) * im.gw * image.patch_width) return error.BadImagePatches;
            const total_img = image.tokens(im.gh, im.gw);
            if (im.tokens == 0 or im.tokens > total_img) return error.BadImagePatches;
            rem_rows = total_img - im.tokens;
            n_whole += 1;
            if (n_whole > limits.max_images) return error.TooManyImages;
        } else {
            if (im.tokens == 0 or im.tokens > rem_rows) return error.BadImagePatches;
            rem_rows -= im.tokens;
        }
        total_tokens += im.tokens;
        if (total_tokens > limits.image_tokens) return error.ImageTokensExceeded;
    }
    if (rem_rows != 0) return error.BadImagePatches;
    return total_tokens;
}
