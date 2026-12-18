//! Mistral 5 (NemoChonk) 44-block HIP forward pass: wide residual, GDP, Sparse MQA + DSA, Shortcut MXFP4 MoE.
const std = @import("std");
const hip = @import("hip");
const cfg = @import("../config.zig");
const model = @import("model.zig");
const cache = @import("cache.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;
const Mat = model.Mat;

pub const Error = hip.ops.Error || hip.collective.Error || hip.Error || error{BadShape};

/// Projected vision rows to splice into token embeddings during a prompt chunk.
pub const VisionSplice = struct {
    first_row: usize,
    rows: usize,
    features: u64, // BF16 [rows, dim]
};

/// BF16 dense matmul `y = x @ w^T` using TensorFold's dot2 (decode / narrow N) or gfx12 WMMA dense GEMM.
pub fn matMul(o: Ops, x_bf16: u64, w: Mat, rows: usize, f32_out: bool) Error!u64 {
    const out_bytes = rows * w.n * (if (f32_out) @as(usize, 4) else 2);
    const out_ptr = try o.arena.take(out_bytes);
    const tile: hip.launches.dense.Tile = if (w.n % 64 == 0 and rows >= 16) o.l.dense.serve else .dot2;
    try o.denseGemm(
        tile,
        .{ .ptr = x_bf16, .kind = .bf16 },
        w.ptr,
        .{ .ptr = out_ptr, .kind = if (f32_out) .f32 else .bf16 },
        rows,
        w.n,
        w.k,
    );
    return out_ptr;
}

/// Row-parallel BF16 matmul with FP32 TP all-reduce and cast back to BF16.
pub fn matMulReduceBf16(o: Ops, tp: ?hip.collective.Comm, x_bf16: u64, w: Mat, rows: usize) Error!u64 {
    if (tp == null) return matMul(o, x_bf16, w, rows, false);
    const partial_f32 = try matMul(o, x_bf16, w, rows, true);
    const total_f32 = try hip.reduce.sum(o, tp.?, partial_f32, rows * w.n);
    const out_bf16 = try o.arena.of(u16, rows * w.n);
    try o.l.m5.f32ToBf16(total_f32, out_bf16, rows * w.n, o.stream);
    return out_bf16;
}

/// Token embedding lookup (vocab-sharded across TP ranks) with optional vision splice.
pub fn embedTokens(
    o: Ops,
    m: *const model.Model,
    ids_dev: u64,
    rows: usize,
    splices: []const VisionSplice,
) Error!u64 {
    const dim = m.cfg.dim;
    const emb = try o.arena.of(u16, rows * dim);
    try o.l.m5.embedPartial(m.tok_embeddings, ids_dev, emb, rows, dim, m.vocab_start, m.local_vocab, o.stream);
    if (m.tp) |tp| {
        if (o.stream != hip.counting) {
            try tp.allReduce(emb, emb, rows * dim, .bf16, o.stream);
        }
    }
    if (o.stream != hip.counting) {
        for (splices) |sp| {
            try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(
                @ptrFromInt(emb + sp.first_row * dim * 2),
                @ptrFromInt(sp.features),
                sp.rows * dim * 2,
                o.stream,
            ));
        }
    }
    return emb;
}

/// Sparse MQA + DSA indexer (shared by trunk sparse layers and MTP layer 0).
pub fn runSparseMqa(
    o: Ops,
    m: *const model.Model,
    sp: *const model.SparseWeights,
    dsa: cfg.Dsa,
    c: *cache.StreamCache,
    slot: usize,
    x_bf16: u64,
    rows: usize,
    pos: usize,
) Error!u64 {
    const dim = m.cfg.dim;
    const head_dim = m.cfg.head_dim;
    const lh = m.local_attn_heads;
    const kv_dim = m.cfg.n_kv_heads * head_dim;

    const q = try matMul(o, x_bf16, sp.wq, rows, false);
    const k = try matMul(o, x_bf16, sp.wk, rows, false);
    const v = try matMul(o, x_bf16, sp.wv, rows, false);

    // DSA indexer (replicated across ranks).
    const q_ln = try o.arena.of(u16, rows * dim);
    try o.l.m5.layernorm(x_bf16, sp.indexer.q_norm_w, sp.indexer.q_norm_b, q_ln, rows, dim, dsa.norm_eps, o.stream);
    const iq = try matMul(o, q_ln, sp.indexer.wq_b, rows, false);
    const ik_raw = try matMul(o, x_bf16, sp.indexer.wk, rows, false);
    const ik = try o.arena.of(u16, rows * dsa.head_dim);
    try o.l.m5.layernorm(ik_raw, sp.indexer.k_norm_w, sp.indexer.k_norm_b, ik, rows, dsa.head_dim, dsa.norm_eps, o.stream);
    const iw = try matMul(o, x_bf16, sp.indexer.weights_proj, rows, false);

    const k_cache = c.kPtr(slot);
    const v_cache = c.vPtr(slot);
    const ik_cache = c.ikPtr(slot);
    try o.l.m5.kvWrite(k, v, ik, k_cache, v_cache, ik_cache, pos, rows, kv_dim, dsa.head_dim, o.stream);

    const end_max = pos + rows;
    const topk_idx = try o.arena.of(i32, if (end_max > dsa.topk) rows * dsa.topk else 1);
    const topk_cnt = try o.arena.of(i32, rows);
    if (end_max > dsa.topk) {
        const scores = try o.arena.of(f32, rows * end_max);
        const wscale: f32 = 1.0 / (@sqrt(@as(f32, @floatFromInt(dsa.head_dim))) * @sqrt(@as(f32, @floatFromInt(dsa.n_heads))));
        try o.l.m5.dsaScores(iq, iw, ik_cache, scores, pos, rows, dsa.n_heads, dsa.head_dim, end_max, dsa.topk, wscale, o.stream);
        try o.l.m5.dsaSelect(scores, topk_idx, topk_cnt, pos, rows, end_max, dsa.topk, o.stream);
    } else {
        try o.l.m5.dsaSelect(0, topk_idx, topk_cnt, pos, rows, end_max, dsa.topk, o.stream);
    }

    const attn_out = try o.arena.of(u16, rows * lh * head_dim);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    try o.l.m5.sparseMqa(q, k_cache, v_cache, topk_idx, topk_cnt, attn_out, pos, rows, lh, head_dim, dsa.topk, scale, o.stream);
    return matMulReduceBf16(o, m.tp, attn_out, sp.wo, rows);
}

/// 3-Householder Gated Delta Product mixer; saves per-step snapshots when `save_snaps` and `rows > 1`.
fn runGdp(
    o: Ops,
    m: *const model.Model,
    g: *const model.GdpWeights,
    c: *cache.StreamCache,
    slot: usize,
    x_bf16: u64,
    rows: usize,
    save_snaps: bool,
) Error!u64 {
    const gc = m.cfg.gdp;
    const lh = m.local_gdp_heads;
    const nh = gc.num_householder;
    const dk = gc.qk_head_dim;
    const dv = gc.v_head_dim;
    const q_ch = lh * dk;
    const k_ch = lh * nh * dk;
    const v_ch = lh * nh * dv;
    const o_ch = lh * dv;

    const q_in = try matMul(o, x_bf16, g.wq, rows, false);
    const k_in = try matMul(o, x_bf16, g.wk, rows, false);
    const v_in = try matMul(o, x_bf16, g.wv, rows, false);
    const gate = try matMul(o, x_bf16, g.wo_gate, rows, false);
    const decay_l = try matMul(o, x_bf16, g.w_decay, rows, false);
    const beta_l = try matMul(o, x_bf16, g.w_beta, rows, false);

    const g_val = try o.arena.of(f32, rows * lh);
    const beta_val = try o.arena.of(f32, rows * lh * nh);
    try o.l.m5.gdpDecayBeta(decay_l, g.a_log, g.dt_bias, beta_l, g_val, beta_val, rows, lh, nh, o.stream);

    const q_conv = try o.arena.of(f32, rows * q_ch);
    const k_conv = try o.arena.of(f32, rows * k_ch);
    const v_conv = try o.arena.of(f32, rows * v_ch);
    const y_raw = try o.arena.of(f32, rows * o_ch);

    const st = c.gdpStatePtr(slot);
    const qs = c.qConvPtr(slot);
    const ks = c.kConvPtr(slot);
    const vs = c.vConvPtr(slot);

    if (save_snaps and rows > 1) {
        for (0..rows) |r| {
            try o.l.m5.conv1dSilu(q_in + r * q_ch * 2, g.q_conv_w, qs, q_conv + r * q_ch * 4, 0, 1, q_ch, gc.conv_kernel_size, o.stream);
            try o.l.m5.conv1dSilu(k_in + r * k_ch * 2, g.k_conv_w, ks, k_conv + r * k_ch * 4, 0, 1, k_ch, gc.conv_kernel_size, o.stream);
            try o.l.m5.conv1dSilu(v_in + r * v_ch * 2, g.v_conv_w, vs, v_conv + r * v_ch * 4, 0, 1, v_ch, gc.conv_kernel_size, o.stream);
            try o.l.m5.gdpRecur(
                q_conv + r * q_ch * 4,
                k_conv + r * k_ch * 4,
                v_conv + r * v_ch * 4,
                g_val + r * lh * 4,
                beta_val + r * lh * nh * 4,
                st,
                y_raw + r * o_ch * 4,
                0,
                1,
                lh,
                dk,
                dv,
                nh,
                o.stream,
            );
            try c.saveLayerSnap(slot, r, o.stream);
        }
    } else {
        try o.l.m5.conv1dSilu(q_in, g.q_conv_w, qs, q_conv, 0, rows, q_ch, gc.conv_kernel_size, o.stream);
        try o.l.m5.conv1dSilu(k_in, g.k_conv_w, ks, k_conv, 0, rows, k_ch, gc.conv_kernel_size, o.stream);
        try o.l.m5.conv1dSilu(v_in, g.v_conv_w, vs, v_conv, 0, rows, v_ch, gc.conv_kernel_size, o.stream);
        try o.l.m5.gdpRecur(q_conv, k_conv, v_conv, g_val, beta_val, st, y_raw, 0, rows, lh, dk, dv, nh, o.stream);
    }

    const y_norm = try o.arena.of(u16, rows * o_ch);
    try o.l.m5.gatedRmsNorm(y_raw, gate, g.o_norm_w, y_norm, rows, lh, dv, m.cfg.norm_eps, o.stream);
    return matMulReduceBf16(o, m.tp, y_norm, g.wo, rows);
}

/// Routed MXFP4 latent MoE branch (shared by trunk MoE layers and MTP layer 0).
pub fn runRoutedMoe(
    o: Ops,
    m: *const model.Model,
    moe: *const model.MoeWeights,
    x_sc_bf16: u64,
    rows: usize,
) Error!u64 {
    const mc = m.cfg.moe;
    const lat = mc.expert_latent_dim;
    const inter_loc = m.local_expert_inter;

    const router_logits = try matMul(o, x_sc_bf16, moe.gate, rows, false);
    const top_idx = try o.arena.of(i32, rows * mc.topk);
    const top_w = try o.arena.of(f32, rows * mc.topk);
    try o.l.m5.routeSigmoidTopk(
        router_logits,
        moe.router_biases,
        top_idx,
        top_w,
        rows,
        mc.num_experts,
        mc.topk,
        mc.routed_scale,
        mc.bias_on_logits,
        o.stream,
    );

    const lat_bf16 = try matMul(o, x_sc_bf16, moe.down_proj, rows, false);
    const h_exp = try o.arena.of(u16, rows * mc.topk * inter_loc);
    try o.l.m5.mxfp4MoeUp(lat_bf16, moe.w1_codes, moe.w1_scales, top_idx, h_exp, rows, mc.topk, inter_loc, lat, m.cfg.clamp_scale, o.stream);

    const down_bf16 = try o.arena.of(u16, rows * lat);
    try o.l.m5.mxfp4MoeDown(h_exp, moe.w2_codes, moe.w2_scales, top_idx, top_w, down_bf16, rows, mc.topk, lat, inter_loc, o.stream);
    if (m.tp) |tp| {
        const down_f32 = try o.arena.of(f32, rows * lat);
        try o.l.m5.bf16ToF32(down_bf16, down_f32, rows * lat, o.stream);
        const sum_f32 = try hip.reduce.sum(o, tp, down_f32, rows * lat);
        try o.l.m5.f32ToBf16(sum_f32, down_bf16, rows * lat, o.stream);
    }

    const normed_lat = try o.arena.of(u16, rows * lat);
    try o.l.m5.rmsNormBf16(down_bf16, moe.expert_norm_w, normed_lat, rows, lat, m.cfg.norm_eps, o.stream);
    return matMul(o, normed_lat, moe.up_proj, rows, false);
}

/// Shared BF16 FFN expert branch (`shared_experts.w2(clamped_relu2(shared_experts.w1(x)))`).
pub fn runSharedExpert(
    o: Ops,
    m: *const model.Model,
    moe: *const model.MoeWeights,
    x_bf16: u64,
    rows: usize,
) Error!u64 {
    const h = try matMul(o, x_bf16, moe.shared_w1, rows, false);
    try o.l.m5.clampedRelu2(h, h, rows * moe.shared_w1.n, m.cfg.clamp_scale, o.stream);
    return matMulReduceBf16(o, m.tp, h, moe.shared_w2, rows);
}

/// Runs all 44 trunk blocks on `rows` tokens starting at `pos` and writes final normalized hidden states `h_out`.
pub fn runTrunk(
    o: Ops,
    m: *const model.Model,
    c: *cache.StreamCache,
    ids_dev: u64,
    rows: usize,
    pos: usize,
    splices: []const VisionSplice,
    save_snaps: bool,
    h_out: u64, // BF16 [rows, dim]
) Error!void {
    const dim = m.cfg.dim;
    const ns = m.cfg.wide.num_residuals;
    const mf = m.cfg.wide.max_forget;
    const eps = m.cfg.norm_eps;

    const streams = try o.arena.of(f32, rows * ns * dim);
    {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const emb = try embedTokens(o, m, ids_dev, rows, splices);
        try o.l.m5.repeatWide(emb, streams, rows, dim, ns, o.stream);
    }

    for (m.blockSlice()) |*bw| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);

        if (bw.desc.mixer == .none) {
            const d = &bw.dense.?;
            const x = try o.arena.of(u16, rows * dim);
            try o.l.m5.wideReadNorm(streams, d.ffn_read.read_logit, d.ffn_read.norm_w, x, rows, dim, ns, eps, o.stream);
            const h = try matMul(o, x, d.w1, rows, false);
            try o.l.m5.clampedRelu2(h, h, rows * d.w1.n, m.cfg.clamp_scale, o.stream);
            const upd = try matMulReduceBf16(o, m.tp, h, d.w2, rows);
            try o.l.m5.wideWrite(streams, upd, 0, d.ffn_write.write_logit, d.ffn_write.retention_logit, rows, dim, ns, mf, o.stream);
            continue;
        }

        // Capture pre-mixer shortcut MoE input before mixer updates streams.
        var x_sc: u64 = 0;
        if (bw.moe) |*moe| {
            x_sc = try o.arena.of(u16, rows * dim);
            try o.l.m5.wideReadNorm(streams, moe.shortcut_read.read_logit, moe.shortcut_read.norm_w, x_sc, rows, dim, ns, eps, o.stream);
        }

        // Mixer pass (GDP or Sparse MQA).
        {
            const m_mark = o.arena.mark();
            defer o.arena.release(m_mark);
            const x_attn = try o.arena.of(u16, rows * dim);
            try o.l.m5.wideReadNorm(streams, bw.attn_read.read_logit, bw.attn_read.norm_w, x_attn, rows, dim, ns, eps, o.stream);
            const mixer_out = if (bw.desc.mixer == .gdp)
                try runGdp(o, m, &bw.gdp.?, c, bw.desc.mixer_slot, x_attn, rows, save_snaps)
            else
                try runSparseMqa(o, m, &bw.sparse.?, m.cfg.dsa, c, bw.desc.mixer_slot, x_attn, rows, pos);
            try o.l.m5.wideWrite(streams, mixer_out, 0, bw.attn_write.write_logit, bw.attn_write.retention_logit, rows, dim, ns, mf, o.stream);
        }

        // Post-mixer Shortcut Latent MoE + shared expert write.
        if (bw.moe) |*moe| {
            const routed_out = try o.arena.of(u16, rows * dim);
            {
                const r_mark = o.arena.mark();
                defer o.arena.release(r_mark);
                const r_tmp = try runRoutedMoe(o, m, moe, x_sc, rows);
                if (o.stream != hip.counting) {
                    try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(@ptrFromInt(routed_out), @ptrFromInt(r_tmp), rows * dim * 2, o.stream));
                }
            }
            const x_ffn = try o.arena.of(u16, rows * dim);
            try o.l.m5.wideReadNorm(streams, moe.ffn_read.read_logit, moe.ffn_read.norm_w, x_ffn, rows, dim, ns, eps, o.stream);
            const shared_out = try runSharedExpert(o, m, moe, x_ffn, rows);
            try o.l.m5.wideWrite(streams, shared_out, routed_out, moe.ffn_write.write_logit, moe.ffn_write.retention_logit, rows, dim, ns, mf, o.stream);
        }
    }

    try o.l.m5.wideReadNorm(streams, m.readout.read_logit, m.readout.norm_w, h_out, rows, dim, ns, eps, o.stream);
}

/// Vocab-sharded LM head `h [rows, dim]` -> full `[rows, vocab]` BF16 logits.
pub fn logits(o: Ops, m: *const model.Model, h_bf16: u64, rows: usize) Error!Tensor {
    const local = try matMul(o, h_bf16, m.output, rows, false);
    if (m.tp == null) return .{ .ptr = local, .kind = .bf16 };
    const tp = m.tp.?;
    const full = try o.arena.of(u16, rows * m.cfg.vocab_size);
    if (o.stream != hip.counting) {
        for (0..rows) |r| {
            try tp.allGather(
                local + r * m.local_vocab * 2,
                full + r * m.cfg.vocab_size * 2,
                m.local_vocab,
                .bf16,
                o.stream,
            );
        }
    }
    return .{ .ptr = full, .kind = .bf16 };
}
