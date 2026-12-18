//! Mistral 5 depth-3 MTP speculative head: Sparse MQA + Shortcut Latent MXFP4 MoE on a single residual stream.
const std = @import("std");
const hip = @import("hip");
const model = @import("model.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");

const Ops = hip.ops.Ops;
const Tensor = hip.ops.Tensor;

/// Runs `mtp_layers.0` on `rows` pairs `(next_tok_ids, prev_hidden)` at cache position `pos`.
/// Writes the post-`mtp_norm` hidden state `[rows, dim]` BF16 into `h_out`.
pub fn runStep(
    o: Ops,
    m: *const model.Model,
    mtp: *const model.MtpWeights,
    hc: *cache.StreamCache,
    ids_dev: u64,
    prev_h_bf16: u64,
    rows: usize,
    pos: usize,
    h_out: u64,
) forward.Error!void {
    const dim = m.cfg.dim;
    const eps = m.cfg.norm_eps;
    const dsa = m.cfg.mtp.?.dsa;

    // 1. Embed next tokens, RMSNorm both inputs, concatenate [e_norm, h_norm], project via mtp_linear.
    const x = try o.arena.of(u16, rows * dim);
    {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const emb = try forward.embedTokens(o, m, ids_dev, rows, &.{});
        const e_norm = try o.arena.of(u16, rows * dim);
        const h_norm = try o.arena.of(u16, rows * dim);
        try o.l.m5.rmsNormBf16(emb, mtp.norm_e_w, e_norm, rows, dim, eps, o.stream);
        try o.l.m5.rmsNormBf16(prev_h_bf16, mtp.norm_h_w, h_norm, rows, dim, eps, o.stream);
        const eh = try o.arena.of(u16, rows * 2 * dim);
        try o.l.m5.concat2Bf16(e_norm, h_norm, eh, rows, dim, o.stream);
        const x_tmp = try forward.matMul(o, eh, mtp.linear, rows, false);
        if (o.stream != hip.counting) {
            try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(@ptrFromInt(x), @ptrFromInt(x_tmp), rows * dim * 2, o.stream));
        }
    }

    // 2. Capture pre-attention shortcut MoE input from single residual stream x.
    const x_sc = try o.arena.of(u16, rows * dim);
    try o.l.m5.rmsNormBf16(x, mtp.shortcut_norm_w, x_sc, rows, dim, eps, o.stream);

    // 3. Sparse MQA + DSA on x -> x = x + attn_out.
    {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        const x_attn = try o.arena.of(u16, rows * dim);
        try o.l.m5.rmsNormBf16(x, mtp.attn_norm_w, x_attn, rows, dim, eps, o.stream);
        const attn_out = try forward.runSparseMqa(o, m, &mtp.sparse, dsa, hc, 0, x_attn, rows, pos);
        try o.l.m5.addBf16(x, attn_out, x, rows * dim, o.stream);
    }

    // 4. Routed MXFP4 MoE (from x_sc) + shared expert (from post-attn x) -> x = x + shared + routed.
    {
        const routed_out = try o.arena.of(u16, rows * dim);
        {
            const r_mark = o.arena.mark();
            defer o.arena.release(r_mark);
            const r_tmp = try forward.runRoutedMoe(o, m, &mtp.moe, x_sc, rows);
            if (o.stream != hip.counting) {
                try hip.runtime.check(o.l.r.api.hipMemcpyDtoDAsync(@ptrFromInt(routed_out), @ptrFromInt(r_tmp), rows * dim * 2, o.stream));
            }
        }
        const x_ffn = try o.arena.of(u16, rows * dim);
        try o.l.m5.rmsNormBf16(x, mtp.ffn_norm_w, x_ffn, rows, dim, eps, o.stream);
        const shared_out = try forward.runSharedExpert(o, m, &mtp.moe, x_ffn, rows);
        try o.l.m5.addBf16(x, shared_out, x, rows * dim, o.stream);
        try o.l.m5.addBf16(x, routed_out, x, rows * dim, o.stream);
    }

    // 5. Final MTP RMSNorm before shared lm_head (and next depth step).
    try o.l.m5.rmsNormBf16(x, mtp.out_norm_w, h_out, rows, dim, eps, o.stream);
}

/// Computes logits for MTP hidden state `h_bf16` via the shared `output.weight` head.
pub fn logits(o: Ops, m: *const model.Model, h_bf16: u64, rows: usize) forward.Error!Tensor {
    return forward.logits(o, m, h_bf16, rows);
}
