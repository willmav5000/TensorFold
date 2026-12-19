//! Mistral 5 lane backend on HIP: chunked prefill, vision splice, speculative verify/keep, and depth-3 MTP.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const Engine = @import("engine.zig").Engine;
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const vision = @import("vision.zig");
const worker = @import("worker.zig");

const Allocator = std.mem.Allocator;
const be = lanes.backend;
const draw = serve.draw;

pub const ring = 1024;
pub const max_depth = cache.max_window - 1;

pub const Lane = struct {
    id: u32,
    slot: usize,
    trunk: *cache.StreamCache,
    mtp: ?*cache.StreamCache,
    last_h: hip.DeviceBuffer, // BF16 [max_window, dim]
    mtp_h: hip.DeviceBuffer, // BF16 [1, dim]
    fill_at: ?usize = 0,
    first_row: ?[]u16 = null,
    held: [max_depth]u32 = undefined,
    held_n: usize = 0,
    pending_rows: usize = 0,
    spans: []vision.Span = &.{},
};

pub const M5Lanes = struct {
    gpa: Allocator,
    e: *Engine,
    streams: usize,
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, *Lane) = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    link: ?hip.collective.Link = null,
    msg: std.ArrayList(u32) = .empty,
    splices: std.ArrayList(forward.VisionSplice) = .empty,
    next_id: u32 = 0,
    drafts: u32 = 0,
    prob_dev: hip.DeviceBuffer,
    vis_limits: ?vision.Limits = null,

    pub fn init(gpa: Allocator, e: *Engine, streams: usize, vis_limits: ?vision.Limits) !*M5Lanes {
        const f = try gpa.create(M5Lanes);
        errdefer gpa.destroy(f);
        var prob_dev = try hip.DeviceBuffer.alloc(&e.driver, 16);
        errdefer prob_dev.free();
        const d_cap: u32 = if (e.model.mtp != null) @min(@as(u32, max_depth), @as(u32, e.o.policy.mtp.drafts)) else 0;
        f.* = .{
            .gpa = gpa,
            .e = e,
            .streams = streams,
            .drafts = d_cap,
            .prob_dev = prob_dev,
            .vis_limits = vis_limits,
        };
        return f;
    }

    pub fn deinit(f: *M5Lanes) void {
        if (f.link != null) f.send(&.{@backingInt(worker.Op.stop)}) catch {};
        f.e.stream.synchronize() catch {};
        var it = f.lanes.valueIterator();
        while (it.next()) |l| f.freeLane(l.*);
        f.lanes.deinit(f.gpa);
        f.msg.deinit(f.gpa);
        f.splices.deinit(f.gpa);
        f.prob_dev.free();
        f.gpa.destroy(f);
    }

    pub fn withLink(f: *M5Lanes, link: hip.collective.Link) void {
        f.link = link;
    }

    pub fn send(f: *M5Lanes, words: []const u32) !void {
        if (f.e.stopped) return error.GroupStopped;
        if (f.link) |l| try l.send(words);
    }

    pub fn backend(f: *M5Lanes) be.Backend {
        return .{ .ptr = f, .first_before_draft = true, .vtable = &.{
            .prefill = prefillFn,
            .prefill_step = prefillStepFn,
            .first = firstFn,
            .first_masked = firstMaskedFn,
            .held = heldTokensFn,
            .queue = queueFn,
            .read = readFn,
            .verify = verifyFn,
            .keep = keepFn,
            .draft = draftFn,
            .tree = heldFn,
            .release = releaseFn,
        } };
    }

    pub fn facts(f: *const M5Lanes) lanes.Model {
        const drafting = f.e.model.mtp != null and f.drafts > 0;
        return .{
            .exact_width = cache.max_window,
            .first_copy_rows = cache.max_window,
            .gpu_tokens = false,
            .mtp = drafting,
            .speculate = drafting,
            .speculate_early = false,
            .drafts = f.drafts,
            .shared_mtp_cap = if (drafting) max_depth else 0,
            .hidden_rows = true,
            .batch_rows = @intCast(cache.max_window * f.streams),
            .max_streams = @intCast(f.streams),
            .draft_streams = drafting,
            .shared_heads = false,
        };
    }

    fn of(ptr: *anyopaque) *M5Lanes {
        const f: *M5Lanes = @ptrCast(@alignCast(ptr));
        serve.backend.bind(&f.e.ctx);
        return f;
    }

    fn take(f: *M5Lanes, token: u32) u64 {
        const at = f.next;
        f.drawn[at % ring] = token;
        f.next += 1;
        return at;
    }

    fn freeLane(f: *M5Lanes, l: *Lane) void {
        f.e.stream.synchronize() catch {};
        l.mtp_h.free();
        l.last_h.free();
        if (l.first_row) |r| f.gpa.free(r);
        if (l.spans.len > 0) f.gpa.free(l.spans);
        f.e.unlease(l.slot);
        f.gpa.destroy(l);
    }

    fn findFreeSlot(f: *const M5Lanes) !usize {
        for (f.e.in_use.items, 0..) |used, i| if (!used) return i;
        return error.NoFreeSlot;
    }

    fn begin(f: *M5Lanes, s: *lanes.Stream) !*Lane {
        const prompt = s.prompt();
        const total = prompt.len + s.max_new + cache.max_window + 1;
        if (prompt.len == 0 or total > f.e.o.capacity) return error.PromptTooLong;
        for (prompt) |t| if (t >= f.e.model.cfg.vocab_size) return error.InvalidToken;
        if (s.images.len > 0 and f.e.model.vision == null) return error.VisionDisabled;
        if (f.vis_limits) |lim| _ = try vision.validatePieces(lim, s.images, prompt.len);

        const gop = try f.lanes.getOrPut(f.gpa, s);
        if (gop.found_existing) f.freeLane(gop.value_ptr.*);
        errdefer f.lanes.removeByPtr(gop.key_ptr);

        const e = f.e;
        const slot = try f.findFreeSlot();
        const leased = try e.lease(slot);
        errdefer e.unlease(slot);

        const row_bytes = e.model.cfg.dim * 2;
        var last_h = try hip.DeviceBuffer.alloc(&e.driver, cache.max_window * row_bytes);
        errdefer last_h.free();
        var mtp_h = try hip.DeviceBuffer.alloc(&e.driver, row_bytes);
        errdefer mtp_h.free();

        const spans: []vision.Span = if (s.images.len > 0) try f.gpa.alloc(vision.Span, s.images.len) else &.{};
        errdefer if (spans.len > 0) f.gpa.free(spans);

        const lane = try f.gpa.create(Lane);
        lane.* = .{
            .id = f.next_id,
            .slot = slot,
            .trunk = leased.trunk,
            .mtp = leased.mtp,
            .last_h = last_h,
            .mtp_h = mtp_h,
            .fill_at = 0,
            .spans = spans,
        };
        f.next_id += 1;
        gop.value_ptr.* = lane;

        if (f.link != null) try f.send(&.{ @backingInt(worker.Op.begin), lane.id, @intCast(slot) });

        // Encode any visual images for this request into `e.visFeatBase(slot)` across all TP ranks.
        if (s.images.len > 0) {
            const feat_base = e.visFeatBase(slot);
            var tok_off: usize = 0;
            for (s.images, spans) |im, *sp| {
                if (im.pixels.len > 0) {
                    const packed_bf16 = try vision.packPatchesBf16(f.gpa, im.pixels, im.gh, im.gw);
                    defer f.gpa.free(packed_bf16);
                    if (f.link != null) {
                        try f.send(&.{
                            @backingInt(worker.Op.vision_encode),
                            lane.id,
                            im.gh,
                            im.gw,
                            @intCast(tok_off),
                        });
                    }
                    try e.encodeImage(packed_bf16, im.gh, im.gw, feat_base + tok_off * row_bytes);
                }
                sp.* = .{
                    .at = im.at,
                    .tokens = im.tokens,
                    .features = feat_base + tok_off * row_bytes,
                };
                tok_off += im.tokens;
            }
        }

        s.cached = 0;
        return lane;
    }

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        while (!try prefillStepFn(ptr, s, 0)) {}
    }

    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, _: u32) anyerror!bool {
        const f = of(ptr);
        if (s.isCancelled()) return error.Cancelled;
        const lane = if (f.lanes.get(s)) |l| (if (l.fill_at != null) l else try f.begin(s)) else try f.begin(s);
        const e = f.e;
        const prompt = s.prompt();
        const at = lane.fill_at.?;
        const to = @min(prompt.len, at + e.o.chunk);
        const rows = to - at;
        const is_last = to == prompt.len;
        const dim = e.model.cfg.dim;
        const row_bytes = dim * 2;
        const feat_base = if (e.model.vision != null) e.visFeatBase(lane.slot) else 0;

        f.splices.clearRetainingCapacity();
        for (lane.spans) |sp| {
            if (vision.intersect(sp, at, to, dim)) |vis_sp| {
                try f.splices.append(f.gpa, vis_sp);
            }
        }

        const mtp_n: usize = if (lane.mtp != null) (if (is_last) rows - 1 else rows) else 0;
        const mtp_next: []const u32 = if (mtp_n > 0) prompt[at + 1 ..][0..mtp_n] else &.{};

        if (f.link != null) {
            f.msg.clearRetainingCapacity();
            try f.msg.appendSlice(f.gpa, &.{
                @backingInt(worker.Op.fill),
                lane.id,
                @intFromBool(is_last),
                @intCast(f.splices.items.len),
                @intCast(rows),
            });
            for (f.splices.items) |vis_sp| {
                const tok_off: u32 = @intCast((vis_sp.features - feat_base) / row_bytes);
                try f.msg.appendSlice(f.gpa, &.{ @intCast(vis_sp.first_row), @intCast(vis_sp.rows), tok_off });
            }
            try f.msg.appendSlice(f.gpa, prompt[at..to]);
            try f.msg.append(f.gpa, @intCast(mtp_n));
            if (mtp_n > 0) try f.msg.appendSlice(f.gpa, mtp_next);
            try f.send(f.msg.items);
        }

        const start_pos = lane.trunk.len;
        const logits_opt = try e.prefillChunk(lane.trunk, prompt[at..to], f.splices.items, is_last);
        if (is_last) {
            // Draw token 0 before mtpRun resets e.arena (which holds logits_opt).
            try hip.raw.copy(lane.last_h, 0, e.h_buf.base() + (rows - 1) * row_bytes, row_bytes, e.stream.handle);
            if (s.grammar != null and lane.first_row == null) {
                lane.first_row = try f.gpa.alloc(u16, e.model.cfg.vocab_size);
            }

            var token: [1]u32 = undefined;
            try e.drawer.draw(
                e.ops(false),
                e.stream,
                logits_opt.?,
                &.{.{
                    .sampling = s.sampling,
                    .position = prompt.len,
                    .keep = if (s.grammar != null) lane.first_row else null,
                }},
                &token,
                false,
            );
            _ = f.take(token[0]);
        }
        if (lane.mtp) |hc| if (mtp_n > 0) {
            _ = try e.mtpRun(hc, mtp_next, e.h_buf.base(), start_pos, e.mtp_h_buf.base(), false);
        };
        try e.stream.synchronize();

        lane.fill_at = if (is_last) null else to;
        return is_last;
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const f = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        return f.next - 1;
    }

    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, bits: []const u32) anyerror!u64 {
        const f = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const lane = f.lanes.get(s) orelse return error.UnknownStream;
        const kept = lane.first_row orelse return error.StructuresUnsupported;
        const row = try f.gpa.dupe(u16, kept);
        defer f.gpa.free(row);
        return f.take(try f.e.drawer.drawHost(row, .{ .sampling = s.sampling, .position = position, .mask = bits }));
    }

    fn heldTokensFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const lane = of(ptr).lanes.get(s) orelse return error.UnknownStream;
        if (out.len > lane.held_n) return error.NoHeldDrafts;
        @memcpy(out, lane.held[0..out.len]);
    }

    fn queueFn(_: *anyopaque, _: *lanes.Stream, _: be.Feed, _: u64) anyerror!u64 {
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const f = of(ptr);
        if (handle >= f.next or f.next - handle > ring) return error.NoSuchToken;
        return f.drawn[handle % ring];
    }

    fn commitPending(f: *M5Lanes, lane: *Lane, kept: usize) !void {
        if (lane.pending_rows == 0) return;
        const verified = lane.pending_rows;
        if (f.link != null) try f.send(&.{ @backingInt(worker.Op.keep), lane.id, @intCast(verified), @intCast(kept) });
        try f.e.keepWindow(lane.trunk, verified, kept);
        lane.pending_rows = 0;
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const f = of(ptr);
        const e = f.e;
        const row_bytes = e.model.cfg.dim * 2;
        for (windows, out) |w, *v| {
            if (w.parents != null) return error.TreesNotBuilt;
            const lane = f.lanes.get(w.stream) orelse return error.UnknownStream;
            if (lane.pending_rows > 0) try f.commitPending(lane, lane.pending_rows);

            const n = w.rows();
            if (n > cache.max_window) return error.WindowTooWide;
            if (w.held > lane.held_n or (w.held > 0 and w.tokens.len > 0)) return error.NoHeldDrafts;

            var toks: [cache.max_window]u32 = undefined;
            toks[0] = w.pending;
            if (w.held > 0) @memcpy(toks[1..n], lane.held[0..w.held]) else @memcpy(toks[1..n], w.tokens);
            for (w.positions, 0..) |p, r| if (p != lane.trunk.len + 1 + r) return error.PositionMismatch;

            if (f.link != null) {
                f.msg.clearRetainingCapacity();
                try f.msg.appendSlice(f.gpa, &.{ @backingInt(worker.Op.verify), lane.id, @intCast(n) });
                try f.msg.appendSlice(f.gpa, toks[0..n]);
                try f.send(f.msg.items);
            }

            const logits = try e.verifyWindow(lane.trunk, toks[0..n]);
            try hip.raw.copy(lane.last_h, 0, e.h_buf.base(), n * row_bytes, e.stream.handle);

            var reqs: [cache.max_window]draw.Request = undefined;
            const words = if (w.masks.len > 0) w.masks.len / n else 0;
            for (w.positions, 0..) |p, r| {
                reqs[r] = .{ .sampling = w.stream.sampling, .position = p, .mask = w.masks[r * words ..][0..words] };
            }
            var drawn: [cache.max_window]u32 = undefined;
            try e.drawer.draw(e.ops(false), e.stream, logits, reqs[0..n], drawn[0..n], false);

            @memcpy(v.sampled[0..n], drawn[0..n]);
            @memcpy(v.drafts, if (w.held > 0) lane.held[0..w.held] else w.tokens);
            lane.held_n = 0;
            lane.pending_rows = n;
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const f = of(ptr);
        for (windows, paths) |w, path| {
            const lane = f.lanes.get(w.stream) orelse return error.UnknownStream;
            if (lane.pending_rows == 0) continue;
            if (path.len == 0 or path.len > lane.pending_rows) return error.BadKeep;
            try f.commitPending(lane, path.len);
        }
    }

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const f = of(ptr);
        const e = f.e;
        const row_bytes = e.model.cfg.dim * 2;
        for (requests) |r| {
            const lane = f.lanes.get(r.stream) orelse return error.UnknownStream;
            if (lane.pending_rows > 0) try f.commitPending(lane, if (r.rows) |kept| kept.len else lane.pending_rows);
            lane.held_n = 0;
            if (r.position != lane.trunk.len + 1) return error.PositionMismatch;
            const hc = lane.mtp orelse continue;

            var follow_buf: [cache.max_window]u32 = undefined;
            const follow: []const u32 = if (r.rows != null) r.follow else blk: {
                const tok = switch (r.first orelse return error.NoFirstToken) {
                    .handle => |at| f.drawn[at % ring],
                    .value => |v| v,
                };
                follow_buf[0] = tok;
                break :blk follow_buf[0..1];
            };
            const start = lane.trunk.len - follow.len;

            if (f.link != null) {
                f.msg.clearRetainingCapacity();
                try f.msg.appendSlice(f.gpa, &.{
                    @backingInt(worker.Op.draft_absorb),
                    lane.id,
                    @intCast(start),
                    @intCast(follow.len),
                });
                try f.msg.appendSlice(f.gpa, follow);
                try f.send(f.msg.items);
            }

            var logits = (try e.mtpRun(hc, follow, lane.last_h.base(), start, e.mtp_h_buf.base(), true)).?;
            try hip.raw.copy(lane.mtp_h, 0, e.mtp_h_buf.base() + (follow.len - 1) * row_bytes, row_bytes, e.stream.handle);

            const depth = @min(r.depth, max_depth);
            const stop_under: f32 = if (r.rows != null) @floatCast(e.o.policy.mtp.confidence) else 0.0;

            var d: usize = 0;
            while (d < depth) : (d += 1) {
                var tok: [1]u32 = undefined;
                if (stop_under > 0.0) {
                    try e.ops(false).tokenProb(logits, 1, e.model.cfg.vocab_size, 0, f.prob_dev.base());
                }
                try e.drawer.draw(e.ops(false), e.stream, logits, &.{.{ .sampling = null, .position = 0 }}, &tok, false);
                var prob: f32 = 1.0;
                if (stop_under > 0.0) {
                    try f.prob_dev.download(0, std.mem.asBytes(&prob));
                }
                lane.held[d] = tok[0];
                lane.held_n = d + 1;
                if (d + 1 == depth or prob < stop_under) break;

                const step_pos = lane.trunk.len + d;
                if (f.link != null) {
                    try f.send(&.{ @backingInt(worker.Op.draft_step), lane.id, @intCast(step_pos), tok[0] });
                }
                logits = (try e.mtpRun(hc, &tok, lane.mtp_h.base(), step_pos, e.mtp_h_buf.base(), true)).?;
                try hip.raw.copy(lane.mtp_h, 0, e.mtp_h_buf.base(), row_bytes, e.stream.handle);
            }
        }
    }

    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, _: Allocator) anyerror!?lanes.stream.Held {
        const lane = of(ptr).lanes.get(s) orelse return error.UnknownStream;
        return .{ .count = @intCast(lane.held_n) };
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const f = of(ptr);
        const kv = f.lanes.fetchRemove(s) orelse return;
        if (f.link != null) f.send(&.{ @backingInt(worker.Op.release), kv.value.id }) catch {};
        f.freeLane(kv.value);
    }
};
