//! Tensor-parallel follower loop (ranks > 0) for Mistral 5 on HIP: executes rank 0's steps in lockstep.
const std = @import("std");
const hip = @import("hip");
const Engine = @import("engine.zig").Engine;
const cache = @import("cache.zig");
const forward = @import("forward.zig");

const Allocator = std.mem.Allocator;

pub const Op = enum(u32) {
    stop = 0,
    begin = 1,
    vision_encode = 2,
    fill = 3,
    verify = 4,
    keep = 5,
    draft_absorb = 6,
    draft_step = 7,
    release = 8,
};

const FollowerLane = struct {
    slot: usize,
    trunk: *cache.StreamCache,
    mtp: ?*cache.StreamCache,
    last_h: hip.DeviceBuffer, // BF16 [max_window, dim]
    mtp_h: hip.DeviceBuffer, // BF16 [1, dim]
};

pub fn step(w: []const u32) error{ EmptyMessage, ShortMessage, UnknownStep }!Op {
    if (w.len == 0) return error.EmptyMessage;
    const op = std.enums.fromInt(Op, w[0]) orelse return error.UnknownStep;
    const need: usize = switch (op) {
        .stop => 1,
        .release => 2,
        .begin, .verify => 3,
        .keep, .draft_step, .draft_absorb => 4,
        .vision_encode, .fill => 5,
    };
    if (w.len < need) return error.ShortMessage;
    return op;
}

pub fn follow(gpa: Allocator, e: *Engine, link: hip.collective.Link) !void {
    var lanes: std.AutoHashMapUnmanaged(u32, *FollowerLane) = .empty;
    defer {
        var it = lanes.valueIterator();
        while (it.next()) |l| freeLane(gpa, e, l.*);
        lanes.deinit(gpa);
    }

    var msg: std.ArrayList(u32) = .empty;
    defer msg.deinit(gpa);
    var splices: std.ArrayList(forward.VisionSplice) = .empty;
    defer splices.deinit(gpa);

    const dim = e.model.cfg.dim;
    const row_bytes = dim * 2;

    while (true) {
        msg.clearRetainingCapacity();
        try link.recv(gpa, &msg);
        const w = msg.items;
        switch (try step(w)) {
            .stop => return,
            .begin => {
                const lane_id = w[1];
                const slot = w[2];
                if (lanes.fetchRemove(lane_id)) |kv| freeLane(gpa, e, kv.value);
                const leased = try e.lease(slot);
                errdefer e.unlease(slot);
                var last_h = try hip.DeviceBuffer.alloc(&e.driver, cache.max_window * row_bytes);
                errdefer last_h.free();
                var mtp_h = try hip.DeviceBuffer.alloc(&e.driver, row_bytes);
                errdefer mtp_h.free();
                const lane = try gpa.create(FollowerLane);
                lane.* = .{ .slot = slot, .trunk = leased.trunk, .mtp = leased.mtp, .last_h = last_h, .mtp_h = mtp_h };
                try lanes.put(gpa, lane_id, lane);
            },
            .vision_encode => {
                const lane = lanes.get(w[1]) orelse return error.UnknownStream;
                const gh: usize = w[2];
                const gw: usize = w[3];
                const tok_off: usize = w[4];
                const dst = e.visFeatBase(lane.slot) + tok_off * row_bytes;
                try e.encodeImage(null, gh, gw, dst);
            },
            .fill => {
                // Layout: [op, lane_id, last_flag, n_splices, n_tokens, splices(3*u32 each), tokens(n_tokens), mtp_next_len, mtp_next...]
                const lane = lanes.get(w[1]) orelse return error.UnknownStream;
                const is_last = w[2] != 0;
                const n_sp: usize = w[3];
                const n_tok: usize = w[4];
                var at: usize = 5;
                if (w.len < at + n_sp * 3 + n_tok + 1) return error.ShortMessage;
                splices.clearRetainingCapacity();
                for (0..n_sp) |_| {
                    const tok_off: usize = w[at + 2];
                    try splices.append(gpa, .{
                        .first_row = w[at],
                        .rows = w[at + 1],
                        .features = e.visFeatBase(lane.slot) + tok_off * row_bytes,
                    });
                    at += 3;
                }
                const tokens = w[at..][0..n_tok];
                at += n_tok;
                const mtp_n: usize = w[at];
                at += 1;
                if (w.len < at + mtp_n) return error.ShortMessage;
                const mtp_next = w[at..][0..mtp_n];
                const start_pos = lane.trunk.len;

                _ = try e.prefillChunk(lane.trunk, tokens, splices.items, is_last);
                if (lane.mtp) |hc| if (mtp_n > 0) {
                    _ = try e.mtpRun(hc, mtp_next, e.h_buf.base(), start_pos, e.mtp_h_buf.base(), false);
                };
                if (is_last) {
                    try hip.raw.copy(lane.last_h, 0, e.h_buf.base() + (n_tok - 1) * row_bytes, row_bytes, e.stream.handle);
                }
                try e.stream.synchronize();
            },
            .verify => {
                // Layout: [op, lane_id, n_tokens, tokens...]
                const lane = lanes.get(w[1]) orelse return error.UnknownStream;
                const n_tok: usize = w[2];
                if (w.len < 3 + n_tok) return error.ShortMessage;
                _ = try e.verifyWindow(lane.trunk, w[3..][0..n_tok]);
                try hip.raw.copy(lane.last_h, 0, e.h_buf.base(), n_tok * row_bytes, e.stream.handle);
                try e.stream.synchronize();
            },
            .keep => {
                const lane = lanes.get(w[1]) orelse return error.UnknownStream;
                try e.keepWindow(lane.trunk, w[2], w[3]);
                try e.stream.synchronize();
            },
            .draft_absorb => {
                // Layout: [op, lane_id, start_pos, n_follow, follow...]
                const lane = lanes.get(w[1]) orelse return error.UnknownStream;
                const start_pos: usize = w[2];
                const n_f: usize = w[3];
                if (w.len < 4 + n_f) return error.ShortMessage;
                if (lane.mtp) |hc| {
                    _ = try e.mtpRun(hc, w[4..][0..n_f], lane.last_h.base(), start_pos, e.mtp_h_buf.base(), true);
                    try hip.raw.copy(lane.mtp_h, 0, e.mtp_h_buf.base() + (n_f - 1) * row_bytes, row_bytes, e.stream.handle);
                }
                try e.stream.synchronize();
            },
            .draft_step => {
                // Layout: [op, lane_id, pos, token]
                const lane = lanes.get(w[1]) orelse return error.UnknownStream;
                const pos: usize = w[2];
                const tok = [_]u32{w[3]};
                if (lane.mtp) |hc| {
                    _ = try e.mtpRun(hc, &tok, lane.mtp_h.base(), pos, e.mtp_h_buf.base(), true);
                    try hip.raw.copy(lane.mtp_h, 0, e.mtp_h_buf.base(), row_bytes, e.stream.handle);
                }
                try e.stream.synchronize();
            },
            .release => {
                if (lanes.fetchRemove(w[1])) |kv| {
                    try e.stream.synchronize();
                    freeLane(gpa, e, kv.value);
                }
            },
        }
    }
}

fn freeLane(gpa: Allocator, e: *Engine, l: *FollowerLane) void {
    l.mtp_h.free();
    l.last_h.free();
    e.unlease(l.slot);
    gpa.destroy(l);
}
