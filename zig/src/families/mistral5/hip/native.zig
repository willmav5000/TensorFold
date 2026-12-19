//! Mistral 5 (NemoChonk) native HIP server admission, open, and TP follower entry points.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const cfg = @import("../config.zig");
const loader = @import("load.zig");
const cache = @import("cache.zig");
const Engine = @import("engine.zig").Engine;
const M5Lanes = @import("lanes.zig").M5Lanes;
const vision = @import("vision.zig");
const worker = @import("worker.zig");

const Allocator = std.mem.Allocator;

pub const model_type = "mistral_large5";
pub const formats: []const []const u8 = &.{"mxfp4-bf16"};
pub const default_context: i64 = 16384;
pub const prefill_step: u32 = 0;
pub const mtp_max_drafts: u32 = cache.max_window - 1;
/// All dense GEMMs use BF16 denseGemm, which has native RDNA4 (gfx12) WMMA12 tiles.
pub const matrix_wmma12 = true;

pub const Loaded = struct {
    backend: lanes.backend.Backend,
    facts: lanes.Model,
    rows: u32,
    ctx: *anyopaque,
    deinit: *const fn (*anyopaque) void,
    streams: usize,
    startup: []const u8,
    offer: serve.Offer = .{},
};

const Owned = struct {
    gpa: Allocator,
    engine: *Engine,
    lanes: *M5Lanes,
    vis_offer: ?vision.Offer = null,
    startup: []u8,

    fn close(ptr: *anyopaque) void {
        const own: *Owned = @ptrCast(@alignCast(ptr));
        own.lanes.deinit();
        own.engine.deinit();
        own.gpa.free(own.startup);
        own.gpa.destroy(own);
    }
};

fn refuse(a: Allocator, problem: *[]const u8, comptime fmt: []const u8, args: anytype) error{Refused} {
    problem.* = std.fmt.allocPrint(a, fmt, args) catch fmt;
    return error.Refused;
}

fn gibs(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn cardRoom(gpa: Allocator, io: std.Io, dev: hip.Device) !u64 {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, dev.index);
    defer ctx.deinit();
    const pool = try hip.admission.budget(gpa, io, ctx);
    return pool.room(hip.usage(false).device);
}

fn checkFit(
    a: Allocator,
    gpa: Allocator,
    io: std.Io,
    dev: hip.Device,
    dir: []const u8,
    o: serve.Options,
    problem: *[]const u8,
) !struct { c: cfg.Config, streams: usize, chunk: usize, vis_limits: ?vision.Limits } {
    if (dev.caps.act != .bf16) {
        return refuse(a, problem, "Mistral 5 on HIP requires a GPU with native BF16 support", .{});
    }
    const c = cfg.Config.read(gpa, io, dir) catch |err| {
        return refuse(a, problem, "cannot read Mistral 5 params.json in {s} ({s})", .{ dir, @errorName(err) });
    };
    const with_mtp = c.mtp != null and dev.policy.mtp.drafts > 0;
    const with_vis = o.vision != null and c.vision != null;
    const vis_limits: ?vision.Limits = if (with_vis) blk: {
        const v = o.vision.?;
        break :blk .{
            .image_tokens = @intCast(@min(v.image_tokens, o.window)),
            .max_images = v.max_images,
            .image_share = v.image_share,
        };
    } else null;

    const weight_bytes = loader.estimateWeightBytes(&c, o.world, with_mtp, with_vis) catch |err| {
        return refuse(a, problem, "--tp {d} does not evenly shard Mistral 5 ({s})", .{ o.world, @errorName(err) });
    };
    const room = cardRoom(gpa, io, dev) catch |err| {
        return refuse(a, problem, "cannot query HIP device {d} memory ({s})", .{ dev.index, @errorName(err) });
    };

    const capacity = o.window + cache.max_window + 1;
    const trunk_l = cache.Layout.of(&c, o.world, capacity, c.n_sparse, c.n_gdp);
    const mtp_l = cache.Layout.of(&c, o.world, capacity, if (with_mtp) 1 else 0, 0);
    const vis_stream_bytes: u64 = if (vis_limits) |vl| @as(u64, vl.image_tokens) * c.dim * 2 else 0;
    const stream_bytes: u64 = trunk_l.total_bytes + trunk_l.snap_bytes * cache.max_window + mtp_l.total_bytes + vis_stream_bytes;
    const chunk: usize = @intCast(@min(@as(u32, 256), @max(@as(u32, 64), dev.policy.prefill_step)));
    const scratch_est: u64 = if (with_vis) (320 << 20) else (192 << 20);
    const need_one = weight_bytes + scratch_est + stream_bytes;

    if (room < need_one) {
        return refuse(
            a,
            problem,
            "Mistral 5 on {d} rank(s) needs ~{d:.2} GiB/rank ({d:.2} GiB weights + {d:.2} GiB cache/scratch at context {d}), but GPU {d} has {d:.2} GiB free",
            .{ o.world, gibs(need_one), gibs(weight_bytes), gibs(scratch_est + stream_bytes), o.window, dev.index, gibs(room) },
        );
    }

    const fit_streams: usize = @max(1, @min(o.streams, @as(usize, @intCast((room - weight_bytes - scratch_est) / @max(stream_bytes, 1)))));
    if (o.fixed and fit_streams < o.streams) {
        return refuse(a, problem, "GPU {d} fits {d} stream(s) of Mistral 5, fewer than requested --parallel {d}", .{ dev.index, fit_streams, o.streams });
    }
    return .{ .c = c, .streams = fit_streams, .chunk = chunk, .vis_limits = vis_limits };
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) !Loaded {
    const plan = try checkFit(a, gpa, io, dev, dir, o, problem);
    const with_mtp = plan.c.mtp != null and dev.policy.mtp.drafts > 0;
    const with_vis = plan.vis_limits != null;
    const capacity = o.window + cache.max_window + 1;

    const e = Engine.open(gpa, io, dir, .{
        .device = dev.index,
        .rank = o.rank,
        .world = o.world,
        .group = dev.group,
        .policy = dev.policy,
        .capacity = capacity,
        .chunk = plan.chunk,
        .streams = plan.streams,
        .with_mtp = with_mtp,
        .with_vision = with_vis,
        .image_tokens = if (plan.vis_limits) |vl| vl.image_tokens else 0,
        .max_images = if (plan.vis_limits) |vl| vl.max_images else 0,
    }) catch |err| {
        return refuse(a, problem, "failed to load Mistral 5 on HIP rank {d} ({s})", .{ o.rank, @errorName(err) });
    };
    errdefer e.deinit();

    const ml = try M5Lanes.init(gpa, e, plan.streams, plan.vis_limits);
    errdefer ml.deinit();
    if (dev.group) |g| ml.withLink(g.link());

    const own = try gpa.create(Owned);
    errdefer gpa.destroy(own);
    const startup = try std.fmt.allocPrint(
        gpa,
        "mistral5 hip rank {d}/{d}: {d:.2} GiB weights, ctx={d}, streams={d}, mtp={s}, vision={s}",
        .{
            o.rank,
            o.world,
            gibs(e.model.deviceBytes()),
            o.window,
            plan.streams,
            if (e.model.mtp != null and ml.drafts > 0) "on" else "off",
            if (e.model.vision != null) "on" else "off",
        },
    );
    errdefer gpa.free(startup);

    own.* = .{
        .gpa = gpa,
        .engine = e,
        .lanes = ml,
        .vis_offer = if (plan.vis_limits) |vl| vision.Offer.init(io, plan.c.vision.?, vl) else null,
        .startup = startup,
    };

    return .{
        .backend = ml.backend(),
        .facts = ml.facts(),
        .rows = cache.max_window,
        .ctx = own,
        .deinit = Owned.close,
        .streams = plan.streams,
        .startup = startup,
        .offer = .{
            .vision = if (own.vis_offer) |*vo| vo.asApi() else null,
        },
    };
}

pub fn follow(a: Allocator, gpa: Allocator, io: std.Io, dev: hip.Device, dir: []const u8, o: serve.Options, problem: *[]const u8) !void {
    const plan = try checkFit(a, gpa, io, dev, dir, o, problem);
    const with_mtp = plan.c.mtp != null and dev.policy.mtp.drafts > 0;
    const with_vis = plan.vis_limits != null;
    const capacity = o.window + cache.max_window + 1;

    const e = Engine.open(gpa, io, dir, .{
        .device = dev.index,
        .rank = o.rank,
        .world = o.world,
        .group = dev.group,
        .policy = dev.policy,
        .capacity = capacity,
        .chunk = plan.chunk,
        .streams = plan.streams,
        .with_mtp = with_mtp,
        .with_vision = with_vis,
        .image_tokens = if (plan.vis_limits) |vl| vl.image_tokens else 0,
        .max_images = if (plan.vis_limits) |vl| vl.max_images else 0,
    }) catch |err| {
        return refuse(a, problem, "failed to load Mistral 5 follower rank {d} ({s})", .{ o.rank, @errorName(err) });
    };
    defer e.deinit();

    const g = dev.group orelse return refuse(a, problem, "follower rank {d} has no TP group", .{o.rank});
    try worker.follow(gpa, e, g.link());
}
