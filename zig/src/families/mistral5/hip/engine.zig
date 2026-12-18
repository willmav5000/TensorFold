//! Mistral 5 HIP engine: owns device context, launcher, weights, scratch arena, caches, and token drawer.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const serve = @import("hip_serve");
const cfg = @import("../config.zig");
const model = @import("model.zig");
const loader = @import("load.zig");
const cache = @import("cache.zig");
const forward = @import("forward.zig");
const mtp = @import("mtp.zig");
const vision = @import("vision.zig");

const Allocator = std.mem.Allocator;

pub const Options = struct {
    device: c_int = 0,
    rank: usize = 0,
    world: usize = 1,
    group: ?hip.collective.Group = null,
    startup: ?*hip.Startup = null,
    policy: hip.Policy = .{},
    capacity: usize = 16384,
    chunk: usize = 256,
    streams: usize = 1,
    with_mtp: bool = true,
    with_vision: bool = false,
    image_tokens: u32 = 3072,
    max_images: u32 = 4,
};

pub const Engine = struct {
    gpa: Allocator,
    io: std.Io,
    driver: hip.Runtime,
    ctx: hip.Context,
    lib: hip.Launcher,
    stream: hip.Stream,
    comm: ?hip.collective.Comm = null,
    o: Options,
    model: model.Model,
    arena: hip.Arena,
    drawer: serve.draw.Drawer,
    ids_dev: hip.DeviceBuffer,
    h_buf: hip.DeviceBuffer,
    mtp_h_buf: hip.DeviceBuffer,
    vis_patch_buf: hip.DeviceBuffer,
    vis_feat_buf: hip.DeviceBuffer,
    trunk_layout: cache.Layout,
    mtp_layout: cache.Layout,
    pool: std.ArrayList(cache.StreamCache) = .empty,
    mtp_pool: std.ArrayList(cache.StreamCache) = .empty,
    in_use: std.ArrayList(bool) = .empty,
    stopped: bool = false,

    pub fn open(gpa: Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        var own: hip.Startup = .{ .link = if (o.world > 1) (o.group orelse return error.NoGroup).link() else null };
        var with = o;
        with.startup = o.startup orelse &own;
        return init(gpa, io, dir, with) catch |err| {
            with.startup.?.failed(err);
            return err;
        };
    }

    pub fn init(gpa: Allocator, io: std.Io, dir: []const u8, o: Options) !*Engine {
        var own: hip.Startup = .{ .link = if (o.world > 1) (o.group orelse return error.NoGroup).link() else null };
        const steps = o.startup orelse &own;

        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        e.* = .{
            .gpa = gpa,
            .io = io,
            .driver = undefined,
            .ctx = undefined,
            .lib = undefined,
            .stream = undefined,
            .o = o,
            .model = undefined,
            .arena = undefined,
            .drawer = undefined,
            .ids_dev = undefined,
            .h_buf = undefined,
            .mtp_h_buf = undefined,
            .vis_patch_buf = undefined,
            .vis_feat_buf = undefined,
            .trunk_layout = undefined,
            .mtp_layout = undefined,
        };

        e.driver = try hip.Runtime.open();
        errdefer e.driver.close();
        e.ctx = try hip.Context.init(&e.driver, o.device);
        errdefer e.ctx.deinit();
        const caps = try hip.Device.kernelCaps(&e.driver, o.device);
        if (caps.act != .bf16) return error.Bf16Required;

        e.lib = try hip.Launcher.load(&e.driver, o.policy.choices(), hip.kernels.images);
        errdefer e.lib.unload();
        e.stream = try hip.Stream.init(&e.driver);
        errdefer e.stream.deinit();

        _ = try steps.done(.{ 0, 0 }, .first);
        if (o.world > 1) e.comm = try (o.group orelse return error.NoGroup).open();
        errdefer if (e.comm) |c| c.close();
        _ = try steps.done(.{ 0, 0 }, .first);

        const c = try cfg.Config.read(gpa, io, dir);
        var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        defer ck.close();

        e.model = try loader.load(gpa, &e.driver, &ck, &c, .{
            .rank = o.rank,
            .world = o.world,
            .load_mtp = o.with_mtp,
            .load_vision = o.with_vision,
        });
        errdefer e.model.deinit(gpa);
        e.model.tp = e.comm;

        _ = try steps.done(.{ 0, 0 }, .first);

        const has_mtp = e.model.mtp != null;
        const has_vis = e.model.vision != null;
        e.trunk_layout = cache.Layout.of(&c, o.world, o.capacity, c.n_sparse, c.n_gdp);
        e.mtp_layout = cache.Layout.of(&c, o.world, o.capacity, if (has_mtp) 1 else 0, 0);

        const arena_bytes = try e.measureArena(has_vis);
        e.arena = try hip.Arena.init(&e.driver, arena_bytes);
        errdefer e.arena.deinit();

        const max_rows = @max(o.chunk, cache.max_window);
        e.drawer = try serve.draw.Drawer.init(gpa, &e.driver, .bf16, c.vocab_size, cache.max_window);
        errdefer e.drawer.deinit();

        e.ids_dev = try hip.DeviceBuffer.alloc(&e.driver, max_rows * 4);
        errdefer e.ids_dev.free();
        e.h_buf = try hip.DeviceBuffer.alloc(&e.driver, max_rows * c.dim * 2);
        errdefer e.h_buf.free();
        e.mtp_h_buf = try hip.DeviceBuffer.alloc(&e.driver, if (has_mtp) max_rows * c.dim * 2 else 0);
        errdefer e.mtp_h_buf.free();

        const vis_patch_bytes: usize = if (has_vis) 110 * 110 * 640 * 2 else 0;
        e.vis_patch_buf = try hip.DeviceBuffer.alloc(&e.driver, vis_patch_bytes);
        errdefer e.vis_patch_buf.free();
        const vis_feat_bytes: usize = if (has_vis) o.streams * @as(usize, o.image_tokens) * c.dim * 2 else 0;
        e.vis_feat_buf = try hip.DeviceBuffer.alloc(&e.driver, vis_feat_bytes);
        errdefer e.vis_feat_buf.free();

        // Pre-allocate stream cache slots.
        try e.pool.ensureTotalCapacityPrecise(gpa, o.streams);
        try e.in_use.ensureTotalCapacityPrecise(gpa, o.streams);
        if (has_mtp) try e.mtp_pool.ensureTotalCapacityPrecise(gpa, o.streams);
        errdefer e.freePools();

        for (0..o.streams) |i| {
            e.pool.appendAssumeCapacity(try cache.StreamCache.init(&e.driver, e.trunk_layout, true, @intCast(i)));
            if (has_mtp) {
                e.mtp_pool.appendAssumeCapacity(try cache.StreamCache.init(&e.driver, e.mtp_layout, false, @intCast(i)));
            }
            e.in_use.appendAssumeCapacity(false);
        }

        _ = try steps.done(.{ 0, 0 }, .first);
        return e;
    }

    fn freePools(e: *Engine) void {
        for (e.pool.items) |*sc| sc.deinit();
        for (e.mtp_pool.items) |*sc| sc.deinit();
        e.pool.deinit(e.gpa);
        e.mtp_pool.deinit(e.gpa);
        e.in_use.deinit(e.gpa);
    }

    pub fn deinit(e: *Engine) void {
        e.stream.synchronize() catch {};
        e.freePools();
        e.vis_feat_buf.free();
        e.vis_patch_buf.free();
        e.mtp_h_buf.free();
        e.h_buf.free();
        e.ids_dev.free();
        e.drawer.deinit();
        e.arena.deinit();
        e.model.deinit(e.gpa);
        if (e.comm) |c| c.close();
        e.stream.deinit();
        e.lib.unload();
        e.ctx.deinit();
        e.driver.close();
        e.gpa.destroy(e);
    }

    fn measureArena(e: *const Engine, has_vis: bool) !usize {
        var dry = hip.Arena.counting();
        const o: hip.ops.Ops = .{ .l = &e.lib, .bf16 = true, .stream = hip.counting, .arena = &dry };
        var fake_cache: cache.StreamCache = .{
            .layout = e.trunk_layout,
            .slab = .{ .r = &e.driver, .ptr = @ptrFromInt(0x10000), .len = e.trunk_layout.total_bytes },
            .snaps = .{ .r = &e.driver, .ptr = null, .len = 0 },
        };
        const pos = if (e.o.capacity > e.o.chunk) e.o.capacity - e.o.chunk else 0;
        try forward.runTrunk(o, &e.model, &fake_cache, 0x10000, e.o.chunk, pos, &.{}, false, 0x20000);
        _ = try forward.logits(o, &e.model, 0x20000, cache.max_window);
        var peak = dry.peak;

        if (has_vis) {
            var vdry = hip.Arena.counting();
            const vo: hip.ops.Ops = .{ .l = &e.lib, .bf16 = true, .stream = hip.counting, .arena = &vdry };
            try vision.runTower(vo, &e.model, 0x10000, 110, 110, 0x20000);
            peak = @max(peak, vdry.peak);
        }
        return std.mem.alignForward(usize, peak + (16 << 20), 1 << 20);
    }

    pub fn ops(e: *Engine, prefill: bool) hip.ops.Ops {
        return .{ .l = &e.lib, .bf16 = true, .stream = e.stream.handle, .arena = &e.arena, .prefill = prefill };
    }

    pub fn lease(e: *Engine, slot: usize) !struct { trunk: *cache.StreamCache, mtp: ?*cache.StreamCache } {
        if (slot >= e.pool.items.len or e.in_use.items[slot]) return error.SlotBusy;
        e.in_use.items[slot] = true;
        try e.pool.items[slot].reset(e.stream.handle);
        const mc: ?*cache.StreamCache = if (e.mtp_pool.items.len > slot) blk: {
            try e.mtp_pool.items[slot].reset(e.stream.handle);
            break :blk &e.mtp_pool.items[slot];
        } else null;
        return .{ .trunk = &e.pool.items[slot], .mtp = mc };
    }

    pub fn unlease(e: *Engine, slot: usize) void {
        if (slot < e.in_use.items.len) e.in_use.items[slot] = false;
    }

    pub fn visFeatBase(e: *const Engine, slot: usize) u64 {
        return e.vis_feat_buf.base() + slot * @as(usize, e.o.image_tokens) * e.model.cfg.dim * 2;
    }

    /// Uploads packed BF16 patches on rank 0, broadcasts to all ranks under TP, and runs the vision tower.
    pub fn encodeImage(e: *Engine, patches_host: ?[]const u16, gh: usize, gw: usize, out_feat_ptr: u64) !void {
        const count = gh * gw * 640;
        if (patches_host) |p| {
            if (p.len != count) return error.BadImagePatches;
            try e.vis_patch_buf.upload(0, std.mem.sliceAsBytes(p));
        }
        if (e.comm) |c| {
            try c.broadcast(e.vis_patch_buf.base(), e.vis_patch_buf.base(), count, .bf16, 0, e.stream.handle);
        }
        e.arena.reset();
        try vision.runTower(e.ops(true), &e.model, e.vis_patch_buf.base(), gh, gw, out_feat_ptr);
        try e.stream.synchronize();
    }

    /// Runs a prompt chunk `[pos .. pos + tokens.len)`. Leaves trunk hidden states in `e.h_buf`.
    pub fn prefillChunk(
        e: *Engine,
        sc: *cache.StreamCache,
        tokens: []const u32,
        splices: []const forward.VisionSplice,
        need_logits: bool,
    ) !?hip.ops.Tensor {
        if (tokens.len == 0 or tokens.len > e.o.chunk) return error.BadShape;
        try e.ids_dev.upload(0, std.mem.sliceAsBytes(tokens));
        e.arena.reset();
        const o = e.ops(true);
        try forward.runTrunk(o, &e.model, sc, e.ids_dev.base(), tokens.len, sc.len, splices, false, e.h_buf.base());
        sc.len += tokens.len;
        if (!need_logits) return null;
        const last_h = e.h_buf.base() + (tokens.len - 1) * e.model.cfg.dim * 2;
        return try forward.logits(o, &e.model, last_h, 1);
    }

    /// Runs a decode or speculative verify window (`1..max_window` tokens). Returns full `[rows, vocab]` logits.
    pub fn verifyWindow(e: *Engine, sc: *cache.StreamCache, tokens: []const u32) !hip.ops.Tensor {
        if (tokens.len == 0 or tokens.len > cache.max_window) return error.WindowTooWide;
        try e.ids_dev.upload(0, std.mem.sliceAsBytes(tokens));
        e.arena.reset();
        const o = e.ops(false);
        const save_snaps = tokens.len > 1;
        try forward.runTrunk(o, &e.model, sc, e.ids_dev.base(), tokens.len, sc.len, &.{}, save_snaps, e.h_buf.base());
        return try forward.logits(o, &e.model, e.h_buf.base(), tokens.len);
    }

    /// Commits `kept` rows of a `verified`-row window, rolling back GDP state if `kept < verified`.
    pub fn keepWindow(e: *Engine, sc: *cache.StreamCache, verified: usize, kept: usize) !void {
        if (kept == 0 or kept > verified) return error.BadKeep;
        if (kept < verified) {
            try sc.restoreSnap(kept - 1, e.stream.handle);
        }
        sc.len += kept;
    }

    /// Runs one MTP step (prefill absorb or decode chain) at MTP cache position `pos`.
    pub fn mtpRun(
        e: *Engine,
        hc: *cache.StreamCache,
        tokens: []const u32,
        prev_h_ptr: u64,
        pos: usize,
        out_h_ptr: u64,
        need_logits: bool,
    ) !?hip.ops.Tensor {
        const mw = &(e.model.mtp orelse return null);
        if (tokens.len == 0) return null;
        try e.ids_dev.upload(0, std.mem.sliceAsBytes(tokens));
        e.arena.reset();
        const o = e.ops(tokens.len > cache.max_window);
        try mtp.runStep(o, &e.model, mw, hc, e.ids_dev.base(), prev_h_ptr, tokens.len, pos, out_h_ptr);
        hc.len = pos + tokens.len;
        if (!need_logits) return null;
        const last_h = out_h_ptr + (tokens.len - 1) * e.model.cfg.dim * 2;
        return try mtp.logits(o, &e.model, last_h, 1);
    }
};
