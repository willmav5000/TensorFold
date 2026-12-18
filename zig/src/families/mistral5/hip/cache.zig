//! Per-stream device caches for Mistral 5: Sparse MQA KV + DSA indexer keys + 32 GDP recurrent states.
const std = @import("std");
const hip = @import("hip");
const cfg = @import("../config.zig");

/// Maximum tokens verified in one speculative decode window (1 pending + 3 MTP drafts).
pub const max_window: usize = 4;

/// Exact byte layout of one stream's cache slab (trunk or MTP).
pub const Layout = struct {
    capacity: usize,
    n_sparse: usize,
    n_gdp: usize,
    kv_dim: usize,
    idx_dim: usize,
    local_gdp_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    nh: usize,
    conv_hist: usize,

    k_layer_bytes: usize,
    v_layer_bytes: usize,
    ik_layer_bytes: usize,
    gdp_state_bytes: usize,
    q_conv_bytes: usize,
    k_conv_bytes: usize,
    v_conv_bytes: usize,
    gdp_layer_bytes: usize,
    total_bytes: usize,
    /// Bytes needed to snapshot all `n_gdp` states for one speculative window rollback.
    snap_bytes: usize,

    pub fn of(c: *const cfg.Config, world: usize, capacity: usize, n_sparse: usize, n_gdp: usize) Layout {
        const kv_dim = c.n_kv_heads * c.head_dim; // 256
        const idx_dim = c.dsa.head_dim; // 128
        const lh = c.gdp.n_qk_heads / world;
        const conv_hist = c.gdp.conv_kernel_size - 1; // 3

        const k_layer = align256(capacity * kv_dim * 2);
        const v_layer = align256(capacity * kv_dim * 2);
        const ik_layer = align256(capacity * idx_dim * 2);

        const gdp_state = align256(lh * c.gdp.qk_head_dim * c.gdp.v_head_dim * 4);
        const q_conv = align256(lh * c.gdp.qk_head_dim * conv_hist * 4);
        const k_conv = align256(lh * c.gdp.num_householder * c.gdp.qk_head_dim * conv_hist * 4);
        const v_conv = align256(lh * c.gdp.num_householder * c.gdp.v_head_dim * conv_hist * 4);
        const gdp_layer = gdp_state + q_conv + k_conv + v_conv;

        const kv_total = n_sparse * (k_layer + v_layer + ik_layer);
        const gdp_total = n_gdp * gdp_layer;
        return .{
            .capacity = capacity,
            .n_sparse = n_sparse,
            .n_gdp = n_gdp,
            .kv_dim = kv_dim,
            .idx_dim = idx_dim,
            .local_gdp_heads = lh,
            .qk_dim = c.gdp.qk_head_dim,
            .v_dim = c.gdp.v_head_dim,
            .nh = c.gdp.num_householder,
            .conv_hist = conv_hist,
            .k_layer_bytes = k_layer,
            .v_layer_bytes = v_layer,
            .ik_layer_bytes = ik_layer,
            .gdp_state_bytes = gdp_state,
            .q_conv_bytes = q_conv,
            .k_conv_bytes = k_conv,
            .v_conv_bytes = v_conv,
            .gdp_layer_bytes = gdp_layer,
            .total_bytes = kv_total + gdp_total,
            .snap_bytes = gdp_total,
        };
    }

    pub fn align256(n: usize) usize {
        return std.mem.alignForward(usize, n, 256);
    }

    pub fn kOff(l: Layout, slot: usize) usize {
        return slot * (l.k_layer_bytes + l.v_layer_bytes + l.ik_layer_bytes);
    }

    pub fn vOff(l: Layout, slot: usize) usize {
        return l.kOff(slot) + l.k_layer_bytes;
    }

    pub fn ikOff(l: Layout, slot: usize) usize {
        return l.vOff(slot) + l.v_layer_bytes;
    }

    pub fn gdpBaseOff(l: Layout) usize {
        return l.n_sparse * (l.k_layer_bytes + l.v_layer_bytes + l.ik_layer_bytes);
    }

    pub fn gdpOff(l: Layout, slot: usize) usize {
        return l.gdpBaseOff() + slot * l.gdp_layer_bytes;
    }
};

/// One stream's live KV/indexer/GDP cache + speculative window rollback snapshots.
pub const StreamCache = struct {
    layout: Layout,
    slab: hip.DeviceBuffer,
    /// `max_window` copies of the GDP block for exact rollback when `verify` keeps `1..max_window` rows.
    snaps: hip.DeviceBuffer,
    /// Committed token length in the cache.
    len: usize = 0,
    /// Slot index in the engine pool.
    id: u32 = 0,

    pub fn init(r: *const hip.Runtime, layout: Layout, with_snaps: bool, id: u32) !StreamCache {
        var slab = try hip.DeviceBuffer.alloc(r, layout.total_bytes);
        errdefer slab.free();
        const snap_total = if (with_snaps) layout.snap_bytes * max_window else 0;
        var snaps = try hip.DeviceBuffer.alloc(r, snap_total);
        errdefer snaps.free();
        return .{ .layout = layout, .slab = slab, .snaps = snaps, .len = 0, .id = id };
    }

    pub fn deinit(c: *StreamCache) void {
        c.snaps.free();
        c.slab.free();
        c.* = undefined;
    }

    pub fn reset(c: *StreamCache, stream: hip.abi.Stream) !void {
        c.len = 0;
        if (c.layout.n_gdp > 0) {
            const off = c.layout.gdpBaseOff();
            const gdp_bytes = c.layout.snap_bytes;
            if (gdp_bytes > 0 and stream != hip.counting) {
                try hip.runtime.check(c.slab.r.api.hipMemsetAsync(@ptrFromInt(c.slab.base() + off), 0, gdp_bytes, stream));
            }
        }
    }

    pub fn kPtr(c: *const StreamCache, slot: usize) u64 {
        return c.slab.base() + c.layout.kOff(slot);
    }

    pub fn vPtr(c: *const StreamCache, slot: usize) u64 {
        return c.slab.base() + c.layout.vOff(slot);
    }

    pub fn ikPtr(c: *const StreamCache, slot: usize) u64 {
        return c.slab.base() + c.layout.ikOff(slot);
    }

    pub fn gdpStatePtr(c: *const StreamCache, slot: usize) u64 {
        return c.slab.base() + c.layout.gdpOff(slot);
    }

    pub fn qConvPtr(c: *const StreamCache, slot: usize) u64 {
        return c.gdpStatePtr(slot) + c.layout.gdp_state_bytes;
    }

    pub fn kConvPtr(c: *const StreamCache, slot: usize) u64 {
        return c.qConvPtr(slot) + c.layout.q_conv_bytes;
    }

    pub fn vConvPtr(c: *const StreamCache, slot: usize) u64 {
        return c.kConvPtr(slot) + c.layout.k_conv_bytes;
    }

    /// Snapshot one GDP layer's state + conv buffers into slot `step` (`0..max_window-1`).
    pub fn saveLayerSnap(c: *const StreamCache, slot: usize, step: usize, stream: hip.abi.Stream) !void {
        if (c.layout.gdp_layer_bytes == 0 or c.snaps.len == 0) return;
        const src = c.gdpStatePtr(slot);
        const dst_off = step * c.layout.snap_bytes + slot * c.layout.gdp_layer_bytes;
        try hip.raw.copy(c.snaps, dst_off, src, c.layout.gdp_layer_bytes, stream);
    }

    /// Snapshot current GDP state block into slot `step` (`0..max_window-1`).
    pub fn saveSnap(c: *const StreamCache, step: usize, stream: hip.abi.Stream) !void {
        if (c.layout.snap_bytes == 0 or c.snaps.len == 0) return;
        const src = c.slab.base() + c.layout.gdpBaseOff();
        try hip.raw.copy(c.snaps, step * c.layout.snap_bytes, src, c.layout.snap_bytes, stream);
    }

    /// Restore GDP state block from slot `step` (`0..max_window-1`).
    pub fn restoreSnap(c: *const StreamCache, step: usize, stream: hip.abi.Stream) !void {
        if (c.layout.snap_bytes == 0 or c.snaps.len == 0) return;
        const src = c.snaps.base() + step * c.layout.snap_bytes;
        try hip.raw.copy(c.slab, c.layout.gdpBaseOff(), src, c.layout.snap_bytes, stream);
    }
};
