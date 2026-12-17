//! Resource record for tf_fn_idx_select; fn_cut_held is a device helper, not a separate launch.
const std = @import("std");
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

const U = limits.HipUsage;

fn row(vgprs: u32, sgprs: u32) U {
    return .{ .vgprs = vgprs, .sgprs = sgprs, .lds = 33928, .private = 0, .bound = 1024, .wave = 32 };
}

pub const records = [_]Record{
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_select", .symbol = "tf_fn_idx_select", .image = "flashnext", .threads = 1024 },
        .usage = .{ row(90, 107), row(90, 104), row(90, 104), row(90, 100) },
    },
    .{
        .launch = .{ .name = "flashnext tf_qk_mrope", .symbol = "tf_qk_mrope", .image = "ops", .threads = 256 },
        .usage = .{
            .{ .vgprs = 29, .sgprs = 31, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 35, .sgprs = 31, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 28, .sgprs = 31, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 28, .sgprs = 32, .lds = 16384, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_pool_mrope", .symbol = "tf_fn_idx_pool_mrope", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 17, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 17, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 17, .sgprs = 30, .lds = 1056, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
