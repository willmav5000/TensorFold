//! Gate 5's records of the Flash Next Qwen-VL vision and 3D M-RoPE HIP kernels.
const Record = @import("hip_records.zig").Record;

pub const records = [_]Record{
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
    .{
        .launch = .{ .name = "Qwen vision tf_qvh_qkv_rope72", .symbol = "tf_qvh_qkv_rope72", .image = "qwen_vision", .threads = 128 },
        .usage = .{
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 34, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 22, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "Qwen vision tf_qvh_attention72", .symbol = "tf_qvh_attention72", .image = "qwen_vision", .threads = 64 },
        .usage = .{
            .{ .vgprs = 156, .sgprs = 32, .lds = 36864, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 156, .sgprs = 32, .lds = 36864, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 156, .sgprs = 32, .lds = 36864, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 155, .sgprs = 33, .lds = 36864, .private = 0, .bound = 64, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "Qwen vision tf_qvh_splice", .symbol = "tf_qvh_splice", .image = "qwen_vision", .threads = 256 },
        .usage = .{
            .{ .vgprs = 7, .sgprs = 17, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 6, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 6, .sgprs = 17, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 6, .sgprs = 15, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
};
