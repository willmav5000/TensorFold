//! Mistral 5 Pixtral image preprocessing: resize (max 1540, multiple of 28), CLIP normalize, and row-piece markers.
const std = @import("std");
const api = @import("engine_api");
const picture = @import("core").picture;
const cfg = @import("config.zig");

const Allocator = std.mem.Allocator;

pub const Error = picture.Error || error{ ImageTooSmall, ImageTokensExceeded };
pub const Size = struct { h: u32, w: u32 };

pub const patch: u32 = 14;
pub const merge: u32 = 2;
pub const step: u32 = patch * merge; // 28
pub const patch_width: u32 = 3 * patch * patch; // 588
pub const mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
pub const sd = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };
pub const rescale: f64 = 1.0 / 255.0;

/// Resize longer edge to at most `longest_edge` (keeping aspect ratio), then round each side up to a multiple of 28.
pub fn targetSize(height: u32, width: u32, longest_edge: u32) Error!Size {
    if (height == 0 or width == 0 or longest_edge == 0 or longest_edge > 1540) return error.ImageTooSmall;
    var h: u32 = height;
    var w: u32 = width;
    const long = @max(h, w);
    if (long > longest_edge) {
        const ratio = @as(f64, @floatFromInt(long)) / @as(f64, @floatFromInt(longest_edge));
        h = @intFromFloat(@floor(@as(f64, @floatFromInt(h)) / ratio));
        w = @intFromFloat(@floor(@as(f64, @floatFromInt(w)) / ratio));
    }
    if (h == 0 or w == 0) return error.ImageTooSmall;
    return .{ .h = roundUp(h), .w = roundUp(w) };
}

fn roundUp(n: u32) u32 {
    return (n + step - 1) / step * step;
}

/// Number of merged visual `[IMG]` tokens for a `(gh, gw)` patch grid.
pub fn tokens(gh: u32, gw: u32) u32 {
    return (gh / merge) * (gw / merge);
}

/// Decodes and preprocesses an image into Pixtral row pieces with `[IMG_BREAK]` and `[IMG_END]` separators.
pub fn prepare(io: std.Io, gpa: Allocator, bytes: []const u8, v: cfg.Vision, max_tokens: u32) Error!api.PreparedImage {
    var rgb = try picture.decode(io, gpa, bytes);
    defer rgb.deinit(gpa);
    return prepareRgb(gpa, rgb, picture.identity.ofBytes(0x4d35_0001, bytes), v, max_tokens);
}

pub fn prepareRgb(gpa: Allocator, rgb: picture.Rgb, bytes_hash: u64, v: cfg.Vision, max_tokens: u32) Error!api.PreparedImage {
    const limits = picture.effectiveLimits();
    if (rgb.width > limits.side or rgb.height > limits.side) return error.Oversized;
    try limits.fits(rgb.width, rgb.height);
    if (rgb.pixels.len != rgb.width * rgb.height * 3) return error.Invalid;

    const longest: u32 = @intCast(@min(v.max_image_size, 1540));
    const size = try targetSize(@intCast(rgb.height), @intCast(rgb.width), longest);
    const gh = size.h / patch;
    const gw = size.w / patch;
    const mh = gh / merge;
    const mw = gw / merge;
    const count = mh * mw;
    if (count == 0) return error.ImageTooSmall;
    if (count > max_tokens) return error.ImageTokensExceeded;

    const resized = try picture.resample.resize(gpa, .torch, .of(rgb.pixels, rgb.width, rgb.height), size.w, size.h);
    defer gpa.free(resized);
    const lut = picture.normalize.table(.fused, rescale, mean, sd);
    const out = try gpa.alloc(f32, @as(usize, gh) * gw * patch_width);
    errdefer gpa.free(out);
    for (0..gh) |py| for (0..gw) |px| for (0..3) |ch| for (0..patch) |y| for (0..patch) |x| {
        const val = resized[((py * patch + y) * size.w + px * patch + x) * 3 + ch];
        out[(py * gw + px) * patch_width + (ch * patch + y) * patch + x] = lut[ch][val];
    };

    // Emit one Piece per merged row so image_pieces places `[IMG]*mw [IMG_BREAK] ... [IMG]*mw [IMG_END]`.
    const pieces = try gpa.alloc(api.Piece, mh);
    const brk = try gpa.dupe(u32, &.{v.image_break_token_id});
    const end = try gpa.dupe(u32, &.{v.image_end_token_id});
    for (0..mh) |r| {
        pieces[r] = .{
            .pixels = if (r == 0) out else &.{},
            .gh = if (r == 0) gh else 0,
            .gw = if (r == 0) gw else 0,
            .tokens = mw,
            .after = if (r + 1 < mh) brk else end,
        };
    }

    return .{
        .pixels = out,
        .gh = gh,
        .gw = gw,
        .tokens = count,
        .hash = picture.identity.withGrid(bytes_hash, .{ gh, gw }),
        .frame = .{ .width = size.w, .height = size.h },
        .pieces = pieces,
    };
}

pub fn explain(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.ImageTooSmall => "Mistral 5 vision needs each image side to keep at least one pixel when scaled to 1540",
        error.ImageTokensExceeded => "the image exceeds this request's visual-token budget",
        else => picture.decoderProblem(err),
    };
}
