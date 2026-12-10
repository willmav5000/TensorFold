//! A family-side helper: a typed image tower (`c.image_token`, `limits`, `prepare`, `explain`) as an api.Vision.
const std = @import("std");
const api = @import("engine_api");

/// `tower` is an optional pointer to the tower; null gives null (text only). The host never calls this.
pub fn offer(tower: anytype) ?api.Vision {
    const x = tower orelse return null;
    const T = @typeInfo(@TypeOf(x)).pointer.child;
    const prepare = struct {
        fn f(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
            const t: *T = @ptrCast(@alignCast(ctx));
            const p = try t.prepare(a, bytes, max_tokens);
            return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
        }
    }.f;
    var out: api.Vision = .{
        .ctx = x,
        .prepare = prepare,
        .image_token = x.c.image_token,
        .image_tokens = x.limits.image_tokens,
        .max_images = x.limits.max_images,
        .image_share = if (comptime @hasField(@TypeOf(x.limits), "image_share")) x.limits.image_share else .request,
        .explain = T.explain,
    };
    if (comptime @hasField(T, "markers")) {
        out.markers = &x.markers;
    } else {
        // A marker-free template still reserves its image placeholder against literal request text.
        out.markers = @as(*const [1]u32, @ptrCast(&x.c.image_token));
    }
    if (comptime @hasDecl(T, "part_type")) out.part_type = T.part_type;
    if (comptime @hasDecl(T, "prepareVideo")) if (x.video_ids) |*vm| {
        out.video = .{
            .prepare = Video(T).prepare,
            .video_token = vm[1],
            .group_open = vm[0],
            .group_close = vm[2],
            .markers = vm,
            .video_tokens = x.limits.video_tokens,
            .max_videos = x.limits.max_videos,
            .max_frames = x.limits.max_frames,
        };
        if (comptime @hasDecl(T, "video_time_first")) out.video.?.time_first = vm[1];
        if (comptime @hasDecl(T, "video_groups_replace_markers")) out.video.?.groups_replace_markers = true;
    };
    return out;
}

/// Adapts a family tower's `prepareVideo` to `api.VideoSource` / `api.PreparedVideo`.
fn Video(comptime T: type) type {
    return struct {
        src: api.VideoSource,

        fn decode(c: *anyopaque, indices: []const u32, sink: *T.video.Sink) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(c));
            const into = struct {
                fn take(s: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
                    const g: *T.video.Sink = @ptrCast(@alignCast(s));
                    try g.take(k, rgb, w, h, stride);
                }
            }.take;
            try self.src.decode(self.src.ctx, indices, .{ .ctx = sink, .take = into });
        }

        fn prepare(ctx: *anyopaque, a: std.mem.Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
            const t: *T = @ptrCast(@alignCast(ctx));
            var ad: @This() = .{ .src = src };
            const s: T.video.Source = .{ .frames = src.frames, .rate_num = src.rate_num, .rate_den = src.rate_den, .width = src.width, .height = src.height, .ctx = &ad, .decode = decode };
            const p = try t.prepareVideo(a, s, max_tokens, max_frames);
            const groups = try a.alloc(api.PreparedImage, p.groups.len);
            for (groups, p.groups) |*g, q| g.* = .{ .pixels = q.pixels, .gh = q.gh, .gw = q.gw, .tokens = q.tokens, .hash = q.hash };
            return .{ .groups = groups, .times = p.times };
        }
    };
}

test "a marker-free image offer reserves its placeholder without adding wrapper tokens" {
    const Tower = struct {
        pub const part_type = "image";
        c: struct { image_token: u32 } = .{ .image_token = 57 },
        limits: struct { image_tokens: u32, max_images: u32 } = .{ .image_tokens = 64, .max_images = 2 },
        pub fn prepare(_: *@This(), _: std.mem.Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        pub fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    var tower: Tower = .{};
    const v = offer(@as(?*Tower, &tower)).?;
    try std.testing.expectEqualSlices(u32, &.{57}, v.markers);
    try std.testing.expectEqual(@as(u32, 57), v.image_token);
    try std.testing.expectEqualStrings("image", v.part_type);
    try std.testing.expect(v.wrap == null);
    try std.testing.expect(v.markers.ptr == @as([*]const u32, @ptrCast(&tower.c.image_token)));
    try std.testing.expect(offer(@as(?*Tower, null)) == null);
}

test "a tower with markers offers them, and its limits reach the host" {
    const Tower = struct {
        c: struct { image_token: u32 } = .{ .image_token = 9 },
        limits: struct { image_tokens: u32, max_images: u32 } = .{ .image_tokens = 256, .max_images = 3 },
        markers: [3]u32 = .{ 8, 9, 10 },
        pub fn prepare(_: *@This(), _: std.mem.Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        pub fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    var tower: Tower = .{};
    const v = offer(@as(?*Tower, &tower)).?;
    try std.testing.expectEqualSlices(u32, &.{ 8, 9, 10 }, v.markers);
    try std.testing.expectEqual(@as(u32, 256), v.image_tokens);
    try std.testing.expectEqual(@as(u32, 3), v.max_images);
    try std.testing.expect(v.video == null);
}

test "a tower with video_ids and prepareVideo exposes api.VideoOffer with Qwen time-first markers" {
    const core = @import("core");
    const Tower = struct {
        pub const video = core.qwen_vl.video;
        pub const video_time_first = true;
        pub const video_groups_replace_markers = true;
        c: struct { image_token: u32 } = .{ .image_token = 50 },
        limits: api.VisionOpen = .{ .image_tokens = 1024, .max_images = 4, .video_tokens = 8192, .max_videos = 2, .max_frames = 64 },
        markers: [3]u32 = .{ 48, 50, 49 },
        video_ids: ?[3]u32 = .{ 48, 51, 49 },
        pub fn prepare(_: *@This(), _: std.mem.Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        pub fn prepareVideo(_: *@This(), _: std.mem.Allocator, _: video.Source, _: u32, _: u32) !video.Prepared {
            return error.Unused;
        }
        pub fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    var tower: Tower = .{};
    const v = offer(@as(?*Tower, &tower)).?;
    const vo = v.video.?;
    try std.testing.expectEqual(@as(u32, 51), vo.video_token);
    try std.testing.expectEqual(@as(u32, 48), vo.group_open);
    try std.testing.expectEqual(@as(u32, 49), vo.group_close);
    try std.testing.expectEqual(@as(?u32, 51), vo.time_first);
    try std.testing.expect(vo.groups_replace_markers);
    try std.testing.expectEqualSlices(u32, &.{ 48, 51, 49 }, vo.markers);
    try std.testing.expectEqual(@as(u32, 8192), vo.video_tokens);
    try std.testing.expectEqual(@as(u32, 2), vo.max_videos);
    try std.testing.expectEqual(@as(u32, 64), vo.max_frames);
}
