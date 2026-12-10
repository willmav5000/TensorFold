//! Flash Next HIP multimodal vision: Qwen-VL image & video tower on rank 0, M-RoPE layouts, and per-lane media state.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const api = @import("engine_api");
const lanes = @import("lanes");
const shared = @import("qwen_hip_vision");
const cancels = @import("hip_serve").cancel;

const vl = core.qwen_vl;
const Allocator = std.mem.Allocator;
const CancelCheck = lanes.stream.CancelCheck;

/// Validates `--vision` image and video limits before device work.
pub fn checkLimits(l: api.VisionOpen) !void {
    if (l.image_tokens == 0 or l.image_tokens > shared.max_patches / 4 or l.max_images == 0 or l.max_images > 64)
        return error.BadImageLimits;
    if (l.video_tokens > 262144 or l.max_videos > 16 or l.max_frames > vl.video.max_frames)
        return error.BadImageLimits;
}

/// Spans a prompt may hold: its images, plus one span per pair of sampled video frames.
pub fn maxRuns(l: api.VisionOpen) usize {
    return l.max_images + @as(usize, l.max_videos) * ((@as(usize, l.max_frames) + 1) / 2);
}

/// Total vision rows a prompt may hold: images plus videos.
pub fn maxRows(l: api.VisionOpen) usize {
    return @as(usize, l.image_tokens) + l.video_tokens;
}

/// One encoded image or video-pair span inside a prompt.
pub const Run = struct {
    at: u32,
    gh: u32,
    gw: u32,

    pub fn tokens(r: Run) usize {
        return @as(usize, r.gh / 2) * (r.gw / 2);
    }

    pub fn patches(r: Run) usize {
        return @as(usize, r.gh) * r.gw;
    }
};

/// Host-side multimodal layout for one prompt: feature source map, 3D M-RoPE positions, and decode shift.
pub const Plan = struct {
    a: Allocator,
    runs: []Run,
    src: []i32,
    pos: []i32,
    delta: i32,
    rows: usize,

    pub fn init(a: Allocator, n: usize, runs: []const Run, l: api.VisionOpen) !Plan {
        try checkLimits(l);
        if (n == 0 or n > std.math.maxInt(i32) / 3 or runs.len == 0 or runs.len > maxRuns(l))
            return error.BadImageCount;
        var end: usize = 0;
        var rows: usize = 0;
        for (runs) |r| {
            if (r.gh == 0 or r.gw == 0 or r.gh > 4096 or r.gw > 4096 or r.gh % 2 != 0 or r.gw % 2 != 0 or
                r.patches() > shared.max_patches or r.tokens() > @max(l.image_tokens, l.video_tokens))
                return error.BadImageGrid;
            if (r.at == 0 or r.at <= end or r.at >= n or r.tokens() >= n - r.at) return error.BadImagePlaceholders;
            end = r.at + r.tokens();
            rows += r.tokens();
            if (rows > maxRows(l)) return error.BadImageGrid;
        }
        const rr = try a.dupe(Run, runs);
        errdefer a.free(rr);
        const src = try a.alloc(i32, n);
        errdefer a.free(src);
        const pos = try a.alloc(i32, 3 * n);
        errdefer a.free(pos);
        return .{ .a = a, .runs = rr, .src = src, .pos = pos, .delta = layout(n, rr, src, pos), .rows = rows };
    }

    pub fn deinit(p: *Plan) void {
        p.a.free(p.runs);
        p.a.free(p.src);
        p.a.free(p.pos);
    }
};

/// Validates `images` (images and video frame pairs) against placeholder tokens in `ids` and builds their `Plan`.
pub fn placeholders(a: Allocator, c: vl.Config, ids: []const u32, images: []const lanes.stream.Image, l: api.VisionOpen) !Plan {
    try checkLimits(l);
    if (images.len == 0 or images.len > maxRuns(l)) return error.BadImageCount;
    const runs = try a.alloc(Run, images.len);
    defer a.free(runs);
    for (images, runs) |im, *r| r.* = .{ .at = im.at, .gh = im.gh, .gw = im.gw };
    var p = try Plan.init(a, ids.len, runs, l);
    errdefer p.deinit();
    const vid = if (l.max_videos > 0) c.video_token else null;
    var j: usize = 0;
    var pictures: usize = 0;
    var picture_rows: usize = 0;
    var video_rows: usize = 0;
    for (ids, 0..) |id, at| {
        if (c.video_token) |v| if (id == v and vid == null) return error.QwenVideoUnsupported;
        if (j < p.runs.len and at == p.runs[j].at) {
            const r = p.runs[j];
            const im = images[j];
            if (im.tokens != r.tokens() or im.pixels.len != r.patches() * shared.patch_width) return error.BadImagePatches;
            if (ids[at - 1] != c.vision_start or ids[at + r.tokens()] != c.vision_end) return error.BadImagePlaceholders;
            const mark = if (vid != null and id == vid.?) vid.? else c.image_token;
            for (ids[at..][0..r.tokens()]) |x| if (x != mark) return error.BadImagePlaceholders;
            if (mark == c.image_token) {
                pictures += 1;
                picture_rows += r.tokens();
            } else video_rows += r.tokens();
            j += 1;
        }
        if ((id == c.image_token or (vid != null and id == vid.?)) and p.src[at] < 0) return error.BadImagePlaceholders;
    }
    if (pictures > l.max_images) return error.BadImageCount;
    if (picture_rows > l.image_tokens or video_rows > l.video_tokens) return error.BadImageGrid;
    return p;
}

/// Computes `src[n]` (-1 for text, feature row for media), `pos[3 * n]` ([axis * n + r]), and decode shift `delta`.
pub fn layout(n: usize, runs: []const Run, src: []i32, pos: []i32) i32 {
    @memset(src, -1);
    var next: i32 = 0;
    var cursor: usize = 0;
    var row: i32 = 0;
    for (runs) |img| {
        const begin = img.at;
        const h: usize = img.gh / 2;
        const w: usize = img.gw / 2;
        for (cursor..begin) |r| {
            const v = next + @as(i32, @intCast(r - cursor));
            for (0..3) |ax| pos[ax * n + r] = v;
        }
        const base = next + @as(i32, @intCast(begin - cursor));
        for (0..h * w) |k| {
            const r = begin + k;
            pos[r] = base;
            pos[n + r] = base + @as(i32, @intCast(k / w));
            pos[2 * n + r] = base + @as(i32, @intCast(k % w));
            src[r] = row;
            row += 1;
        }
        next = base + @as(i32, @intCast(@max(h, w)));
        cursor = begin + h * w;
    }
    for (cursor..n) |r| {
        const v = next + @as(i32, @intCast(r - cursor));
        for (0..3) |ax| pos[ax * n + r] = v;
    }
    return next - @as(i32, @intCast(cursor));
}

/// Non-owning device view of a lane's multimodal features and 3D M-RoPE table passed through forward and mixers.
pub const MediaView = struct {
    features: u64,
    src: u64,
    rope: u64,
    n: usize,
    delta: i32,
    width: usize,
    ops: *const shared.Kernels,

    /// Splices vision rows into `[rows, width * copies]` residual streams starting at logical prompt position `at`.
    pub fn inject(m: MediaView, stream: hip.abi.Stream, out: hip.ops.Tensor, at: usize, rows: usize, copies: usize) !void {
        if (at >= m.n or rows == 0 or stream == hip.counting) return;
        const s: hip.Stream = .{ .r = m.ops.splice_fn.r, .handle = stream };
        try m.ops.splice(s, m.features, m.src, out, at, m.n, rows, m.width, copies);
    }
};

/// Request-owned device buffers for one lane's encoded images/video frames and 3D M-RoPE positions.
pub const Media = struct {
    plan: Plan,
    features: hip.DeviceBuffer,
    src: hip.DeviceBuffer,
    rope: hip.DeviceBuffer,
    width: usize,
    ops: *const shared.Kernels,

    pub fn allocate(r: *const hip.Runtime, p: Plan, width: usize, ops: *const shared.Kernels) !Media {
        var plan = p;
        errdefer plan.deinit();
        var features = try hip.DeviceBuffer.alloc(r, plan.rows * width * 2);
        errdefer features.free();
        var src = try hip.DeviceBuffer.alloc(r, plan.src.len * 4);
        errdefer src.free();
        var rope = try hip.DeviceBuffer.alloc(r, plan.pos.len * 4);
        errdefer rope.free();
        const default: hip.Stream = .{ .r = r, .handle = null };
        errdefer default.synchronize() catch @panic("Flash Next HIP media upload did not drain");
        try src.upload(0, std.mem.sliceAsBytes(plan.src));
        try rope.upload(0, std.mem.sliceAsBytes(plan.pos));
        try default.synchronize();
        return .{ .plan = plan, .features = features, .src = src, .rope = rope, .width = width, .ops = ops };
    }

    pub fn view(m: *const Media) MediaView {
        return .{
            .features = m.features.base(),
            .src = m.src.base(),
            .rope = m.rope.base(),
            .n = m.plan.src.len,
            .delta = m.plan.delta,
            .width = m.width,
            .ops = m.ops,
        };
    }

    pub fn deinit(m: *Media) void {
        m.features.free();
        m.src.free();
        m.rope.free();
        m.plan.deinit();
    }
};

/// Whether `index_json` contains any Qwen-VL patch_embed weight tensor under supported prefixes.
pub fn hasWeightsInIndex(a: Allocator, index_json: []const u8) bool {
    const doc = std.json.parseFromSlice(std.json.Value, a, index_json, .{}) catch return false;
    defer doc.deinit();
    const map = core.safetensors.index.weightMap(doc.value) catch return false;
    for ([_][]const u8{
        "model.visual.patch_embed.proj.weight",
        "vision_tower.patch_embed.proj.weight",
        "model.vision_tower.patch_embed.proj.weight",
    }) |name| {
        if (map.get(name) != null) return true;
    }
    return false;
}

/// Validates config.json's interleaved [11, 11, 10] text M-RoPE and optional video_token_id.
fn checkTextRope(a: Allocator, cfg_json: []const u8) !void {
    const doc = std.json.parseFromSlice(std.json.Value, a, cfg_json, .{}) catch return error.UnsupportedQwenVision;
    defer doc.deinit();
    if (doc.value != .object) return error.UnsupportedQwenVision;
    const root = doc.value.object;
    const tc = root.get("text_config");
    const text = if (tc != null and tc.? == .object) tc.?.object else root;
    const rope = text.get("rope_parameters") orelse return error.UnsupportedQwenVision;
    if (rope != .object) return error.UnsupportedQwenVision;
    const inter = rope.object.get("mrope_interleaved") orelse return error.UnsupportedQwenVision;
    const sec = rope.object.get("mrope_section") orelse return error.UnsupportedQwenVision;
    if (inter != .bool or !inter.bool or sec != .array or sec.array.items.len != 3) return error.UnsupportedQwenVision;
    for (sec.array.items, [_]i64{ 11, 11, 10 }) |x, want|
        if (x != .integer or x.integer != want) return error.UnsupportedQwenVision;
}

fn readFile(a: Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]const u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => err,
    };
}

/// Reads and validates Qwen-VL image + video processor settings from `dir`; null when no vision_config is declared.
pub fn readConfig(a: Allocator, io: std.Io, dir: []const u8, log_video: bool) !?vl.Config {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const cfg = try readFile(aa, io, dir, "config.json") orelse return null;
    if (!api.visionDeclared(aa, cfg)) return null;
    var parsed = (vl.Config.parse(aa, cfg, try readFile(aa, io, dir, "preprocessor_config.json"), try readFile(aa, io, dir, "processor_config.json")) catch |err|
        return if (err == error.OutOfMemory) err else error.UnsupportedQwenVision) orelse return null;
    const video_cfg = try readFile(aa, io, dir, "video_preprocessor_config.json");
    if (video_cfg) |text| parsed.videoProcessor(aa, text) catch |err|
        return if (err == error.OutOfMemory) err else error.UnsupportedQwenVision;
    try checkTextRope(aa, cfg);
    try shared.check(parsed);
    if (log_video and parsed.video_token != null) std.log.info("vision: video frames take {s}: {d} to {d} pixels", .{
        if (video_cfg != null) "video_preprocessor_config.json" else "the image processor's bounds",
        parsed.video_min_pixels orelse parsed.min_pixels,
        parsed.video_max_pixels orelse parsed.max_pixels,
    });
    return parsed;
}

/// Validates markers against `vocab` and `out_hidden` against `hidden`.
pub fn checkCompatibility(c: vl.Config, hidden: usize, vocab: usize) !void {
    if (c.out_hidden != hidden) return error.BadVisionWidth;
    var marks: [4]u32 = undefined;
    var count: usize = 0;
    for ([_]?u32{ c.image_token, c.video_token, c.vision_start, c.vision_end }) |mark| if (mark) |id| {
        marks[count] = id;
        count += 1;
    };
    for (marks[0..count], 0..) |id, i| {
        if (id >= vocab) return error.UnsupportedQwenVision;
        for (marks[0..i]) |prior| if (prior == id) return error.UnsupportedQwenVision;
    }
}

/// Device bytes the vision tower and its bounded patch scratch reserve on rank 0.
pub fn towerBytes(c: vl.Config, l: api.VisionOpen) !usize {
    try checkLimits(l);
    const cap = @max(@as(usize, l.image_tokens) * 4, if (l.max_videos > 0) @as(usize, shared.max_patches) else 0);
    return try shared.weightBytes(c) + try shared.scratchBytes(c, @min(cap, shared.max_patches));
}

/// Engine-owned vision context: rank 0 holds the Qwen-VL tower; followers load only the splice kernel.
pub const Vision = struct {
    pub const video_time_first = true;
    pub const video_groups_replace_markers = true;
    pub const video = vl.video;

    gpa: Allocator,
    io: std.Io,
    r: *const hip.Runtime,
    s: hip.Stream,
    c: vl.Config,
    limits: api.VisionOpen,
    markers: [3]u32,
    video_ids: ?[3]u32,
    tower: ?*shared.Tower,
    kernels: ?shared.Kernels,

    pub fn open(gpa: Allocator, io: std.Io, r: *const hip.Runtime, s: hip.Stream, lib: *const hip.Launcher, dir: []const u8, hidden: usize, vocab: usize, limits: api.VisionOpen, rank: usize) !*Vision {
        try checkLimits(limits);
        const c = (try readConfig(gpa, io, dir, rank == 0)) orelse return error.NoVisionTower;
        try checkCompatibility(c, hidden, vocab);
        const cap = @min(@max(@as(usize, limits.image_tokens) * 4, if (limits.max_videos > 0) @as(usize, shared.max_patches) else 0), shared.max_patches);
        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        const t: ?*shared.Tower = if (rank == 0) try shared.Tower.init(gpa, io, r, s, lib, dir, c, cap) else null;
        errdefer if (t) |x| x.deinit();
        const k: ?shared.Kernels = if (t == null) try shared.Kernels.load(r, hip.kernels.images[@backingInt(hip.kernels.Group.qwen_vision)]) else null;
        v.* = .{
            .gpa = gpa,
            .io = io,
            .r = r,
            .s = s,
            .c = c,
            .limits = limits,
            .markers = .{ c.vision_start, c.image_token, c.vision_end },
            .video_ids = if (c.video_token != null and limits.max_videos > 0) .{ c.vision_start, c.video_token.?, c.vision_end } else null,
            .tower = t,
            .kernels = k,
        };
        return v;
    }

    pub fn deinit(v: *Vision) void {
        if (v.tower) |t| t.deinit();
        if (v.kernels) |*k| k.deinit();
        v.gpa.destroy(v);
    }

    fn opsPtr(v: *const Vision) *const shared.Kernels {
        return if (v.tower) |t| &t.ops else &v.kernels.?;
    }

    pub fn prepare(v: *const Vision, a: Allocator, bytes: []const u8, max_tokens: u32) !vl.geometry.Prepared {
        if (max_tokens == 0 or max_tokens > v.limits.image_tokens) return error.BadImageLimits;
        return vl.geometry.prepare(v.io, a, bytes, v.c, @min(max_tokens, shared.max_patches / 4));
    }

    pub fn prepareVideo(v: *const Vision, a: Allocator, src: video.Source, max_tokens: u32, max_frames: u32) !video.Prepared {
        const sampled = try video.sample(a, src, max_frames);
        defer a.free(sampled);
        const pairs = (sampled.len + 1) / 2;
        const per_pair = shared.max_patches / (@as(usize, v.c.merge) * v.c.merge);
        return video.prepare(a, src, v.c, @intCast(@min(@as(usize, max_tokens), pairs * per_pair)), max_frames);
    }

    /// Encodes `images` ending past `from` on rank 0 into request-owned `Media`.
    pub fn state(v: *Vision, ids: []const u32, images: []const lanes.stream.Image, from: usize, cancel: ?CancelCheck) !Media {
        try cancels.poll(cancel);
        const t = v.tower orelse return error.FollowerCannotEncode;
        const p = try placeholders(v.gpa, v.c, ids, images, v.limits);
        var m = try Media.allocate(v.r, p, v.c.out_hidden, v.opsPtr());
        errdefer m.deinit();
        var row: usize = 0;
        for (images) |im| {
            if (@as(usize, im.at) + im.tokens > from) {
                try t.encodeCancelable(im.pixels, &.{.{ .h = im.gh, .w = im.gw }}, m.features.base() + row * m.width * 2, cancel);
            }
            row += im.tokens;
        }
        return m;
    }

    /// Allocates follower-side `Media` from rank 0's run spans before the RCCL feature broadcast.
    pub fn receive(v: *Vision, n: usize, runs: []const Run) !Media {
        const p = try Plan.init(v.gpa, n, runs, v.limits);
        return Media.allocate(v.r, p, v.c.out_hidden, v.opsPtr());
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.BadImageLimits, error.BadImageCount => "image or video count or row budget exceeds the configured limits",
            error.QwenVideoUnsupported => "videos are off on this server",
            error.BadImageGrid, error.BadImagePatches, error.BadImagePlaceholders => "image rows do not match the prompt placeholders",
            error.NoVisionTower => api.visionWords("this Flash Next checkpoint", error.VisionWithoutTower),
            error.BadVisionWidth, error.UnsupportedQwenVision => "unsupported Flash Next Qwen-VL tower configuration",
            else => vl.geometry.problem(err),
        };
    }
};

/// Decodes packed `[at, gh, gw]` triples from a `worker.Op.media` message payload.
pub fn decodeRuns(a: Allocator, words: []const u32, count: usize, l: api.VisionOpen) ![]Run {
    if (count == 0 or count > maxRuns(l) or words.len < count * 3) return error.ShortMessage;
    const runs = try a.alloc(Run, count);
    for (runs, 0..) |*r, i| r.* = .{ .at = words[i * 3], .gh = words[i * 3 + 1], .gw = words[i * 3 + 2] };
    return runs;
}

test "Flash Next HIP vision plan lays out 3D M-RoPE positions and accepts images plus video frame pairs" {
    const a = std.testing.allocator;
    const c: vl.Config = .{
        .depth = 27,
        .hidden = 1152,
        .heads = 16,
        .intermediate = 4304,
        .out_hidden = 2048,
        .patch = 16,
        .temporal = 2,
        .merge = 2,
        .positions = 2304,
        .image_token = 248056,
        .video_token = 248057,
        .vision_start = 248053,
        .vision_end = 248054,
        .min_pixels = 4096,
        .max_pixels = 16777216,
        .rescale = 1.0 / 255.0,
        .mean = .{ 0.5, 0.5, 0.5 },
        .std = .{ 0.5, 0.5, 0.5 },
    };
    try checkCompatibility(c, 2048, 248320);
    try std.testing.expectError(error.BadVisionWidth, checkCompatibility(c, 4096, 248320));
    const px = try a.alloc(f32, 24 * shared.patch_width);
    defer a.free(px);
    @memset(px, 0);
    const ids = [_]u32{ 10, 248053, 248056, 248056, 248056, 248056, 248056, 248056, 248054, 248053, 248057, 248054, 11 };
    const imgs = [_]lanes.stream.Image{
        .{ .pixels = px, .gh = 4, .gw = 6, .at = 2, .tokens = 6 },
        .{ .pixels = px[0 .. 4 * shared.patch_width], .gh = 2, .gw = 2, .at = 10, .tokens = 1 },
    };
    const l: api.VisionOpen = .{ .image_tokens = 6, .max_images = 1, .video_tokens = 1, .max_videos = 1, .max_frames = 2 };
    var p = try placeholders(a, c, &ids, &imgs, l);
    defer p.deinit();
    try std.testing.expectEqual(@as(usize, 7), p.rows);
    try std.testing.expectEqual(@as(i32, -3), p.delta);
    try std.testing.expectEqual(@as(i32, 2), p.pos[2]);
    try std.testing.expectEqual(@as(i32, 3), p.pos[ids.len + 5]);
    try std.testing.expectEqual(@as(i32, 4), p.pos[2 * ids.len + 4]);
    try std.testing.expectEqual(@as(i32, 6), p.src[10]);
    try std.testing.expectError(error.QwenVideoUnsupported, placeholders(a, c, &ids, &imgs, .{ .image_tokens = 16, .max_images = 2, .max_videos = 0 }));
    try std.testing.expect(hasWeightsInIndex(a, "{\"weight_map\":{\"model.vision_tower.patch_embed.proj.weight\":\"s.safetensors\"}}"));
    try std.testing.expect(!hasWeightsInIndex(a, "{\"weight_map\":{\"model.embed_tokens.weight\":\"s.safetensors\"}}"));
}
