//! Mistral 5 Tekken v15 tokenizer and native v15 chat renderer behind `model_text.Text`.
const std = @import("std");
const tokenizer = @import("tokenizer");
const json = @import("json");
const mt = @import("model_text.zig");
const A = std.mem.Allocator;
const Tekken = tokenizer.tekken.Tekken;

pub const MistralText = struct {
    gpa: A,
    arena: std.heap.ArenaAllocator,
    tok: Tekken,
    eos: []const u32 = &.{2},
    vocab_lookup: std.StringHashMapUnmanaged(u32) = .empty,

    pub fn load(gpa: A, io: std.Io, dir: []const u8) !*MistralText {
        const t = try gpa.create(MistralText);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .arena = .init(gpa), .tok = undefined };
        errdefer t.arena.deinit();
        const a = t.arena.allocator();
        t.tok = try Tekken.load(io, gpa, dir);
        errdefer t.tok.deinit();
        const eos_id = t.tok.specialId("</s>") orelse 2;
        t.eos = try a.dupe(u32, &.{eos_id});
        return t;
    }

    pub fn deinit(t: *MistralText) void {
        t.tok.deinit();
        t.arena.deinit();
        t.gpa.destroy(t);
    }

    pub fn identity(t: *const MistralText) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("mistral-tekken-v15");
        var cnt: [8]u8 = undefined;
        std.mem.writeInt(u64, &cnt, t.tok.vocab_size, .little);
        h.update(&cnt);
        for (t.tok.specials) |sp| {
            std.mem.writeInt(u64, &cnt, sp.name.len, .little);
            h.update(&cnt);
            h.update(sp.name);
        }
        for (t.tok.vocab) |piece| {
            std.mem.writeInt(u64, &cnt, piece.len, .little);
            h.update(&cnt);
            h.update(piece);
        }
        h.update(std.mem.sliceAsBytes(t.eos));
        return h.finalResult();
    }

    pub fn text(t: *MistralText) mt.Text {
        return .{ .exact_token_bytes = true, .ctx = t, .vtable = &.{
            .encode = encode,
            .encode_plain = plain,
            .encode_masked = masked,
            .decode = decode,
            .token_id = tokenId,
            .token_string = tokenString,
            .token_bytes = tokenBytes,
            .vocab_size = vocab,
            .eos_ids = eosIds,
            .render = render,
            .template_source = source,
            .special = special,
            .added = added,
        } };
    }

    fn self(ctx: *anyopaque) *MistralText {
        return @ptrCast(@alignCast(ctx));
    }

    fn encoded(ctx: *anyopaque, a: A, s: []const u8, allow: bool) mt.Error![]u32 {
        return self(ctx).tok.encodeAlloc(a, s, allow) catch |err|
            if (err == error.OutOfMemory) error.OutOfMemory else error.Template;
    }

    fn encode(ctx: *anyopaque, a: A, s: []const u8, add_special: bool) mt.Error![]u32 {
        if (!add_special) return encoded(ctx, a, s, true);
        const ids = try encoded(ctx, a, s, true);
        const bos = self(ctx).tok.specialId("<s>") orelse 1;
        if (ids.len > 0 and ids[0] == bos) return ids;
        defer a.free(ids);
        const out = try a.alloc(u32, ids.len + 1);
        out[0] = bos;
        @memcpy(out[1..], ids);
        return out;
    }

    fn plain(ctx: *anyopaque, a: A, s: []const u8) mt.Error![]u32 {
        return encoded(ctx, a, s, false);
    }

    fn masked(ctx: *anyopaque, a: A, s: []const u8, spans: []const mt.Span, problem: *[]const u8) mt.Error![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var pos: usize = 0;
        for (spans) |span| {
            if (span[0] < pos or span[1] <= span[0] or span[1] > s.len) {
                problem.* = "invalid Mistral request byte provenance";
                return error.Template;
            }
            if (span[0] > pos) {
                const ctrl = try encoded(ctx, a, s[pos..span[0]], true);
                defer a.free(ctrl);
                try out.appendSlice(a, ctrl);
            }
            const data = try encoded(ctx, a, s[span[0]..span[1]], false);
            defer a.free(data);
            try out.appendSlice(a, data);
            pos = span[1];
        }
        if (pos < s.len) {
            const rest = try encoded(ctx, a, s[pos..], true);
            defer a.free(rest);
            try out.appendSlice(a, rest);
        }
        return out.toOwnedSlice(a);
    }

    fn decode(ctx: *anyopaque, a: A, ids: []const u32) A.Error![]u8 {
        const tok = &self(ctx).tok;
        var kept: std.ArrayList(u32) = .empty;
        defer kept.deinit(a);
        try kept.ensureTotalCapacity(a, ids.len);
        for (ids) |id| if (!tok.isControl(id)) kept.appendAssumeCapacity(id);
        return tok.decodeAlloc(a, kept.items) catch |err|
            if (err == error.OutOfMemory) error.OutOfMemory else a.dupe(u8, "\u{fffd}");
    }

    fn tokenId(ctx: *anyopaque, piece: []const u8) ?u32 {
        const t = self(ctx);
        if (t.tok.specialId(piece)) |id| return id;
        if (t.tok.ranks.get(piece)) |r| return t.tok.special_count + r;
        return null;
    }

    fn tokenString(ctx: *anyopaque, a: A, id: u32) A.Error![]u8 {
        return self(ctx).tok.tokenString(a, id);
    }

    fn tokenBytes(ctx: *anyopaque, a: A, id: u32) A.Error!?[]u8 {
        const tok = &self(ctx).tok;
        if (tok.isControl(id)) return try a.dupe(u8, "");
        return if (tok.tokenBytes(id)) |b| try a.dupe(u8, b) else null;
    }

    fn vocab(ctx: *anyopaque) u32 {
        return self(ctx).tok.vocab_size;
    }

    fn eosIds(ctx: *anyopaque) []const u32 {
        return self(ctx).eos;
    }

    fn added(ctx: *anyopaque, id: u32) bool {
        return self(ctx).tok.isSpecial(id);
    }

    fn special(ctx: *anyopaque, id: u32) bool {
        return self(ctx).tok.isControl(id);
    }

    fn source(_: *anyopaque) []const u8 {
        return "enable_thinking reasoning_effort [\"low\",\"high\",\"max\"] [IMG] [THINK] native Mistral v15";
    }

    /// Renders OpenAI chat messages into Mistral v15 control-token format with request-span provenance.
    fn render(_: *anyopaque, a: A, messages: json.Value, options: mt.RenderOptions, problem: *[]const u8) mt.Error!mt.Rendered {
        if (messages != .array) {
            problem.* = "Mistral v15 chat renderer requires a message array";
            return error.Template;
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        var spans: std.ArrayList(mt.Span) = .empty;
        errdefer spans.deinit(a);

        try out.appendSlice(a, "<s>");
        // Emit [MODEL_SETTINGS] mapping OpenAI/TensorFold reasoning_effort to Mistral 5's low/high/max.
        const raw_effort = options.reasoning_effort orelse if (options.enable_thinking) "high" else "low";
        const effort: []const u8 = if (std.mem.eql(u8, raw_effort, "none") or std.mem.eql(u8, raw_effort, "low"))
            "low"
        else if (std.mem.eql(u8, raw_effort, "max") or std.mem.eql(u8, raw_effort, "xhigh"))
            "max"
        else
            "high";
        try out.print(a, "[MODEL_SETTINGS]{{\"reasoning_effort\":\"{s}\"}}[/MODEL_SETTINGS]", .{effort});
        if (options.tools) |tools| if (tools == .array and tools.array.len > 0) {
            try out.appendSlice(a, "[AVAILABLE_TOOLS]");
            const start = out.items.len;
            var aw: std.Io.Writer.Allocating = .init(a);
            defer aw.deinit();
            json.write(&aw.writer, tools, .{}) catch return error.OutOfMemory;
            try out.appendSlice(a, aw.written());
            try spans.append(a, .{ start, out.items.len });
            try out.appendSlice(a, "[/AVAILABLE_TOOLS]");
        };

        for (messages.array) |msg| {
            const role = msg.strField("role") orelse continue;
            if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
                try out.appendSlice(a, "[SYSTEM_PROMPT]");
                try appendContent(a, &out, &spans, msg.get("content"), options.images);
                try out.appendSlice(a, "[/SYSTEM_PROMPT]");
            } else if (std.mem.eql(u8, role, "user")) {
                try out.appendSlice(a, "[INST]");
                try appendContent(a, &out, &spans, msg.get("content"), options.images);
                try out.appendSlice(a, "[/INST]");
            } else if (std.mem.eql(u8, role, "assistant")) {
                if (msg.strField("reasoning_content")) |rc| if (rc.len > 0) {
                    try out.appendSlice(a, "[THINK]");
                    try appendSpan(a, &out, &spans, rc);
                    try out.appendSlice(a, "[/THINK]");
                };
                try appendContent(a, &out, &spans, msg.get("content"), false);
                try out.appendSlice(a, "</s>");
            } else if (std.mem.eql(u8, role, "tool")) {
                try out.appendSlice(a, "[TOOL_RESULTS]");
                if (msg.strField("tool_call_id")) |cid| if (cid.len > 0) {
                    try out.appendSlice(a, "[CALL_ID]");
                    try appendSpan(a, &out, &spans, cid);
                };
                try out.appendSlice(a, "[TOOL_CONTENT]");
                try appendContent(a, &out, &spans, msg.get("content"), false);
                try out.appendSlice(a, "[/TOOL_RESULTS]");
            }
        }
        return .{ .text = try out.toOwnedSlice(a), .spans = try spans.toOwnedSlice(a) };
    }

    fn appendSpan(a: A, out: *std.ArrayList(u8), spans: *std.ArrayList(mt.Span), s: []const u8) A.Error!void {
        if (s.len == 0) return;
        const start = out.items.len;
        try out.appendSlice(a, s);
        try spans.append(a, .{ start, out.items.len });
    }

    fn appendContent(a: A, out: *std.ArrayList(u8), spans: *std.ArrayList(mt.Span), content: ?json.Value, images: bool) A.Error!void {
        const v = content orelse return;
        switch (v) {
            .string => |s| try appendSpan(a, out, spans, s),
            .array => |arr| for (arr) |part| {
                const pt = part.strField("type") orelse continue;
                if (std.mem.eql(u8, pt, "text")) {
                    if (part.strField("text")) |tv| try appendSpan(a, out, spans, tv);
                } else if (images and (std.mem.eql(u8, pt, "image") or std.mem.eql(u8, pt, "image_url"))) {
                    try out.appendSlice(a, "[IMG]");
                }
            },
            else => {},
        }
    }
};
