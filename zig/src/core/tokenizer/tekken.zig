//! Mistral Tekken v15 BPE tokenizer: tekken.json special tokens (0..N-1) and base64 byte vocab (N..V-1).
const std = @import("std");
const unicode = @import("unicode.zig");
const Allocator = std.mem.Allocator;

const Cat = unicode.Category;

fn inCats(cp: u21, mask: u32) bool {
    return unicode.bit(unicode.category(cp)) & mask != 0;
}

const upper_mask = unicode.bit(Cat.Lu) | unicode.bit(Cat.Lt) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;
const lower_mask = unicode.bit(Cat.Ll) | unicode.bit(Cat.Lm) | unicode.bit(Cat.Lo) | unicode.mark;

fn upperish(cp: u21) bool {
    return inCats(cp, upper_mask);
}

fn lowerish(cp: u21) bool {
    return inCats(cp, lower_mask);
}

fn lead(cp: u21) bool {
    return cp != '\r' and cp != '\n' and !inCats(cp, unicode.letter | unicode.number);
}

fn punct(cp: u21) bool {
    return !unicode.isSpace(cp) and !inCats(cp, unicode.letter | unicode.number);
}

fn isNumber(cp: u21) bool {
    return inCats(cp, unicode.number);
}

fn isNlSlash(cp: u21) bool {
    return cp == '\r' or cp == '\n' or cp == '/';
}

fn isNl(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

const Text = struct {
    s: []const u8,

    fn at(t: Text, i: usize) ?struct { cp: u21, len: usize } {
        if (i >= t.s.len) return null;
        const r = unicode.scan(t.s, i);
        return .{ .cp = r.cp orelse 0xFFFD, .len = r.len };
    }

    fn run(t: Text, i: usize, comptime f: fn (u21) bool) usize {
        var j = i;
        while (t.at(j)) |c| {
            if (!f(c.cp)) break;
            j += c.len;
        }
        return j;
    }

    fn is(t: Text, i: usize, comptime f: fn (u21) bool) ?usize {
        const c = t.at(i) orelse return null;
        return if (f(c.cp)) i + c.len else null;
    }
};

/// U* L+ from j with regex backtracking when a code point is both U and L.
fn upperThenLower(t: Text, j: usize) ?usize {
    var p = j;
    var last_both: ?usize = null;
    while (t.at(p)) |c| {
        if (!upperish(c.cp)) break;
        if (lowerish(c.cp)) last_both = p + c.len;
        p += c.len;
    }
    if (t.is(p, lowerish) != null) return t.run(p, lowerish);
    return last_both;
}

/// U+ L* from j; null when no U starts it.
fn upperRun(t: Text, j: usize) ?usize {
    const e = t.run(j, upperish);
    return if (e == j) null else t.run(e, lowerish);
}

/// Tekken v15 split piece end at byte offset `i`, or null.
pub fn piece(s: []const u8, i: usize) ?usize {
    const t: Text = .{ .s = s };
    const c = t.at(i) orelse return null;
    // Alt 1 & 2: [^\r\n\p{L}\p{N}]? U* L+ | [^\r\n\p{L}\p{N}]? U+ L*
    inline for (.{ upperThenLower, upperRun }) |word| {
        if (lead(c.cp)) if (word(t, i + c.len)) |e| return e;
        if (word(t, i)) |e| return e;
    }
    // Alt 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
    if (isNumber(c.cp)) {
        var count: usize = 0;
        var j = i;
        while (t.at(j)) |d| {
            if (!isNumber(d.cp)) break;
            count += 1;
            j += d.len;
        }
        const take = if (count % 3 == 0) 3 else count % 3;
        var e = i;
        for (0..take) |_| e += t.at(e).?.len;
        return e;
    }
    // Alt 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    if (c.cp == ' ') if (t.is(i + 1, punct) != null) return t.run(t.run(i + 1, punct), isNlSlash);
    if (punct(c.cp)) return t.run(t.run(i, punct), isNlSlash);
    // Alt 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (!unicode.isSpace(c.cp)) return null;
    const w = t.run(i, unicode.isSpace);
    var last_nl: ?usize = null;
    var j = i;
    while (j < w) {
        const d = t.at(j).?;
        if (isNl(d.cp)) last_nl = j + d.len;
        j += d.len;
    }
    if (last_nl) |e| return e;
    if (w == s.len) return w;
    var prev = i;
    j = i;
    while (j < w) {
        prev = j;
        j += t.at(j).?.len;
    }
    return if (prev > i) prev else w;
}

pub const Special = struct {
    name: []const u8,
    is_control: bool,
};

pub const Tekken = struct {
    a: Allocator,
    arena: std.heap.ArenaAllocator,
    ranks: std.StringHashMapUnmanaged(u32) = .empty,
    vocab: [][]const u8 = &.{},
    specials: []Special = &.{},
    special_map: std.StringHashMapUnmanaged(u32) = .empty,
    special_count: u32 = 0,
    vocab_size: u32 = 0,

    pub fn load(io: std.Io, gpa: Allocator, dir: []const u8) !Tekken {
        const path = try std.fs.path.join(gpa, &.{ dir, "tekken.json" });
        defer gpa.free(path);
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
        defer gpa.free(bytes);
        return parse(gpa, bytes);
    }

    pub fn parse(gpa: Allocator, bytes: []const u8) !Tekken {
        var t: Tekken = .{ .a = gpa, .arena = .init(gpa) };
        errdefer t.deinit();
        const aa = t.arena.allocator();

        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadTekken;
        const root = parsed.value.object;
        const cfg = root.get("config") orelse return error.BadTekken;
        if (cfg != .object) return error.BadTekken;
        const n_spec_v = cfg.object.get("default_num_special_tokens") orelse return error.BadTekken;
        const n_vocab_v = cfg.object.get("default_vocab_size") orelse return error.BadTekken;
        if (n_spec_v != .integer or n_vocab_v != .integer or n_spec_v.integer < 0 or n_vocab_v.integer <= n_spec_v.integer)
            return error.BadTekken;
        t.special_count = @intCast(n_spec_v.integer);
        t.vocab_size = @intCast(n_vocab_v.integer);

        const spec_arr = root.get("special_tokens") orelse return error.BadTekken;
        if (spec_arr != .array or spec_arr.array.items.len < t.special_count) return error.BadTekken;
        t.specials = try aa.alloc(Special, t.special_count);
        for (t.specials) |*s| s.* = .{ .name = "", .is_control = true };
        for (spec_arr.array.items) |entry| {
            if (entry != .object) return error.BadTekken;
            const rv = entry.object.get("rank") orelse return error.BadTekken;
            const sv = entry.object.get("token_str") orelse return error.BadTekken;
            if (rv != .integer or sv != .string or rv.integer < 0) return error.BadTekken;
            const r: u32 = @intCast(rv.integer);
            if (r >= t.special_count) continue;
            const is_ctrl = if (entry.object.get("is_control")) |c| (c == .bool and c.bool) else true;
            const dup = try aa.dupe(u8, sv.string);
            t.specials[r] = .{ .name = dup, .is_control = is_ctrl };
            if (dup.len > 0) try t.special_map.put(aa, dup, r);
        }

        const vocab_arr = root.get("vocab") orelse return error.BadTekken;
        if (vocab_arr != .array) return error.BadTekken;
        const inner_max = t.vocab_size - t.special_count;
        const n_inner = @min(vocab_arr.array.items.len, inner_max);
        t.vocab = try aa.alloc([]const u8, n_inner);
        try t.ranks.ensureTotalCapacity(aa, @intCast(n_inner));
        var total_bytes: usize = 0;
        for (vocab_arr.array.items[0..n_inner]) |entry| {
            if (entry != .object) return error.BadTekken;
            const bv = entry.object.get("token_bytes") orelse return error.BadTekken;
            if (bv != .string) return error.BadTekken;
            total_bytes += std.base64.standard.Decoder.calcSizeForSlice(bv.string) catch return error.BadTekken;
        }
        const buf = try aa.alloc(u8, total_bytes);
        var at: usize = 0;
        for (vocab_arr.array.items[0..n_inner], 0..) |entry, i| {
            const rv = entry.object.get("rank") orelse return error.BadTekken;
            const bv = entry.object.get("token_bytes") orelse return error.BadTekken;
            if (rv != .integer or rv.integer != @as(i64, @intCast(i))) return error.BadTekken;
            const n = try std.base64.standard.Decoder.calcSizeForSlice(bv.string);
            try std.base64.standard.Decoder.decode(buf[at .. at + n], bv.string);
            const slice = buf[at .. at + n];
            t.vocab[i] = slice;
            t.ranks.putAssumeCapacity(slice, @intCast(i));
            at += n;
        }
        for (0..256) |b| if (!t.ranks.contains(&.{@as(u8, @intCast(b))})) return error.BadTekken;
        return t;
    }

    pub fn deinit(t: *Tekken) void {
        t.arena.deinit();
    }

    pub fn specialId(t: *const Tekken, name: []const u8) ?u32 {
        return t.special_map.get(name);
    }

    pub fn isSpecial(t: *const Tekken, id: u32) bool {
        return id < t.special_count;
    }

    pub fn isControl(t: *const Tekken, id: u32) bool {
        return id < t.special_count and t.specials[id].is_control;
    }

    pub fn tokenBytes(t: *const Tekken, id: u32) ?[]const u8 {
        if (id < t.special_count) return t.specials[id].name;
        const inner = id - t.special_count;
        return if (inner < t.vocab.len) t.vocab[inner] else null;
    }

    pub fn tokenString(t: *const Tekken, a: Allocator, id: u32) ![]u8 {
        const bytes = t.tokenBytes(id) orelse return a.dupe(u8, "");
        if (id < t.special_count) return a.dupe(u8, bytes);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (bytes) |b| try unicode.appendCodepoint(&out, a, @import("steps.zig").byte_chars[b]);
        return out.toOwnedSlice(a);
    }

    fn bpe(t: *const Tekken, a: Allocator, p: []const u8, out: *std.ArrayList(u32)) !void {
        if (t.ranks.get(p)) |r| return out.append(a, t.special_count + r);
        const none = std.math.maxInt(u32);
        var starts: std.ArrayList(usize) = .empty;
        defer starts.deinit(a);
        var rank: std.ArrayList(u32) = .empty;
        defer rank.deinit(a);
        try starts.ensureTotalCapacity(a, p.len + 1);
        for (0..p.len + 1) |i| starts.appendAssumeCapacity(i);
        const get = struct {
            fn f(tk: *const Tekken, pp: []const u8, st: []const usize, i: usize) u32 {
                return if (i + 2 < st.len) tk.ranks.get(pp[st[i]..st[i + 2]]) orelse none else none;
            }
        }.f;
        try rank.ensureTotalCapacity(a, p.len);
        for (0..p.len) |i| rank.appendAssumeCapacity(get(t, p, starts.items, i));
        while (starts.items.len > 2) {
            var best: u32 = none;
            var at: usize = 0;
            for (rank.items[0 .. starts.items.len - 2], 0..) |r, i| if (r < best) {
                best = r;
                at = i;
            };
            if (best == none) break;
            _ = starts.orderedRemove(at + 1);
            _ = rank.orderedRemove(at + 1);
            rank.items[at] = get(t, p, starts.items, at);
            if (at > 0) rank.items[at - 1] = get(t, p, starts.items, at - 1);
        }
        for (0..starts.items.len - 1) |i| {
            const r = t.ranks.get(p[starts.items[i]..starts.items[i + 1]]) orelse return error.UnknownPiece;
            try out.append(a, t.special_count + r);
        }
    }

    fn ordinary(t: *const Tekken, a: Allocator, s: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < s.len) {
            if (piece(s, i)) |e| {
                try t.bpe(a, s[i..e], out);
                i = e;
            } else {
                const step = unicode.scan(s, i);
                try t.bpe(a, s[i .. i + step.len], out);
                i += step.len;
            }
        }
    }

    fn withSpecials(t: *const Tekken, a: Allocator, s: []const u8, out: *std.ArrayList(u32)) !void {
        var i: usize = 0;
        while (i < s.len) {
            var hit: ?struct { at: usize, id: u32, len: usize } = null;
            var j = i;
            search: while (j < s.len) : (j += 1) {
                if (s[j] != '<' and s[j] != '[') continue;
                for (t.specials, 0..) |sp, k| {
                    if (sp.name.len == 0) continue;
                    if (std.mem.startsWith(u8, s[j..], sp.name)) {
                        if (hit == null or sp.name.len > hit.?.len)
                            hit = .{ .at = j, .id = @intCast(k), .len = sp.name.len };
                    }
                }
                if (hit != null) break :search;
            }
            const end = if (hit) |h| h.at else s.len;
            try t.ordinary(a, s[i..end], out);
            if (hit) |h| try out.append(a, h.id);
            i = if (hit) |h| h.at + h.len else s.len;
        }
    }

    pub fn encodeAlloc(t: *const Tekken, a: Allocator, s: []const u8, allow_special: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        if (allow_special) try t.withSpecials(a, s, &out) else try t.ordinary(a, s, &out);
        return out.toOwnedSlice(a);
    }

    pub fn decodeAlloc(t: *const Tekken, a: Allocator, ids: []const u32) ![]u8 {
        var raw: std.ArrayList(u8) = .empty;
        defer raw.deinit(a);
        for (ids) |id| {
            const bytes = t.tokenBytes(id) orelse return error.UnknownToken;
            try raw.appendSlice(a, bytes);
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try unicode.appendLossy(&out, a, raw.items);
        return out.toOwnedSlice(a);
    }
};

test "Tekken v15 split pattern handles words, right-aligned 3-digit numbers, punctuation and spaces" {
    try std.testing.expectEqual(@as(?usize, 6), piece(" hello", 0));
    try std.testing.expectEqual(@as(?usize, 5), piece("Hello world", 0));
    // Right-aligned 3-digit grouping: 12345 -> "12", "345"; 1234567 -> "1", "234", "567"
    try std.testing.expectEqual(@as(?usize, 2), piece("12345", 0));
    try std.testing.expectEqual(@as(?usize, 5), piece("12345", 2));
    try std.testing.expectEqual(@as(?usize, 1), piece("1234567", 0));
    try std.testing.expectEqual(@as(?usize, 4), piece("1234567", 1));
    try std.testing.expectEqual(@as(?usize, 5), piece(" !!\n/", 0));
    try std.testing.expectEqual(@as(?usize, 4), piece("  \n\nx", 0));
    try std.testing.expectEqual(@as(?usize, 2), piece("   x", 0));
}

test "Tekken parse, BPE encode, special tokens and decode round-trip" {
    const a = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    try buf.appendSlice(a, "{\"config\":{\"default_num_special_tokens\":4,\"default_vocab_size\":261},\"special_tokens\":[" ++
        "{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true}," ++
        "{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true}," ++
        "{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}," ++
        "{\"rank\":3,\"token_str\":\"[INST]\",\"is_control\":true}],\"vocab\":[");
    for (0..256) |b| {
        if (b > 0) try buf.append(a, ',');
        var enc: [4]u8 = undefined;
        const b64 = std.base64.standard.Encoder.encode(&enc, &.{@as(u8, @intCast(b))});
        try buf.print(a, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, b64 });
    }
    try buf.appendSlice(a, ",{\"rank\":256,\"token_bytes\":\"aGk=\"}]}"); // "hi"
    var tk = try Tekken.parse(a, buf.items);
    defer tk.deinit();
    const ids = try tk.encodeAlloc(a, "<s>[INST]hi</s>", true);
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 260, 2 }, ids);
    const dec = try tk.decodeAlloc(a, ids);
    defer a.free(dec);
    try std.testing.expectEqualStrings("<s>[INST]hi</s>", dec);
    // Plain mode does not match special tokens.
    const plain = try tk.encodeAlloc(a, "<s>", false);
    defer a.free(plain);
    try std.testing.expectEqualSlices(u32, &.{ 4 + '<', 4 + 's', 4 + '>' }, plain);
}
