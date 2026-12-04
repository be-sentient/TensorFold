const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const E = @import("cuda_engine.zig");
const cache_mod = @import("cuda_cache.zig");
const cuda_rope = @import("cuda_rope.zig");
const scratch = @import("cuda_scratch.zig");

/// Verify scratch rows: 128 parallel, 64 one-stream with drafts/recall, 4 plain one-stream without recall.
pub fn verifyRows(o: anytype) usize {
    if (!o.one_stream) return E.most_verify;
    const allow_drafts = o.serving_drafts orelse (o.drafts or o.mtp_drafts == 0);
    return if (allow_drafts or o.recall) E.most_window else scratch.min_verify;
}

pub fn contextCeiling(a: std.mem.Allocator, io: std.Io, dir: []const u8, flag: ?f64) !i64 {
    return @intCast((try cuda_rope.resolveDir(a, io, dir, flag)).ceiling);
}

pub fn cacheBytes(e: *const E.Engine, cap: usize, test_tokens: usize) !usize {
    return cacheBytesWithTaps(e, cap, test_tokens, e.n_taps);
}

pub fn cacheBytesWithTaps(e: *const E.Engine, cap: usize, test_tokens: usize, taps: usize) !usize {
    return std.math.add(usize, e.streamBytesWithTaps(cap, taps), try cache_mod.pageExtra(e.g, cap, test_tokens, e.kv8));
}

pub fn modelFacts(window: u32, verify: u32, g: anytype) lanes.Model {
    var facts = laneFacts(window, verify);
    if (@import("cuda_geometry.zig").dense27(g)) {
        facts.root_copies = true;
        facts.lone_first_copy_rows = 0;
    }
    return facts;
}

pub fn laneFacts(window: u32, verify: u32) lanes.Model {
    return .{ .exact_width = window, .lone_first_copy_rows = 16, .hidden_rows = true, .batch_rows = verify, .max_streams = E.max_segs, .streams_exact = true, .copy_match = 5, .context_copies = true, .lone_cost_tile = 16 };
}

pub fn pick(sampling: ?lanes.Sampling, position: u64) E.Draw {
    const s = sampling orelse return .{ .rule = null, .position = position };
    if (s.temperature <= 0) return .{ .rule = null, .position = position };
    return .{ .rule = cuda.sample.Rule.from(lanes.gpu_rule.rule(s)), .position = position };
}

test "verify rows policy: plain single stream uses 4, drafted or recalled single stream uses 64, parallel uses 128" {
    const Opts = @import("cuda_native.zig").Options;
    const g: E.Geometry = .{
        .hidden = 2560,
        .intermediate = 9216,
        .layers = 32,
        .vocab = 248320,
        .k_heads = 16,
        .v_heads = 32,
        .q_heads = 16,
        .kv_heads = 4,
        .eps = 1e-6,
        .tied = false,
        .context = 262144,
        .linear = @splat(false),
    };
    const cases = [_]struct { o: Opts, want: usize }{
        .{ .o = .{ .context = 4096, .drafts = false, .one_stream = false }, .want = 128 },
        .{ .o = .{ .context = 4096, .drafts = true, .one_stream = false }, .want = 128 },
        .{ .o = .{ .context = 4096, .drafts = false, .one_stream = true }, .want = 4 },
        .{ .o = .{ .context = 4096, .drafts = false, .drafter = "/dflash2", .one_stream = true }, .want = 4 },
        .{ .o = .{ .context = 4096, .drafts = false, .recall = true, .one_stream = true }, .want = 64 },
        .{ .o = .{ .context = 4096, .drafts = true, .one_stream = true }, .want = 64 },
        .{ .o = .{ .context = 4096, .drafts = true, .drafter = "/dflash2", .one_stream = true }, .want = 64 },
        .{ .o = .{ .context = 4096, .drafts = false, .mtp_drafts = 0, .one_stream = true }, .want = 64 },
        .{ .o = .{ .context = 4096, .drafts = false, .mtp_drafts = 0, .one_stream = true, .serving_drafts = false }, .want = 4 },
        .{ .o = .{ .context = 4096, .drafts = false, .mtp_drafts = 0, .one_stream = true, .serving_drafts = true }, .want = 64 },
        .{ .o = .{ .context = 4096, .drafts = false, .mtp_drafts = 0, .one_stream = true, .serving_drafts = false, .recall = true }, .want = 64 },
    };
    for (cases) |tc| {
        const v = verifyRows(tc.o);
        try std.testing.expectEqual(tc.want, v);
        const resolved = try scratch.resolveVerifyRows(g, v);
        const win: u32 = @intCast(@min(E.most_window, resolved));
        const facts = modelFacts(win, @intCast(resolved), g);
        try std.testing.expect(facts.exact_width <= facts.batch_rows);
        var cfg = try lanes.Config.init(std.testing.allocator, facts, win, win - 1);
        defer cfg.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, @intCast(resolved)), cfg.batch_rows);
        try std.testing.expectEqual(win, cfg.family_width);
    }
}

test "copy ramp: non-dense27 starts at 16 rows and doubles to 64 on full hits, while dense27 stays full width" {
    const a = std.testing.allocator;
    const g4b: E.Geometry = .{
        .hidden = 2560,
        .intermediate = 9216,
        .layers = 32,
        .vocab = 248320,
        .k_heads = 16,
        .v_heads = 32,
        .q_heads = 16,
        .kv_heads = 4,
        .eps = 1e-6,
        .tied = false,
        .context = 262144,
        .linear = @splat(false),
    };
    const g27b: E.Geometry = .{
        .hidden = 5120,
        .intermediate = 17408,
        .layers = 64,
        .vocab = 248320,
        .k_heads = 16,
        .v_heads = 48,
        .q_heads = 24,
        .kv_heads = 4,
        .eps = 1e-6,
        .tied = false,
        .context = 262144,
        .linear = @splat(false),
    };
    const f4 = modelFacts(64, 64, g4b);
    try std.testing.expect(!f4.root_copies);
    try std.testing.expectEqual(@as(u32, 0), f4.first_copy_rows);
    try std.testing.expectEqual(@as(u32, 16), f4.lone_first_copy_rows);
    var cfg4 = try lanes.Config.init(a, f4, 64, 63);
    defer cfg4.deinit(a);
    try std.testing.expectEqual(@as(u32, 63), cfg4.first_copy);
    try std.testing.expectEqual(@as(u32, 15), cfg4.lone_first_copy);
    try std.testing.expectEqual(@as(u32, 63), cfg4.max_copy);
    try std.testing.expectEqual(@as(u32, 64), cfg4.base_width);

    const f27 = modelFacts(64, 64, g27b);
    try std.testing.expect(f27.root_copies);
    try std.testing.expectEqual(@as(u32, 0), f27.first_copy_rows);
    try std.testing.expectEqual(@as(u32, 0), f27.lone_first_copy_rows);
    var cfg27 = try lanes.Config.init(a, f27, 64, 63);
    defer cfg27.deinit(a);
    try std.testing.expectEqual(@as(u32, 63), cfg27.first_copy);
    try std.testing.expectEqual(@as(u32, 63), cfg27.lone_first_copy);
    try std.testing.expectEqual(@as(u32, 63), cfg27.max_copy);
    try std.testing.expectEqual(@as(u32, 64), cfg27.base_width);

    var pattern: [80]u32 = undefined;
    for (&pattern, 0..) |*tok, i| tok.* = @intCast(11 + i);
    var prompt: [240]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = pattern[i % pattern.len];
    var target: lanes.fake.Fake = .{ .gpa = a, .probe_prompt = prompt.len, .cycle_after = 0, .pattern = &pattern };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var eng = lanes.Engine.init(a, &cfg4, target.backend(), clock.clock());
    defer eng.deinit();
    var suffix = try lanes.SuffixLookup.init(a, .{ .min_match = 5 });
    defer suffix.deinit();
    var stream = try lanes.Stream.init(a, .{ .id = "ramp", .prompt = &prompt, .max_new = 300, .proposer = suffix.proposer() });
    defer stream.deinit(a);
    try eng.addStream(&stream);

    try eng.step();
    try std.testing.expectEqual(@as(usize, 16), target.last_rows);
    try std.testing.expectEqual(@as(?u32, 31), stream.copy_width);
    try eng.step();
    try std.testing.expectEqual(@as(usize, 32), target.last_rows);
    try std.testing.expectEqual(@as(?u32, 63), stream.copy_width);
    try eng.step();
    try std.testing.expectEqual(@as(usize, 64), target.last_rows);
    try std.testing.expectEqual(@as(?u32, 63), stream.copy_width);

    target.pattern = &.{ 92, 93, 94 };
    try eng.step();
    try std.testing.expectEqual(@as(usize, 64), target.last_rows);
    try std.testing.expectEqual(@as(?u32, 15), stream.copy_width);
}

test "copy ramp: context_copy caps cleanly at 63 drafts while standalone copy and Recall start at 15" {
    const a = std.testing.allocator;
    const LongCopy = struct {
        enabled: bool = true,
        tokens: [80]u32 = blk: {
            var out: [80]u32 = undefined;
            for (&out, 0..) |*v, i| v.* = @intCast(101 + i);
            break :blk out;
        },
        fn propose(ptr: *anyopaque, _: []const u32, most: i64) ![]const u32 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            if (!self.enabled or most <= 0) return &.{};
            return self.tokens[0..@intCast(@min(@as(i64, self.tokens.len), most))];
        }
        fn match(ptr: *anyopaque) i64 {
            const self: *@This() = @ptrCast(@alignCast(ptr));
            return if (self.enabled) 5 else 0;
        }
    };
    var cfg = try lanes.Config.init(a, laneFacts(64, 128), 64, 63);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var eng = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer eng.deinit();
    eng.alone = true;
    var copy: LongCopy = .{};
    var stream = try lanes.Stream.init(a, .{
        .id = "extend",
        .prompt = &.{ 1, 2, 3, 4, 5 },
        .max_new = 128,
        .proposer = .{ .ptr = &copy, .vtable = &.{ .propose = LongCopy.propose, .last_match = LongCopy.match } },
    });
    defer stream.deinit(a);

    // Without a drafter head, a standalone lone copy window starts at lone_first_copy (15 drafts = 16 rows).
    const lone = try lanes.windows.plan(&eng, &stream, null);
    try std.testing.expectEqual(lanes.windows.Kind.copy, lone.kind);
    try std.testing.expectEqualSlices(u32, copy.tokens[0..15], lone.tokens);

    // With a 15-draft head whose 15th token diverges from an 80-token copy (15 + 49 = 64 uncapped), cap at 63 drafts.
    var parents: [15]i32 = undefined;
    for (&parents, 0..) |*up, i| up.* = @as(i32, @intCast(i)) - 1;
    var head_tokens: [15]u32 = undefined;
    @memcpy(head_tokens[0..14], copy.tokens[0..14]);
    head_tokens[14] = 999;
    stream.next = .{ .count = 15, .tokens = try a.dupe(u32, &head_tokens), .parents = try a.dupe(i32, &parents) };
    const extended = try lanes.windows.plan(&eng, &stream, null);
    try std.testing.expectEqual(lanes.windows.Kind.head, extended.kind);
    try std.testing.expect(extended.context_copy);
    try std.testing.expectEqual(@as(u32, 16), extended.branch_from);
    var want_tokens: [63]u32 = undefined;
    @memcpy(want_tokens[0..15], &head_tokens);
    @memcpy(want_tokens[15..63], copy.tokens[14..62]);
    try std.testing.expectEqualSlices(u32, &want_tokens, extended.tokens);
    var want_parents: [63]i32 = undefined;
    for (&want_parents, 0..) |*up, i| up.* = if (i == 15) 13 else @as(i32, @intCast(i)) - 1;
    try std.testing.expectEqualSlices(i32, &want_parents, extended.parents.?);

    // When the context proposer misses and Recall hits beside a queued head, Recall stays a ramped standalone copy.
    copy.enabled = false;
    var shared: lanes.recall.Shared = .{ .io = std.testing.io, .record = try lanes.recall.Record.init(a, 10) };
    defer shared.record.deinit();
    var rec_seq: [128]u32 = undefined;
    for (&rec_seq, 0..) |*v, i| v.* = @intCast(1 + i);
    try shared.record.add(&rec_seq);
    var rec: lanes.recall.Reader = .{ .gpa = a, .shared = &shared };
    defer rec.deinit();
    stream.recall = &rec;
    stream.context.clearRetainingCapacity();
    try stream.context.appendSlice(a, rec_seq[0..32]);
    stream.next = .{ .count = 15, .tokens = try a.dupe(u32, copy.tokens[0..15]), .parents = try a.dupe(i32, &parents) };
    const recalled = try lanes.windows.plan(&eng, &stream, null);
    try std.testing.expectEqual(lanes.windows.Kind.copy, recalled.kind);
    try std.testing.expect(recalled.recalled);
    try std.testing.expectEqualSlices(u32, rec_seq[32..47], recalled.tokens);

    // In multi-stream shared rounds (!alone), suffix and Recall copies still offer full 63 drafts to the allocator.
    eng.alone = false;
    copy.enabled = true;
    const shared_copy = try lanes.windows.plan(&eng, &stream, null);
    try std.testing.expectEqual(lanes.windows.Kind.copy, shared_copy.kind);
    try std.testing.expectEqualSlices(u32, copy.tokens[0..63], shared_copy.tokens);

    copy.enabled = false;
    const shared_recall = try lanes.windows.plan(&eng, &stream, null);
    try std.testing.expectEqual(lanes.windows.Kind.copy, shared_recall.kind);
    try std.testing.expect(shared_recall.recalled);
    try std.testing.expectEqualSlices(u32, rec_seq[32..95], shared_recall.tokens);

    // Forced-token sequences retain the full base_width (64 rows = 63 forced drafts).
    try stream.force.appendSlice(a, copy.tokens[0..70]);
    const forced = try lanes.windows.plan(&eng, &stream, null);
    try std.testing.expectEqual(lanes.windows.Kind.forced, forced.kind);
    try std.testing.expectEqualSlices(u32, copy.tokens[0..63], forced.tokens);
    try std.testing.expectEqual(@as(usize, 7), stream.force.items.len);
}
