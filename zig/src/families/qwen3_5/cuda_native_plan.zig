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
    facts.root_copies = @import("cuda_geometry.zig").dense27(g);
    return facts;
}

pub fn laneFacts(window: u32, verify: u32) lanes.Model {
    return .{ .exact_width = window, .hidden_rows = true, .batch_rows = verify, .max_streams = E.max_segs, .streams_exact = true, .copy_match = 5, .context_copies = true, .lone_cost_tile = 16 };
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
