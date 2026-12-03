//! The engine's separate CUDA scratch allocation: mixer and dense MLP rows share one region.
const std = @import("std");
const cuda = @import("cuda");
const geometry = @import("cuda_geometry.zig");
const routed = @import("cuda_routed.zig");
const Round = @import("cuda_round.zig");
const DeviceBuffer = cuda.DeviceBuffer;
const head_dim = geometry.head_dim;
const max_rows = Round.max_rows;
const most_verify = Round.most_verify;
const max_chunks = 64;
/// Minimum verify scratch rows: warmCache's 3-row tree captures in the 4-row bucket.
pub const min_verify: usize = 4;

pub const Mode = enum { measure, allocate };

pub fn aligned(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

pub fn argmaxSlices(vocab: usize) usize {
    return (vocab + 4095) / 4096;
}

/// Smallest captured verify bucket holding `rows` rows (matches cuda_shapes.Shape.init).
pub fn verifyBucket(rows: usize) usize {
    return if (rows <= 1) 1 else if (rows <= 4) 4 else if (rows <= 8) 8 else std.mem.alignForward(usize, rows, 16);
}

/// Validate `verify_rows` and round up to its captured bucket ceiling (never past `most_verify`).
pub fn verifyScratchRows(verify_rows: usize) !usize {
    if (verify_rows == 0 or verify_rows > most_verify) return error.InvalidScratchRows;
    return verifyBucket(verify_rows);
}

/// Startup `verify_rows`: at least `min_verify`, keeping `most_verify` when odd groups use decode partials.
pub fn resolveVerifyRows(g: geometry.Geometry, requested: usize) !usize {
    const bucketed = try verifyScratchRows(requested);
    if ((g.q_heads / g.kv_heads) % 2 != 0) return most_verify;
    return @max(min_verify, bucketed);
}

/// Measure or carve row-dependent forward scratch and fixed verify buffers.
pub fn scratch(e: anytype, rows: usize, mode: Mode) !usize {
    if (rows == 0 or rows > max_rows) return error.InvalidScratchRows;
    const Take = struct {
        e: @TypeOf(e),
        mode: Mode,
        total: usize = 0,

        const Mark = struct { total: usize };

        pub fn alloc(t: *@This(), bytes: usize) !u64 {
            const at = t.total;
            t.total += aligned(bytes);
            return if (t.mode == .measure) 0 else t.e.scratch_buf.?.ptr + at;
        }

        fn mark(t: *const @This()) Mark {
            return .{ .total = t.total };
        }

        fn rewind(t: *@This(), start: Mark) Mark {
            const end = t.mark();
            t.total = start.total;
            return end;
        }

        fn past(t: *@This(), ends: []const Mark) void {
            for (ends) |m| t.total = @max(t.total, m.total);
        }
    };
    var t: Take = .{ .e = e, .mode = mode };
    const g = e.g;
    const wide = @max(g.valueWidth(), g.attnWidth(), g.hidden);
    inline for (.{ "h", "x", "r" }) |name| @field(e, name) = try t.alloc(rows * g.hidden * 2);
    e.xs = try t.alloc(rows * (@max(g.intermediate, wide) / 64) * 4);
    // a layer's mixer, then its MLP, pass only h, x, xs and r (outside it): their rows share one start
    const shared = t.mark();
    inline for (.{ "y", "mix", "z", "v" }) |name| @field(e, name) = try t.alloc(rows * wide * 2);
    inline for (.{ "q", "k" }) |name| @field(e, name) = try t.alloc(rows * g.k_heads * geometry.dk * 2);
    e.qkv = try t.alloc(rows * g.convWidth() * 2);
    inline for (.{ "a", "b", "beta" }) |name| @field(e, name) = try t.alloc(rows * g.v_heads * 2);
    e.g_ = try t.alloc(rows * g.v_heads * 4);
    const delta = t.rewind(shared);
    inline for (.{ "y", "mix" }) |_| _ = try t.alloc(rows * wide * 2); // the attention mixer's y and mix: the same rows
    e.qraw = try t.alloc(rows * 2 * g.attnWidth() * 2);
    e.qn = try t.alloc(rows * g.attnWidth() * 2);
    inline for (.{ "kraw", "vraw", "kn" }) |name| @field(e, name) = try t.alloc(rows * g.kv_heads * head_dim * 2);
    const attention = t.rewind(shared);
    inline for (.{ "gate", "up", "act" }) |name| @field(e, name) = try t.alloc(rows * g.intermediate * 2);
    t.past(&.{ delta, attention });
    // the decode partials: verify rows only (a prompt chunk's attention runs cuda_prompt_attention's tiles)
    const verify = try verifyScratchRows(e.verify_rows);
    const partials = try std.math.mul(usize, try std.math.mul(usize, verify, g.q_heads), max_chunks);
    e.pm = try t.alloc(try std.math.mul(usize, partials, 4));
    e.pl = try t.alloc(try std.math.mul(usize, partials, 4));
    e.po = try t.alloc(try std.math.mul(usize, try std.math.mul(usize, partials, head_dim), 4));
    // a stage without the head keeps no logits
    e.logits = if (g.heads) try t.alloc(try std.math.mul(usize, try std.math.mul(usize, verify, g.vocab), 2)) else 0;
    if (g.moe()) e.routed = try routed.Scratch.carve(&t, g, rows);
    e.amax = if (g.heads) try t.alloc(try std.math.mul(usize, try std.math.mul(usize, verify, argmaxSlices(g.vocab)), 8)) else 0;
    e.picks = if (g.heads) try t.alloc(try std.math.mul(usize, verify, cuda.sample.Draws.row_scratch)) else 0;
    return t.total;
}

/// A reservation for the requested rows, bounded by the ceiling: scratch_rows (solo rows at most), never max_rows.
pub fn growthCapacity(capacity: usize, rows: usize, ceiling: usize) usize {
    if (capacity >= rows) return capacity;
    if (capacity == 0) return rows;
    return @max(rows, ceiling);
}

/// The main scratch also serves verify forwards, independently of the prompt ceiling.
fn mainGrowthCeiling(prompt_rows: usize, verify_rows: usize) usize {
    return @max(prompt_rows, verify_rows);
}

/// Refuse a forward that exceeds the scratch capacity committed during startup.
pub fn requireCapacity(capacity: usize, rows: usize) !void {
    if (rows == 0 or rows > max_rows) return error.InvalidScratchRows;
    if (rows > capacity) return error.ScratchCapacityExceeded;
}

test "scratch startup capacity refuses rows beyond its reserved ceiling" {
    try requireCapacity(128, 128);
    try std.testing.expectError(error.ScratchCapacityExceeded, requireCapacity(128, 129));
    try std.testing.expectError(error.InvalidScratchRows, requireCapacity(128, 0));
    try std.testing.expectEqual(@as(usize, 128), mainGrowthCeiling(64, 128));
    try std.testing.expectEqual(@as(usize, 256), mainGrowthCeiling(256, 128));
    try std.testing.expectEqual(@as(usize, 40), growthCapacity(0, 40, 512));
    try std.testing.expectEqual(@as(usize, 512), growthCapacity(32, 40, 512));
    try std.testing.expectEqual(@as(usize, 64), growthCapacity(32, 40, 64));
    // TF_QWEN35_CHUNK_SOLO unset, --context 8192 and more: startup reserves main's 4096 rows, 8192 only when set
    const solo = @import("cuda_solo.zig");
    for ([_]usize{ 8192, 262144 }) |context| for ([_]?[]const u8{ null, "8192" }) |raw| {
        const rows = solo.scratchRows(try solo.rowsOf(raw, false), context);
        const want: usize = if (raw == null) 4096 else 8192;
        try std.testing.expectEqual(want, growthCapacity(0, @max(rows, most_verify), mainGrowthCeiling(rows, most_verify)));
        try std.testing.expectEqual(want, growthCapacity(most_verify, rows, rows)); // the INT8 workspace's growth
    };
}

test "verify scratch: pm/pl/po/logits/amax/picks scale with verify_rows and save exact bytes on Qwen3.5-4B" {
    const Engine = @import("cuda_engine.zig").Engine;
    const Shape = @import("cuda_shapes.zig").Shape;
    var g: geometry.Geometry = .{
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
        .linear = @splat(true),
    };
    for (0..g.layers) |i| g.linear[i] = (i + 1) % 4 != 0;

    // Bucket helper agrees with captured verify shapes across the full 1..128 envelope.
    for (1..most_verify + 1) |r| {
        const want: usize = Shape.init(r, 1, true, false, 1).total;
        try std.testing.expectEqual(want, try verifyScratchRows(r));
    }
    try std.testing.expectError(error.InvalidScratchRows, verifyScratchRows(0));
    try std.testing.expectError(error.InvalidScratchRows, verifyScratchRows(most_verify + 1));

    var totals: [3]usize = undefined;
    for ([_]usize{ 128, 64, 4 }, 0..) |vr, idx| {
        var e: Engine = undefined;
        e.g = g;
        e.verify_rows = vr;
        e.scratch_buf = .{ .d = undefined, .ptr = 0x100000, .len = 1 << 31 };
        const measured = try scratch(&e, 4096, .measure);
        const allocated = try scratch(&e, 4096, .allocate);
        try std.testing.expectEqual(measured, allocated);
        totals[idx] = measured;
        // Every verify pointer is 256-byte aligned and spaced by the right-sized verify row count.
        const partials = vr * g.q_heads * max_chunks;
        try std.testing.expectEqual(aligned(partials * 4), e.pl - e.pm);
        try std.testing.expectEqual(aligned(partials * 4), e.po - e.pl);
        try std.testing.expectEqual(aligned(partials * head_dim * 4), e.logits - e.po);
        try std.testing.expectEqual(aligned(vr * g.vocab * 2), e.amax - e.logits);
        try std.testing.expectEqual(aligned(vr * argmaxSlices(g.vocab) * 8), e.picks - e.amax);
        try std.testing.expectEqual(e.scratch_buf.?.ptr + measured, e.picks + aligned(vr * cuda.sample.Draws.row_scratch));
    }
    // Exact Qwen3.5-4B verify scratch savings vs 128 rows: 95.34 MiB (at 64) and 184.72 MiB (at 4).
    try std.testing.expectEqual(@as(usize, 99_973_632), totals[0] - totals[1]);
    try std.testing.expectEqual(@as(usize, 193_698_816), totals[0] - totals[2]);

    // Non-head pipeline stage omits logits/amax/picks and still right-sizes pm/pl/po.
    var headless: Engine = undefined;
    headless.g = g;
    headless.g.heads = false;
    headless.verify_rows = 4;
    headless.scratch_buf = .{ .d = undefined, .ptr = 0x100000, .len = 1 << 31 };
    const headless_bytes = try scratch(&headless, 4096, .allocate);
    try std.testing.expectEqual(@as(u64, 0), headless.logits);
    try std.testing.expectEqual(@as(u64, 0), headless.amax);
    try std.testing.expectEqual(@as(u64, 0), headless.picks);
    try std.testing.expect(headless_bytes < totals[2]);

    // Invalid verify_rows rejected before carving; odd GQA groups keep most_verify for prompt fallbacks.
    var bad: Engine = undefined;
    bad.g = g;
    bad.verify_rows = 0;
    try std.testing.expectError(error.InvalidScratchRows, scratch(&bad, 64, .measure));
    bad.verify_rows = most_verify + 1;
    try std.testing.expectError(error.InvalidScratchRows, scratch(&bad, 64, .measure));
    try std.testing.expectEqual(@as(usize, min_verify), try resolveVerifyRows(g, 1));
    try std.testing.expectEqual(@as(usize, 64), try resolveVerifyRows(g, 64));
    try std.testing.expectEqual(@as(usize, 128), try resolveVerifyRows(g, 128));
    var odd = g;
    odd.q_heads = 3;
    odd.kv_heads = 1;
    try std.testing.expectEqual(@as(usize, most_verify), try resolveVerifyRows(odd, 4));
    try std.testing.expectEqual(@as(usize, most_verify), try resolveVerifyRows(odd, 64));
}

/// Ensure scratch is allocated during startup, before any request forward uses it.
pub fn ensureScratch(e: anytype, rows: usize) !void {
    if (rows == 0 or rows > max_rows) return error.InvalidScratchRows;
    if (rows <= e.scratch_capacity) return;
    const capacity = growthCapacity(e.scratch_capacity, rows, mainGrowthCeiling(e.scratch_rows, e.verify_rows));
    var measured = e.*;
    const bytes = try scratch(&measured, capacity, .measure);
    var replacement = DeviceBuffer.alloc(e.d, bytes) catch {
        std.log.err("Qwen3.5 CUDA scratch startup allocation failed: {d} bytes for {d} rows", .{ bytes, capacity });
        return error.ScratchGrowFailed;
    };
    e.stream.synchronize() catch |err| {
        replacement.free();
        return err;
    };
    var it = e.graphs.valueIterator();
    while (it.next()) |graph| graph.deinit();
    e.graphs.clearRetainingCapacity();
    const previous = e.scratch_buf;
    const previous_capacity = e.scratch_capacity;
    e.scratch_buf = replacement;
    e.scratch_capacity = capacity;
    _ = scratch(e, capacity, .allocate) catch |err| {
        e.scratch_buf = previous;
        e.scratch_capacity = previous_capacity;
        if (previous_capacity > 0) _ = scratch(e, previous_capacity, .allocate) catch {};
        replacement.free();
        return err;
    };
    if (previous) |old_value| {
        var old = old_value;
        old.free();
    }
}
