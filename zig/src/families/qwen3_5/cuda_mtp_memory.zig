//! Peak device-memory admission for loading and calibrating Qwen's CUDA MTP drafter.
const std = @import("std");
const geometry = @import("cuda_geometry.zig");
const weights = @import("cuda_mtp_weights.zig");
const types = @import("cuda_mtp_types.zig");

pub const Room = struct { ctx: *anyopaque, read: *const fn (*anyopaque) ?u64 };

pub fn check(gpa: std.mem.Allocator, io: std.Io, g: geometry.Geometry, dir: []const u8, scratch_bytes: usize, ring_bytes: usize, calibration_cache_bytes: usize, extra_resident_bytes: usize, room: ?Room) !void {
    const plan = try weights.allocationPlan(gpa, io, g, dir);
    const peak = try peakBytes(plan.resident, plan.staging, scratch_bytes, ring_bytes, calibration_cache_bytes, extra_resident_bytes, g.hidden, types.max_lanes);
    if (room) |r| {
        const available = r.read(r.ctx) orelse return error.MtpBudgetUnavailable;
        const need = std.math.cast(u64, peak) orelse return error.MtpMemorySizeOverflow;
        if (need > available) {
            if (!@import("builtin").is_test) std.log.err("qwen MTP startup needs {d:.2} GiB at its peak; {d:.2} GiB remains after the CUDA reserve", .{ @as(f64, @floatFromInt(need)) / (1 << 30), @as(f64, @floatFromInt(available)) / (1 << 30) });
            return error.MtpDoesNotFit;
        }
    }
}

pub fn peakBytes(resident_weights: usize, staging_weights: usize, scratch: usize, ring: usize, calibration_cache: usize, extra_resident: usize, hidden: usize, lanes: usize) !usize {
    const hidden_bytes = std.math.mul(usize, hidden, 4) catch return error.MtpMemorySizeOverflow;
    const held_bytes = std.math.mul(usize, lanes, 4) catch return error.MtpMemorySizeOverflow;
    const ctx_hidden = std.math.add(usize, ring, hidden_bytes) catch return error.MtpMemorySizeOverflow;
    const ctx_bytes = std.math.add(usize, ctx_hidden, held_bytes) catch return error.MtpMemorySizeOverflow;
    const resident_state = std.math.add(usize, scratch, ctx_bytes) catch return error.MtpMemorySizeOverflow;
    const resident_peak = std.math.add(usize, resident_weights, resident_state) catch return error.MtpMemorySizeOverflow;
    const loading_peak = std.math.add(usize, resident_weights, staging_weights) catch return error.MtpMemorySizeOverflow;
    // Calibration follows warm-up release: target cache and deferred W4A8 coexist with MTP weights and scratch.
    const calibration_extra = std.math.add(usize, calibration_cache, extra_resident) catch return error.MtpMemorySizeOverflow;
    const calibration_state = std.math.add(usize, scratch, calibration_extra) catch return error.MtpMemorySizeOverflow;
    const calibration_peak = std.math.add(usize, resident_weights, calibration_state) catch return error.MtpMemorySizeOverflow;
    return @max(@max(resident_peak, loading_peak), calibration_peak);
}

test "MTP startup peak counts resident state, conversion staging, calibration cache, and deferred W4A8 workspace" {
    try std.testing.expectEqual(@as(usize, 158), try peakBytes(100, 40, 20, 10, 30, 0, 5, 2));
    try std.testing.expectEqual(@as(usize, 300), try peakBytes(100, 200, 10, 10, 20, 0, 1, 1));
    try std.testing.expectEqual(@as(usize, 230), try peakBytes(100, 20, 10, 10, 120, 0, 1, 1));
    // Deferred W4A8 workspace raises the calibration peak when target layers did not allocate it earlier.
    try std.testing.expectEqual(@as(usize, 270), try peakBytes(100, 20, 10, 10, 120, 40, 1, 1));
    try std.testing.expectEqual(@as(usize, 250), try peakBytes(100, 40, 20, 10, 30, 100, 5, 2));
}

test "MTP startup peak rejects allocation-size overflow" {
    try std.testing.expectError(error.MtpMemorySizeOverflow, peakBytes(std.math.maxInt(usize), 1, 0, 0, 0, 0, 0, 0));
    try std.testing.expectError(error.MtpMemorySizeOverflow, peakBytes(0, 0, 0, 0, 0, 0, std.math.maxInt(usize), 1));
    try std.testing.expectError(error.MtpMemorySizeOverflow, peakBytes(0, 0, 1, 0, std.math.maxInt(usize), 0, 0, 0));
    try std.testing.expectError(error.MtpMemorySizeOverflow, peakBytes(0, 0, 0, 0, 1, std.math.maxInt(usize), 0, 0));
}

test "MTP startup budget check refuses when deferred W4A8 workspace pushes calibration peak over room" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const file = try tmp.dir.createFile(io, weights.file, .{});
    file.close(io);
    const g: geometry.Geometry = .{
        .hidden = 256,
        .intermediate = 128,
        .layers = 1,
        .vocab = 256,
        .k_heads = 1,
        .v_heads = 1,
        .q_heads = 2,
        .kv_heads = 1,
        .eps = 1e-6,
        .tied = false,
        .context = 512,
        .experts = 4,
        .linear = @splat(false),
    };
    const plan = try weights.allocationPlan(a, io, g, root);
    const base = try peakBytes(plan.resident, plan.staging, 4096, 1024, plan.staging + 4096, 0, g.hidden, types.max_lanes);
    const extra = @import("cuda_prompt_int8.zig").workspaceBytes(g, 512);
    const with_int8 = try peakBytes(plan.resident, plan.staging, 4096, 1024, plan.staging + 4096, extra, g.hidden, types.max_lanes);
    try std.testing.expectEqual(base + extra, with_int8);
    const Budget = struct {
        available: u64,
        fn read(p: *anyopaque) ?u64 {
            return @as(*const @This(), @ptrCast(@alignCast(p))).available;
        }
    };
    var tight: Budget = .{ .available = base };
    const room: Room = .{ .ctx = &tight, .read = Budget.read };
    try check(a, io, g, root, 4096, 1024, plan.staging + 4096, 0, room);
    try std.testing.expectError(error.MtpDoesNotFit, check(a, io, g, root, 4096, 1024, plan.staging + 4096, extra, room));
    tight.available = with_int8;
    try check(a, io, g, root, 4096, 1024, plan.staging + 4096, extra, room);
}
