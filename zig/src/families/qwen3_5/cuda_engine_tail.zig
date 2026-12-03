//! Fallible post-load allocations, synchronization and warmup before the engine takes ownership.
const std = @import("std");
const cuda = @import("cuda");
const DeviceBuffer = cuda.DeviceBuffer;
const tables_len = @import("cuda_round.zig").bytes;

/// Pinned host logits bytes for `rows` bf16 rows, at least `verify_rows * 4` for `.draws` readback.
pub fn hostLogitsBytes(rows: usize, vocab: usize, verify_rows: usize) !usize {
    const logits_bytes = try std.math.mul(usize, try std.math.mul(usize, rows, vocab), 2);
    const draw_bytes = try std.math.mul(usize, verify_rows, 4);
    return @max(logits_bytes, draw_bytes);
}

/// Grow pinned `host_logits` lazily when `.logits` asks for more rows than held, capped at `verify_rows`.
pub fn ensureHostLogits(e: anytype, rows: usize) !void {
    if (rows == 0 or rows > e.verify_rows) return error.InvalidHostLogitsRows;
    if (rows <= e.host_logits_rows) return;
    const bytes = try hostLogitsBytes(rows, e.g.vocab, e.verify_rows);
    var replacement = try cuda.HostBuffer.alloc(e.d, bytes);
    errdefer replacement.free();
    const had = e.host_logits_rows > 0;
    if (had) try e.stream.synchronize();
    var old = e.host_logits;
    e.host_logits = replacement;
    e.host_logits_rows = rows;
    if (had) old.free();
    replacement = undefined;
}

/// Free whatever pinned `host_logits` capacity is currently held, idempotently.
pub fn freeHostLogits(e: anytype) void {
    if (e.host_logits_rows == 0) return;
    e.host_logits.free();
    e.host_logits_rows = 0;
}

pub fn finish(e: anytype, io: std.Io, started: i96) !void {
    errdefer if (e.kit) |k| k.deinit(e.gpa);
    errdefer if (comptime @hasField(@TypeOf(e.*), "tfq3")) if (e.tfq3) |t| t.deinit(e.gpa);
    e.tables = try DeviceBuffer.alloc(e.d, tables_len);
    errdefer e.tables.free();
    e.staged = try cuda.HostBuffer.alloc(e.d, tables_len);
    errdefer e.staged.free();
    // Pin 1 logit row at startup (0.47 MiB for 248,320 vocab); multi-row `.logits` grows lazily.
    e.host_logits_rows = 0;
    e.host_logits = try cuda.HostBuffer.alloc(e.d, try hostLogitsBytes(1, e.g.vocab, e.verify_rows));
    e.host_logits_rows = 1;
    errdefer freeHostLogits(e);
    try e.stream.synchronize();
    try e.finishWarm(io, started);
}

test "host_logits: startup pins one row, lazily grows up to verify_rows, rolls back on faults and frees cleanly" {
    const t = std.testing;
    const Stub = struct {
        var allocs: usize = 0;
        var frees: usize = 0;
        var syncs: usize = 0;
        var last_bytes: usize = 0;
        var sync_before_free: bool = false;
        var fail_alloc: bool = false;
        var fail_sync: bool = false;
        var next_addr: usize = 0x100000;
        var live_ptrs: [16]usize = @splat(0);
        var live_count: usize = 0;

        fn reset() void {
            allocs = 0;
            frees = 0;
            syncs = 0;
            last_bytes = 0;
            sync_before_free = false;
            fail_alloc = false;
            fail_sync = false;
            next_addr = 0x100000;
            live_count = 0;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            if (fail_alloc) return cuda.abi.error_not_ready;
            allocs += 1;
            last_bytes = len;
            next_addr += 0x100000;
            live_ptrs[live_count] = next_addr;
            live_count += 1;
            out.* = @ptrFromInt(next_addr);
            return 0;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) cuda.abi.Result {
            frees += 1;
            sync_before_free = syncs > 0;
            const addr = @intFromPtr(ptr.?);
            for (0..live_count) |i| {
                if (live_ptrs[i] == addr) {
                    live_count -= 1;
                    live_ptrs[i] = live_ptrs[live_count];
                    return 0;
                }
            }
            unreachable; // double-free or unknown pointer
        }
        fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            if (fail_sync) return cuda.abi.error_not_ready;
            syncs += 1;
            return 0;
        }
        fn devAlloc(out: *u64, _: usize) callconv(.c) cuda.abi.Result {
            out.* = 0x2000;
            return 0;
        }
        fn devFree(_: u64) callconv(.c) cuda.abi.Result {
            return 0;
        }
    };
    const FakeEngine = struct {
        gpa: std.mem.Allocator = t.allocator,
        d: *cuda.Driver,
        kit: ?*struct {
            pub fn deinit(_: *@This(), _: std.mem.Allocator) void {}
        } = null,
        stream: cuda.Stream,
        g: struct { vocab: usize = 248320 } = .{},
        verify_rows: usize = 128,
        tables: cuda.DeviceBuffer = undefined,
        staged: cuda.HostBuffer = undefined,
        host_logits: cuda.HostBuffer = undefined,
        host_logits_rows: usize = 0,
        pub fn finishWarm(_: *@This(), _: std.Io, _: i96) !void {}
    };

    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Stub.devAlloc;
    d.api.cuMemFree_v2 = Stub.devFree;
    d.api.cuMemHostAlloc = Stub.hostAlloc;
    d.api.cuMemFreeHost = Stub.hostFree;
    d.api.cuStreamSynchronize = Stub.wait;

    // Tiny vocab still reserves verify_rows * 4 bytes so `.draws` token readback stays in-bounds.
    try t.expectEqual(@as(usize, 512), try hostLogitsBytes(1, 8, 128));
    // Real Qwen3.5 vocab pins exactly 1 row (496,640 B = 0.47 MiB), saving 63,073,280 B (60.15 MiB) vs 128 rows.
    const one_row = try hostLogitsBytes(1, 248320, 128);
    const full_128 = try hostLogitsBytes(128, 248320, 128);
    try t.expectEqual(@as(usize, 496_640), one_row);
    try t.expectEqual(@as(usize, 63_073_280), full_128 - one_row);

    Stub.reset();
    var e: FakeEngine = .{ .d = &d, .stream = .{ .d = &d, .handle = null } };
    try finish(&e, t.io, 0);
    try t.expectEqual(@as(usize, 1), e.host_logits_rows);
    try t.expectEqual(one_row, e.host_logits.bytes.len);
    try t.expectEqual(one_row, Stub.last_bytes);
    const start_allocs = Stub.allocs;

    // 1-row `.last` / `.logits` performs no allocation or stream sync.
    Stub.syncs = 0;
    try ensureHostLogits(&e, 1);
    try t.expectEqual(start_allocs, Stub.allocs);
    try t.expectEqual(@as(usize, 0), Stub.syncs);

    // Growing to 4 rows allocates 4 * vocab * 2, syncs before freeing old buffer, and updates capacity.
    const ptr1 = @intFromPtr(e.host_logits.bytes.ptr);
    try ensureHostLogits(&e, 4);
    try t.expectEqual(start_allocs + 1, Stub.allocs);
    try t.expectEqual(@as(usize, 1), Stub.frees);
    try t.expect(Stub.sync_before_free);
    try t.expectEqual(@as(usize, 4), e.host_logits_rows);
    try t.expectEqual(@as(usize, 4 * 248320 * 2), e.host_logits.bytes.len);
    try t.expect(@intFromPtr(e.host_logits.bytes.ptr) != ptr1);

    // Smaller requests reuse existing capacity without reallocating.
    try ensureHostLogits(&e, 3);
    try t.expectEqual(start_allocs + 1, Stub.allocs);

    // Out-of-range row counts are rejected cleanly without mutating state.
    try t.expectError(error.InvalidHostLogitsRows, ensureHostLogits(&e, 0));
    try t.expectError(error.InvalidHostLogitsRows, ensureHostLogits(&e, 129));
    try t.expectEqual(@as(usize, 4), e.host_logits_rows);

    // Failed alloc during grow leaves previous buffer and row count intact with zero leaks.
    const ptr4 = @intFromPtr(e.host_logits.bytes.ptr);
    Stub.fail_alloc = true;
    try t.expectError(error.NotReady, ensureHostLogits(&e, 16));
    Stub.fail_alloc = false;
    try t.expectEqual(@as(usize, 4), e.host_logits_rows);
    try t.expectEqual(ptr4, @intFromPtr(e.host_logits.bytes.ptr));

    // Failed stream sync during grow frees the replacement and retains the old buffer.
    const frees_before = Stub.frees;
    Stub.fail_sync = true;
    try t.expectError(error.NotReady, ensureHostLogits(&e, 16));
    Stub.fail_sync = false;
    try t.expectEqual(frees_before + 1, Stub.frees);
    try t.expectEqual(@as(usize, 4), e.host_logits_rows);
    try t.expectEqual(ptr4, @intFromPtr(e.host_logits.bytes.ptr));

    // Teardown frees the grown buffer once and is idempotent.
    freeHostLogits(&e);
    freeHostLogits(&e);
    try t.expectEqual(@as(usize, 0), e.host_logits_rows);
    e.staged.free();
    e.tables.free();
    try t.expectEqual(@as(usize, 0), Stub.live_count);
}
