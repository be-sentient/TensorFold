//! The Qwen3.5 CUDA disk image's tests: it covers a host copy, goes to disk and back byte-equal, refuses what differs.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const disk = @import("cuda_disk.zig");
const reuse = @import("cuda_reuse.zig");
const engine = @import("cuda_engine.zig");
const geometry = @import("cuda_geometry.zig");
const pc = api.prompt_cache;
const rows = pc.rows;
const Engine = engine.Engine;
const Copy = reuse.Copy;

/// Pinned host memory from the C heap, as the driver would hand it out.
const HostFake = struct {
    var live_allocs: usize = 0;
    var alloc_count: usize = 0;
    var live_bytes: usize = 0;
    var peak_bytes: usize = 0;
    fn resetPeak() void {
        alloc_count = 0;
        peak_bytes = live_bytes;
    }
    fn alloc(p: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        const raw = std.c.malloc(len + 16) orelse return 2;
        const bytes: [*]u8 = @ptrCast(raw);
        std.mem.writeInt(usize, bytes[0..@sizeOf(usize)], len, .little);
        p.* = bytes + 16;
        live_allocs += 1;
        alloc_count += 1;
        live_bytes += len;
        peak_bytes = @max(peak_bytes, live_bytes);
        return cuda.abi.success;
    }
    fn free(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        const ptr = p orelse return cuda.abi.success;
        const base: [*]u8 = @as([*]u8, @ptrCast(ptr)) - 16;
        const len = std.mem.readInt(usize, base[0..@sizeOf(usize)], .little);
        live_allocs -= 1;
        live_bytes -= len;
        std.c.free(base);
        return cuda.abi.success;
    }
    var fail_sync = false;
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return if (fail_sync) cuda.abi.error_not_ready else cuda.abi.success;
    }
    fn dtoh(dst: ?*anyopaque, src: u64, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const out: [*]u8 = @ptrCast(dst.?);
        @memset(out[0..len], @truncate(src ^ len));
        return cuda.abi.success;
    }
};

/// Three linear layers then attention, twice: the 27B's pattern at a test's size.
fn testGeometry() geometry.Geometry {
    var g: geometry.Geometry = undefined;
    g.hidden = 256;
    g.k_heads = 2;
    g.v_heads = 4;
    g.q_heads = 4;
    g.kv_heads = 2;
    g.layers = 8;
    g.first = 0; // one engine, not a pipeline stage
    g.whole = 0;
    @memset(&g.linear, false);
    for (0..g.layers) |i| g.linear[i] = i % 4 != 3;
    return g;
}

const Fixture = struct {
    d: cuda.Driver,
    e: Engine,
    caches: std.AutoHashMapUnmanaged(*@import("lanes").Stream, *engine.Cache) = .empty,
    seen: std.AutoHashMapUnmanaged(*@import("lanes").Stream, []reuse.Seen) = .empty,
    t: reuse.Target = undefined,

    fn init(f: *Fixture, kv8: bool) void {
        var a: cuda.abi.Api = undefined;
        a.cuMemHostAlloc = HostFake.alloc;
        a.cuMemFreeHost = HostFake.free;
        a.cuStreamSynchronize = HostFake.sync;
        a.cuMemcpyDtoHAsync_v2 = HostFake.dtoh;
        f.d = .{ .lib = undefined, .api = a };
        f.e = undefined;
        f.e.kit = null;
        f.e.gpa = std.testing.allocator;
        f.e.d = &f.d;
        f.e.g = testGeometry();
        f.e.stream = .{ .d = &f.d, .handle = null };
        if (comptime @hasField(Engine, "kv8")) f.e.kv8 = kv8;
        f.t = .{ .e = &f.e, .caches = &f.caches, .seen = &f.seen };
    }

    /// A kept state at `at` whose bytes are a function of position and piece: a longer state extends a shorter one.
    fn kept(f: *Fixture, at: u32) !*Copy {
        const c = try disk.blankCopy(&f.e, at, null);
        const l = reuse.layoutOf(&f.e, at);
        var off: usize = 0;
        for (0..l.count()) |i| {
            const p = l.piece(i);
            const row = if (i == 0) p.len else p.len / at;
            for (c.host.bytes[off..][0..p.len], 0..) |*b, j| b.* = @truncate(i *% 131 +% (j / row) *% 7 +% j % row);
            if (i == 0) @memset(c.host.bytes[off..][0..p.len], @truncate(at)); // the recurrences: the position's own
            off += p.len;
        }
        return c;
    }

    fn snapshots(f: *Fixture) pc.Snapshots {
        return .{ .ptr = &f.t, .vtable = &vtable };
    }

    const vtable: pc.Snapshots.VTable = .{ .bytes = reuse.bytes, .save = reuse.save, .restore = reuse.restore, .drop = reuse.drop, .rows = &disk.image };
};

fn imageOf(a: std.mem.Allocator, f: *Fixture, c: *Copy) ![]u8 {
    var parts: std.ArrayList(rows.image.Part) = .empty;
    defer parts.deinit(a);
    try disk.partsOf(&f.e, @intCast(c.at), &parts, a);
    const out = try a.alloc(u8, @intCast(rows.image.imageBytes(parts.items)));
    try disk.image.gather(&f.t, c, &.{.{ .off = 0, .len = out.len }}, out);
    return out;
}

test "the image is the host copy and 16 bytes of words, its rows split into 256-token blocks, bf16 and fp8" {
    const a = std.testing.allocator;
    for ([_]bool{ false, true }) |kv8| {
        var f: Fixture = .{ .d = undefined, .e = undefined };
        f.init(kv8);
        for ([_]u32{ 1, 255, 256, 4096, 4100 }) |at| {
            var parts: std.ArrayList(rows.image.Part) = .empty;
            defer parts.deinit(a);
            try disk.partsOf(&f.e, at, &parts, a);
            try std.testing.expect(rows.image.valid(parts.items, at, rows.block_tokens));
            try std.testing.expectEqual(16 + reuse.layoutOf(&f.e, at).total(), rows.image.imageBytes(parts.items));
            try std.testing.expectEqual(f.e.g.stateBytes(), parts.items[1].bytes); // the recurrences and tails, own
        }
    }
}

test "gather and scatter give back the copy byte for byte; a copy kept with images stays off disk" {
    const a = std.testing.allocator;
    var f: Fixture = .{ .d = undefined, .e = undefined };
    f.init(true);
    defer f.t.spares.deinit(); // blanks and saves through the target leave their buffers on its list
    const c = try f.kept(512);
    defer reuse.dropCopy(&f.e, c);
    c.delta = -3;
    const img = try imageOf(a, &f, c);
    defer a.free(img);
    const back: *Copy = @ptrCast(@alignCast(try disk.image.blank(&f.t, 512)));
    defer reuse.dropCopy(&f.e, back);
    // two pieces, split inside the words: the store reads blocks and a state's own ranges apart
    try disk.image.scatter(&f.t, back, &.{ .{ .off = 0, .len = 9 }, .{ .off = 9, .len = img.len - 9 } }, img);
    try std.testing.expectEqualSlices(u8, c.host.bytes[0..c.len], back.host.bytes[0..back.len]);
    try std.testing.expectEqual(@as(i32, -3), back.delta);
    try std.testing.expect(disk.image.whole.?(&f.t, c));
    var images = [_]reuse.Seen{.{ .at = 4, .id = 9 }};
    const own = c.images;
    c.images = &images;
    try std.testing.expect(!disk.image.whole.?(&f.t, c));
    c.images = own;
    // a state read back into another position or format restores nowhere
    const other: *Copy = @ptrCast(@alignCast(try disk.image.blank(&f.t, 512)));
    defer reuse.dropCopy(&f.e, other);
    other.format = .bf16;
    try std.testing.expectError(error.KeptWordsDiffer, disk.image.scatter(&f.t, other, &.{.{ .off = 0, .len = img.len }}, img));
}

/// Every file under `path` whose name ends in `ext`: cut to 100 bytes, or byte 40 overwritten.
fn spoil(a: std.mem.Allocator, io: std.Io, path: []const u8, ext: []const u8, cut: bool) !void {
    var d = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer d.close(io);
    var w = try d.walk(a);
    defer w.deinit();
    while (try w.next(io)) |e| {
        if (e.kind != .file or !std.mem.endsWith(u8, e.basename, ext)) continue;
        const f = try e.dir.openFile(io, e.basename, .{ .mode = .read_write });
        defer f.close(io);
        if (cut) try f.setLength(io, 100) else try f.writePositionalAll(io, "x", 40);
    }
}

fn entry(a: std.mem.Allocator, c: *Copy, prompt: []u32) !*pc.Entry {
    const e = try a.create(pc.Entry);
    e.* = .{ .tokens = prompt[0..c.at], .at = @intCast(c.at), .saved = c, .bytes = c.len, .born = @intCast(prompt.len), .used = 0, .last = prompt };
    return e;
}

/// The short and long states written under `o.root` by a store that closes after.
fn writeBoth(a: std.mem.Allocator, f: *Fixture, o: rows.Options, prompt: []u32, short: *Copy, long: *Copy) !void {
    const r = try rows.Rows.open(std.testing.allocator, f.snapshots(), o);
    defer r.deinit();
    rows.write.queued(r, try entry(a, short, prompt), &.{ 0, 512 });
    rows.write.queued(r, try entry(a, long, prompt), &.{ 0, 512 });
    // Wait for the worker to publish every queued state: a wall-clock bound fails on a loaded host.
    _ = rows.write.drain(r, std.math.maxInt(i128));
    try std.testing.expectEqual(@as(usize, 2), r.states.items.len);
    try std.testing.expectEqual(@as(usize, 4), r.blocks.count()); // 512 and 1024 tokens on a 512-row chunk grid: two blocks shared
}

test "kept states written to disk read back byte-equal after a restart, sharing blocks; a cut or flipped file is refused" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(a, "{s}/restart", .{try tmp.dir.realPathFileAlloc(io, ".", a)});
    const prompt = try a.alloc(u32, 1200);
    for (prompt, 0..) |*x, i| x.* = @intCast(1000 + i * 7 % 997);
    const o: rows.Options = .{ .root = root, .identity = 5, .cap = 1 << 34, .floor = 0, .daily = 1 << 40, .planned = true };
    for ([_]bool{ false, true }) |kv8| {
        try tmp.dir.deleteTree(io, "restart");
        var f: Fixture = .{ .d = undefined, .e = undefined };
        f.init(kv8);
        defer f.t.spares.deinit(); // blanks and saves through the target leave their buffers on its list
        const short = try f.kept(512);
        defer reuse.dropCopy(&f.e, short);
        const long = try f.kept(1024);
        defer reuse.dropCopy(&f.e, long);
        try writeBoth(a, &f, o, prompt, short, long);
        const r = try rows.Rows.open(gpa, f.snapshots(), o);
        defer r.deinit();
        try std.testing.expectEqual(@as(usize, 2), r.states.items.len);
        for (r.states.items, 0..) |s, i| {
            const want = if (s.at == 512) short else long;
            const got: *Copy = @ptrCast(@alignCast(try rows.read.read(r, i)));
            defer reuse.dropCopy(&f.e, got);
            try std.testing.expectEqualSlices(u8, want.host.bytes[0..want.len], got.host.bytes[0..got.len]);
        }
    }
    // a block cut short, then a state's byte flipped: each read fails its check, those states go, nothing crashes
    for ([_][]const u8{ ".blk", ".st" }) |ext| {
        try tmp.dir.deleteTree(io, "restart");
        var f: Fixture = .{ .d = undefined, .e = undefined };
        f.init(true);
        defer f.t.spares.deinit(); // blanks and saves through the target leave their buffers on its list
        const short = try f.kept(512);
        defer reuse.dropCopy(&f.e, short);
        const long = try f.kept(1024);
        defer reuse.dropCopy(&f.e, long);
        try writeBoth(a, &f, o, prompt, short, long);
        const r = try rows.Rows.open(gpa, f.snapshots(), o);
        defer r.deinit();
        try spoil(a, io, r.dir, ext, std.mem.eql(u8, ext, ".blk"));
        while (r.states.items.len > 0) {
            const before = r.states.items.len;
            if (rows.read.read(r, 0)) |got| {
                reuse.dropCopy(&f.e, @ptrCast(@alignCast(got)));
                return error.CorruptStateRead;
            } else |err| try std.testing.expect(err == error.RowsRead or err == error.RowsHash or err == error.RowsMissing);
            try std.testing.expect(r.states.items.len < before);
        }
    }
}

/// A target whose prompt pass fails or not, counting its releases.
const ProbeTarget = struct {
    fail: bool = false,
    releases: usize = 0,

    fn of(p: *anyopaque) *ProbeTarget {
        return @ptrCast(@alignCast(p));
    }
    fn prefill(p: *anyopaque, _: *Stream) anyerror!void {
        if (of(p).fail) return error.Injected;
    }
    fn release(p: *anyopaque, _: *Stream) void {
        of(p).releases += 1;
    }
    fn first(_: *anyopaque, _: *Stream, _: u64) anyerror!u64 {
        return error.Unexpected;
    }
    fn queue(_: *anyopaque, _: *Stream, _: backend.Feed, _: u64) anyerror!u64 {
        return error.Unexpected;
    }
    fn read(_: *anyopaque, _: u64) anyerror!u32 {
        return error.Unexpected;
    }
    fn verify(_: *anyopaque, _: []const backend.Window, _: []backend.Verified) anyerror!void {
        return error.Unexpected;
    }
    fn keep(_: *anyopaque, _: []const backend.Window, _: []const []const u32) anyerror!void {
        return error.Unexpected;
    }
    fn draft(_: *anyopaque, _: []const backend.DraftRequest) anyerror!void {
        return error.Unexpected;
    }
    const vtable: backend.Backend.VTable = .{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release };
};
const Stream = @import("lanes").Stream;
const backend = @import("lanes").backend;

test "the probe releases its stream once whether its prompt pass, its wait or its mark fails" {
    var f: Fixture = undefined;
    f.init(false);
    defer f.t.spares.deinit(); // blanks and saves through the target leave their buffers on its list
    const io = std.testing.io;
    for ([_]struct { fail: bool, sync: bool, err: anyerror }{
        .{ .fail = true, .sync = false, .err = error.Injected },
        .{ .fail = false, .sync = true, .err = error.NotReady },
        .{ .fail = false, .sync = false, .err = error.ProbeUnmarked }, // the pass kept no state at the mark
    }) |c| {
        var target: ProbeTarget = .{ .fail = c.fail };
        HostFake.fail_sync = c.sync;
        defer HostFake.fail_sync = false;
        try std.testing.expectError(c.err, disk.probe(std.testing.allocator, io, .{ .ptr = &target, .vtable = &ProbeTarget.vtable }, &f.t));
        try std.testing.expectEqual(@as(usize, 1), target.releases);
    }
}

test "probePlan scales prompt and mark inside compact contexts while keeping >= 4144 identical" {
    const t = std.testing;
    const prefill = @import("cuda_prefill.zig");
    for ([_]usize{ 0, 4144, 8192, 32768 }) |cap| {
        const p = try disk.probePlan(cap);
        try t.expectEqual(disk.full_probe_len, p.len);
        try t.expectEqual(@as(u32, engine.grid_rows), p.mark);
        try t.expect(!p.cut);
        try t.expect(prefill.coldCut(p.len, &.{}, p.mark));
    }
    for ([_]usize{ 4143, 4096, 2048, 512, 64, 4, 3 }) |cap| {
        const p = try disk.probePlan(cap);
        try t.expect(p.len + 1 <= cap);
        try t.expect(p.mark > 0 and p.mark < p.len);
        try t.expect(p.cut);
        try t.expect(prefill.coldCut(p.len, &.{p.mark}, p.mark));
    }
    for ([_]usize{ 1, 2 }) |tiny| {
        try t.expectError(error.ProbeContextTooSmall, disk.probePlan(tiny));
    }
    try t.expect(@import("cuda_native_explain.zig").explain(null, error.ProbeContextTooSmall) != null);
}

test "disk probe runs end-to-end through prefill.run on compact contexts (4096, 2048, 512) and 8192" {
    const t = std.testing;
    const prefill = @import("cuda_prefill.zig");
    const FakeEngine = struct {
        scratch_rows: usize,
        forwards: usize = 0,
        layers: [2]void = .{ {}, {} },
        taps: [1]u32 = undefined,
        n_taps: usize = 0,
        learning: ?*const anyopaque = null,
        mlp: ?*const anyopaque = null,
        pockets: struct {
            pub fn any(_: *const @This()) bool {
                return false;
            }
        } = .{},
        int8: struct { on: bool = false } = .{},
        pub fn forward(self: *@This(), parts: []const engine.Part, ids_: []const u32, _: engine.Keep) !void {
            self.forwards += 1;
            parts[0].cache.len += ids_.len;
            parts[0].cache.written += ids_.len;
        }
    };
    const Runner = struct {
        gpa: std.mem.Allocator,
        e: FakeEngine,
        capacity: usize,
        cache: engine.Cache,
        caches: *std.AutoHashMapUnmanaged(*Stream, *engine.Cache),
        seen: *std.AutoHashMapUnmanaged(*Stream, []reuse.Seen),
        fills: std.AutoHashMapUnmanaged(*Stream, void) = .empty,
        vision: ?*@import("cuda_vision.zig").Vision = null,
        prefix: ?*@import("cuda_prefix.zig").Prefix = null,
        pages: ?*@import("cuda_pages.zig").Pages = null,
        mtp: ?*const anyopaque = null,
        releases: usize = 0,

        fn of(p: *anyopaque) *@This() {
            return @ptrCast(@alignCast(p));
        }
        pub fn seenOf(_: *@This(), _: []const @import("lanes").stream.Image) ![]reuse.Seen {
            return &.{};
        }
        pub fn take(self: *@This(), _: usize, _: usize) !*engine.Cache {
            return &self.cache;
        }
        pub fn give(_: *@This(), _: *engine.Cache) void {}
        pub fn cacheOf(self: *@This(), _: *Stream) !*engine.Cache {
            return &self.cache;
        }
        pub fn restoreKept(_: *@This(), _: *engine.Cache, _: *anyopaque, _: []const reuse.Seen) !void {}
        fn prefillFn(p: *anyopaque, s: *Stream) anyerror!void {
            try prefill.run(of(p), s);
        }
        fn releaseFn(p: *anyopaque, s: *Stream) void {
            const self = of(p);
            _ = self.caches.remove(s);
            _ = self.seen.remove(s);
            self.releases += 1;
        }
        const vtable: backend.Backend.VTable = .{
            .prefill = prefillFn,
            .first = ProbeTarget.first,
            .queue = ProbeTarget.queue,
            .read = ProbeTarget.read,
            .verify = ProbeTarget.verify,
            .keep = ProbeTarget.keep,
            .draft = ProbeTarget.draft,
            .release = releaseFn,
        };
    };

    for ([_]usize{ 512, 2048, 4096, 8192 }) |cap| {
        for ([_]usize{ engine.grid_rows, 2 * engine.grid_rows }) |solo_rows| {
            var f: Fixture = .{ .d = undefined, .e = undefined };
            f.init(false);
            defer f.t.spares.deinit();
            defer f.caches.deinit(t.allocator);
            defer f.seen.deinit(t.allocator);
            f.t.capacity = cap;
            var cache: engine.Cache = undefined;
            cache.state = .{ .d = &f.d, .ptr = 0x1000, .len = f.e.g.stateBytes() };
            cache.kv = .{ .d = &f.d, .ptr = 0x100000, .len = f.e.g.kvBytes(cap, false) };
            cache.cap = cap;
            cache.len = 0;
            cache.written = 0;
            cache.delta = 0;
            cache.last = null;
            cache.paged = null;
            cache.pend = 0;
            cache.pbuf = null;
            var runner: Runner = .{
                .gpa = t.allocator,
                .e = .{ .scratch_rows = solo_rows },
                .capacity = cap,
                .cache = cache,
                .caches = &f.caches,
                .seen = &f.seen,
            };
            defer runner.fills.deinit(t.allocator);
            const allocs_before = HostFake.live_allocs;
            const r = try disk.probe(t.allocator, t.io, .{ .ptr = &runner, .vtable = &Runner.vtable }, &f.t);
            try t.expect(r.hash != 0);
            try t.expect(r.rate > 0 and std.math.isFinite(r.rate));
            try t.expectEqual(@as(usize, 2), runner.e.forwards); // marked cold cut + tail
            try t.expectEqual(@as(usize, 1), runner.releases);
            // One-shot startup probe must free its temporary pinned buffer rather than retaining it in t.spares.
            try t.expectEqual(@as(u64, 0), f.t.spares.bytes());
            try t.expectEqual(allocs_before, HostFake.live_allocs);
        }
    }
    var tiny: Fixture = .{ .d = undefined, .e = undefined };
    tiny.init(false);
    defer tiny.t.spares.deinit();
    tiny.t.capacity = 2;
    var noop: ProbeTarget = .{};
    try t.expectError(error.ProbeContextTooSmall, disk.probe(t.allocator, t.io, .{ .ptr = &noop, .vtable = &ProbeTarget.vtable }, &tiny.t));
    try t.expectEqual(@as(usize, 0), noop.releases);

    // Budget-bounded probe: clamp mark inside a small admitted budget, or refuse below-minimum with zero pinned bytes.
    const MiB: u64 = 1 << 20;
    // Wide geometry: at context=512, mark=464 exceeds 2 MiB, so a 2 MiB budget clamps cleanly inside budget.
    var wide: Fixture = .{ .d = undefined, .e = undefined };
    wide.init(false);
    wide.e.g.layers = 16;
    for (0..wide.e.g.layers) |i| wide.e.g.linear[i] = i % 4 != 3;
    wide.e.g.kv_heads = 4;
    defer wide.t.spares.deinit();
    defer wide.caches.deinit(t.allocator);
    defer wide.seen.deinit(t.allocator);
    wide.t.capacity = 512;
    const state_bytes = reuse.layoutOf(&wide.e, 0).total();
    const row_bytes = reuse.layoutOf(&wide.e, 1).total() - state_bytes;
    const full_512 = reuse.layoutOf(&wide.e, 464).total();
    const clamp_budget = state_bytes + 100 * row_bytes;
    try t.expect(state_bytes > 2 * MiB and full_512 > clamp_budget);
    var wcache: engine.Cache = undefined;
    wcache.state = .{ .d = &wide.d, .ptr = 0x1000, .len = wide.e.g.stateBytes() };
    wcache.kv = .{ .d = &wide.d, .ptr = 0x100000, .len = wide.e.g.kvBytes(512, false) };
    wcache.cap = 512;
    wcache.len = 0;
    wcache.written = 0;
    wcache.delta = 0;
    wcache.last = null;
    wcache.paged = null;
    wcache.pend = 0;
    wcache.pbuf = null;
    var wrunner: Runner = .{
        .gpa = t.allocator,
        .e = .{ .scratch_rows = engine.grid_rows },
        .capacity = 512,
        .cache = wcache,
        .caches = &wide.caches,
        .seen = &wide.seen,
    };
    defer wrunner.fills.deinit(t.allocator);
    // Clamped budget: mark scales down so peak pinned snapshot stays <= clamp_budget (< full_512) and frees on return.
    HostFake.resetPeak();
    const clamped = try disk.probeWithBudget(t.allocator, t.io, .{ .ptr = &wrunner, .vtable = &Runner.vtable }, &wide.t, clamp_budget);
    try t.expect(clamped.hash != 0);
    try t.expect(HostFake.peak_bytes > 0 and HostFake.peak_bytes <= clamp_budget and HostFake.peak_bytes < full_512);
    try t.expectEqual(@as(usize, 0), HostFake.live_bytes);
    try t.expectEqual(@as(u64, 0), wide.t.spares.bytes());
    // Below minimum (2 MiB and exact state+row-1): fails cleanly with zero pinned allocations and zero forwards.
    for ([_]u64{ 2 * MiB, state_bytes + row_bytes - 1 }) |small_budget| {
        wrunner.e.forwards = 0;
        HostFake.resetPeak();
        try t.expectError(error.ProbeBudgetTooSmall, disk.probeWithBudget(t.allocator, t.io, .{ .ptr = &wrunner, .vtable = &Runner.vtable }, &wide.t, small_budget));
        try t.expectEqual(@as(usize, 0), HostFake.alloc_count);
        try t.expectEqual(@as(usize, 0), HostFake.peak_bytes);
        try t.expectEqual(@as(usize, 0), wrunner.e.forwards);
    }
    try t.expect(@import("cuda_native_explain.zig").explain(null, error.ProbeBudgetTooSmall) != null);
}
