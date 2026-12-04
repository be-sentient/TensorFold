//! Actual prompt projection dispatch and ownership with inert driver callbacks, without opening CUDA.
const std = @import("std");
const cuda = @import("cuda");
const q = @import("qwen35");
const fixture = @import("qwen35_verify_host.zig");
const T = std.testing;

const Trace = struct {
    var count: usize = 0;
    var ids: [600]usize = undefined;
    var grids: [600][3]u32 = undefined;
    var blocks: [600]u32 = undefined;
    var shares: [600]u32 = undefined;
    var args: [600][7]u64 = undefined;
    var sizes: [600][5]c_int = undefined;
    var allocations: usize = 0;
    var frees: usize = 0;
    var last_alloc_bytes: usize = 0;
    var host_allocs: usize = 0;
    var host_frees: usize = 0;
    var fail = false;
    var fail_host_alloc = false;
    var fail_after: ?usize = null;
    var exceptional: u32 = 0;
    fn reset() void {
        count = 0;
        allocations = 0;
        frees = 0;
        last_alloc_bytes = 0;
        host_allocs = 0;
        host_frees = 0;
        fail = false;
        fail_host_alloc = false;
        fail_after = null;
        exceptional = 0;
    }
    fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        host_allocs += 1;
        if (fail_host_alloc) return cuda.abi.error_not_ready;
        out.* = @ptrFromInt(0x800000 + host_allocs * 0x10000);
        return 0;
    }
    fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
        host_frees += 1;
        return 0;
    }
    fn alloc(out: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        allocations += 1;
        if (fail or (fail_after != null and allocations > fail_after.?)) return cuda.abi.error_not_ready;
        last_alloc_bytes = len;
        out.* = 0x900000 + allocations * 0x1000;
        return 0;
    }
    fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        frees += 1;
        return 0;
    }
    fn download(dst: ?*anyopaque, _: u64, bytes: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const data = @as([*]u8, @ptrCast(dst.?))[0..bytes];
        @memset(data, 0);
        if (bytes == 4) std.mem.writeInt(u32, data[0..4], exceptional, .little);
        return 0;
    }
    fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, shared: c_uint, _: cuda.abi.Stream, a: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const id = @intFromPtr(f);
        ids[count] = id;
        grids[count] = .{ gx, gy, gz };
        blocks[count] = bx;
        shares[count] = shared;
        if (id == 8 or id == 9) for (0..if (id == 8) @as(usize, 4) else 7) |i| {
            args[count][i] = @as(*const u64, @ptrCast(@alignCast(a.?[i].?))).*;
        };
        if (id == 9) {
            for (0..5) |i| sizes[count][i] = @as(*const c_int, @ptrCast(@alignCast(a.?[7 + i].?))).*;
        }
        count += 1;
        return 0;
    }
};
fn function(d: *cuda.Driver, id: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(id) };
}
fn engine(d: *cuda.Driver) q.engine.Engine {
    var e = fixture.engine(d, false);
    d.api.cuLaunchKernel = Trace.launch;
    d.api.cuMemAlloc_v2 = Trace.alloc;
    d.api.cuMemFree_v2 = Trace.free;
    d.api.cuMemcpyDtoHAsync_v2 = Trace.download;
    d.api.cuMemsetD8Async = Trace.memset;
    d.api.cuStreamSynchronize = Trace.sync;
    e.int8.kernels = .{ .quantize = function(d, 8), .prefill = function(d, 9) };
    e.wide.prefill_fns = @splat(function(d, 10));
    e.wide.gemv_fns = @splat(function(d, 11));
    e.wide.gemv_blocks = @splat(1);
    e.wide.split = null;
    e.wide.pdl = false;
    e.g = .{ .hidden = 256, .intermediate = 512, .layers = 0, .vocab = 1, .k_heads = 1, .v_heads = 1, .q_heads = 1, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 1, .linear = @splat(false) };
    e.scratch_buf = null;
    e.scratch_capacity = 0;
    e.scratch_rows = 64;
    e.verify_rows = q.engine.most_verify;
    e.window_rows = q.engine.most_window;
    return e;
}
const weight: cuda.qlinear.Affine4 = .{ .w = 10, .s = 20, .b = 30, .n = 129, .k = 256, .npad = 256 };

test "prompt int8: production allocation prefix initializes optional ownership before startup" {
    const e = try q.prompt_int8.Allocation(q.engine.Engine).create(T.allocator);
    defer T.allocator.destroy(e);
    // Inspect the bytes first: a planted missing assignment must fail without reading an invalid bool or optional.
    try T.expectEqual(@as(u8, 0), std.mem.asBytes(&e.int8.on)[0]);
    try T.expect(!e.int8.on and e.int8.buf == null and e.int8.ws == 0);
    e.int8.deinit();
}

test "prompt int8: enable allocates once, failure retains no owner, and deinit is repeatable" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    Trace.reset();
    e.int8.deinit();
    try T.expectEqual(@as(usize, 0), Trace.frees);
    Trace.fail = true;
    try T.expectError(error.NotReady, e.int8.enable(&e));
    try T.expect(!e.int8.on and e.int8.buf == null and e.int8.ws == 0);
    Trace.fail = false;
    try e.int8.enable(&e);
    try e.int8.enable(&e);
    try T.expectEqual(@as(usize, 2), Trace.allocations);
    try T.expect(e.int8.on);
    try T.expect(e.int8.buf == null and e.int8.ws == 0 and e.int8.capacity == 0);

    // The configured ceiling is reserved at startup; it is not grown during a request.
    try e.int8.ensureRows(&e, e.scratch_rows);
    try T.expectEqual(@as(usize, 3), Trace.allocations);
    try T.expectEqual(@as(usize, 0), Trace.frees);
    try T.expectEqual(@as(usize, 64), e.int8.capacity);
    e.int8.deinit();
    try T.expect(!e.int8.on and e.int8.buf == null and e.int8.ws == 0 and e.int8.capacity == 0);
    e.int8.deinit();
    try T.expectEqual(@as(usize, 2), Trace.frees);
    try T.expect(!e.int8.on and e.int8.buf == null and e.int8.ws == 0 and e.int8.capacity == 0);
}

test "prompt int8: actual dispatch keeps option, role and affine width separate at all row edges" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    e.int8.flag = .{ .d = &d, .ptr = 0x910000, .len = 4 };
    for ([_]bool{ false, true }) |on| for ([_]bool{ false, true }) |prompt| {
        for ([_]usize{ 1, 16, 17, 32, 127, 128, 129, 4096 }) |rows| {
            for ([_]bool{ false, true }) |other| {
                Trace.reset();
                e.int8.on = on;
                e.int8.ws = 0x900000;
                const p: q.engine.Proj = if (other) .{ .an = .{ .w = 10, .s = 20, .b = 30, .n = 129, .k = 256, .npad = 256, .bits = 8 } } else .{ .a4 = weight };
                try e.projSums(p, 0x10000, 0x20000, 0x30000, rows, prompt, 0);
                try T.expectEqual(@as(usize, 0), Trace.allocations); // projection never grows workspace mid-forward
                const quantized = on and prompt and !other;
                const wide_prompt = prompt and rows > 16;
                try T.expectEqual(if (quantized) (if (rows <= 16) @as(usize, 3) else 2) else if (wide_prompt) 1 else 1 + (rows + 15) / 16, Trace.count);
                if (quantized) {
                    try T.expectEqualSlices(usize, &.{ 8, 9 }, Trace.ids[0..2]);
                    try T.expectEqual([3]u32{ @intCast(rows), 1, 1 }, Trace.grids[0]);
                    try T.expectEqual(@as(u32, 128), Trace.blocks[0]);
                    try T.expectEqual(@as(u32, 256), Trace.blocks[1]);
                    try T.expectEqual(@as(u32, cuda.w4a8.smem), Trace.shares[1]);
                    try T.expectEqual(@as(u64, 0x10000), Trace.args[0][0]);
                    try T.expectEqual(@as(u64, 0x900000), Trace.args[1][0]);
                    try T.expectEqual(@as(u64, 0x900000 + rows * 256), Trace.args[1][1]);
                    try T.expectEqual(@as(u64, 0x900000 + rows * 272), Trace.args[1][2]);
                    try T.expectEqual(@as(u64, 0x30000), Trace.args[1][6]);
                    try T.expectEqual([5]c_int{ @intCast(rows), 129, 256, 256, @intCast(@min((rows + 127) / 128, 192)) }, Trace.sizes[1]);
                } else for (Trace.ids[0..Trace.count]) |id| try T.expect(id != 8 and id != 9);
            }
        }
    };
}

test "prompt int8: every prompt row takes int8, and an exceptional group is recomputed in the default precision" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    e.int8.flag = .{ .d = &d, .ptr = 0x910000, .len = 4 };
    for ([_]usize{ 1, 16, 17, 129 }) |rows| {
        // every prompt row of an int8 request takes int8, whatever the chunk's size
        Trace.reset();
        e.int8.on = true;
        e.int8.ws = 0x900000;
        try e.projSums(.{ .a4 = weight }, 0x10000, 0x20000, 0x30000, rows, true, 0);
        try T.expectEqual(@as(usize, 8), Trace.ids[0]);
        try T.expectEqual(@as(usize, 9), Trace.ids[1]);
        // a non-finite activation or an overflowed scale: the chunk is recomputed in the default precision
        Trace.reset();
        Trace.exceptional = 1;
        try e.projSums(.{ .a4 = weight }, 0x10000, 0x20000, 0x30000, rows, true, 0);
        for (Trace.ids[0..Trace.count]) |id| try T.expect(id != 9);
        Trace.exceptional = 0;
    }
}

test "prompt int8: hand-built projection fixture initializes all newly read selection and ownership fields" {
    var driver: cuda.Driver = undefined;
    var e = fixture.engine(&driver, false);
    try T.expectEqual(@as(u8, 0), std.mem.asBytes(&e.int8.on)[0]);
    try T.expectEqual(@as(u8, 0), std.mem.asBytes(&e.affine.half_prompt)[0]);
    try T.expect(!e.int8.on and e.int8.buf == null and e.int8.flag == null and e.int8.ws == 0);
    try T.expect(e.scratch_buf == null and e.scratch_capacity == 0);
    try T.expectEqual(q.engine.most_verify, e.verify_rows);
    try T.expectEqual(@as(usize, 0), e.host_logits_rows);
    try T.expect(!e.affine.half_prompt);
    try T.expectEqual(@as(usize, 4), @intFromPtr(e.affine.prefill22_fn.handle));
}

fn capacityCache(d: *cuda.Driver) q.engine.Cache {
    const b: cuda.DeviceBuffer = .{ .d = d, .ptr = 1, .len = 1 };
    return .{
        .state = b,
        .kv = b,
        .log = b,
        .cap = 128,
        .logits = &.{},
    };
}

test "prompt int8: forward rejects rows beyond reserved scratch before launching kernels" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    e.learning = null;
    e.g.q_heads = 2;
    e.g.kv_heads = 1;
    e.g.context = 128;
    e.scratch_capacity = 64;

    var cache = capacityCache(&d);
    const parts = [_]q.engine.Part{.{ .cache = &cache, .rows = 65 }};
    const ids: [65]u32 = @splat(0);

    Trace.reset();
    try T.expectError(
        error.ScratchCapacityExceeded,
        e.forward(&parts, &ids, .last),
    );
    try T.expectEqual(@as(usize, 0), Trace.count);
}

test "prompt int8: forward rejects rows beyond reserved int8 workspace before launching kernels" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    e.learning = null;
    e.g.q_heads = 2;
    e.g.kv_heads = 1;
    e.g.context = 128;
    e.scratch_capacity = 65;
    e.int8.on = true;
    e.int8.capacity = 64;

    var cache = capacityCache(&d);
    const parts = [_]q.engine.Part{.{ .cache = &cache, .rows = 65 }};
    const ids: [65]u32 = @splat(0);

    Trace.reset();
    try T.expectError(
        error.PromptInt8CapacityExceeded,
        e.forward(&parts, &ids, .last),
    );
    try T.expectEqual(@as(usize, 0), Trace.count);
}

test "prompt int8: Engine.forward pre-ensures host_logits before mutating cache or launching GPU work" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    d.api.cuMemHostAlloc = Trace.hostAlloc;
    d.api.cuMemFreeHost = Trace.hostFree;
    e.learning = null;
    e.mtp_prompt = .{};
    e.g.q_heads = 2;
    e.g.kv_heads = 1;
    e.g.context = 128;
    e.g.vocab = 64;
    e.g.heads = true;
    e.scratch_capacity = 64;
    e.verify_rows = 16;
    e.host_logits = .{ .d = &d, .bytes = @as([*]align(16) u8, @ptrFromInt(0x700000))[0..128] };
    e.host_logits_rows = 1;
    e.penalties = .{};
    defer e.penalties.deinit(T.allocator);
    try e.penalties.row(T.allocator, 0, .{ .presence = 1.0, .frequency = 0.0 }, &.{7});
    try T.expectEqual(@as(usize, 1), e.penalties.len());

    var cache = capacityCache(&d);
    cache.len = 3;
    const parts = [_]q.engine.Part{.{ .cache = &cache, .rows = 4 }};
    const ids: [4]u32 = @splat(0);

    Trace.reset();
    Trace.fail_host_alloc = true;
    try T.expectError(error.NotReady, e.forward(&parts, &ids, .logits));
    // Pre-flight OOM clears staged penalties and stops before advancing cache, bumping epoch, or launching kernels.
    try T.expectEqual(@as(usize, 0), Trace.count);
    try T.expectEqual(@as(usize, 1), Trace.host_allocs);
    try T.expectEqual(@as(usize, 0), Trace.host_frees);
    try T.expectEqual(@as(usize, 0), e.penalties.len());
    try T.expectEqual(@as(usize, 3), cache.len);
    try T.expect(cache.last == null);
    try T.expectEqual(@as(u64, 0), e.mtp_prompt.epoch);
    try T.expectEqual(@as(usize, 1), e.host_logits_rows);
    try T.expectEqual(@as(usize, 0x700000), @intFromPtr(e.host_logits.bytes.ptr));
}

test "prompt int8: large GDN groups retain four separate quantized projections" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    e.affine.pdl = true;
    e.int8.on = true;
    e.int8.ws = 0x900000;
    e.int8.flag = .{ .d = &d, .ptr = 0x910000, .len = 4 };
    var ls: [4]q.engine.Proj = undefined;
    for (&ls, [_]usize{ 10240, 6144, 48, 48 }) |*l, n| l.* = .{ .a4 = .{ .w = 10, .s = 20, .b = 30, .n = n, .k = 5120, .npad = std.mem.alignForward(usize, n, 128) } };
    for ([_]usize{ 2048, 4096 }) |rows| {
        Trace.reset();
        try e.projectMany(&ls, 0x10000, 0x20000, &.{ 0x30000, 0x40000, 0x50000, 0x60000 }, rows, true, 0, false, true);
        try T.expectEqualSlices(usize, &.{ 8, 9, 8, 9, 8, 9, 8, 9 }, Trace.ids[0..Trace.count]);
    }
}

fn layerWith(proj: q.engine.Proj, delta_mixer: bool, moe_mlp: bool) q.engine.Layer {
    return .{
        .input_norm = 0,
        .post_norm = 0,
        .mlp = if (moe_mlp) .{ .moe = .{ .router = 0, .experts = undefined } } else .{ .dense = .{ .gate = proj, .up = proj, .down = proj } },
        .mixer = if (delta_mixer)
            .{ .delta = .{ .qkv = proj, .z = proj, .a = proj, .b = proj, .out = proj, .conv = 0, .norm = 0, .a_log = 0, .dt_bias = 0 } }
        else
            .{ .attention = .{ .q = proj, .k = proj, .v = proj, .o = proj, .q_norm = 0, .k_norm = 0 } },
    };
}

test "prompt int8: non-.a4 checkpoints skip W4A8 scratch allocation and .a4 checkpoints allocate exact workspace" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    // Qwen3.5-4B widths: k = max(9216, 4096, 4096, 2560) = 9216 -> 40.50 MiB at 4K, 20.25 MiB at 2K.
    e.g = .{ .hidden = 2560, .intermediate = 9216, .layers = 2, .vocab = 248320, .k_heads = 16, .v_heads = 32, .q_heads = 16, .kv_heads = 4, .eps = 1e-6, .tied = false, .context = 262144, .linear = @splat(true) };
    e.g.linear[1] = false;
    e.scratch_rows = 4096;

    const p_a4: q.engine.Proj = .{ .a4 = weight };
    const p_an: q.engine.Proj = .{ .an = .{ .w = 1, .s = 2, .b = 3, .n = 64, .k = 256, .npad = 64, .bits = 3 } };
    const p_x3: q.engine.Proj = .{ .x3 = undefined };
    const p_tfq3: q.engine.Proj = .{ .tfq3 = undefined };
    const p_bf: q.engine.Proj = .{ .bf = .{ .w = 1, .n = 64, .k = 256 } };
    const p_ql: q.engine.Proj = .{ .ql = undefined };

    // Every non-.a4 target skips W4A8 scratch at open (an .a4 lm_head is only prompted if DSpine attaches later).
    e.head = p_a4;
    for ([_]q.engine.Proj{ p_an, p_x3, p_tfq3, p_bf, p_ql }) |proj| {
        var layers = [_]q.engine.Layer{ layerWith(proj, true, false), layerWith(proj, false, false) };
        e.layers = &layers;
        Trace.reset();
        try T.expect(!try q.prompt_int8.enableForLoaded(&e));
        try T.expectEqual(@as(usize, 0), Trace.allocations);
        try T.expect(!e.int8.on and e.int8.buf == null and e.int8.flag == null and e.int8.capacity == 0);
        e.int8.deinit();
        try T.expectEqual(@as(usize, 0), Trace.frees);
    }

    // MoE with non-.a4 mixers skips; MoE with an .a4 mixer enables and allocates exact workspace.
    var moe_an = [_]q.engine.Layer{ layerWith(p_an, true, true), layerWith(p_an, false, true) };
    e.layers = &moe_an;
    Trace.reset();
    try T.expect(!try q.prompt_int8.enableForLoaded(&e));
    try T.expectEqual(@as(usize, 0), Trace.allocations);
    var moe_a4 = [_]q.engine.Layer{ layerWith(p_an, true, true), layerWith(p_a4, false, true) };
    e.layers = &moe_a4;
    Trace.reset();
    try T.expect(try q.prompt_int8.enableForLoaded(&e));
    try T.expectEqual(@as(usize, 2), Trace.allocations);
    try T.expectEqual(@as(usize, 42_467_328), Trace.last_alloc_bytes);
    try T.expect(e.int8.on and e.int8.capacity == 4096);
    e.int8.deinit();
    try T.expectEqual(@as(usize, 2), Trace.frees);

    // Mixed checkpoint with a single .a4 layer projection enables and reserves exact 40.50 MiB at 4K / 20.25 MiB at 2K.
    var mixed = [_]q.engine.Layer{ layerWith(p_an, true, false), layerWith(p_an, false, false) };
    mixed[1].mlp.dense.down = p_a4;
    e.layers = &mixed;
    for ([_]struct { rows: usize, bytes: usize }{
        .{ .rows = 4096, .bytes = 42_467_328 }, // 40.50 MiB
        .{ .rows = 2048, .bytes = 21_233_664 }, // 20.25 MiB
    }) |tc| {
        e.scratch_rows = tc.rows;
        Trace.reset();
        try T.expect(try q.prompt_int8.enableForLoaded(&e));
        try T.expectEqual(@as(usize, 2), Trace.allocations); // 4-byte flag + W4A8 scratch
        try T.expectEqual(tc.bytes, Trace.last_alloc_bytes);
        try T.expect(e.int8.on and e.int8.buf != null and e.int8.flag != null and e.int8.capacity == tc.rows);
        e.int8.deinit();
        try T.expectEqual(@as(usize, 2), Trace.frees);
        try T.expect(!e.int8.on and e.int8.buf == null and e.int8.flag == null and e.int8.capacity == 0);
    }

    // Workspace alloc failure after flag alloc rolls back flag cleanly with zero leaks.
    Trace.reset();
    Trace.fail_after = 1;
    try T.expectError(error.ScratchGrowFailed, q.prompt_int8.enableForLoaded(&e));
    try T.expectEqual(@as(usize, 1), Trace.frees);
    try T.expect(!e.int8.on and e.int8.buf == null and e.int8.flag == null and e.int8.capacity == 0);
}

test "prompt int8: attached .a4 MTP and DSpine consumers enable W4A8 on non-.a4 targets while plain DFlash2 skips" {
    var d: cuda.Driver = undefined;
    var e = engine(&d);
    e.g = .{ .hidden = 256, .intermediate = 512, .layers = 2, .vocab = 256, .k_heads = 1, .v_heads = 1, .q_heads = 1, .kv_heads = 1, .eps = 1e-6, .tied = false, .context = 4096, .linear = @splat(true) };
    e.g.linear[1] = false;
    e.scratch_rows = 256;

    const p_a4: q.engine.Proj = .{ .a4 = weight };
    const p_an: q.engine.Proj = .{ .an = .{ .w = 1, .s = 2, .b = 3, .n = 64, .k = 256, .npad = 64, .bits = 3 } };
    const p_ql: q.engine.Proj = .{ .ql = undefined };

    // ModelOpt target skips target-layer W4A8, then an attached routed `.a4` MTP enables it and dispatches W4A8.
    var modelopt_layers = [_]q.engine.Layer{ layerWith(p_ql, true, true), layerWith(p_ql, false, true) };
    e.layers = &modelopt_layers;
    Trace.reset();
    try T.expect(!try q.prompt_int8.enableForLoaded(&e));
    try T.expectEqual(@as(usize, 0), Trace.allocations);

    const FakeMtp = struct { fc_e: q.engine.Proj, fc_h: q.engine.Proj, q: q.engine.Proj, k: q.engine.Proj, v: q.engine.Proj, o: q.engine.Proj, mlp: q.engine.Mlp };
    const non_a4_mtp: FakeMtp = .{ .fc_e = p_an, .fc_h = p_an, .q = p_an, .k = p_an, .v = p_an, .o = p_an, .mlp = .{ .dense = .{ .gate = p_an, .up = p_an, .down = p_an } } };
    try T.expect(!q.prompt_int8.hasAffine4Mtp(non_a4_mtp));
    const dense_a4_mtp: FakeMtp = .{ .fc_e = p_an, .fc_h = p_an, .q = p_an, .k = p_an, .v = p_an, .o = p_an, .mlp = .{ .dense = .{ .gate = p_an, .up = p_an, .down = p_a4 } } };
    try T.expect(q.prompt_int8.hasAffine4Mtp(dense_a4_mtp));
    const routed_a4_mtp: FakeMtp = .{ .fc_e = p_a4, .fc_h = p_a4, .q = p_a4, .k = p_a4, .v = p_a4, .o = p_a4, .mlp = .{ .moe = .{ .router = 0, .experts = undefined } } };
    try T.expect(q.prompt_int8.hasAffine4Mtp(routed_a4_mtp));

    // Enabling for MTP with 512-row prompt KV tile sizes workspace to max(scratch_rows=256, 512) = 512.
    try T.expectEqual(q.prompt_int8.workspaceBytes(e.g, 512), q.prompt_int8.consumerExtraBytes(&e, 512));
    try T.expect(try q.prompt_int8.enableForConsumer(&e, 512));
    try T.expectEqual(@as(usize, 2), Trace.allocations);
    try T.expect(e.int8.on and e.int8.capacity == 512);
    // Once enabled at sufficient capacity, consumerExtraBytes is 0 (no double-counting) and enable is a no-op.
    try T.expectEqual(@as(usize, 0), q.prompt_int8.consumerExtraBytes(&e, 512));
    try T.expect(!try q.prompt_int8.enableForConsumer(&e, 512));
    try T.expectEqual(@as(usize, 2), Trace.allocations);
    Trace.count = 0;
    try e.projSums(routed_a4_mtp.fc_e, 0x10000, 0x20000, 0x30000, 64, true, 0);
    try T.expectEqualSlices(usize, &.{ 8, 9 }, Trace.ids[0..2]);
    e.int8.deinit();
    try T.expectEqual(@as(usize, 2), Trace.frees);

    // Non-.a4 target with `.a4` lm_head enables W4A8 for DSpine above cutoff, not for plain DFlash2 or rank <= 16.
    const Kind = q.draft.Config.Kind;
    e.head = p_a4;
    try T.expect(q.prompt_int8.hasAffine4DSpine(true, p_a4, Kind.dspine, 64));
    try T.expect(!q.prompt_int8.hasAffine4DSpine(true, p_a4, Kind.dspine, 16));
    try T.expect(!q.prompt_int8.hasAffine4DSpine(true, p_a4, Kind.dflash2, 64));
    try T.expect(!q.prompt_int8.hasAffine4DSpine(true, p_an, Kind.dspine, 64));
    try T.expect(!q.prompt_int8.hasAffine4DSpine(false, p_a4, Kind.dspine, 64));

    Trace.reset();
    try T.expect(try q.prompt_int8.enableForConsumer(&e, 64));
    try T.expectEqual(@as(usize, 2), Trace.allocations);
    try T.expect(e.int8.on and e.int8.capacity == 256); // max(scratch_rows=256, rank=64)
    try q.draft.precision.project(&e, e.head, 0x10000, 0x20000, 0x30000, 64, .prompt, q.draft.precision.dflash_projection_prompt_cutoff);
    try T.expectEqualSlices(usize, &.{ 8, 9 }, Trace.ids[0..2]);
    e.int8.deinit();
    try T.expectEqual(@as(usize, 2), Trace.frees);

    // OOM after flag allocation in enableForConsumer rolls back flag cleanly with zero leaks.
    Trace.reset();
    Trace.fail_after = 1;
    try T.expectError(error.ScratchGrowFailed, q.prompt_int8.enableForConsumer(&e, 64));
    try T.expectEqual(@as(usize, 1), Trace.frees);
    try T.expect(!e.int8.on and e.int8.flag == null and e.int8.buf == null and e.int8.capacity == 0);
}
