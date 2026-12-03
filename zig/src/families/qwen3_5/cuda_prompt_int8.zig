//! --prompt-precision int8: the engine's switch, cuda.w4a8's kernels and a prompt chunk's quantized inputs.
const std = @import("std");
const cuda = @import("cuda");
const max_rows = @import("cuda_round.zig").max_rows;
const scratch_memory = @import("cuda_scratch.zig");
const layers_mod = @import("cuda_layers.zig");
const geometry_mod = @import("cuda_geometry.zig");

/// Whether any loaded layer projection runs through W4A8 INT8 prompt matmuls (`.a4` only; `head` is never prompted).
pub fn hasAffine4Layers(layers: []const layers_mod.Layer) bool {
    for (layers) |l| {
        switch (l.mixer) {
            .delta => |m| if (m.qkv == .a4 or m.z == .a4 or m.a == .a4 or m.b == .a4 or m.out == .a4) return true,
            .attention => |m| if (m.q == .a4 or m.k == .a4 or m.v == .a4 or m.o == .a4) return true,
        }
        switch (l.mlp) {
            .dense => |m| if (m.gate == .a4 or m.up == .a4 or m.down == .a4) return true,
            .moe => {},
        }
    }
    return false;
}

/// Geometry-level check matching `hasAffine4Layers` before weights are loaded (e.g. host-embedding fit).
pub fn geometryHasAffine4Layers(g: geometry_mod.Geometry) bool {
    if (g.exl3 or g.tfq3 or g.bf16 or g.kinds.modelopt) return false;
    for (g.first..g.first + g.layers) |i| {
        if (!g.moe()) {
            for ([_]geometry_mod.Slot{ .gate, .up, .down }) |slot| {
                if (cuda.qlinear.servedBits(g.bits.of(i, slot)) == 4) return true;
            }
        }
        if (g.linear[i]) {
            for ([_]geometry_mod.Slot{ .qkv, .z, .a, .b, .out }) |slot| {
                if (cuda.qlinear.servedBits(g.bits.of(i, slot)) == 4) return true;
            }
        } else {
            for ([_]geometry_mod.Slot{ .q, .k, .v, .o }) |slot| {
                if (cuda.qlinear.servedBits(g.bits.of(i, slot)) == 4) return true;
            }
        }
    }
    return false;
}

/// Enable prompt INT8 and reserve its W4A8 workspace only when at least one loaded layer uses `.a4`.
pub fn enableForLoaded(e: anytype) !bool {
    if (!hasAffine4Layers(e.layers)) {
        std.log.info("qwen3_5: skipping --prompt-precision int8 workspace (checkpoint has no 4-bit affine layer projections)", .{});
        return false;
    }
    errdefer e.int8.deinit();
    try e.int8.enable(e);
    try e.warmPromptInt8();
    return true;
}

pub const State = struct {
    on: bool = false,
    kernels: cuda.w4a8.Kernels = undefined,
    buf: ?cuda.DeviceBuffer = null, // the quantized inputs, taken only when int8 is on
    flag: ?cuda.DeviceBuffer = null, // the quantizer's mark for an exceptional group
    ws: u64 = 0,
    capacity: usize = 0,
    fell: u32 = 0, // this prompt chunk's projections that took bf16 (a non-finite input or a group's scale overflow)
    fallbacks: u64 = 0, // prompt chunks with any such projection

    pub fn resolve(s: *State, m: cuda.Module) !void {
        s.kernels = try cuda.w4a8.Kernels.resolve(m);
    }

    /// Enable prompt INT8; reserve its row workspace during the next startup warmup.
    pub fn enable(s: *State, e: anytype) !void {
        if (s.flag == null)
            s.flag = try cuda.DeviceBuffer.alloc(e.d, 4);
        s.on = true;
    }

    /// Reserve prompt workspace before a forward starts; projection kernels never grow it.
    pub fn ensureRows(s: *State, e: anytype, rows: usize) !void {
        if (rows == 0 or rows > max_rows) return error.InvalidPromptRows;
        if (rows <= s.capacity) return;

        const g = e.g;
        const k = @max(g.intermediate, g.valueWidth(), g.attnWidth(), g.hidden);
        const capacity = scratch_memory.growthCapacity(s.capacity, rows, e.scratch_rows);

        // Allocate first: a failed grow must leave the previous workspace usable.
        const bytes = cuda.w4a8.Kernels.scratch(capacity, k);
        var replacement = cuda.DeviceBuffer.alloc(e.d, bytes) catch {
            std.log.warn("Qwen3.5 CUDA INT8 startup workspace allocation failed: {d} bytes for {d} rows (current capacity {d})", .{ bytes, capacity, s.capacity });
            return error.ScratchGrowFailed;
        };
        errdefer replacement.free();

        try e.stream.synchronize();
        // Prompt forwards are uncaptured, so this workspace is not referenced by decode graphs.
        const previous = s.buf;
        s.buf = replacement;
        s.ws = replacement.ptr;
        s.capacity = capacity;
        if (previous) |old_value| {
            var old = old_value;
            old.free();
        }
        replacement = undefined;
    }

    pub fn deinit(s: *State) void {
        if (s.flag) |*f| f.free();
        s.flag = null;
        if (s.buf) |*b| b.free();
        s.buf = null;
        s.ws = 0;
        s.capacity = 0;
        s.on = false;
    }
};

/// A prompt chunk's affine 4-bit projection (every prompt row) with int8 activations; false when it is exceptional.
pub fn project(e: anytype, x: u64, q: cuda.qlinear.Affine4, out: u64, rows: usize) !bool {
    // forward() prepares the full prompt workspace before any layer launches.
    var exceptional: u32 = 0;
    try e.int8.kernels.prompt(e.stream, x, q, out, rows, e.int8.ws, e.int8.flag.?.ptr, &exceptional);
    return exceptional == 0;
}

/// A prompt chunk's affine 4-bit projection in int8, with the group sums a short chunk needs.
pub fn projectRows(e: anytype, q: cuda.qlinear.Affine4, x: u64, xs: u64, out: u64, rows: usize, sums: bool, params: u64, k: usize) !bool {
    if (!try project(e, x, q, out, rows)) return false;
    if (rows <= 16 and sums) try e.run(e.fns.sums, .{ rows, (k / 64 + 63) / 64, 1 }, .{ 64, 1, 1 }, .{ x, xs, @as(c_int, @intCast(k)), params });
    return true;
}

/// The production allocation prefix, isolated so an inert driver can check ownership before startup.
pub fn Allocation(comptime Engine: type) type {
    return struct {
        pub fn create(gpa: std.mem.Allocator) !*Engine {
            const e = try gpa.create(Engine);
            e.* = undefined;
            e.int8 = .{};
            if (comptime @hasField(Engine, "host_logits_rows")) e.host_logits_rows = 0;
            return e;
        }
    };
}

/// A prompt chunk starts: no projection of it has taken bf16 yet.
pub fn chunkStart(e: anytype) void {
    e.int8.fell = 0;
}

/// A projection of the current prompt chunk took bf16 (a non-finite input or a group's scale overflow).
pub fn fellBack(e: anytype) void {
    e.int8.fell += 1;
}

/// A prompt chunk of `rows` rows is through every layer: counted and logged once if any projection took bf16.
pub fn chunkEnd(e: anytype, rows: usize) void {
    if (e.int8.fell == 0) return;
    e.int8.fallbacks += 1;
    std.log.info("int8 prompt: a chunk of {d} rows took bf16 in {d} projections; {d} such chunks so far", .{ rows, e.int8.fell, e.int8.fallbacks });
    e.int8.fell = 0;
}

test "a chunk's returns to bf16 count once" {
    var e: struct { int8: State } = .{ .int8 = .{} };
    chunkStart(&e);
    chunkEnd(&e, max_rows);
    try std.testing.expectEqual(@as(u64, 0), e.int8.fallbacks);
    chunkStart(&e);
    for (0..64) |_| fellBack(&e);
    chunkEnd(&e, max_rows);
    chunkStart(&e);
    fellBack(&e);
    chunkEnd(&e, 16);
    try std.testing.expectEqual(@as(u64, 2), e.int8.fallbacks);
    try std.testing.expectEqual(@as(u32, 0), e.int8.fell);
}

test "geometryHasAffine4Layers distinguishes MLX 4-bit from 3-bit, EXL3, TFQ3, ModelOpt and BF16" {
    var g: geometry_mod.Geometry = .{
        .hidden = 2560,
        .intermediate = 9216,
        .layers = 4,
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
    g.linear[3] = false;
    try std.testing.expect(geometryHasAffine4Layers(g)); // uniform MLX 4-bit

    // Uniform MLX 3-bit (even with 4-bit head) has no .a4 layer projections.
    g.bits.proj = @splat(@splat(3));
    g.bits.head = 4;
    try std.testing.expect(!geometryHasAffine4Layers(g));

    // A single active 4-bit layer slot enables it; an inactive attention slot on a linear layer does not.
    g.bits.proj[0][@backingInt(geometry_mod.Slot.q)] = 4; // layer 0 is linear, so .q is unused
    try std.testing.expect(!geometryHasAffine4Layers(g));
    g.bits.proj[3][@backingInt(geometry_mod.Slot.q)] = 4; // layer 3 is attention, so .q is active
    try std.testing.expect(geometryHasAffine4Layers(g));

    // EXL3, TFQ3, ModelOpt and BF16 never create .a4 projections.
    g.bits.proj = @splat(@splat(4));
    var exl3 = g;
    exl3.exl3 = true;
    try std.testing.expect(!geometryHasAffine4Layers(exl3));
    var tfq3 = g;
    tfq3.tfq3 = true;
    try std.testing.expect(!geometryHasAffine4Layers(tfq3));
    var bf16 = g;
    bf16.bf16 = true;
    try std.testing.expect(!geometryHasAffine4Layers(bf16));
    var mo = g;
    mo.kinds.modelopt = true;
    try std.testing.expect(!geometryHasAffine4Layers(mo));
}
