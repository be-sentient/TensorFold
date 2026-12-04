//! An EXL3 checkpoint's bf16 embedding rows in mapped host memory, only when the card has no room for them.
const std = @import("std");
const cuda = @import("cuda");

/// What a load has to leave room for: the server's room before it, one stream's window, and the drafter's directory.
pub const Fit = struct { room: u64, context: usize, drafter: ?[]const u8, prompt_int8: bool = false };

pub fn fromRoom(room: anytype, context: usize, drafts: bool, drafter_dir: ?[]const u8) ?Fit {
    const r = room orelse return null;
    const available = r.read(r.ctx) orelse return null;
    return .{ .room = available, .context = context, .drafter = if (drafts) drafter_dir else null };
}

/// The load's other bytes (kernels, kit, startup costs): ~112 MiB on a 3090 Ti; less refuses as main does, more maps.
const others: u64 = 96 << 20;

/// Whether the rows go to host memory: a discrete card whose room holds the device bytes and one stream only so.
pub fn mapped(unified: bool, room: u64, device: u64, stream: u64, beside: u64) bool {
    return !unified and room < device +| stream +| beside;
}

/// The engine's arena of weights and scratch rows, with any host memory for the embedding rows made first.
pub fn arena(e: anytype, io: std.Io, ctx: *const cuda.Context, ck: anytype, fit: ?Fit) !cuda.DeviceBuffer {
    e.host_embed = null;
    errdefer if (e.host_embed) |*h| h.free();
    const bytes = try measure(e, io, ctx, ck, fit);
    return cuda.DeviceBuffer.alloc(e.d, bytes);
}

/// The arena and the host memory `arena` made.
pub fn release(e: anytype) void {
    e.arena.free();
    if (e.host_embed) |*h| h.free();
}

/// Pending W4A8 prompt workspace for EXL3/TFQ3 loads: 0 unless `--prompt-precision int8` attaches a valid `.a4` MTP.
pub fn mtpPromptInt8Bytes(gpa: std.mem.Allocator, io: std.Io, g: anytype, prompt_rows: usize, f: Fit) usize {
    const dir = f.drafter orelse return 0;
    return mtpPromptInt8BytesFor(gpa, io, g, prompt_rows, f, @import("cuda_draft_config.zig").declared(gpa, io, dir));
}

fn mtpPromptInt8BytesFor(gpa: std.mem.Allocator, io: std.Io, g: anytype, prompt_rows: usize, f: Fit, dflash_declared: bool) usize {
    if (!f.prompt_int8 or dflash_declared) return 0;
    const dir = f.drafter orelse return 0;
    if (g.exl3 and g.moe()) return 0;
    _ = @import("cuda_mtp_weights.zig").allocationPlan(gpa, io, g, dir) catch return 0;
    const int8_rows = @max(prompt_rows, @min(f.context, @import("cuda_mtp_absorb.zig").prompt_kv_tile));
    return @import("cuda_prompt_int8.zig").workspaceBytes(g, int8_rows);
}

/// The weights' bytes on the card (EXL3/TFQ3: a dry run of the loader, as widths come from the tensors).
fn measure(e: anytype, io: std.Io, ctx: *const cuda.Context, ck: anytype, fit: ?Fit) !usize {
    if (!e.g.exl3 and !e.g.tfq3) return @import("cuda_weights.zig").total(e.g);
    const x3w = @import("cuda_exl3_weights.zig");
    const tfq3w = @import("cuda_tfq3_weights.zig");
    const bytes = if (e.g.tfq3) try tfq3w.measure(e, ck) else try x3w.measure(e, ck);
    const f = fit orelse return bytes;
    const unified = (try ctx.attribute(.integrated)) != 0;
    const stream = e.streamBytes(f.context);
    const draft_cfg = if (f.drafter) |dir| @import("cuda_draft_config.zig").readDeclared(e.gpa, io, dir) else null;
    defer if (draft_cfg) |doc| doc.deinit();
    const beside = if (draft_cfg) |doc| try drafter(e, io, f.drafter.?, doc.value) else 0;
    // EXL3/TFQ3 host-embedding decision must count the scratch that startup will commit before admission.
    const scratch = @import("cuda_scratch.zig");
    const prompt_rows = e.scratch_rows; // the context's rows, TF_QWEN35_CHUNK_SOLO's at most (cuda_solo.scratchRows)
    const main_rows = @max(prompt_rows, e.verify_rows);
    var measured = e.*;
    const pending = try scratch.scratch(&measured, main_rows, .measure) + mtpPromptInt8BytesFor(e.gpa, io, e.g, prompt_rows, f, draft_cfg != null);
    const extra_shards: u64 = if (e.g.tfq3) tfq3w.shardBytes(e.gpa, io, e.dir) else 0;
    if (!mapped(unified, f.room, bytes + extra_shards + pending + others, stream, beside)) return bytes;
    if (e.g.tfq3 and !tfq3w.hasBf16Embed(ck, e.g)) return bytes;
    e.host_embed = try cuda.HostBuffer.allocMapped(e.d, e.g.vocab * e.g.hidden * 2);
    std.log.info("qwen3_5: embedding rows read from host memory: no room beside a {d}-token stream", .{f.context});
    return if (e.g.tfq3) tfq3w.measure(e, ck) else x3w.measure(e, ck);
}

/// A DFlash2 drafter's device bytes: its weights (bf16 linears made 4-bit, 5/16) and one stream's ring, taps and frame.
fn drafter(e: anytype, io: std.Io, dir: []const u8, config_root: std.json.Value) !u64 {
    const draft = @import("cuda_draft.zig");
    const c = draft.Config.parseValue(config_root, e.g) catch return 0; // not a DFlash2 drafter: its open says why
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (try it.next(io)) |f| {
        if (std.mem.endsWith(u8, f.name, ".safetensors")) total += (try d.statFile(io, f.name, .{})).size;
    }
    return total / 16 * 5 + try draft.Draft.streamBytesFor(c, e.g.hidden, e.tapRows());
}

/// The rows copied to the pinned host memory the device reads in place.
pub fn rows(host: cuda.HostBuffer, bytes: []const u8) !u64 {
    if (bytes.len != host.bytes.len) return error.EmbeddingShape;
    @memcpy(host.bytes, bytes);
    return host.device();
}

test "the rows stay on the card unless a discrete card's room is short of the device bytes and one stream" {
    try std.testing.expect(!mapped(false, 20, 10, 5, 5));
    try std.testing.expect(mapped(false, 19, 10, 5, 5));
    try std.testing.expect(!mapped(true, 19, 10, 5, 5)); // unified memory: host memory is the same memory
    try std.testing.expect(mapped(false, 0, std.math.maxInt(u64), 1, 1));
}

test "EXL3/TFQ3 host-embedding fit counts W4A8 workspace only when --prompt-precision int8 attaches a valid MTP" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const Geometry = @import("cuda_geometry.zig").Geometry;
    const g: Geometry = .{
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
        .exl3 = true,
        .linear = @splat(false),
    };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);

    // Valid indexed-BF16 dense MTP fixture directory.
    try tmp.dir.createDir(io, "mtp", .default_dir);
    var mtp_dir = try tmp.dir.openDir(io, "mtp", .{});
    defer mtp_dir.close(io);
    const mtp_path = try std.fs.path.join(a, &.{ root, "mtp" });
    defer a.free(mtp_path);
    const specs = [_]struct { []const u8, usize, usize }{
        .{ "mtp.fc.weight", 256, 512 },
        .{ "mtp.pre_fc_norm_embedding.weight", 256, 0 },
        .{ "mtp.pre_fc_norm_hidden.weight", 256, 0 },
        .{ "mtp.norm.weight", 256, 0 },
        .{ "mtp.layers.0.input_layernorm.weight", 256, 0 },
        .{ "mtp.layers.0.post_attention_layernorm.weight", 256, 0 },
        .{ "mtp.layers.0.self_attn.q_norm.weight", 256, 0 },
        .{ "mtp.layers.0.self_attn.k_norm.weight", 256, 0 },
        .{ "mtp.layers.0.self_attn.q_proj.weight", 1024, 256 },
        .{ "mtp.layers.0.self_attn.k_proj.weight", 256, 256 },
        .{ "mtp.layers.0.self_attn.v_proj.weight", 256, 256 },
        .{ "mtp.layers.0.self_attn.o_proj.weight", 256, 512 },
        .{ "mtp.layers.0.mlp.gate_proj.weight", 128, 256 },
        .{ "mtp.layers.0.mlp.up_proj.weight", 128, 256 },
        .{ "mtp.layers.0.mlp.down_proj.weight", 256, 128 },
    };
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    try hdr.appendSlice(a, "{");
    var off: usize = 0;
    for (specs, 0..) |s, i| {
        if (i > 0) try hdr.appendSlice(a, ",");
        const end = off + s[1] * (if (s[2] == 0) @as(usize, 1) else s[2]) * 2;
        const entry = if (s[2] == 0)
            try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ s[0], s[1], off, end })
        else
            try std.fmt.allocPrint(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ s[0], s[1], s[2], off, end });
        defer a.free(entry);
        try hdr.appendSlice(a, entry);
        off = end;
    }
    try hdr.appendSlice(a, "}");
    const sf = try mtp_dir.createFile(io, "model.safetensors", .{});
    defer sf.close(io);
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, hdr.items.len, .little);
    try sf.writePositionalAll(io, &prefix, 0);
    try sf.writePositionalAll(io, hdr.items, 8);
    try sf.setLength(io, 8 + hdr.items.len + off);

    // DFlash2 fixture directory (never attaches MTP or W4A8 on EXL3/TFQ3).
    try tmp.dir.createDir(io, "dflash", .default_dir);
    var df_dir = try tmp.dir.openDir(io, "dflash", .{});
    defer df_dir.close(io);
    const df_path = try std.fs.path.join(a, &.{ root, "dflash" });
    defer a.free(df_path);
    try df_dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"dflash_config\":{\"block_size\":8}}" });

    const want = @import("cuda_prompt_int8.zig").workspaceBytes(g, 512);
    // Plain EXL3 (no drafter), EXL3 + DFlash2, EXL3 + MTP without int8, and EXL3 MoE all reserve 0 W4A8 bytes.
    try std.testing.expectEqual(@as(usize, 0), mtpPromptInt8Bytes(a, io, g, 256, .{ .room = 0, .context = 512, .drafter = null, .prompt_int8 = true }));
    try std.testing.expectEqual(@as(usize, 0), mtpPromptInt8Bytes(a, io, g, 256, .{ .room = 0, .context = 512, .drafter = df_path, .prompt_int8 = true }));
    try std.testing.expectEqual(@as(usize, 0), mtpPromptInt8Bytes(a, io, g, 256, .{ .room = 0, .context = 512, .drafter = mtp_path, .prompt_int8 = false }));
    var moe = g;
    moe.experts = 4;
    try std.testing.expectEqual(@as(usize, 0), mtpPromptInt8Bytes(a, io, moe, 256, .{ .room = 0, .context = 512, .drafter = mtp_path, .prompt_int8 = true }));
    // Dense EXL3 and TFQ3 with --prompt-precision int8 and a valid indexed-BF16 MTP count exact W4A8 workspace.
    try std.testing.expectEqual(want, mtpPromptInt8Bytes(a, io, g, 256, .{ .room = 0, .context = 512, .drafter = mtp_path, .prompt_int8 = true }));
    var tfq3 = g;
    tfq3.exl3 = false;
    tfq3.tfq3 = true;
    try std.testing.expectEqual(@as(usize, 0), mtpPromptInt8Bytes(a, io, tfq3, 256, .{ .room = 0, .context = 512, .drafter = null, .prompt_int8 = true }));
    try std.testing.expectEqual(want, mtpPromptInt8Bytes(a, io, tfq3, 256, .{ .room = 0, .context = 512, .drafter = mtp_path, .prompt_int8 = true }));
}
