const std = @import("std");
const Gltf = @import("zgltf").Gltf;

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    std.debug.print("\n=== zgltf Performance Benchmarks (ReleaseFast) ===\n\n", .{});

    // -------------------------------------------------------------------------
    // 1. JSON Parsing Benchmark: Synthetic Large glTF (~1.2 MB JSON: 1000 nodes, 200 meshes, 100 materials)
    // -------------------------------------------------------------------------
    const large_json = try generateLargeGltfJson(allocator, 1000, 200, 100);
    defer allocator.free(large_json);
    const large_json_aligned = try allocator.alignedAlloc(u8, .@"4", large_json.len);
    defer allocator.free(large_json_aligned);
    @memcpy(large_json_aligned, large_json);

    const json_iters: usize = 30;

    // Baseline: std.json.parseFromSlice(std.json.Value) (what zgltf originally did)
    var baseline_checksum: usize = 0;
    const t0 = std.Io.Clock.awake.now(io);
    for (0..json_iters) |_| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), large_json_aligned, .{});
        defer parsed.deinit();
        baseline_checksum +%= parsed.value.object.get("nodes").?.array.items.len;
    }
    const t1 = std.Io.Clock.awake.now(io);
    const baseline_ns: u64 = @intCast(t0.durationTo(t1).toNanoseconds());

    // Optimized: zgltf with simdjson + typed RawGltf (fresh parser per call)
    var opt_checksum: usize = 0;
    const t2 = std.Io.Clock.awake.now(io);
    for (0..json_iters) |_| {
        var gltf = Gltf.init(allocator);
        defer gltf.deinit();
        try gltf.parse(large_json_aligned);
        opt_checksum +%= gltf.data.nodes.len;
    }
    const t3 = std.Io.Clock.awake.now(io);
    const opt_ns: u64 = @intCast(t2.durationTo(t3).toNanoseconds());

    // Optimized + Reusable TapeParser + Gltf.reset()
    var reuse_checksum: usize = 0;
    const tape_parser = try Gltf.TapeParser.init(allocator, .{});
    defer tape_parser.deinit();
    var reuse_gltf = Gltf.init(allocator);
    defer reuse_gltf.deinit();

    const t4 = std.Io.Clock.awake.now(io);
    for (0..json_iters) |_| {
        reuse_gltf.reset();
        try reuse_gltf.parseWithParser(large_json_aligned, tape_parser);
        reuse_checksum +%= reuse_gltf.data.nodes.len;
    }
    const t5 = std.Io.Clock.awake.now(io);
    const reuse_ns: u64 = @intCast(t4.durationTo(t5).toNanoseconds());

    const json_mb = @as(f64, @floatFromInt(large_json.len)) / (1024.0 * 1024.0);
    const base_ms = @as(f64, @floatFromInt(baseline_ns)) / (@as(f64, json_iters) * 1e6);
    const opt_ms = @as(f64, @floatFromInt(opt_ns)) / (@as(f64, json_iters) * 1e6);
    const reuse_ms = @as(f64, @floatFromInt(reuse_ns)) / (@as(f64, json_iters) * 1e6);

    std.debug.print("1) Large glTF JSON ({d:.2} MB, 1000 nodes / 200 meshes / 100 materials, {} iters):\n", .{ json_mb, json_iters });
    std.debug.print("   Baseline std.json.Value DOM : {d:7.2} ms/parse ({d:6.1} MB/s) [chk={}]\n", .{ base_ms, json_mb / (base_ms / 1000.0), baseline_checksum });
    std.debug.print("   zgltf + simdjson (fresh)    : {d:7.2} ms/parse ({d:6.1} MB/s) -> {d:.2}x faster [chk={}]\n", .{ opt_ms, json_mb / (opt_ms / 1000.0), base_ms / opt_ms, opt_checksum });
    std.debug.print("   zgltf + TapeParser + reset(): {d:7.2} ms/parse ({d:6.1} MB/s) -> {d:.2}x faster [chk={}]\n\n", .{ reuse_ms, json_mb / (reuse_ms / 1000.0), base_ms / reuse_ms, reuse_checksum });

    // -------------------------------------------------------------------------
    // 2. Binary Buffer Reading Benchmark: 500,000 vec3 f32 vertices (6 MB) + 500,000 u16 indices
    // -------------------------------------------------------------------------
    const vertex_count: usize = 500_000;
    const bin_f32 = try allocator.alignedAlloc(f32, .@"4", vertex_count * 3);
    defer allocator.free(bin_f32);
    for (bin_f32, 0..) |*v, i| v.* = @floatFromInt(i % 1024);
    const bin_bytes = std.mem.sliceAsBytes(bin_f32);

    var bin_gltf = Gltf.init(allocator);
    defer bin_gltf.deinit();
    var bvs = [_]Gltf.BufferView{.{ .buffer = 0, .byte_length = bin_bytes.len }};
    bin_gltf.data.buffer_views = &bvs;
    const pos_acc = Gltf.Accessor{
        .buffer_view = 0,
        .component_type = .float,
        .type = .vec3,
        .count = vertex_count,
    };

    const bin_iters: usize = 50;

    // Old-style per-element ArrayList copy
    var old_bin_sum: f32 = 0;
    const b0 = std.Io.Clock.awake.now(io);
    for (0..bin_iters) |_| {
        const data = @as([]const f32, @ptrCast(@alignCast(bin_bytes)));
        var list = try std.ArrayList(f32).initCapacity(allocator, vertex_count * 3);
        defer list.deinit(allocator);
        var c: usize = 0;
        while (c < vertex_count) : (c += 1) {
            list.appendSliceAssumeCapacity(data[c * 3 ..][0..3]);
        }
        old_bin_sum += list.items[vertex_count];
    }
    const b1 = std.Io.Clock.awake.now(io);
    const old_bin_ns: u64 = @intCast(b0.durationTo(b1).toNanoseconds());

    // New bulk @memcpy getDataFromBufferView
    var new_bin_sum: f32 = 0;
    const b2 = std.Io.Clock.awake.now(io);
    for (0..bin_iters) |_| {
        const out = try bin_gltf.getDataFromBufferView(f32, allocator, pos_acc, bin_bytes);
        defer allocator.free(out);
        new_bin_sum += out[vertex_count];
    }
    const b3 = std.Io.Clock.awake.now(io);
    const new_bin_ns: u64 = @intCast(b2.durationTo(b3).toNanoseconds());

    // Zero-copy getSliceFromBufferView
    var zc_sum: f32 = 0;
    const b4 = std.Io.Clock.awake.now(io);
    for (0..bin_iters) |_| {
        const slice = bin_gltf.getSliceFromBufferView(f32, pos_acc, bin_bytes).?;
        zc_sum += slice[vertex_count];
    }
    const b5 = std.Io.Clock.awake.now(io);
    const zc_ns: u64 = @intCast(b4.durationTo(b5).toNanoseconds());

    const old_bin_ms = @as(f64, @floatFromInt(old_bin_ns)) / (@as(f64, bin_iters) * 1e6);
    const new_bin_ms = @as(f64, @floatFromInt(new_bin_ns)) / (@as(f64, bin_iters) * 1e6);
    const zc_us = @as(f64, @floatFromInt(zc_ns)) / (@as(f64, bin_iters) * 1e3);

    std.debug.print("2) Binary vec3<f32> Extraction (500k vertices = 6.0 MB, {} iters):\n", .{bin_iters});
    std.debug.print("   Old element-by-element loop : {d:7.3} ms [sum={d:.0}]\n", .{ old_bin_ms, old_bin_sum });
    std.debug.print("   New bulk @memcpy copy       : {d:7.3} ms -> {d:.2}x faster [sum={d:.0}]\n", .{ new_bin_ms, old_bin_ms / new_bin_ms, new_bin_sum });
    std.debug.print("   New zero-copy slice (O(1))  : {d:7.4} us -> {d:.0}x faster [sum={d:.0}]\n\n", .{ zc_us, (old_bin_ms * 1000.0) / @max(zc_us, 0.0001), zc_sum });

    // -------------------------------------------------------------------------
    // 3. SIMD Normalized u16 -> f32 & u16 -> u32 Index Widening (1,000,000 elements)
    // -------------------------------------------------------------------------
    const elem_count: usize = 1_000_000;
    const u16_buf = try allocator.alloc(u16, elem_count);
    defer allocator.free(u16_buf);
    for (u16_buf, 0..) |*v, i| v.* = @intCast(i % 65536);
    const u16_bytes = std.mem.sliceAsBytes(u16_buf);

    bvs[0].byte_length = u16_bytes.len;
    const u16_acc = Gltf.Accessor{
        .buffer_view = 0,
        .component_type = .unsigned_short,
        .type = .scalar,
        .count = elem_count,
        .normalized = true,
    };

    const s0 = std.Io.Clock.awake.now(io);
    const norm_out = try bin_gltf.readNormalizedF32(allocator, u16_acc, u16_bytes);
    defer allocator.free(norm_out);
    const s1 = std.Io.Clock.awake.now(io);
    const idx_out = try bin_gltf.readIndicesU32(allocator, u16_acc, u16_bytes);
    defer allocator.free(idx_out);
    const s2 = std.Io.Clock.awake.now(io);

    const norm_ms = @as(f64, @floatFromInt(s0.durationTo(s1).toNanoseconds())) / 1e6;
    const idx_ms = @as(f64, @floatFromInt(s1.durationTo(s2).toNanoseconds())) / 1e6;
    std.debug.print("3) SIMD Batch Decoders (1,000,000 u16 elements):\n", .{});
    std.debug.print("   readNormalizedF32 (u16->f32): {d:7.3} ms ({d:.1} M elems/s) [last={d:.3}]\n", .{ norm_ms, 1000.0 / norm_ms, norm_out[elem_count - 1] });
    std.debug.print("   readIndicesU32    (u16->u32): {d:7.3} ms ({d:.1} M elems/s) [last={}]\n\n", .{ idx_ms, 1000.0 / idx_ms, idx_out[elem_count - 1] });

    // -------------------------------------------------------------------------
    // 4. Interleaved Buffer De-interleaving (500,000 vertices, stride = 32B -> vec3 f32)
    // -------------------------------------------------------------------------
    const Vertex32 = extern struct { pos: [3]f32, norm: [3]f32, uv: [2]f32 };
    const interleaved = try allocator.alloc(Vertex32, vertex_count);
    defer allocator.free(interleaved);
    for (interleaved, 0..) |*v, i| {
        const f: f32 = @floatFromInt(i % 1024);
        v.* = .{ .pos = .{ f, f + 1, f + 2 }, .norm = .{ 0, 1, 0 }, .uv = .{ 0.5, 0.5 } };
    }
    const inter_bytes = std.mem.sliceAsBytes(interleaved);
    bvs[0] = .{ .buffer = 0, .byte_length = inter_bytes.len, .byte_stride = @sizeOf(Vertex32) };
    const inter_acc = Gltf.Accessor{
        .buffer_view = 0,
        .component_type = .float,
        .type = .vec3,
        .count = vertex_count,
    };

    const dst_strided = try allocator.alloc(f32, vertex_count * 3);
    defer allocator.free(dst_strided);

    const strided_iters: usize = 30;
    const st0 = std.Io.Clock.awake.now(io);
    for (0..strided_iters) |_| {
        bin_gltf.getDataFromBufferViewInto(f32, dst_strided, inter_acc, inter_bytes);
    }
    const st1 = std.Io.Clock.awake.now(io);
    const strided_ms = @as(f64, @floatFromInt(st0.durationTo(st1).toNanoseconds())) / (@as(f64, strided_iters) * 1e6);
    const strided_gb_s = (@as(f64, @floatFromInt(inter_bytes.len)) / (1024.0 * 1024.0 * 1024.0)) / (strided_ms / 1000.0);
    std.debug.print("4) Interleaved Strided Extract (500k verts, 16 MB stride=32B -> 6 MB vec3, {} iters):\n", .{strided_iters});
    std.debug.print("   4x unrolled copyStrided     : {d:7.3} ms ({d:.2} GB/s scanned) [last={d:.0}]\n\n", .{ strided_ms, strided_gb_s, dst_strided[vertex_count * 3 - 1] });
}

fn generateLargeGltfJson(allocator: std.mem.Allocator, num_nodes: usize, num_meshes: usize, num_materials: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;

    try out.appendSlice(allocator, "{\"asset\":{\"version\":\"2.0\",\"generator\":\"zgltf-bench\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[");
    for (0..num_nodes) |i| {
        if (i > 0) try out.append(allocator, ',');
        const line = std.fmt.bufPrint(&buf,
            "{{\"name\":\"Node_{d}\",\"mesh\":{d},\"translation\":[{d:.4},{d:.4},{d:.4}],\"rotation\":[0.0,0.7071068,0.0,0.7071068],\"scale\":[1.0,1.0,1.0]}}",
            .{ i, i % num_meshes, @as(f32, @floatFromInt(i)) * 0.125, -1.5, 2.25 },
        ) catch unreachable;
        try out.appendSlice(allocator, line);
    }
    try out.appendSlice(allocator, "],\"meshes\":[");
    for (0..num_meshes) |i| {
        if (i > 0) try out.append(allocator, ',');
        const line = std.fmt.bufPrint(&buf,
            "{{\"name\":\"Mesh_{d}\",\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2}},\"indices\":3,\"material\":{d}}}]}}",
            .{ i, i % num_materials },
        ) catch unreachable;
        try out.appendSlice(allocator, line);
    }
    try out.appendSlice(allocator, "],\"materials\":[");
    for (0..num_materials) |i| {
        if (i > 0) try out.append(allocator, ',');
        const line = std.fmt.bufPrint(&buf,
            "{{\"name\":\"Mat_{d}\",\"pbrMetallicRoughness\":{{\"baseColorFactor\":[0.8,0.5,0.2,1.0],\"metallicFactor\":0.1,\"roughnessFactor\":0.75}}}}",
            .{i},
        ) catch unreachable;
        try out.appendSlice(allocator, line);
    }
    try out.appendSlice(allocator,
        \\],"accessors":[
        \\{"bufferView":0,"componentType":5126,"count":24,"type":"VEC3","min":[-0.5,-0.5,-0.5],"max":[0.5,0.5,0.5]},
        \\{"bufferView":0,"componentType":5126,"count":24,"type":"VEC3"},
        \\{"bufferView":0,"componentType":5126,"count":24,"type":"VEC2"},
        \\{"bufferView":1,"componentType":5123,"count":36,"type":"SCALAR"}
        \\],"bufferViews":[
        \\{"buffer":0,"byteOffset":0,"byteLength":576,"target":34962},
        \\{"buffer":0,"byteOffset":576,"byteLength":72,"target":34963}
        \\],"buffers":[{"byteLength":648,"uri":"Box0.bin"}]}
    );
    return out.toOwnedSlice(allocator);
}
