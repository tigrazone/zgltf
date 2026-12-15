///
/// glTFв„ў 2.0 Specification is available here:
/// https://www.khronos.org/registry/glTF/specs/2.0/glTF-2.0.html
///
const Gltf = @This();

const std = @import("std");
const builtin = @import("builtin");
const simdjson = @import("simdjson");
const helpers = @import("helpers.zig");
const types = @import("types.zig");
const tape_parser_mod = @import("tape_parser.zig");

const mem = std.mem;
const math = std.math;
const json = std.json;
const fmt = std.fmt;
const panic = std.debug.panic;
const print = std.debug.print;
const assert = std.debug.assert;
const ArrayList = std.ArrayList;
const Allocator = std.mem.Allocator;
const ArenaAllocator = std.heap.ArenaAllocator;
const Mat4 = helpers.Mat4;
const Vec3 = helpers.Vec3;
const Quat = helpers.Quat;

pub const Scene = types.Scene;
pub const Node = types.Node;
pub const Index = types.Index;
pub const Mesh = types.Mesh;
pub const Material = types.Material;
pub const Skin = types.Skin;
pub const TextureSampler = types.TextureSampler;
pub const Image = types.Image;
pub const Camera = types.Camera;
pub const Animation = types.Animation;
pub const Texture = types.Texture;
pub const Accessor = types.Accessor;
pub const AccessorType = types.AccessorType;
pub const AccessorIterator = types.AccessorIterator;
pub const TypedAccessorIterator = types.TypedAccessorIterator;
pub const TapeParser = simdjson.TapeParser;
pub const MappedFile = @import("mapped_file.zig");
pub const BufferView = types.BufferView;
pub const Buffer = types.Buffer;
pub const Primitive = types.Primitive;
pub const Attribute = types.Attribute;
pub const Mode = types.Mode;
pub const ComponentType = types.ComponentType;
pub const Target = types.Target;
pub const MetallicRoughness = types.MetallicRoughness;
pub const AnimationSampler = types.AnimationSampler;
pub const Interpolation = types.Interpolation;
pub const Channel = types.Channel;
pub const MagFilter = types.MagFilter;
pub const MinFilter = types.MinFilter;
pub const WrapMode = types.WrapMode;
pub const TargetProperty = types.TargetProperty;
pub const Asset = types.Asset;
pub const LightType = types.LightType;
pub const Light = types.Light;
pub const LightSpot = types.LightSpot;

pub const Data = struct {
    asset: Asset,
    scene: ?Index = null,
    scenes: []Scene,
    cameras: []Camera,
    nodes: []Node,
    meshes: []Mesh,
    materials: []Material,
    skins: []Skin,
    samplers: []TextureSampler,
    images: []Image,
    animations: []Animation,
    textures: []Texture,
    accessors: []Accessor,
    buffer_views: []BufferView,
    buffers: []Buffer,
    lights: []Light,
};

arena: *ArenaAllocator,
data: Data,

glb_binary: ?[]align(4) const u8 = null,

pub fn init(allocator: Allocator) Gltf {
    const arena = allocator.create(ArenaAllocator) catch {
        panic("Error while allocating memory for gltf arena.", .{});
    };
    arena.* = ArenaAllocator.init(allocator);

    return Gltf{
        .arena = arena,
        .data = emptyData(),
    };
}

fn emptyData() Data {
    return .{
        .asset = Asset{ .version = "Undefined" },
        .scenes = &[_]Scene{},
        .nodes = &[_]Node{},
        .cameras = &[_]Camera{},
        .meshes = &[_]Mesh{},
        .materials = &[_]Material{},
        .skins = &[_]Skin{},
        .samplers = &[_]TextureSampler{},
        .images = &[_]Image{},
        .animations = &[_]Animation{},
        .textures = &[_]Texture{},
        .accessors = &[_]Accessor{},
        .buffer_views = &[_]BufferView{},
        .buffers = &[_]Buffer{},
        .lights = &[_]Light{},
    };
}

/// Reset parsed data while retaining arena capacity for fast batch loading.
pub fn reset(self: *Gltf) void {
    _ = self.arena.reset(.retain_capacity);
    self.data = emptyData();
    self.glb_binary = null;
}

/// Fill data by parsing a glTF file's buffer.
pub fn parse(self: *Gltf, file_buffer: []align(4) const u8) !void {
    if (isGlb(file_buffer)) {
        try self.parseGlb(file_buffer, null);
    } else {
        try self.parseGltfJson(file_buffer, null);
    }
}

/// Fill data by parsing a glTF/GLB buffer while reusing an existing `simdjson.TapeParser`
/// to avoid recreating the SIMD parser and its internal buffers across multiple files.
pub fn parseWithParser(self: *Gltf, file_buffer: []align(4) const u8, tape_parser: TapeParser) !void {
    if (isGlb(file_buffer)) {
        try self.parseGlb(file_buffer, tape_parser);
    } else {
        try self.parseGltfJson(file_buffer, tape_parser);
    }
}

pub fn debugPrint(self: *const Gltf) void {
    const msg =
        \\
        \\  glTF file info:
        \\
        \\    Node       {}
        \\    Mesh       {}
        \\    Skin       {}
        \\    Animation  {}
        \\    Texture    {}
        \\    Material   {}
        \\    Accessor   {}
        \\    BufferView {}
        \\    Buffer     {}
        \\    Camera     {}
        \\    Light      {}
        \\    Scene      {}
        \\
    ;

    print(msg, .{
        self.data.nodes.len,
        self.data.meshes.len,
        self.data.skins.len,
        self.data.animations.len,
        self.data.textures.len,
        self.data.materials.len,
        self.data.accessors.len,
        self.data.buffer_views.len,
        self.data.buffers.len,
        self.data.cameras.len,
        self.data.lights.len,
        self.data.scenes.len,
    });

    print("  Details:\n\n", .{});

    if (self.data.skins.len > 0) {
        print("   Skins found:\n", .{});

        for (self.data.skins) |skin| {
            print("     '{?s}' found with {} joint(s).\n", .{
                skin.name,
                skin.joints.len,
            });
        }

        print("\n", .{});
    }

    if (self.data.animations.len > 0) {
        print("  Animations found:\n", .{});

        for (self.data.animations) |anim| {
            print(
                "     '{?s}' found with {} sampler(s) and {} channel(s).\n",
                .{ anim.name, anim.samplers.len, anim.channels.len },
            );
        }

        print("\n", .{});
    }
}

/// Zero-copy OS memory-map an external `.bin` file referenced by `self.data.buffers[buffer_index].uri`.
/// Returns an error if the buffer has no URI or uses an embedded `data:` URI (use `decodeBase64DataUri` for those).
pub fn mapBuffer(
    self: *const Gltf,
    buffer_index: Index,
    base_dir: std.Io.Dir,
    io: std.Io,
    options: MappedFile.Options,
) !MappedFile {
    const uri = self.data.buffers[buffer_index].uri orelse return error.MissingBufferUri;
    if (mem.startsWith(u8, uri, "data:")) return error.EmbeddedDataUri;
    return try MappedFile.open(base_dir, io, uri, options);
}

/// Fast Base64 decoder for embedded glTF `data:<mime>;base64,<payload>` buffer URIs.
/// Returns `null` if `uri` is not a Base64 data URI; otherwise returns a 4-byte aligned owned buffer.
pub fn decodeBase64DataUri(allocator: Allocator, uri: []const u8) !?[]align(4) u8 {
    if (!mem.startsWith(u8, uri, "data:")) return null;
    const marker = ";base64,";
    const marker_pos = mem.indexOf(u8, uri, marker) orelse return null;
    const payload = uri[marker_pos + marker.len ..];
    const decoded_len = try std.base64.standard.Decoder.calcSizeForSlice(payload);
    const out = try allocator.alignedAlloc(u8, .@"4", decoded_len);
    errdefer allocator.free(out);
    try std.base64.standard.Decoder.decode(out, payload);
    return out;
}

/// Zero-copy O(1) view into a tightly-packed, properly-aligned glTF BufferView.
/// Returns `null` if the buffer view is interleaved (`byte_stride` != element byte size),
/// unaligned for `T`, or on a big-endian host.
pub fn getSliceFromBufferView(
    self: *const Gltf,
    comptime T: type,
    accessor: Accessor,
    binary: []const u8,
) ?[]const T {
    if (builtin.cpu.arch.endian() != .little) return null;

    if (ComponentType.fromType(T) != accessor.component_type) {
        panic(
            "Mismatch between gltf component '{}' and given type '{}'.",
            .{ accessor.component_type, T },
        );
    }

    const bv_index = accessor.buffer_view orelse {
        panic("Accessors without buffer_view are not supported yet.", .{});
    };
    const buffer_view = self.data.buffer_views[bv_index];
    const datum_count = accessor.type.componentCount();
    const elem_bytes = datum_count * @sizeOf(T);

    if (buffer_view.byte_stride) |stride| {
        if (stride != elem_bytes) return null;
    }

    const total_offset = accessor.byte_offset + buffer_view.byte_offset;
    const base_ptr = binary.ptr + total_offset;
    if (@intFromPtr(base_ptr) % @alignOf(T) != 0) return null;

    const total_elems = accessor.count * datum_count;
    const typed_ptr: [*]const T = @ptrCast(@alignCast(base_ptr));
    return typed_ptr[0..total_elems];
}

/// Fill a caller-provided slice `dst` with data from a glTF BufferView through a given Accessor.
/// Uses a single bulk `@memcpy` for tightly packed data and `comptime`-specialized byte-strided loops otherwise.
pub fn getDataFromBufferViewInto(
    self: *const Gltf,
    comptime T: type,
    dst: []T,
    accessor: Accessor,
    binary: []const u8,
) void {
    if (ComponentType.fromType(T) != accessor.component_type) {
        panic(
            "Mismatch between gltf component '{}' and given type '{}'.",
            .{ accessor.component_type, T },
        );
    }

    const bv_index = accessor.buffer_view orelse {
        panic("Accessors without buffer_view are not supported yet.", .{});
    };
    const buffer_view = self.data.buffer_views[bv_index];

    const total_offset = accessor.byte_offset + buffer_view.byte_offset;
    const total_count = accessor.count;
    const datum_count = accessor.type.componentCount();
    const total_elems = total_count * datum_count;
    assert(dst.len == total_elems);

    if (total_elems == 0) return;

    const elem_bytes = datum_count * @sizeOf(T);
    const byte_stride = buffer_view.byte_stride orelse elem_bytes;
    const src_bytes = binary[total_offset..];

    if (byte_stride == elem_bytes) {
        @memcpy(mem.sliceAsBytes(dst), src_bytes[0 .. total_elems * @sizeOf(T)]);
    } else {
        switch (accessor.type) {
            .scalar => copyStrided(T, 1, dst, src_bytes, total_count, byte_stride),
            .vec2 => copyStrided(T, 2, dst, src_bytes, total_count, byte_stride),
            .vec3 => copyStrided(T, 3, dst, src_bytes, total_count, byte_stride),
            .vec4, .mat2x2 => copyStrided(T, 4, dst, src_bytes, total_count, byte_stride),
            .mat3x3 => copyStrided(T, 9, dst, src_bytes, total_count, byte_stride),
            .mat4x4 => copyStrided(T, 16, dst, src_bytes, total_count, byte_stride),
        }
    }

    if (comptime builtin.cpu.arch.endian() == .big and @sizeOf(T) > 1) {
        for (dst) |*v| {
            v.* = swapEndianValue(T, v.*);
        }
    }
}

fn copyStrided(
    comptime T: type,
    comptime N: usize,
    dst: []T,
    src_bytes: []const u8,
    count: usize,
    byte_stride: usize,
) void {
    const elem_bytes = N * @sizeOf(T);
    const stride4 = byte_stride * 4;
    var src_ptr = src_bytes.ptr;
    var dst_ptr = dst.ptr;
    var i: usize = 0;

    // 4x unrolled register loads/stores to maximize memory-level parallelism on interleaved buffers.
    while (i + 4 <= count) : (i += 4) {
        if (i + 12 <= count) {
            @prefetch(src_ptr + byte_stride * 8, .{ .rw = .read, .locality = 1, .cache = .data });
        }
        var t0: [N]T = undefined;
        var t1: [N]T = undefined;
        var t2: [N]T = undefined;
        var t3: [N]T = undefined;
        @memcpy(mem.sliceAsBytes(&t0), src_ptr[0..elem_bytes]);
        @memcpy(mem.sliceAsBytes(&t1), (src_ptr + byte_stride)[0..elem_bytes]);
        @memcpy(mem.sliceAsBytes(&t2), (src_ptr + byte_stride * 2)[0..elem_bytes]);
        @memcpy(mem.sliceAsBytes(&t3), (src_ptr + byte_stride * 3)[0..elem_bytes]);
        dst_ptr[0..N].* = t0;
        dst_ptr[N .. 2 * N].* = t1;
        dst_ptr[2 * N .. 3 * N].* = t2;
        dst_ptr[3 * N .. 4 * N].* = t3;
        src_ptr += stride4;
        dst_ptr += 4 * N;
    }

    while (i < count) : (i += 1) {
        var tmp: [N]T = undefined;
        @memcpy(mem.sliceAsBytes(&tmp), src_ptr[0..elem_bytes]);
        dst_ptr[0..N].* = tmp;
        src_ptr += byte_stride;
        dst_ptr += N;
    }
}

fn swapEndianValue(comptime T: type, value: T) T {
    return switch (@typeInfo(T)) {
        .float => |f| blk: {
            const Int = std.meta.Int(.unsigned, f.bits);
            break :blk @bitCast(@byteSwap(@as(Int, @bitCast(value))));
        },
        .int => @byteSwap(value),
        else => value,
    };
}

/// Retrieve actual data from a glTF BufferView through a given glTF Accessor.
/// Note: This library won't pull to memory the binary buffer corresponding
/// to the BufferView.
pub fn getDataFromBufferView(
    self: *const Gltf,
    comptime T: type,
    allocator: std.mem.Allocator,
    accessor: Accessor,
    binary: []const u8,
) std.mem.Allocator.Error![]T {
    const total_elems = accessor.count * accessor.type.componentCount();
    const out = try allocator.alloc(T, total_elems);
    self.getDataFromBufferViewInto(T, out, accessor, binary);
    return out;
}

/// SIMD-accelerated decoding of an accessor's components into `f32`, supporting
/// `f32`, `u8`, `i8`, `u16`, `i16` (both normalized per glTF 2.0 spec and unnormalized).
pub fn readNormalizedF32(
    self: *const Gltf,
    allocator: Allocator,
    accessor: Accessor,
    binary: []const u8,
) Allocator.Error![]f32 {
    const total_elems = accessor.count * accessor.type.componentCount();
    const out = try allocator.alloc(f32, total_elems);
    self.readNormalizedF32Into(out, accessor, binary);
    return out;
}

/// SIMD-accelerated decoding into a caller-provided `[]f32` buffer.
pub fn readNormalizedF32Into(
    self: *const Gltf,
    dst: []f32,
    accessor: Accessor,
    binary: []const u8,
) void {
    const bv_index = accessor.buffer_view orelse {
        panic("Accessors without buffer_view are not supported yet.", .{});
    };
    const buffer_view = self.data.buffer_views[bv_index];
    const datum_count = accessor.type.componentCount();
    const total_elems = accessor.count * datum_count;
    assert(dst.len == total_elems);
    if (total_elems == 0) return;

    if (accessor.component_type == .float) {
        self.getDataFromBufferViewInto(f32, dst, accessor, binary);
        return;
    }

    const total_offset = accessor.byte_offset + buffer_view.byte_offset;
    const comp_size = accessor.component_type.byteSize();
    const elem_bytes = datum_count * comp_size;
    const byte_stride = buffer_view.byte_stride orelse elem_bytes;
    const src_bytes = binary[total_offset..];
    const norm = accessor.normalized;

    if (byte_stride == elem_bytes and comptime builtin.cpu.arch.endian() == .little) {
        if (norm) {
            switch (accessor.component_type) {
                .unsigned_byte => decodeTightIntToF32(u8, 16, true, 1.0 / 255.0, false, dst, src_bytes),
                .byte => decodeTightIntToF32(i8, 16, true, 1.0 / 127.0, true, dst, src_bytes),
                .unsigned_short => decodeTightIntToF32(u16, 8, true, 1.0 / 65535.0, false, dst, src_bytes),
                .short => decodeTightIntToF32(i16, 8, true, 1.0 / 32767.0, true, dst, src_bytes),
                .unsigned_integer => decodeTightIntToF32(u32, 8, false, 1.0, false, dst, src_bytes),
                .float => unreachable,
            }
        } else {
            switch (accessor.component_type) {
                .unsigned_byte => decodeTightIntToF32(u8, 16, false, 1.0, false, dst, src_bytes),
                .byte => decodeTightIntToF32(i8, 16, false, 1.0, false, dst, src_bytes),
                .unsigned_short => decodeTightIntToF32(u16, 8, false, 1.0, false, dst, src_bytes),
                .short => decodeTightIntToF32(i16, 8, false, 1.0, false, dst, src_bytes),
                .unsigned_integer => decodeTightIntToF32(u32, 8, false, 1.0, false, dst, src_bytes),
                .float => unreachable,
            }
        }
        return;
    }

    // Strided (or big-endian) fallback.
    var src_ptr = src_bytes.ptr;
    var out_idx: usize = 0;
    for (0..accessor.count) |_| {
        var c: usize = 0;
        while (c < datum_count) : (c += 1) {
            const p = src_ptr + c * comp_size;
            dst[out_idx] = switch (accessor.component_type) {
                .unsigned_byte => blk: {
                    const v: f32 = @floatFromInt(p[0]);
                    break :blk if (norm) v * (1.0 / 255.0) else v;
                },
                .byte => blk: {
                    const raw: i8 = @bitCast(p[0]);
                    const v: f32 = @floatFromInt(raw);
                    break :blk if (norm) @max(v * (1.0 / 127.0), -1.0) else v;
                },
                .unsigned_short => blk: {
                    const raw = mem.readInt(u16, p[0..2], .little);
                    const v: f32 = @floatFromInt(raw);
                    break :blk if (norm) v * (1.0 / 65535.0) else v;
                },
                .short => blk: {
                    const raw = mem.readInt(i16, p[0..2], .little);
                    const v: f32 = @floatFromInt(raw);
                    break :blk if (norm) @max(v * (1.0 / 32767.0), -1.0) else v;
                },
                .unsigned_integer => @floatFromInt(mem.readInt(u32, p[0..4], .little)),
                .float => unreachable,
            };
            out_idx += 1;
        }
        src_ptr += byte_stride;
    }
}

fn decodeTightIntToF32(
    comptime SrcT: type,
    comptime VLen: usize,
    comptime normalized: bool,
    comptime scale: f32,
    comptime clamp_signed: bool,
    dst: []f32,
    src_bytes: []const u8,
) void {
    const VecSrc = @Vector(VLen, SrcT);
    const VecF32 = @Vector(VLen, f32);
    const scale_vec: VecF32 = @splat(scale);
    const neg_one: VecF32 = @splat(-1.0);
    const chunk_bytes = VLen * @sizeOf(SrcT);

    var i: usize = 0;
    const total = dst.len;

    // 2x unrolled SIMD loop (branchless at runtime since `normalized` is comptime).
    while (i + 2 * VLen <= total) : (i += 2 * VLen) {
        var c0: [VLen]SrcT = undefined;
        var c1: [VLen]SrcT = undefined;
        @memcpy(mem.sliceAsBytes(&c0), src_bytes[i * @sizeOf(SrcT) ..][0..chunk_bytes]);
        @memcpy(mem.sliceAsBytes(&c1), src_bytes[(i + VLen) * @sizeOf(SrcT) ..][0..chunk_bytes]);
        var f0: VecF32 = @floatFromInt(@as(VecSrc, c0));
        var f1: VecF32 = @floatFromInt(@as(VecSrc, c1));
        if (normalized) {
            f0 *= scale_vec;
            f1 *= scale_vec;
            if (clamp_signed) {
                f0 = @max(f0, neg_one);
                f1 = @max(f1, neg_one);
            }
        }
        dst[i..][0..VLen].* = f0;
        dst[i + VLen ..][0..VLen].* = f1;
    }

    while (i + VLen <= total) : (i += VLen) {
        var chunk: [VLen]SrcT = undefined;
        @memcpy(mem.sliceAsBytes(&chunk), src_bytes[i * @sizeOf(SrcT) ..][0..chunk_bytes]);
        var v_f32: VecF32 = @floatFromInt(@as(VecSrc, chunk));
        if (normalized) {
            v_f32 *= scale_vec;
            if (clamp_signed) v_f32 = @max(v_f32, neg_one);
        }
        dst[i..][0..VLen].* = v_f32;
    }

    while (i < total) : (i += 1) {
        var raw: SrcT = undefined;
        @memcpy(mem.asBytes(&raw), src_bytes[i * @sizeOf(SrcT) ..][0..@sizeOf(SrcT)]);
        var v: f32 = @floatFromInt(raw);
        if (normalized) {
            v *= scale;
            if (clamp_signed) v = @max(v, -1.0);
        }
        dst[i] = v;
    }
}

/// SIMD-accelerated decoding of index accessors (`u8`, `u16`, or `u32`) into `[]u32`.
pub fn readIndicesU32(
    self: *const Gltf,
    allocator: Allocator,
    accessor: Accessor,
    binary: []const u8,
) Allocator.Error![]u32 {
    const out = try allocator.alloc(u32, accessor.count);
    self.readIndicesU32Into(out, accessor, binary);
    return out;
}

/// SIMD-accelerated index widening into a caller-provided `[]u32` buffer.
pub fn readIndicesU32Into(
    self: *const Gltf,
    dst: []u32,
    accessor: Accessor,
    binary: []const u8,
) void {
    assert(accessor.type == .scalar);
    assert(dst.len == accessor.count);
    if (dst.len == 0) return;

    if (accessor.component_type == .unsigned_integer) {
        self.getDataFromBufferViewInto(u32, dst, accessor, binary);
        return;
    }

    const bv_index = accessor.buffer_view orelse {
        panic("Accessors without buffer_view are not supported yet.", .{});
    };
    const buffer_view = self.data.buffer_views[bv_index];
    const total_offset = accessor.byte_offset + buffer_view.byte_offset;
    const comp_size = accessor.component_type.byteSize();
    const byte_stride = buffer_view.byte_stride orelse comp_size;
    const src_bytes = binary[total_offset..];

    if (byte_stride == comp_size and comptime builtin.cpu.arch.endian() == .little) {
        switch (accessor.component_type) {
            .unsigned_byte => widenTightIndices(u8, 16, dst, src_bytes),
            .unsigned_short => widenTightIndices(u16, 8, dst, src_bytes),
            else => panic("Unsupported index component type '{}'.", .{accessor.component_type}),
        }
        return;
    }

    var src_ptr = src_bytes.ptr;
    for (dst) |*out_val| {
        out_val.* = switch (accessor.component_type) {
            .unsigned_byte => src_ptr[0],
            .unsigned_short => mem.readInt(u16, src_ptr[0..2], .little),
            else => panic("Unsupported index component type '{}'.", .{accessor.component_type}),
        };
        src_ptr += byte_stride;
    }
}

fn widenTightIndices(comptime SrcT: type, comptime VLen: usize, dst: []u32, src_bytes: []const u8) void {
    const VecSrc = @Vector(VLen, SrcT);
    const VecU32 = @Vector(VLen, u32);
    const chunk_bytes = VLen * @sizeOf(SrcT);

    var i: usize = 0;
    const total = dst.len;
    while (i + 2 * VLen <= total) : (i += 2 * VLen) {
        var c0: [VLen]SrcT = undefined;
        var c1: [VLen]SrcT = undefined;
        @memcpy(mem.sliceAsBytes(&c0), src_bytes[i * @sizeOf(SrcT) ..][0..chunk_bytes]);
        @memcpy(mem.sliceAsBytes(&c1), src_bytes[(i + VLen) * @sizeOf(SrcT) ..][0..chunk_bytes]);
        dst[i..][0..VLen].* = @as(VecU32, @as(VecSrc, c0));
        dst[i + VLen ..][0..VLen].* = @as(VecU32, @as(VecSrc, c1));
    }
    while (i + VLen <= total) : (i += VLen) {
        var chunk: [VLen]SrcT = undefined;
        @memcpy(mem.sliceAsBytes(&chunk), src_bytes[i * @sizeOf(SrcT) ..][0..chunk_bytes]);
        dst[i..][0..VLen].* = @as(VecU32, @as(VecSrc, chunk));
    }
    while (i < total) : (i += 1) {
        var raw: SrcT = undefined;
        @memcpy(mem.asBytes(&raw), src_bytes[i * @sizeOf(SrcT) ..][0..@sizeOf(SrcT)]);
        dst[i] = raw;
    }
}

pub fn deinit(self: *Gltf) void {
    self.arena.deinit();
    self.arena.child_allocator.destroy(self.arena);
}

pub fn getLocalTransform(node: Node) Mat4 {
    return blk: {
        if (node.matrix) |mat4x4| {
            break :blk .{
                mat4x4[0..4].*,
                mat4x4[4..8].*,
                mat4x4[8..12].*,
                mat4x4[12..16].*,
            };
        }

        break :blk helpers.recompose(
            node.translation,
            node.rotation,
            node.scale,
        );
    };
}

pub fn getGlobalTransform(data: *const Data, node: Node) Mat4 {
    var parent_index = node.parent;
    var node_transform: Mat4 = getLocalTransform(node);

    while (parent_index != null) {
        const parent = data.nodes[parent_index.?];
        const parent_transform = getLocalTransform(parent);

        node_transform = helpers.mul(parent_transform, node_transform);
        parent_index = parent.parent;
    }

    return node_transform;
}

fn isGlb(glb_buffer: []align(4) const u8) bool {
    const GLB_MAGIC_NUMBER: u32 = 0x46546C67; // 'gltf' in ASCII.
    const fields = @as([*]const u32, @ptrCast(glb_buffer));

    return fields[0] == GLB_MAGIC_NUMBER;
}

fn parseGlb(self: *Gltf, glb_buffer: []align(4) const u8, tape_parser: ?TapeParser) !void {
    const GLB_CHUNK_TYPE_JSON: u32 = 0x4E4F534A; // 'JSON' in ASCII.
    const GLB_CHUNK_TYPE_BIN: u32 = 0x004E4942; // 'BIN' in ASCII.

    // Keep track of the moving index in the glb buffer.
    var index: usize = 0;

    // 'cause most of the interesting fields are u32s in the buffer, it's
    // easier to read them with a pointer cast.
    const fields = @as([*]const u32, @ptrCast(glb_buffer));

    // The 12-byte header consists of three 4-byte entries:
    //  u32 magic
    //  u32 version
    //  u32 length
    const total_length = blk: {
        const header = fields[0..3];

        const version = header[1];
        const length = header[2];

        if (!isGlb(glb_buffer)) {
            panic("First 32 bits are not equal to magic number.", .{});
        }

        if (version != 2) {
            panic("Only glTF spec v2 is supported.", .{});
        }

        index = header.len * @sizeOf(u32);
        break :blk length;
    };

    // Each chunk has the following structure:
    //  u32 chunkLength
    //  u32 chunkType
    //  ubyte[] chunkData
    const json_buffer = blk: {
        const json_chunk = fields[3..6];

        if (json_chunk[1] != GLB_CHUNK_TYPE_JSON) {
            panic("First GLB chunk must be JSON data.", .{});
        }

        const json_bytes: u32 = fields[3];
        const start = index + 2 * @sizeOf(u32);
        const end = start + json_bytes;

        const json_buffer = glb_buffer[start..end];

        index = end;
        break :blk json_buffer;
    };

    const binary_buffer: ?[]align(4) const u8 = if (index < total_length) blk: {
        const fields_index = index / @sizeOf(u32);

        const binary_bytes = fields[fields_index];
        const start = index + 2 * @sizeOf(u32);
        const end = start + binary_bytes;

        assert(end == total_length);

        std.debug.assert(start % 4 == 0);
        std.debug.assert(end % 4 == 0);
        const binary: []align(4) const u8 = @alignCast(glb_buffer[start..end]);

        if (fields[fields_index + 1] != GLB_CHUNK_TYPE_BIN) {
            panic("Second GLB chunk must be binary data.", .{});
        }

        index = end;
        break :blk binary;
    } else null;

    try self.parseGltfJson(json_buffer, tape_parser);
    self.glb_binary = binary_buffer;

    if (binary_buffer) |bin| {
        const buffer_views = self.data.buffer_views;

        for (self.data.images) |*image| {
            if (image.buffer_view) |buffer_view_index| {
                const buffer_view = buffer_views[buffer_view_index];
                const start = buffer_view.byte_offset;
                const end = start + buffer_view.byte_length;
                image.data = bin[start..end];
            }
        }
    }
}

fn parseGltfJson(self: *Gltf, gltf_json: []const u8, tape_parser: ?TapeParser) !void {
    const alloc = self.arena.allocator();
    try tape_parser_mod.parseGltfJson(&self.data, alloc, gltf_json, tape_parser);

    // For each node, fill parent indexes.
    for (self.data.scenes) |scene| {
        if (scene.nodes) |nodes| {
            for (nodes) |node_index| {
                const node = &self.data.nodes[node_index];
                fillParents(&self.data, node, node_index);
            }
        }
    }
}

fn fillParents(data: *Data, node: *Node, parent_index: Index) void {
    for (node.children) |child_index| {
        var child_node = &data.nodes[child_index];
        child_node.parent = parent_index;
        fillParents(data, child_node, child_index);
    }
}

test "gltf.parseGlb" {
    const allocator = std.testing.allocator;
    const expectEqualSlices = std.testing.expectEqualSlices;

    // This is the '.glb' file.
    const glb_buf = try std.Io.Dir.cwd().readFileAllocOptions(std.testing.io, "test-samples/box_binary/Box.glb", allocator, .limited(512_000), .@"4", null);
    defer allocator.free(glb_buf);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    try expectEqualSlices(u8, gltf.data.asset.version, "Undefined");

    try gltf.parseGlb(glb_buf, null);

    const mesh = gltf.data.meshes[0];
    for (mesh.primitives) |primitive| {
        for (primitive.attributes) |attribute| {
            switch (attribute) {
                .position => |accessor_index| {
                    const accessor = gltf.data.accessors[accessor_index];
                    const tmp = try gltf.getDataFromBufferView(f32, allocator, accessor, gltf.glb_binary.?);
                    defer allocator.free(tmp);

                    try expectEqualSlices(f32, tmp, &[72]f32{
                        // zig fmt: off
                        -0.50, -0.50, 0.50, 0.50, -0.50, 0.50, -0.50, 0.50, 0.50,
                        0.50, 0.50, 0.50, 0.50, -0.50, 0.50, -0.50, -0.50, 0.50,
                        0.50, -0.50, -0.50, -0.50, -0.50, -0.50, 0.50, 0.50, 0.50,
                        0.50, -0.50, 0.50, 0.50, 0.50, -0.50, 0.50, -0.50, -0.50,
                        -0.50, 0.50, 0.50, 0.50, 0.50, 0.50, -0.50, 0.50, -0.50,
                        0.50, 0.50, -0.50, -0.50, -0.50, 0.50, -0.50, 0.50, 0.50,
                        -0.50, -0.50, -0.50, -0.50, 0.50, -0.50, -0.50, -0.50, -0.50,
                        -0.50, 0.50, -0.50, 0.50, -0.50, -0.50, 0.50, 0.50, -0.50,
                    });
                },
                else => {},
            }
        }
    }
}

test "gltf.parseGlbTextured" {
    const allocator = std.testing.allocator;
    const expectEqualSlices = std.testing.expectEqualSlices;

    // This is the '.glb' file.
    const glb_buf = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/box_binary_textured/BoxTextured.glb",
        allocator,
        .limited(512_000),
        .@"4",
        null,
    );
    defer allocator.free(glb_buf);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    try gltf.parseGlb(glb_buf, null);

    const test_to_check = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        "test-samples/box_binary_textured/test.png",
        allocator,
        .limited(512_000),
    );
    defer allocator.free(test_to_check);

    const data = gltf.data.images[0].data.?;
    try expectEqualSlices(u8, test_to_check, data);
}

test "gltf.parse" {
    const allocator = std.testing.allocator;
    const expectEqualSlices = std.testing.expectEqualSlices;
    const expectEqual = std.testing.expectEqual;

    // This is the '.gltf' file, a json specifying what information is in the
    // model and how to retrieve it inside binary file(s).
    const buf = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/rigged_simple/RiggedSimple.gltf",
        allocator,
        .limited(512_000),
        .@"4",
        null,
    );
    defer allocator.free(buf);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    try expectEqualSlices(u8, gltf.data.asset.version, "Undefined");

    try gltf.parse(buf);

    try expectEqualSlices(u8, gltf.data.asset.version, "2.0");
    try expectEqualSlices(u8, gltf.data.asset.generator.?, "COLLADA2GLTF");

    try expectEqual(gltf.data.scene, 0);

    // Nodes.
    const nodes = gltf.data.nodes;
    try expectEqualSlices(u8, nodes[0].name orelse "", "Z_UP");
    try expectEqualSlices(usize, nodes[0].children, &[_]usize{1});
    try expectEqualSlices(u8, nodes[2].name orelse "", "Cylinder");
    try expectEqual(nodes[2].skin, 0);

    try expectEqual(gltf.data.buffers.len > 0, true);

    // Skin
    const skin = gltf.data.skins[0];
    try expectEqualSlices(u8, skin.name.?, "Armature");
}

test "gltf.parse (cameras)" {
    const allocator = std.testing.allocator;
    const expectEqual = std.testing.expectEqual;

    const buf = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/cameras/Cameras.gltf",
        allocator,
        .limited(512_000),
        .@"4",
        null,
    );
    defer allocator.free(buf);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    try gltf.parse(buf);

    try expectEqual(gltf.data.nodes[1].camera, 0);
    try expectEqual(gltf.data.nodes[2].camera, 1);

    const camera_0 = gltf.data.cameras[0];
    try expectEqual(camera_0.type.perspective, Camera.Perspective{
        .aspect_ratio = 1.0,
        .yfov = 0.7,
        .zfar = 100,
        .znear = 0.01,
    });

    const camera_1 = gltf.data.cameras[1];
    try expectEqual(camera_1.type.orthographic, Camera.Orthographic{
        .xmag = 1.0,
        .ymag = 1.0,
        .zfar = 100,
        .znear = 0.01,
    });
}

test "gltf.getDataFromBufferView" {
    const allocator = std.testing.allocator;
    const expectEqualSlices = std.testing.expectEqualSlices;

    const buf = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/box/Box.gltf",
        allocator,
        .limited(512_000),
        .@"4",
        null,
    );
    defer allocator.free(buf);

    // This is the '.bin' file containing all the gltf underneath data.
    const binary = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/box/Box0.bin",
        allocator,
        .limited(5_000_000),
        // From gltf spec, data from BufferView should be 4 bytes aligned.
        .@"4",
        null,
    );
    defer allocator.free(binary);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    try gltf.parse(buf);

    const mesh = gltf.data.meshes[0];
    for (mesh.primitives) |primitive| {
        for (primitive.attributes) |attribute| {
            switch (attribute) {
                .position => |accessor_index| {
                    const accessor = gltf.data.accessors[accessor_index];
                    const tmp = try gltf.getDataFromBufferView(f32, allocator, accessor, binary);
                    defer allocator.free(tmp);

                    try expectEqualSlices(f32, tmp, &[72]f32{
                        // zig fmt: off
                        -0.50, -0.50, 0.50, 0.50, -0.50, 0.50, -0.50, 0.50, 0.50,
                        0.50, 0.50, 0.50, 0.50, -0.50, 0.50, -0.50, -0.50, 0.50,
                        0.50, -0.50, -0.50, -0.50, -0.50, -0.50, 0.50, 0.50, 0.50,
                        0.50, -0.50, 0.50, 0.50, 0.50, -0.50, 0.50, -0.50, -0.50,
                        -0.50, 0.50, 0.50, 0.50, 0.50, 0.50, -0.50, 0.50, -0.50,
                        0.50, 0.50, -0.50, -0.50, -0.50, 0.50, -0.50, 0.50, 0.50,
                        -0.50, -0.50, -0.50, -0.50, 0.50, -0.50, -0.50, -0.50, -0.50,
                        -0.50, 0.50, -0.50, 0.50, -0.50, -0.50, 0.50, 0.50, -0.50,
                    });
                },
                else => {},
            }
        }
    }
}

test "gltf.parse (lights)" {
    const allocator = std.testing.allocator;
    const expect = std.testing.expect;
    const expectEqual = std.testing.expectEqual;

    const buf = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/khr_lights_punctual/Lights.gltf",
        allocator,
        .limited(512_000),
        .@"4",
        null,
    );
    defer allocator.free(buf);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    try gltf.parse(buf);

    try expectEqual(@as(usize, 3), gltf.data.lights.len);

    try expect(gltf.data.lights[0].name != null);
    try expect(std.mem.eql(u8, "Light", gltf.data.lights[0].name.?));
    try expectEqual([3]f32 { 1, 1, 1 }, gltf.data.lights[0].color);
    try expectEqual(@as(f32, 1000), gltf.data.lights[0].intensity);
    try expectEqual(LightType.point, gltf.data.lights[0].type);

    try expect(gltf.data.lights[1].name != null);
    try expect(std.mem.eql(u8, "Light.001", gltf.data.lights[1].name.?));
    try expectEqual([3]f32 { 1, 1, 1 }, gltf.data.lights[1].color);
    try expectEqual(@as(f32, 1000), gltf.data.lights[1].intensity);
    try expectEqual(LightType.spot, gltf.data.lights[1].type);

    try expect(gltf.data.lights[1].spot != null);
    try expectEqual(@as(f32, 0), gltf.data.lights[1].spot.?.inner_cone_angle);
    try expectEqual(@as(f32, 1), gltf.data.lights[1].spot.?.outer_cone_angle);

    try expect(gltf.data.lights[2].name != null);
    try expect(std.mem.eql(u8, "Light.002", gltf.data.lights[2].name.?));
    try expectEqual([3]f32 { 1, 1, 1 }, gltf.data.lights[2].color);
    try expectEqual(@as(f32, 1000), gltf.data.lights[2].intensity);
    try expectEqual(LightType.directional, gltf.data.lights[2].type);

    try expect(gltf.data.nodes[0].light != null);
    try expectEqual(@as(?Index, 0), gltf.data.nodes[0].light);
}

test "gltf.getSliceFromBufferView (zero-copy) and strided getDataFromBufferView" {
    const allocator = std.testing.allocator;
    const expect = std.testing.expect;
    const expectEqual = std.testing.expectEqual;
    const expectEqualSlices = std.testing.expectEqualSlices;

    const glb_buf = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/box_binary/Box.glb",
        allocator,
        .limited(512_000),
        .@"4",
        null,
    );
    defer allocator.free(glb_buf);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();
    try gltf.parse(glb_buf);

    const pos_index: Index = for (gltf.data.meshes[0].primitives[0].attributes) |attr| {
        if (attr == .position) break attr.position;
    } else unreachable;
    const accessor = gltf.data.accessors[pos_index];
    const zero_copy = gltf.getSliceFromBufferView(f32, accessor, gltf.glb_binary.?).?;
    const copied = try gltf.getDataFromBufferView(f32, allocator, accessor, gltf.glb_binary.?);
    defer allocator.free(copied);
    try expectEqualSlices(f32, zero_copy, copied);

    // Verify interleaved / strided buffer view returns null for zero-copy and decodes accurately via getDataFromBufferView + TypedAccessorIterator.
    const Vertex = extern struct { pos: [3]f32, pad: u32, uv: [2]f32 };
    const verts = [_]Vertex{
        .{ .pos = .{ 1, 2, 3 }, .pad = 0xDEADBEEF, .uv = .{ 0.25, 0.75 } },
        .{ .pos = .{ 4, 5, 6 }, .pad = 0xCAFEBABE, .uv = .{ 0.5, 1.0 } },
        .{ .pos = .{ 7, 8, 9 }, .pad = 0x12345678, .uv = .{ 0.0, 0.5 } },
    };
    const bin_bytes = mem.sliceAsBytes(&verts);

    var custom = Gltf.init(allocator);
    defer custom.deinit();
    var bvs = [_]BufferView{.{
        .buffer = 0,
        .byte_length = bin_bytes.len,
        .byte_offset = 0,
        .byte_stride = @sizeOf(Vertex),
    }};
    custom.data.buffer_views = &bvs;

    const pos_acc = Accessor{
        .buffer_view = 0,
        .byte_offset = 0,
        .component_type = .float,
        .type = .vec3,
        .count = verts.len,
    };
    const uv_acc = Accessor{
        .buffer_view = 0,
        .byte_offset = 16,
        .component_type = .float,
        .type = .vec2,
        .count = verts.len,
    };

    try expect(custom.getSliceFromBufferView(f32, pos_acc, bin_bytes) == null);

    const pos_out = try custom.getDataFromBufferView(f32, allocator, pos_acc, bin_bytes);
    defer allocator.free(pos_out);
    try expectEqualSlices(f32, &[_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 }, pos_out);

    var uv_it = uv_acc.typedIterator([2]f32, &custom, bin_bytes);
    try expectEqual([2]f32{ 0.25, 0.75 }, uv_it.peek().?);
    try expectEqual([2]f32{ 0.25, 0.75 }, uv_it.next().?);
    try expectEqual([2]f32{ 0.5, 1.0 }, uv_it.next().?);
    try expectEqual([2]f32{ 0.0, 0.5 }, uv_it.next().?);
    try expectEqual(@as(?[2]f32, null), uv_it.next());
}

test "gltf.readNormalizedF32 and readIndicesU32 (SIMD + scalar tail)" {
    const allocator = std.testing.allocator;
    const expectApproxEqAbs = std.testing.expectApproxEqAbs;
    const expectEqualSlices = std.testing.expectEqualSlices;

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    // 19 elements (16 SIMD + 3 tail) for u8 and i8.
    var u8_data: [19]u8 = undefined;
    var i8_data: [19]i8 = undefined;
    for (0..19) |i| {
        u8_data[i] = @intCast(i * 14);
        i8_data[i] = if (i == 0) -128 else @intCast(@as(i32, @intCast(i * 14)) - 127);
    }

    var u16_data: [11]u16 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 65535 };
    var i16_data: [11]i16 = .{ -32768, -32767, 0, 16384, 32767, -100, 100, 200, -200, 500, 32767 };

    var bvs = [_]BufferView{
        .{ .buffer = 0, .byte_length = u8_data.len },
    };
    gltf.data.buffer_views = &bvs;

    const u8_acc = Accessor{ .buffer_view = 0, .component_type = .unsigned_byte, .type = .scalar, .count = u8_data.len, .normalized = true };
    const u8_f32 = try gltf.readNormalizedF32(allocator, u8_acc, &u8_data);
    defer allocator.free(u8_f32);
    for (u8_data, u8_f32) |raw, got| {
        try expectApproxEqAbs(@as(f32, @floatFromInt(raw)) / 255.0, got, 1e-6);
    }

    const i8_acc = Accessor{ .buffer_view = 0, .component_type = .byte, .type = .scalar, .count = i8_data.len, .normalized = true };
    const i8_f32 = try gltf.readNormalizedF32(allocator, i8_acc, mem.sliceAsBytes(&i8_data));
    defer allocator.free(i8_f32);
    try expectApproxEqAbs(@as(f32, -1.0), i8_f32[0], 1e-6); // -128 clamped to -1.0 per glTF 2.0 spec
    for (i8_data, i8_f32) |raw, got| {
        const expected = @max(@as(f32, @floatFromInt(raw)) / 127.0, -1.0);
        try expectApproxEqAbs(expected, got, 1e-6);
    }

    const u16_acc = Accessor{ .buffer_view = 0, .component_type = .unsigned_short, .type = .scalar, .count = u16_data.len, .normalized = true };
    const u16_f32 = try gltf.readNormalizedF32(allocator, u16_acc, mem.sliceAsBytes(&u16_data));
    defer allocator.free(u16_f32);
    try expectApproxEqAbs(@as(f32, 1.0), u16_f32[10], 1e-6);

    const i16_acc = Accessor{ .buffer_view = 0, .component_type = .short, .type = .scalar, .count = i16_data.len, .normalized = true };
    const i16_f32 = try gltf.readNormalizedF32(allocator, i16_acc, mem.sliceAsBytes(&i16_data));
    defer allocator.free(i16_f32);
    try expectApproxEqAbs(@as(f32, -1.0), i16_f32[0], 1e-6); // -32768 clamped to -1.0

    const idx_u16 = try gltf.readIndicesU32(allocator, u16_acc, mem.sliceAsBytes(&u16_data));
    defer allocator.free(idx_u16);
    try expectEqualSlices(u32, &[_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 65535 }, idx_u16);

    const idx_u8 = try gltf.readIndicesU32(allocator, u8_acc, &u8_data);
    defer allocator.free(idx_u8);
    for (u8_data, idx_u8) |raw, got| {
        try std.testing.expectEqual(@as(u32, raw), got);
    }
}

test "gltf.parseWithParser and reset reuse" {
    const allocator = std.testing.allocator;
    const buf = try std.Io.Dir.cwd().readFileAllocOptions(
        std.testing.io,
        "test-samples/rigged_simple/RiggedSimple.gltf",
        allocator,
        .limited(512_000),
        .@"4",
        null,
    );
    defer allocator.free(buf);

    const parser = try TapeParser.init(allocator, .{});
    defer parser.deinit();

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();

    for (0..3) |_| {
        gltf.reset();
        try gltf.parseWithParser(buf, parser);
        try std.testing.expectEqualSlices(u8, "2.0", gltf.data.asset.version);
        try std.testing.expectEqual(@as(usize, 1), gltf.data.skins.len);
    }
}

test "helpers.recompose and mul accuracy" {
    const t: Vec3 = .{ 3.5, -2.0, 10.25 };
    // 90 deg rotation around Z: (0, 0, sin(45), cos(45))
    const s45 = @sqrt(0.5);
    const r: Quat = .{ 0.0, 0.0, s45, s45 };
    const s: Vec3 = .{ 2.0, 3.0, 4.0 };

    const m = helpers.recompose(t, r, s);
    // Expected column 0: (0, 2, 0, 0), column 1: (-3, 0, 0, 0), column 2: (0, 0, 4, 0), column 3: (3.5, -2, 10.25, 1)
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), m[0][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), m[0][1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -3.0), m[1][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), m[1][1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), m[2][2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), m[3][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), m[3][1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10.25), m[3][2], 1e-5);

    const id_mul = helpers.mul(helpers.identity, m);
    for (0..4) |c| {
        for (0..4) |row| {
            try std.testing.expectApproxEqAbs(m[c][row], id_mul[c][row], 1e-5);
        }
    }
}

test "gltf.MappedFile zero-copy glb and external .bin mapBuffer" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();

    // 1) Zero-copy memory-mapped .glb
    var mapped_glb = try MappedFile.open(cwd, io, "test-samples/box_binary/Box.glb", .{});
    defer mapped_glb.close(io);

    var gltf_glb = Gltf.init(allocator);
    defer gltf_glb.deinit();
    try gltf_glb.parse(mapped_glb.bytes());

    const glb_pos_idx: Index = for (gltf_glb.data.meshes[0].primitives[0].attributes) |attr| {
        if (attr == .position) break attr.position;
    } else unreachable;
    const glb_pos = gltf_glb.getSliceFromBufferView(f32, gltf_glb.data.accessors[glb_pos_idx], gltf_glb.glb_binary.?).?;
    try std.testing.expectEqual(@as(usize, 72), glb_pos.len);

    // 2) Zero-copy memory-mapped .gltf + external .bin via mapBuffer
    var box_dir = try cwd.openDir(io, "test-samples/box", .{});
    defer box_dir.close(io);

    var mapped_gltf = try MappedFile.open(box_dir, io, "Box.gltf", .{});
    defer mapped_gltf.close(io);

    var gltf = Gltf.init(allocator);
    defer gltf.deinit();
    try gltf.parse(mapped_gltf.bytes());

    var mapped_bin = try gltf.mapBuffer(0, box_dir, io, .{ .populate = true });
    defer mapped_bin.close(io);

    const pos_idx: Index = for (gltf.data.meshes[0].primitives[0].attributes) |attr| {
        if (attr == .position) break attr.position;
    } else unreachable;
    const bin_pos = gltf.getSliceFromBufferView(f32, gltf.data.accessors[pos_idx], mapped_bin.bytes()).?;
    try std.testing.expectEqualSlices(f32, glb_pos, bin_pos);
}

test "gltf.decodeBase64DataUri and 4x unrolled strided copy" {
    const allocator = std.testing.allocator;

    // Base64 of bytes { 0x00, 0x00, 0x80, 0x3F } = f32(1.0) little-endian -> "AACAPw=="
    const decoded = (try Gltf.decodeBase64DataUri(allocator, "data:application/octet-stream;base64,AACAPw==")).?;
    defer allocator.free(decoded);
    const floats = mem.bytesAsSlice(f32, decoded);
    try std.testing.expectEqual(@as(f32, 1.0), floats[0]);
    try std.testing.expect((try Gltf.decodeBase64DataUri(allocator, "Box0.bin")) == null);

    // 23 interleaved vertices (exercises 4x unroll + prefetch + remainder tail)
    const Vertex = extern struct { pos: [3]f32, pad: [5]u32 }; // stride = 32 bytes
    var verts: [23]Vertex = undefined;
    for (&verts, 0..) |*v, i| {
        const f: f32 = @floatFromInt(i);
        v.* = .{ .pos = .{ f, f + 1, f + 2 }, .pad = .{ 0, 1, 2, 3, 4 } };
    }
    const bin_bytes = mem.sliceAsBytes(&verts);

    var g = Gltf.init(allocator);
    defer g.deinit();
    var bvs = [_]BufferView{.{ .buffer = 0, .byte_length = bin_bytes.len, .byte_stride = @sizeOf(Vertex) }};
    g.data.buffer_views = &bvs;
    const acc = Accessor{ .buffer_view = 0, .component_type = .float, .type = .vec3, .count = verts.len };

    const out = try g.getDataFromBufferView(f32, allocator, acc, bin_bytes);
    defer allocator.free(out);
    for (0..verts.len) |i| {
        const f: f32 = @floatFromInt(i);
        try std.testing.expectEqual(f, out[i * 3 + 0]);
        try std.testing.expectEqual(f + 1, out[i * 3 + 1]);
        try std.testing.expectEqual(f + 2, out[i * 3 + 2]);
    }
}

test "gltf refAllDecls" {
    std.testing.refAllDecls(@This());
}
