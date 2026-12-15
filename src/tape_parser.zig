const std = @import("std");
const simdjson = @import("simdjson");
const types = @import("types.zig");
const Gltf = @import("Gltf.zig");

const mem = std.mem;
const math = std.math;
const json = std.json;
const panic = std.debug.panic;
const Allocator = std.mem.Allocator;
const ArrayList = std.ArrayList;

const Index = types.Index;
const Data = Gltf.Data;
const Scene = types.Scene;
const Node = types.Node;
const Mesh = types.Mesh;
const Primitive = types.Primitive;
const Attribute = types.Attribute;
const Material = types.Material;
const MetallicRoughness = types.MetallicRoughness;
const Skin = types.Skin;
const TextureSampler = types.TextureSampler;
const Image = types.Image;
const Camera = types.Camera;
const Animation = types.Animation;
const AnimationSampler = types.AnimationSampler;
const Channel = types.Channel;
const Texture = types.Texture;
const Accessor = types.Accessor;
const AccessorType = types.AccessorType;
const BufferView = types.BufferView;
const Buffer = types.Buffer;
const Mode = types.Mode;
const ComponentType = types.ComponentType;
const Target = types.Target;
const Interpolation = types.Interpolation;
const MagFilter = types.MagFilter;
const MinFilter = types.MinFilter;
const WrapMode = types.WrapMode;
const TargetProperty = types.TargetProperty;
const LightType = types.LightType;
const Light = types.Light;

pub const ParseError = simdjson.TapeTokenSourceError || Allocator.Error || error{UnexpectedToken};

pub fn parseGltfJson(
    data: *Data,
    alloc: Allocator,
    gltf_json: []const u8,
    tape_parser: ?simdjson.TapeParser,
) ParseError!void {
    var source = if (tape_parser) |tp|
        simdjson.TapeTokenSource.initWithParser(alloc, tp, gltf_json)
    else
        simdjson.TapeTokenSource.init(alloc, gltf_json);
    defer source.deinit();

    try source.ensureParse();
    const raw_tape = source.cached_tape.?;

    var r = TapeReader{
        .tape = raw_tape.tape,
        .string_buf = raw_tape.string_buf,
        .pos = 1, // Skip leading 'r' root entry.
        .alloc = alloc,
    };

    try r.parseRoot(data);
}

const TapeReader = struct {
    tape: []const u64,
    string_buf: [*]const u8,
    pos: usize,
    alloc: Allocator,

    inline fn tag(self: *const TapeReader) u8 {
        return @truncate(self.tape[self.pos] >> 56);
    }

    inline fn stringAt(self: *const TapeReader, entry: u64) []const u8 {
        const index: usize = @intCast(entry & 0x00FF_FFFF_FFFF_FFFF);
        const len = mem.readInt(u32, self.string_buf[index..][0..4], .little);
        return self.string_buf[index + 4 ..][0..len];
    }

    /// Read string slice directly from simdjson's string_buf (valid until TapeTokenSource.deinit).
    inline fn readStringView(self: *TapeReader) ParseError![]const u8 {
        const entry = self.tape[self.pos];
        if ((entry >> 56) != '"') return error.UnexpectedToken;
        self.pos += 1;
        return self.stringAt(entry);
    }

    /// Read string and copy into the Gltf arena so it outlives the simdjson tape.
    inline fn readStringOwned(self: *TapeReader) ParseError![]const u8 {
        const s = try self.readStringView();
        return try self.alloc.dupe(u8, s);
    }

    /// Read an integer directly from simdjson's binary tape (zero string formatting/re-parsing!).
    inline fn readInt(self: *TapeReader, comptime T: type) ParseError!T {
        const entry = self.tape[self.pos];
        const t: u8 = @truncate(entry >> 56);
        const raw = self.tape[self.pos + 1];
        self.pos += 2;
        return switch (t) {
            'l' => @intCast(@as(i64, @bitCast(raw))),
            'u' => @intCast(raw),
            else => error.UnexpectedToken,
        };
    }

    /// Read an `f32` directly from simdjson's binary tape (`f64`/`i64`/`u64` -> `f32` in 2 instructions!).
    inline fn readF32(self: *TapeReader) ParseError!f32 {
        const entry = self.tape[self.pos];
        const t: u8 = @truncate(entry >> 56);
        const raw = self.tape[self.pos + 1];
        self.pos += 2;
        return switch (t) {
            'd' => @floatCast(@as(f64, @bitCast(raw))),
            'l' => @floatFromInt(@as(i64, @bitCast(raw))),
            'u' => @floatFromInt(raw),
            else => error.UnexpectedToken,
        };
    }

    inline fn readBool(self: *TapeReader) ParseError!bool {
        const t = self.tag();
        self.pos += 1;
        return switch (t) {
            't' => true,
            'f' => false,
            else => error.UnexpectedToken,
        };
    }

    /// O(1) skip of any JSON value (including nested objects/arrays) in 1 instruction!
    inline fn skipValue(self: *TapeReader) void {
        const entry = self.tape[self.pos];
        const t: u8 = @truncate(entry >> 56);
        switch (t) {
            '{', '[' => self.pos = @as(u32, @truncate(entry)),
            'l', 'u', 'd' => self.pos += 2,
            else => self.pos += 1,
        }
    }

    inline fn enterObject(self: *TapeReader) ParseError!usize {
        const entry = self.tape[self.pos];
        if ((entry >> 56) != '{') return error.UnexpectedToken;
        self.pos += 1;
        return @as(u32, @truncate(entry)) - 1; // index of matching '}'
    }

    inline fn enterArray(self: *TapeReader) ParseError!struct { end: usize, count: usize } {
        const entry = self.tape[self.pos];
        if ((entry >> 56) != '[') return error.UnexpectedToken;
        const end = @as(u32, @truncate(entry)) - 1; // index of matching ']'
        const count_hint: usize = @as(u24, @truncate(entry >> 32));
        self.pos += 1;
        return .{ .end = end, .count = count_hint };
    }

    inline fn readFixedF32Array(self: *TapeReader, comptime N: usize) ParseError![N]f32 {
        const arr = try self.enterArray();
        var out: [N]f32 = undefined;
        var i: usize = 0;
        while (self.pos < arr.end) : (i += 1) {
            if (i < N) {
                out[i] = try self.readF32();
            } else {
                self.skipValue();
            }
        }
        self.pos = arr.end + 1;
        return out;
    }

    fn readIndexArray(self: *TapeReader) ParseError![]Index {
        const arr = try self.enterArray();
        if (arr.count < 0xFF_FFFF) {
            const out = try self.alloc.alloc(Index, arr.count);
            var i: usize = 0;
            while (self.pos < arr.end) : (i += 1) {
                out[i] = try self.readInt(Index);
            }
            self.pos = arr.end + 1;
            return out[0..i];
        }
        var list: ArrayList(Index) = .empty;
        while (self.pos < arr.end) {
            try list.append(self.alloc, try self.readInt(Index));
        }
        self.pos = arr.end + 1;
        return try list.toOwnedSlice(self.alloc);
    }

    /// Decode `extras` into `json.ObjectMap` only when `extras` is actually present in the JSON.
    fn readExtras(self: *TapeReader) ParseError!?json.ObjectMap {
        if (self.tag() != '{') {
            self.skipValue();
            return null;
        }
        return try self.readJsonObject();
    }

    fn readJsonValue(self: *TapeReader) ParseError!json.Value {
        const entry = self.tape[self.pos];
        const t: u8 = @truncate(entry >> 56);
        return switch (t) {
            'n' => {
                self.pos += 1;
                return .null;
            },
            't' => {
                self.pos += 1;
                return .{ .bool = true };
            },
            'f' => {
                self.pos += 1;
                return .{ .bool = false };
            },
            'l' => {
                const raw = self.tape[self.pos + 1];
                self.pos += 2;
                return .{ .integer = @bitCast(raw) };
            },
            'u' => {
                const raw = self.tape[self.pos + 1];
                self.pos += 2;
                return .{ .integer = @intCast(raw) };
            },
            'd' => {
                const raw = self.tape[self.pos + 1];
                self.pos += 2;
                return .{ .float = @bitCast(raw) };
            },
            '"' => .{ .string = try self.readStringOwned() },
            '{' => .{ .object = try self.readJsonObject() },
            '[' => .{ .array = try self.readJsonArray() },
            else => {
                self.skipValue();
                return .null;
            },
        };
    }

    fn readJsonObject(self: *TapeReader) ParseError!json.ObjectMap {
        const end = try self.enterObject();
        var map: json.ObjectMap = .empty;
        while (self.pos < end) {
            const k = try self.readStringOwned();
            const v = try self.readJsonValue();
            try map.put(self.alloc, k, v);
        }
        self.pos = end + 1;
        return map;
    }

    fn readJsonArray(self: *TapeReader) ParseError!json.Array {
        const arr = try self.enterArray();
        var list = json.Array.init(self.alloc);
        if (arr.count < 0xFF_FFFF) {
            try list.ensureTotalCapacity(arr.count);
        }
        while (self.pos < arr.end) {
            try list.append(try self.readJsonValue());
        }
        self.pos = arr.end + 1;
        return list;
    }

    fn parseRoot(self: *TapeReader, data: *Data) ParseError!void {
        const end = try self.enterObject();
        while (self.pos < end) {
            const key = try self.readStringView();
            switch (key.len) {
                5 => if (mem.eql(u8, key, "asset")) {
                    try self.parseAsset(&data.asset);
                } else if (mem.eql(u8, key, "nodes")) {
                    data.nodes = try self.parseNodes();
                } else if (mem.eql(u8, key, "scene")) {
                    data.scene = try self.readInt(Index);
                } else if (mem.eql(u8, key, "skins")) {
                    data.skins = try self.parseSkins();
                } else self.skipValue(),
                6 => if (mem.eql(u8, key, "meshes")) {
                    data.meshes = try self.parseMeshes();
                } else if (mem.eql(u8, key, "scenes")) {
                    data.scenes = try self.parseScenes();
                } else if (mem.eql(u8, key, "images")) {
                    data.images = try self.parseImages();
                } else self.skipValue(),
                7 => if (mem.eql(u8, key, "buffers")) {
                    data.buffers = try self.parseBuffers();
                } else if (mem.eql(u8, key, "cameras")) {
                    data.cameras = try self.parseCameras();
                } else self.skipValue(),
                8 => if (mem.eql(u8, key, "textures")) {
                    data.textures = try self.parseTextures();
                } else if (mem.eql(u8, key, "samplers")) {
                    data.samplers = try self.parseSamplers();
                } else self.skipValue(),
                9 => if (mem.eql(u8, key, "accessors")) {
                    data.accessors = try self.parseAccessors();
                } else if (mem.eql(u8, key, "materials")) {
                    data.materials = try self.parseMaterials();
                } else self.skipValue(),
                10 => if (mem.eql(u8, key, "animations")) {
                    data.animations = try self.parseAnimations();
                } else if (mem.eql(u8, key, "extensions")) {
                    try self.parseRootExtensions(data);
                } else self.skipValue(),
                11 => if (mem.eql(u8, key, "bufferViews")) {
                    data.buffer_views = try self.parseBufferViews();
                } else self.skipValue(),
                else => self.skipValue(),
            }
        }
        self.pos = end + 1;
    }

    fn parseAsset(self: *TapeReader, asset: *types.Asset) ParseError!void {
        const end = try self.enterObject();
        var has_version = false;
        while (self.pos < end) {
            const key = try self.readStringView();
            if (mem.eql(u8, key, "version")) {
                asset.version = try self.readStringOwned();
                has_version = true;
            } else if (mem.eql(u8, key, "generator")) {
                asset.generator = try self.readStringOwned();
            } else if (mem.eql(u8, key, "copyright")) {
                asset.copyright = try self.readStringOwned();
            } else if (mem.eql(u8, key, "extras")) {
                asset.extras = try self.readExtras();
            } else self.skipValue();
        }
        self.pos = end + 1;
        if (!has_version) panic("Asset's version is missing.", .{});
    }

    fn parseNodes(self: *TapeReader) ParseError![]Node {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Node, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var node = Node{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                switch (key.len) {
                    4 => if (mem.eql(u8, key, "name")) {
                        node.name = try self.readStringOwned();
                    } else if (mem.eql(u8, key, "mesh")) {
                        node.mesh = try self.readInt(Index);
                    } else if (mem.eql(u8, key, "skin")) {
                        node.skin = try self.readInt(Index);
                    } else self.skipValue(),
                    5 => if (mem.eql(u8, key, "scale")) {
                        node.scale = try self.readFixedF32Array(3);
                    } else self.skipValue(),
                    6 => if (mem.eql(u8, key, "camera")) {
                        node.camera = try self.readInt(Index);
                    } else if (mem.eql(u8, key, "matrix")) {
                        node.matrix = try self.readFixedF32Array(16);
                    } else if (mem.eql(u8, key, "extras")) {
                        node.extras = try self.readExtras();
                    } else self.skipValue(),
                    8 => if (mem.eql(u8, key, "children")) {
                        node.children = try self.readIndexArray();
                    } else if (mem.eql(u8, key, "rotation")) {
                        node.rotation = try self.readFixedF32Array(4);
                    } else self.skipValue(),
                    10 => if (mem.eql(u8, key, "extensions")) {
                        const ext_end = try self.enterObject();
                        while (self.pos < ext_end) {
                            const ext_k = try self.readStringView();
                            if (mem.eql(u8, ext_k, "KHR_lights_punctual")) {
                                const lp_end = try self.enterObject();
                                while (self.pos < lp_end) {
                                    const lp_k = try self.readStringView();
                                    if (mem.eql(u8, lp_k, "light")) {
                                        node.light = try self.readInt(Index);
                                    } else self.skipValue();
                                }
                                self.pos = lp_end + 1;
                            } else self.skipValue();
                        }
                        self.pos = ext_end + 1;
                    } else self.skipValue(),
                    11 => if (mem.eql(u8, key, "translation")) {
                        node.translation = try self.readFixedF32Array(3);
                    } else self.skipValue(),
                    else => self.skipValue(),
                }
            }
            self.pos = obj_end + 1;
            out[idx] = node;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseCameras(self: *TapeReader) ParseError![]Camera {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Camera, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var camera = Camera{ .type = undefined };
            var cam_type: ?[]const u8 = null;
            var persp: ?Camera.Perspective = null;
            var ortho: ?Camera.Orthographic = null;

            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "name")) {
                    camera.name = try self.readStringOwned();
                } else if (mem.eql(u8, key, "type")) {
                    cam_type = try self.readStringView();
                } else if (mem.eql(u8, key, "perspective")) {
                    var p = Camera.Perspective{ .aspect_ratio = null, .yfov = undefined, .zfar = null, .znear = undefined };
                    const p_end = try self.enterObject();
                    while (self.pos < p_end) {
                        const pk = try self.readStringView();
                        if (mem.eql(u8, pk, "aspectRatio")) {
                            p.aspect_ratio = try self.readF32();
                        } else if (mem.eql(u8, pk, "yfov")) {
                            p.yfov = try self.readF32();
                        } else if (mem.eql(u8, pk, "zfar")) {
                            p.zfar = try self.readF32();
                        } else if (mem.eql(u8, pk, "znear")) {
                            p.znear = try self.readF32();
                        } else self.skipValue();
                    }
                    self.pos = p_end + 1;
                    persp = p;
                } else if (mem.eql(u8, key, "orthographic")) {
                    var o = Camera.Orthographic{ .xmag = undefined, .ymag = undefined, .zfar = undefined, .znear = undefined };
                    const o_end = try self.enterObject();
                    while (self.pos < o_end) {
                        const ok = try self.readStringView();
                        if (mem.eql(u8, ok, "xmag")) {
                            o.xmag = try self.readF32();
                        } else if (mem.eql(u8, ok, "ymag")) {
                            o.ymag = try self.readF32();
                        } else if (mem.eql(u8, ok, "zfar")) {
                            o.zfar = try self.readF32();
                        } else if (mem.eql(u8, ok, "znear")) {
                            o.znear = try self.readF32();
                        } else self.skipValue();
                    }
                    self.pos = o_end + 1;
                    ortho = o;
                } else if (mem.eql(u8, key, "extras")) {
                    camera.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;

            if (cam_type) |ct| {
                if (mem.eql(u8, ct, "perspective")) {
                    camera.type = .{ .perspective = persp orelse panic("Camera's perspective value is missing.", .{}) };
                } else if (mem.eql(u8, ct, "orthographic")) {
                    camera.type = .{ .orthographic = ortho orelse panic("Camera's orthographic value is missing.", .{}) };
                } else {
                    panic("Camera's type must be perspective or orthographic.", .{});
                }
            }
            out[idx] = camera;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseSkins(self: *TapeReader) ParseError![]Skin {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Skin, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var skin = Skin{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "name")) {
                    skin.name = try self.readStringOwned();
                } else if (mem.eql(u8, key, "joints")) {
                    skin.joints = try self.readIndexArray();
                } else if (mem.eql(u8, key, "skeleton")) {
                    skin.skeleton = try self.readInt(Index);
                } else if (mem.eql(u8, key, "inverseBindMatrices")) {
                    skin.inverse_bind_matrices = try self.readInt(Index);
                } else if (mem.eql(u8, key, "extras")) {
                    skin.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = skin;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseMeshes(self: *TapeReader) ParseError![]Mesh {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Mesh, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var mesh = Mesh{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "name")) {
                    mesh.name = try self.readStringOwned();
                } else if (mem.eql(u8, key, "primitives")) {
                    mesh.primitives = try self.parsePrimitives();
                } else if (mem.eql(u8, key, "extras")) {
                    mesh.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = mesh;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parsePrimitives(self: *TapeReader) ParseError![]Primitive {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Primitive, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var prim = Primitive{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                switch (key.len) {
                    4 => if (mem.eql(u8, key, "mode")) {
                        prim.mode = @enumFromInt(try self.readInt(u32));
                    } else self.skipValue(),
                    6 => if (mem.eql(u8, key, "extras")) {
                        prim.extras = try self.readExtras();
                    } else self.skipValue(),
                    7 => if (mem.eql(u8, key, "indices")) {
                        prim.indices = try self.readInt(Index);
                    } else self.skipValue(),
                    8 => if (mem.eql(u8, key, "material")) {
                        prim.material = try self.readInt(Index);
                    } else self.skipValue(),
                    10 => if (mem.eql(u8, key, "attributes")) {
                        prim.attributes = try self.parseAttributes();
                    } else self.skipValue(),
                    else => self.skipValue(),
                }
            }
            self.pos = obj_end + 1;
            out[idx] = prim;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseAttributes(self: *TapeReader) ParseError![]Attribute {
        const end = try self.enterObject();
        var stack_buf: [16]Attribute = undefined;
        var count: usize = 0;
        var overflow: ArrayList(Attribute) = .empty;
        defer overflow.deinit(self.alloc);

        while (self.pos < end) {
            const key = try self.readStringView();
            const val = try self.readInt(Index);
            if (parseAttributeKey(key, val)) |attr| {
                if (overflow.items.len == 0 and count < stack_buf.len) {
                    stack_buf[count] = attr;
                    count += 1;
                } else {
                    if (overflow.items.len == 0) {
                        try overflow.appendSlice(self.alloc, stack_buf[0..count]);
                    }
                    try overflow.append(self.alloc, attr);
                }
            }
        }
        self.pos = end + 1;

        if (overflow.items.len > 0) {
            return try overflow.toOwnedSlice(self.alloc);
        }
        const out = try self.alloc.alloc(Attribute, count);
        @memcpy(out, stack_buf[0..count]);
        return out;
    }

    fn parseAccessors(self: *TapeReader) ParseError![]Accessor {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Accessor, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var acc = Accessor{
                .component_type = undefined,
                .type = undefined,
                .count = undefined,
            };
            var has_comp = false;
            var has_count = false;
            var has_type = false;

            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                switch (key.len) {
                    4 => if (mem.eql(u8, key, "type")) {
                        acc.type = parseAccessorType(try self.readStringView());
                        has_type = true;
                    } else self.skipValue(),
                    5 => if (mem.eql(u8, key, "count")) {
                        acc.count = try self.readInt(usize);
                        has_count = true;
                    } else self.skipValue(),
                    6 => if (mem.eql(u8, key, "extras")) {
                        acc.extras = try self.readExtras();
                    } else self.skipValue(),
                    10 => if (mem.eql(u8, key, "bufferView")) {
                        acc.buffer_view = try self.readInt(Index);
                    } else if (mem.eql(u8, key, "byteOffset")) {
                        acc.byte_offset = try self.readInt(usize);
                    } else if (mem.eql(u8, key, "normalized")) {
                        acc.normalized = try self.readBool();
                    } else self.skipValue(),
                    13 => if (mem.eql(u8, key, "componentType")) {
                        acc.component_type = @enumFromInt(try self.readInt(u32));
                        has_comp = true;
                    } else self.skipValue(),
                    else => self.skipValue(),
                }
            }
            self.pos = obj_end + 1;
            if (!has_comp) panic("Accessor's componentType is missing.", .{});
            if (!has_count) panic("Accessor's count is missing.", .{});
            if (!has_type) panic("Accessor's type is missing.", .{});
            out[idx] = acc;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseBufferViews(self: *TapeReader) ParseError![]BufferView {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(BufferView, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var bv = BufferView{ .buffer = undefined, .byte_length = undefined };
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                switch (key.len) {
                    6 => if (mem.eql(u8, key, "buffer")) {
                        bv.buffer = try self.readInt(Index);
                    } else if (mem.eql(u8, key, "target")) {
                        bv.target = @enumFromInt(try self.readInt(u32));
                    } else if (mem.eql(u8, key, "extras")) {
                        bv.extras = try self.readExtras();
                    } else self.skipValue(),
                    10 => if (mem.eql(u8, key, "byteLength")) {
                        bv.byte_length = try self.readInt(usize);
                    } else if (mem.eql(u8, key, "byteOffset")) {
                        bv.byte_offset = try self.readInt(usize);
                    } else if (mem.eql(u8, key, "byteStride")) {
                        bv.byte_stride = try self.readInt(usize);
                    } else self.skipValue(),
                    else => self.skipValue(),
                }
            }
            self.pos = obj_end + 1;
            out[idx] = bv;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseBuffers(self: *TapeReader) ParseError![]Buffer {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Buffer, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var buf = Buffer{ .byte_length = undefined };
            var has_len = false;
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "uri")) {
                    buf.uri = try self.readStringOwned();
                } else if (mem.eql(u8, key, "byteLength")) {
                    buf.byte_length = try self.readInt(usize);
                    has_len = true;
                } else if (mem.eql(u8, key, "extras")) {
                    buf.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            if (!has_len) panic("Buffer's byteLength is missing.", .{});
            out[idx] = buf;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseScenes(self: *TapeReader) ParseError![]Scene {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Scene, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var scene = Scene{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "name")) {
                    scene.name = try self.readStringOwned();
                } else if (mem.eql(u8, key, "nodes")) {
                    scene.nodes = try self.readIndexArray();
                } else if (mem.eql(u8, key, "extras")) {
                    scene.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = scene;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseTextureInfo(self: *TapeReader) ParseError!struct { index: Index, texcoord: i32 } {
        var index: Index = undefined;
        var texcoord: i32 = 0;
        const end = try self.enterObject();
        while (self.pos < end) {
            const key = try self.readStringView();
            if (mem.eql(u8, key, "index")) {
                index = try self.readInt(Index);
            } else if (mem.eql(u8, key, "texCoord")) {
                texcoord = try self.readInt(i32);
            } else self.skipValue();
        }
        self.pos = end + 1;
        return .{ .index = index, .texcoord = texcoord };
    }

    fn parseMaterials(self: *TapeReader) ParseError![]Material {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Material, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var mat = Material{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "name")) {
                    mat.name = try self.readStringOwned();
                } else if (mem.eql(u8, key, "pbrMetallicRoughness")) {
                    var pbr = MetallicRoughness{};
                    const pbr_end = try self.enterObject();
                    while (self.pos < pbr_end) {
                        const pk = try self.readStringView();
                        if (mem.eql(u8, pk, "baseColorFactor")) {
                            pbr.base_color_factor = try self.readFixedF32Array(4);
                        } else if (mem.eql(u8, pk, "metallicFactor")) {
                            pbr.metallic_factor = try self.readF32();
                        } else if (mem.eql(u8, pk, "roughnessFactor")) {
                            pbr.roughness_factor = try self.readF32();
                        } else if (mem.eql(u8, pk, "baseColorTexture")) {
                            const ti = try self.parseTextureInfo();
                            pbr.base_color_texture = .{ .index = ti.index, .texcoord = ti.texcoord };
                        } else if (mem.eql(u8, pk, "metallicRoughnessTexture")) {
                            const ti = try self.parseTextureInfo();
                            pbr.metallic_roughness_texture = .{ .index = ti.index, .texcoord = ti.texcoord };
                        } else self.skipValue();
                    }
                    self.pos = pbr_end + 1;
                    mat.metallic_roughness = pbr;
                } else if (mem.eql(u8, key, "normalTexture")) {
                    var index: Index = undefined;
                    var texcoord: i32 = 0;
                    var scale: f32 = 1;
                    const nt_end = try self.enterObject();
                    while (self.pos < nt_end) {
                        const nk = try self.readStringView();
                        if (mem.eql(u8, nk, "index")) {
                            index = try self.readInt(Index);
                        } else if (mem.eql(u8, nk, "texCoord")) {
                            texcoord = try self.readInt(i32);
                        } else if (mem.eql(u8, nk, "scale")) {
                            scale = try self.readF32();
                        } else self.skipValue();
                    }
                    self.pos = nt_end + 1;
                    mat.normal_texture = .{ .index = index, .texcoord = texcoord, .scale = scale };
                } else if (mem.eql(u8, key, "emissiveTexture")) {
                    const ti = try self.parseTextureInfo();
                    mat.emissive_texture = .{ .index = ti.index, .texcoord = ti.texcoord };
                } else if (mem.eql(u8, key, "occlusionTexture")) {
                    var index: Index = undefined;
                    var texcoord: i32 = 0;
                    var strength: f32 = 1;
                    const ot_end = try self.enterObject();
                    while (self.pos < ot_end) {
                        const ok = try self.readStringView();
                        if (mem.eql(u8, ok, "index")) {
                            index = try self.readInt(Index);
                        } else if (mem.eql(u8, ok, "texCoord")) {
                            texcoord = try self.readInt(i32);
                        } else if (mem.eql(u8, ok, "strength")) {
                            strength = try self.readF32();
                        } else self.skipValue();
                    }
                    self.pos = ot_end + 1;
                    mat.occlusion_texture = .{ .index = index, .texcoord = texcoord, .strength = strength };
                } else if (mem.eql(u8, key, "alphaMode")) {
                    const am = try self.readStringView();
                    if (mem.eql(u8, am, "OPAQUE")) {
                        mat.alpha_mode = .@"opaque";
                    } else if (mem.eql(u8, am, "MASK")) {
                        mat.alpha_mode = .mask;
                    } else if (mem.eql(u8, am, "BLEND")) {
                        mat.alpha_mode = .blend;
                    }
                } else if (mem.eql(u8, key, "doubleSided")) {
                    mat.is_double_sided = try self.readBool();
                } else if (mem.eql(u8, key, "alphaCutoff")) {
                    mat.alpha_cutoff = try self.readF32();
                } else if (mem.eql(u8, key, "emissiveFactor")) {
                    mat.emissive_factor = try self.readFixedF32Array(3);
                } else if (mem.eql(u8, key, "extensions")) {
                    try self.parseMaterialExtensions(&mat);
                } else if (mem.eql(u8, key, "extras")) {
                    mat.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = mat;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseMaterialExtensions(self: *TapeReader, mat: *Material) ParseError!void {
        const ext_end = try self.enterObject();
        while (self.pos < ext_end) {
            const ek = try self.readStringView();
            if (mem.eql(u8, ek, "KHR_materials_emissive_strength")) {
                const e_end = try self.enterObject();
                while (self.pos < e_end) {
                    const k = try self.readStringView();
                    if (mem.eql(u8, k, "emissiveStrength")) {
                        mat.emissive_strength = try self.readF32();
                    } else self.skipValue();
                }
                self.pos = e_end + 1;
            } else if (mem.eql(u8, ek, "KHR_materials_ior")) {
                const e_end = try self.enterObject();
                while (self.pos < e_end) {
                    const k = try self.readStringView();
                    if (mem.eql(u8, k, "ior")) {
                        mat.ior = try self.readF32();
                    } else self.skipValue();
                }
                self.pos = e_end + 1;
            } else if (mem.eql(u8, ek, "KHR_materials_transmission")) {
                const e_end = try self.enterObject();
                while (self.pos < e_end) {
                    const k = try self.readStringView();
                    if (mem.eql(u8, k, "transmissionFactor")) {
                        mat.transmission_factor = try self.readF32();
                    } else if (mem.eql(u8, k, "transmissionTexture")) {
                        const ti = try self.parseTextureInfo();
                        mat.transmission_texture = .{ .index = ti.index, .texcoord = ti.texcoord };
                    } else self.skipValue();
                }
                self.pos = e_end + 1;
            } else if (mem.eql(u8, ek, "KHR_materials_volume")) {
                const e_end = try self.enterObject();
                while (self.pos < e_end) {
                    const k = try self.readStringView();
                    if (mem.eql(u8, k, "thicknessFactor")) {
                        mat.thickness_factor = try self.readF32();
                    } else if (mem.eql(u8, k, "thicknessTexture")) {
                        const ti = try self.parseTextureInfo();
                        mat.thickness_texture = .{ .index = ti.index, .texcoord = ti.texcoord };
                    } else if (mem.eql(u8, k, "attenuationDistance")) {
                        mat.attenuation_distance = try self.readF32();
                    } else if (mem.eql(u8, k, "attenuationColor")) {
                        mat.attenuation_color = try self.readFixedF32Array(3);
                    } else self.skipValue();
                }
                self.pos = e_end + 1;
            } else if (mem.eql(u8, ek, "KHR_materials_dispersion")) {
                const e_end = try self.enterObject();
                while (self.pos < e_end) {
                    const k = try self.readStringView();
                    if (mem.eql(u8, k, "dispersion")) {
                        mat.dispersion = try self.readF32();
                    } else self.skipValue();
                }
                self.pos = e_end + 1;
            } else self.skipValue();
        }
        self.pos = ext_end + 1;
    }

    fn parseTextures(self: *TapeReader) ParseError![]Texture {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Texture, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var tex = Texture{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "source")) {
                    tex.source = try self.readInt(Index);
                } else if (mem.eql(u8, key, "sampler")) {
                    tex.sampler = try self.readInt(Index);
                } else if (mem.eql(u8, key, "extensions")) {
                    const ext_end = try self.enterObject();
                    while (self.pos < ext_end) {
                        const ek = try self.readStringView();
                        if (mem.eql(u8, ek, "EXT_texture_webp")) {
                            const w_end = try self.enterObject();
                            while (self.pos < w_end) {
                                const wk = try self.readStringView();
                                if (mem.eql(u8, wk, "source")) {
                                    tex.extensions.EXT_texture_webp = .{ .source = try self.readInt(Index) };
                                } else self.skipValue();
                            }
                            self.pos = w_end + 1;
                        } else self.skipValue();
                    }
                    self.pos = ext_end + 1;
                } else if (mem.eql(u8, key, "extras")) {
                    tex.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = tex;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseAnimations(self: *TapeReader) ParseError![]Animation {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Animation, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var anim = Animation{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "name")) {
                    anim.name = try self.readStringOwned();
                } else if (mem.eql(u8, key, "samplers")) {
                    const s_arr = try self.enterArray();
                    const samplers = try self.alloc.alloc(AnimationSampler, s_arr.count);
                    var si: usize = 0;
                    while (self.pos < s_arr.end) : (si += 1) {
                        var s = AnimationSampler{ .input = undefined, .output = undefined };
                        var has_in = false;
                        var has_out = false;
                        const s_end = try self.enterObject();
                        while (self.pos < s_end) {
                            const sk = try self.readStringView();
                            if (mem.eql(u8, sk, "input")) {
                                s.input = try self.readInt(Index);
                                has_in = true;
                            } else if (mem.eql(u8, sk, "output")) {
                                s.output = try self.readInt(Index);
                                has_out = true;
                            } else if (mem.eql(u8, sk, "interpolation")) {
                                const interp = try self.readStringView();
                                if (mem.eql(u8, interp, "LINEAR")) {
                                    s.interpolation = .linear;
                                } else if (mem.eql(u8, interp, "STEP")) {
                                    s.interpolation = .step;
                                } else if (mem.eql(u8, interp, "CUBICSPLINE")) {
                                    s.interpolation = .cubicspline;
                                }
                            } else if (mem.eql(u8, sk, "extras")) {
                                s.extras = try self.readExtras();
                            } else self.skipValue();
                        }
                        self.pos = s_end + 1;
                        if (!has_in) panic("Animation sampler's input is missing.", .{});
                        if (!has_out) panic("Animation sampler's output is missing.", .{});
                        samplers[si] = s;
                    }
                    self.pos = s_arr.end + 1;
                    anim.samplers = samplers[0..si];
                } else if (mem.eql(u8, key, "channels")) {
                    const c_arr = try self.enterArray();
                    const channels = try self.alloc.alloc(Channel, c_arr.count);
                    var ci: usize = 0;
                    while (self.pos < c_arr.end) : (ci += 1) {
                        var ch = Channel{
                            .sampler = undefined,
                            .target = .{ .node = undefined, .property = undefined },
                        };
                        var has_sampler = false;
                        var has_target = false;
                        const c_end = try self.enterObject();
                        while (self.pos < c_end) {
                            const ck = try self.readStringView();
                            if (mem.eql(u8, ck, "sampler")) {
                                ch.sampler = try self.readInt(Index);
                                has_sampler = true;
                            } else if (mem.eql(u8, ck, "target")) {
                                has_target = true;
                                var has_node = false;
                                var has_path = false;
                                const t_end = try self.enterObject();
                                while (self.pos < t_end) {
                                    const tk = try self.readStringView();
                                    if (mem.eql(u8, tk, "node")) {
                                        ch.target.node = try self.readInt(Index);
                                        has_node = true;
                                    } else if (mem.eql(u8, tk, "path")) {
                                        const path = try self.readStringView();
                                        ch.target.property = if (mem.eql(u8, path, "translation"))
                                            .translation
                                        else if (mem.eql(u8, path, "rotation"))
                                            .rotation
                                        else if (mem.eql(u8, path, "scale"))
                                            .scale
                                        else if (mem.eql(u8, path, "weights"))
                                            .weights
                                        else
                                            panic("Animation path/property is invalid.", .{});
                                        has_path = true;
                                    } else self.skipValue();
                                }
                                self.pos = t_end + 1;
                                if (!has_node) panic("Animation target's node is missing.", .{});
                                if (!has_path) panic("Animation target's path/property is missing.", .{});
                            } else if (mem.eql(u8, ck, "extras")) {
                                ch.extras = try self.readExtras();
                            } else self.skipValue();
                        }
                        self.pos = c_end + 1;
                        if (!has_sampler) panic("Animation channel's sampler is missing.", .{});
                        if (!has_target) panic("Animation channel's target is missing.", .{});
                        channels[ci] = ch;
                    }
                    self.pos = c_arr.end + 1;
                    anim.channels = channels[0..ci];
                } else if (mem.eql(u8, key, "extras")) {
                    anim.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = anim;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseSamplers(self: *TapeReader) ParseError![]TextureSampler {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(TextureSampler, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var s = TextureSampler{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "magFilter")) {
                    s.mag_filter = @enumFromInt(try self.readInt(u32));
                } else if (mem.eql(u8, key, "minFilter")) {
                    s.min_filter = @enumFromInt(try self.readInt(u32));
                } else if (mem.eql(u8, key, "wrapS")) {
                    s.wrap_s = @enumFromInt(try self.readInt(u32));
                } else if (mem.eql(u8, key, "wrapT") or mem.eql(u8, key, "wrapt")) {
                    s.wrap_t = @enumFromInt(try self.readInt(u32));
                } else if (mem.eql(u8, key, "extras")) {
                    s.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = s;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseImages(self: *TapeReader) ParseError![]Image {
        const arr = try self.enterArray();
        const out = try self.alloc.alloc(Image, arr.count);
        var idx: usize = 0;
        while (self.pos < arr.end) : (idx += 1) {
            var img = Image{};
            const obj_end = try self.enterObject();
            while (self.pos < obj_end) {
                const key = try self.readStringView();
                if (mem.eql(u8, key, "name")) {
                    img.name = try self.readStringOwned();
                } else if (mem.eql(u8, key, "uri")) {
                    img.uri = try self.readStringOwned();
                } else if (mem.eql(u8, key, "mimeType")) {
                    img.mime_type = try self.readStringOwned();
                } else if (mem.eql(u8, key, "bufferView")) {
                    img.buffer_view = try self.readInt(Index);
                } else if (mem.eql(u8, key, "extras")) {
                    img.extras = try self.readExtras();
                } else self.skipValue();
            }
            self.pos = obj_end + 1;
            out[idx] = img;
        }
        self.pos = arr.end + 1;
        return out[0..idx];
    }

    fn parseRootExtensions(self: *TapeReader, data: *Data) ParseError!void {
        const ext_end = try self.enterObject();
        while (self.pos < ext_end) {
            const ek = try self.readStringView();
            if (mem.eql(u8, ek, "KHR_lights_punctual")) {
                const lp_end = try self.enterObject();
                while (self.pos < lp_end) {
                    const lk = try self.readStringView();
                    if (mem.eql(u8, lk, "lights")) {
                        const l_arr = try self.enterArray();
                        const lights = try self.alloc.alloc(Light, l_arr.count);
                        var li: usize = 0;
                        while (self.pos < l_arr.end) : (li += 1) {
                            var light = Light{
                                .type = undefined,
                                .range = math.inf(f32),
                                .spot = null,
                            };
                            const obj_end = try self.enterObject();
                            while (self.pos < obj_end) {
                                const k = try self.readStringView();
                                if (mem.eql(u8, k, "name")) {
                                    light.name = try self.readStringOwned();
                                } else if (mem.eql(u8, k, "color")) {
                                    light.color = try self.readFixedF32Array(3);
                                } else if (mem.eql(u8, k, "intensity")) {
                                    light.intensity = try self.readF32();
                                } else if (mem.eql(u8, k, "type")) {
                                    const t_str = try self.readStringView();
                                    light.type = std.meta.stringToEnum(LightType, t_str) orelse panic("Light's type invalid", .{});
                                } else if (mem.eql(u8, k, "range")) {
                                    light.range = try self.readF32();
                                } else if (mem.eql(u8, k, "spot")) {
                                    var spot = types.LightSpot{};
                                    const s_end = try self.enterObject();
                                    while (self.pos < s_end) {
                                        const sk = try self.readStringView();
                                        if (mem.eql(u8, sk, "innerConeAngle")) {
                                            spot.inner_cone_angle = try self.readF32();
                                        } else if (mem.eql(u8, sk, "outerConeAngle")) {
                                            spot.outer_cone_angle = try self.readF32();
                                        } else self.skipValue();
                                    }
                                    self.pos = s_end + 1;
                                    light.spot = spot;
                                } else if (mem.eql(u8, k, "extras")) {
                                    light.extras = try self.readExtras();
                                } else self.skipValue();
                            }
                            self.pos = obj_end + 1;
                            lights[li] = light;
                        }
                        self.pos = l_arr.end + 1;
                        data.lights = lights[0..li];
                    } else self.skipValue();
                }
                self.pos = lp_end + 1;
            } else self.skipValue();
        }
        self.pos = ext_end + 1;
    }
};

fn parseAccessorType(s: []const u8) AccessorType {
    if (s.len == 6 and mem.eql(u8, s, "SCALAR")) return .scalar;
    if (s.len == 4) {
        if (s[0] == 'V' and s[1] == 'E' and s[2] == 'C') {
            return switch (s[3]) {
                '2' => .vec2,
                '3' => .vec3,
                '4' => .vec4,
                else => panic("Accessor's type '{s}' is invalid.", .{s}),
            };
        }
        if (s[0] == 'M' and s[1] == 'A' and s[2] == 'T') {
            return switch (s[3]) {
                '2' => .mat2x2,
                '3' => .mat3x3,
                '4' => .mat4x4,
                else => panic("Accessor's type '{s}' is invalid.", .{s}),
            };
        }
    }
    panic("Accessor's type '{s}' is invalid.", .{s});
}

fn parseAttributeKey(key: []const u8, index: Index) ?Attribute {
    if (key.len < 6) return null;
    return switch (key[0]) {
        'P' => if (key.len == 8 and mem.eql(u8, key, "POSITION")) .{ .position = index } else null,
        'N' => if (key.len == 6 and mem.eql(u8, key, "NORMAL")) .{ .normal = index } else null,
        'T' => if (key.len == 7 and mem.eql(u8, key, "TANGENT"))
            .{ .tangent = index }
        else if (key.len > 9 and mem.eql(u8, key[0..9], "TEXCOORD_"))
            .{ .texcoord = index }
        else
            null,
        'C' => if (key.len > 6 and mem.eql(u8, key[0..6], "COLOR_")) .{ .color = index } else null,
        'J' => if (key.len > 7 and mem.eql(u8, key[0..7], "JOINTS_")) .{ .joints = index } else null,
        'W' => if (key.len > 8 and mem.eql(u8, key[0..8], "WEIGHTS_")) .{ .weights = index } else null,
        else => null,
    };
}
