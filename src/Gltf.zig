///
/// glTF™ 2.0 Specification is available here:
/// https://www.khronos.org/registry/glTF/specs/2.0/glTF-2.0.html
///
const Gltf = @This();

const std = @import("std");
const simdjson = @import("simdjson");
const helpers = @import("helpers.zig");
const types = @import("types.zig");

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
        .data = .{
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
        },
    };
}

/// Fill data by parsing a glTF file's buffer.
pub fn parse(self: *Gltf, file_buffer: []align(4) const u8) !void {
    if (isGlb(file_buffer)) {
        try self.parseGlb(file_buffer);
    } else {
        try self.parseGltfJson(file_buffer);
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
    if (ComponentType.fromType(T) != accessor.component_type) {
        panic(
            "Mismatch between gltf component '{}' and given type '{}'.",
            .{ accessor.component_type, T },
        );
    }

    if (accessor.buffer_view == null) {
        panic("Accessors without buffer_view are not supported yet.", .{});
    }

    const buffer_view = self.data.buffer_views[accessor.buffer_view.?];

    const total_offset = accessor.byte_offset + buffer_view.byte_offset;

    const stride = if (buffer_view.byte_stride) |byte_stride| (byte_stride / @sizeOf(T)) else accessor.type.componentCount();

    const total_count = accessor.count;
    const datum_count = accessor.type.componentCount();

    const data = @as([]const T, @ptrCast(@alignCast(binary[total_offset..])));
    var list = try ArrayList(T).initCapacity(allocator, total_count * datum_count);
    defer list.deinit(allocator);

    var current_count: usize = 0;
    while (current_count < total_count) : (current_count += 1) {
        const slice = data[current_count * stride ..][0..datum_count];
        list.appendSliceAssumeCapacity(slice);
    }

    return try list.toOwnedSlice(allocator);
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

fn parseGlb(self: *Gltf, glb_buffer: []align(4) const u8) !void {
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

    const binary_buffer = blk: {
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
    };

    try self.parseGltfJson(json_buffer);
    self.glb_binary = binary_buffer;

    const buffer_views = self.data.buffer_views;

    for (self.data.images) |*image| {
        if (image.buffer_view) |buffer_view_index| {
            const buffer_view = buffer_views[buffer_view_index];
            const start = buffer_view.byte_offset;
            const end = start + buffer_view.byte_length;
            image.data = binary_buffer[start..end];
        }
    }
}

fn parseGltfJson(self: *Gltf, gltf_json: []const u8) !void {
    const alloc = self.arena.allocator();

    const raw = try simdjson.parseFromSliceLeaky(RawGltf, alloc, gltf_json, .{
        .ignore_unknown_fields = true,
    });

    if (raw.asset) |raw_asset| {
        self.data.asset = .{
            .version = raw_asset.version orelse panic("Asset's version is missing.", .{}),
            .generator = raw_asset.generator,
            .copyright = raw_asset.copyright,
            .extras = if (raw_asset.extras) |e| e.object else null,
        };
    }

    if (raw.nodes.len > 0) {
        self.data.nodes = try alloc.alloc(Node, raw.nodes.len);
        for (raw.nodes, 0..) |item, index| {
            var node = Node{
                .name = item.name,
                .mesh = item.mesh,
                .camera = item.camera,
                .skin = item.skin,
                .children = item.children,
                .rotation = item.rotation,
                .translation = item.translation,
                .scale = item.scale,
                .matrix = item.matrix,
                .extras = if (item.extras) |e| e.object else null,
            };

            if (item.extensions) |ext| {
                if (ext.KHR_lights_punctual) |lp| {
                    node.light = lp.light;
                }
            }

            self.data.nodes[index] = node;
        }
    }

    if (raw.cameras.len > 0) {
        self.data.cameras = try alloc.alloc(Camera, raw.cameras.len);
        for (raw.cameras, 0..) |item, i| {
            var camera = Camera{
                .name = item.name,
                .type = undefined,
                .extras = if (item.extras) |e| e.object else null,
            };

            if (item.type) |cam_type| {
                if (mem.eql(u8, cam_type, "perspective")) {
                    const p = item.perspective orelse panic("Camera's perspective value is missing.", .{});
                    camera.type = .{
                        .perspective = .{
                            .aspect_ratio = p.aspectRatio,
                            .yfov = p.yfov orelse panic("Camera's perspective yfov is missing.", .{}),
                            .zfar = p.zfar,
                            .znear = p.znear orelse panic("Camera's perspective znear is missing.", .{}),
                        },
                    };
                } else if (mem.eql(u8, cam_type, "orthographic")) {
                    const o = item.orthographic orelse panic("Camera's orthographic value is missing.", .{});
                    camera.type = .{
                        .orthographic = .{
                            .xmag = o.xmag orelse panic("Camera's orthographic xmag is missing.", .{}),
                            .ymag = o.ymag orelse panic("Camera's orthographic ymag is missing.", .{}),
                            .zfar = o.zfar orelse panic("Camera's orthographic zfar is missing.", .{}),
                            .znear = o.znear orelse panic("Camera's orthographic znear is missing.", .{}),
                        },
                    };
                } else {
                    panic("Camera's type must be perspective or orthographic.", .{});
                }
            }

            self.data.cameras[i] = camera;
        }
    }

    if (raw.skins.len > 0) {
        self.data.skins = try alloc.alloc(Skin, raw.skins.len);
        for (raw.skins, 0..) |item, i| {
            self.data.skins[i] = .{
                .name = item.name,
                .joints = item.joints,
                .skeleton = item.skeleton,
                .inverse_bind_matrices = item.inverseBindMatrices,
                .extras = if (item.extras) |e| e.object else null,
            };
        }
    }

    if (raw.meshes.len > 0) {
        self.data.meshes = try alloc.alloc(Mesh, raw.meshes.len);
        for (raw.meshes, 0..) |item, i| {
            var mesh = Mesh{
                .name = item.name,
                .extras = if (item.extras) |e| e.object else null,
            };

            if (item.primitives.len > 0) {
                mesh.primitives = try alloc.alloc(Primitive, item.primitives.len);
                for (item.primitives, 0..) |prim_item, prim_index| {
                    mesh.primitives[prim_index] = .{
                        .mode = prim_item.mode,
                        .indices = prim_item.indices,
                        .material = prim_item.material,
                        .attributes = prim_item.attributes.items,
                        .extras = if (prim_item.extras) |e| e.object else null,
                    };
                }
            }

            self.data.meshes[i] = mesh;
        }
    }

    if (raw.accessors.len > 0) {
        self.data.accessors = try alloc.alloc(Accessor, raw.accessors.len);
        for (raw.accessors, 0..) |item, i| {
            const raw_type = item.type orelse panic("Accessor's type is missing.", .{});
            const accessor_type: AccessorType = parseAccessorType(raw_type);

            self.data.accessors[i] = .{
                .component_type = item.componentType orelse panic("Accessor's componentType is missing.", .{}),
                .count = item.count orelse panic("Accessor's count is missing.", .{}),
                .type = accessor_type,
                .normalized = item.normalized,
                .buffer_view = item.bufferView,
                .byte_offset = item.byteOffset,
                .extras = if (item.extras) |e| e.object else null,
            };
        }
    }

    if (raw.bufferViews.len > 0) {
        self.data.buffer_views = try alloc.alloc(BufferView, raw.bufferViews.len);
        for (raw.bufferViews, 0..) |item, i| {
            self.data.buffer_views[i] = .{
                .buffer = item.buffer orelse undefined,
                .byte_length = item.byteLength orelse undefined,
                .byte_offset = item.byteOffset,
                .byte_stride = item.byteStride,
                .target = item.target,
                .extras = if (item.extras) |e| e.object else null,
            };
        }
    }

    if (raw.buffers.len > 0) {
        self.data.buffers = try alloc.alloc(Buffer, raw.buffers.len);
        for (raw.buffers, 0..) |item, i| {
            self.data.buffers[i] = .{
                .uri = item.uri,
                .byte_length = item.byteLength orelse panic("Buffer's byteLength is missing.", .{}),
                .extras = if (item.extras) |e| e.object else null,
            };
        }
    }

    self.data.scene = raw.scene;

    if (raw.scenes.len > 0) {
        self.data.scenes = try alloc.alloc(Scene, raw.scenes.len);
        for (raw.scenes, 0..) |item, i| {
            self.data.scenes[i] = .{
                .name = item.name,
                .nodes = item.nodes,
                .extras = if (item.extras) |e| e.object else null,
            };
        }
    }

    if (raw.materials.len > 0) {
        self.data.materials = try alloc.alloc(Material, raw.materials.len);
        for (raw.materials, 0..) |item, mat_index| {
            var material = Material{
                .name = item.name,
                .is_double_sided = item.doubleSided,
                .alpha_cutoff = item.alphaCutoff,
                .emissive_factor = item.emissiveFactor,
                .extras = if (item.extras) |e| e.object else null,
            };

            if (item.pbrMetallicRoughness) |pbr| {
                material.metallic_roughness = .{
                    .base_color_factor = pbr.baseColorFactor,
                    .metallic_factor = pbr.metallicFactor,
                    .roughness_factor = pbr.roughnessFactor,
                    .base_color_texture = if (pbr.baseColorTexture) |t| .{
                        .index = t.index orelse undefined,
                        .texcoord = t.texCoord,
                    } else null,
                    .metallic_roughness_texture = if (pbr.metallicRoughnessTexture) |t| .{
                        .index = t.index orelse undefined,
                        .texcoord = t.texCoord,
                    } else null,
                };
            }

            if (item.normalTexture) |nt| {
                material.normal_texture = .{
                    .index = nt.index orelse undefined,
                    .texcoord = nt.texCoord,
                    .scale = nt.scale,
                };
            }

            if (item.emissiveTexture) |et| {
                material.emissive_texture = .{
                    .index = et.index orelse undefined,
                    .texcoord = et.texCoord,
                };
            }

            if (item.occlusionTexture) |ot| {
                material.occlusion_texture = .{
                    .index = ot.index orelse undefined,
                    .texcoord = ot.texCoord,
                    .strength = ot.strength,
                };
            }

            if (item.alphaMode) |alpha_mode| {
                if (mem.eql(u8, alpha_mode, "OPAQUE")) {
                    material.alpha_mode = .@"opaque";
                } else if (mem.eql(u8, alpha_mode, "MASK")) {
                    material.alpha_mode = .mask;
                } else if (mem.eql(u8, alpha_mode, "BLEND")) {
                    material.alpha_mode = .blend;
                }
            }

            if (item.extensions) |ext| {
                if (ext.KHR_materials_emissive_strength) |es| {
                    material.emissive_strength = es.emissiveStrength;
                }
                if (ext.KHR_materials_ior) |ior| {
                    material.ior = ior.ior;
                }
                if (ext.KHR_materials_transmission) |tr| {
                    material.transmission_factor = tr.transmissionFactor;
                    if (tr.transmissionTexture) |t| {
                        material.transmission_texture = .{
                            .index = t.index orelse undefined,
                            .texcoord = t.texCoord,
                        };
                    }
                }
                if (ext.KHR_materials_volume) |vol| {
                    material.thickness_factor = vol.thicknessFactor;
                    if (vol.thicknessTexture) |t| {
                        material.thickness_texture = .{
                            .index = t.index orelse undefined,
                            .texcoord = t.texCoord,
                        };
                    }
                    material.attenuation_distance = vol.attenuationDistance;
                    material.attenuation_color = vol.attenuationColor;
                }
                if (ext.KHR_materials_dispersion) |disp| {
                    material.dispersion = disp.dispersion;
                }
            }

            self.data.materials[mat_index] = material;
        }
    }

    if (raw.textures.len > 0) {
        self.data.textures = try alloc.alloc(Texture, raw.textures.len);
        for (raw.textures, 0..) |item, i| {
            var texture = Texture{
                .source = item.source,
                .sampler = item.sampler,
                .extras = if (item.extras) |e| e.object else null,
            };

            if (item.extensions) |ext| {
                if (ext.EXT_texture_webp) |webp| {
                    if (webp.source) |src| {
                        texture.extensions.EXT_texture_webp = .{ .source = src };
                    }
                }
            }

            self.data.textures[i] = texture;
        }
    }

    if (raw.animations.len > 0) {
        self.data.animations = try alloc.alloc(Animation, raw.animations.len);
        for (raw.animations, 0..) |item, i| {
            var animation = Animation{
                .name = item.name,
                .extras = if (item.extras) |e| e.object else null,
            };

            if (item.samplers.len > 0) {
                animation.samplers = try alloc.alloc(AnimationSampler, item.samplers.len);
                for (item.samplers, 0..) |sampler_item, sampler_index| {
                    var interpolation: Interpolation = .linear;
                    if (sampler_item.interpolation) |interp| {
                        if (mem.eql(u8, interp, "LINEAR")) {
                            interpolation = .linear;
                        } else if (mem.eql(u8, interp, "STEP")) {
                            interpolation = .step;
                        } else if (mem.eql(u8, interp, "CUBICSPLINE")) {
                            interpolation = .cubicspline;
                        }
                    }

                    animation.samplers[sampler_index] = .{
                        .input = sampler_item.input orelse panic("Animation sampler's input is missing.", .{}),
                        .output = sampler_item.output orelse panic("Animation sampler's output is missing.", .{}),
                        .interpolation = interpolation,
                        .extras = if (sampler_item.extras) |e| e.object else null,
                    };
                }
            }

            if (item.channels.len > 0) {
                animation.channels = try alloc.alloc(Channel, item.channels.len);
                for (item.channels, 0..) |channel_item, channel_index| {
                    const target_item = channel_item.target orelse panic("Animation channel's target is missing.", .{});
                    const path = target_item.path orelse panic("Animation target's path/property is missing.", .{});
                    const property: TargetProperty = if (mem.eql(u8, path, "translation"))
                        .translation
                    else if (mem.eql(u8, path, "rotation"))
                        .rotation
                    else if (mem.eql(u8, path, "scale"))
                        .scale
                    else if (mem.eql(u8, path, "weights"))
                        .weights
                    else
                        panic("Animation path/property is invalid.", .{});

                    animation.channels[channel_index] = .{
                        .sampler = channel_item.sampler orelse panic("Animation channel's sampler is missing.", .{}),
                        .target = .{
                            .node = target_item.node orelse panic("Animation target's node is missing.", .{}),
                            .property = property,
                        },
                        .extras = if (channel_item.extras) |e| e.object else null,
                    };
                }
            }

            self.data.animations[i] = animation;
        }
    }

    if (raw.samplers.len > 0) {
        self.data.samplers = try alloc.alloc(TextureSampler, raw.samplers.len);
        for (raw.samplers, 0..) |item, i| {
            self.data.samplers[i] = .{
                .mag_filter = item.magFilter,
                .min_filter = item.minFilter,
                .wrap_s = item.wrapS,
                .wrap_t = item.wrapT orelse item.wrapt,
                .extras = if (item.extras) |e| e.object else null,
            };
        }
    }

    if (raw.images.len > 0) {
        self.data.images = try alloc.alloc(Image, raw.images.len);
        for (raw.images, 0..) |item, i| {
            self.data.images[i] = .{
                .name = item.name,
                .uri = item.uri,
                .mime_type = item.mimeType,
                .buffer_view = item.bufferView,
                .extras = if (item.extras) |e| e.object else null,
            };
        }
    }

    if (raw.extensions) |ext| {
        if (ext.KHR_lights_punctual) |lp| {
            if (lp.lights.len > 0) {
                self.data.lights = try alloc.alloc(Light, lp.lights.len);
                for (lp.lights, 0..) |item, light_index| {
                    var light = Light{
                        .name = item.name,
                        .color = item.color,
                        .intensity = item.intensity,
                        .type = undefined,
                        .range = item.range,
                        .spot = null,
                        .extras = if (item.extras) |e| e.object else null,
                    };

                    if (item.type) |light_type_str| {
                        light.type = std.meta.stringToEnum(LightType, light_type_str) orelse panic("Light's type invalid", .{});
                    }

                    if (item.spot) |spot| {
                        light.spot = .{
                            .inner_cone_angle = spot.innerConeAngle,
                            .outer_cone_angle = spot.outerConeAngle,
                        };
                    }

                    self.data.lights[light_index] = light;
                }
            }
        }
    }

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
    if (mem.eql(u8, key, "POSITION")) return .{ .position = index };
    if (mem.eql(u8, key, "NORMAL")) return .{ .normal = index };
    if (mem.eql(u8, key, "TANGENT")) return .{ .tangent = index };
    if (mem.startsWith(u8, key, "TEXCOORD_")) return .{ .texcoord = index };
    if (mem.startsWith(u8, key, "COLOR_")) return .{ .color = index };
    if (mem.startsWith(u8, key, "JOINTS_")) return .{ .joints = index };
    if (mem.startsWith(u8, key, "WEIGHTS_")) return .{ .weights = index };
    return null;
}

const RawExtras = struct {
    object: ?json.ObjectMap = null,

    pub fn jsonParse(
        allocator: Allocator,
        source: anytype,
        options: json.ParseOptions,
    ) json.ParseError(@TypeOf(source.*))!@This() {
        const val = try json.innerParse(json.Value, allocator, source, options);
        return .{ .object = if (val == .object) val.object else null };
    }
};

const RawAttributes = struct {
    items: []Attribute = &.{},

    pub fn jsonParse(
        allocator: Allocator,
        source: anytype,
        options: json.ParseOptions,
    ) json.ParseError(@TypeOf(source.*))!@This() {
        if (.object_begin != try source.next()) return error.UnexpectedToken;

        var stack_buf: [16]Attribute = undefined;
        var count: usize = 0;
        var overflow: ArrayList(Attribute) = .empty;
        defer overflow.deinit(allocator);

        while (true) {
            const name_token = try source.nextAllocMax(allocator, .alloc_if_needed, options.max_value_len.?);
            const key = switch (name_token) {
                .object_end => break,
                .string, .allocated_string => |s| s,
                else => return error.UnexpectedToken,
            };
            const val = try json.innerParse(Index, allocator, source, options);

            if (parseAttributeKey(key, val)) |attr| {
                if (overflow.items.len == 0 and count < stack_buf.len) {
                    stack_buf[count] = attr;
                    count += 1;
                } else {
                    if (overflow.items.len == 0) {
                        try overflow.appendSlice(allocator, stack_buf[0..count]);
                    }
                    try overflow.append(allocator, attr);
                }
            }
        }

        if (overflow.items.len > 0) {
            return .{ .items = try overflow.toOwnedSlice(allocator) };
        }
        const out = try allocator.alloc(Attribute, count);
        @memcpy(out, stack_buf[0..count]);
        return .{ .items = out };
    }
};

const RawGltf = struct {
    asset: ?RawAsset = null,
    scene: ?Index = null,
    scenes: []const RawScene = &.{},
    nodes: []const RawNode = &.{},
    cameras: []const RawCamera = &.{},
    skins: []const RawSkin = &.{},
    meshes: []const RawMesh = &.{},
    accessors: []const RawAccessor = &.{},
    bufferViews: []const RawBufferView = &.{},
    buffers: []const RawBuffer = &.{},
    materials: []const RawMaterial = &.{},
    textures: []const RawTexture = &.{},
    animations: []const RawAnimation = &.{},
    samplers: []const RawSampler = &.{},
    images: []const RawImage = &.{},
    extensions: ?RawRootExtensions = null,
};

const RawAsset = struct {
    version: ?[]const u8 = null,
    generator: ?[]const u8 = null,
    copyright: ?[]const u8 = null,
    extras: ?RawExtras = null,
};

const RawScene = struct {
    name: ?[]const u8 = null,
    nodes: ?[]Index = null,
    extras: ?RawExtras = null,
};

const RawNode = struct {
    name: ?[]const u8 = null,
    mesh: ?Index = null,
    camera: ?Index = null,
    skin: ?Index = null,
    children: []Index = &.{},
    rotation: [4]f32 = .{ 0, 0, 0, 1 },
    translation: [3]f32 = .{ 0, 0, 0 },
    scale: [3]f32 = .{ 1, 1, 1 },
    matrix: ?[16]f32 = null,
    extensions: ?struct {
        KHR_lights_punctual: ?struct {
            light: ?Index = null,
        } = null,
    } = null,
    extras: ?RawExtras = null,
};

const RawCamera = struct {
    name: ?[]const u8 = null,
    type: ?[]const u8 = null,
    perspective: ?struct {
        aspectRatio: ?f32 = null,
        yfov: ?f32 = null,
        zfar: ?f32 = null,
        znear: ?f32 = null,
    } = null,
    orthographic: ?struct {
        xmag: ?f32 = null,
        ymag: ?f32 = null,
        zfar: ?f32 = null,
        znear: ?f32 = null,
    } = null,
    extras: ?RawExtras = null,
};

const RawSkin = struct {
    name: ?[]const u8 = null,
    joints: []Index = &.{},
    skeleton: ?Index = null,
    inverseBindMatrices: ?Index = null,
    extras: ?RawExtras = null,
};

const RawMesh = struct {
    name: ?[]const u8 = null,
    primitives: []const RawPrimitive = &.{},
    extras: ?RawExtras = null,
};

const RawPrimitive = struct {
    mode: Mode = .triangles,
    indices: ?Index = null,
    material: ?Index = null,
    attributes: RawAttributes = .{},
    extras: ?RawExtras = null,
};

const RawAccessor = struct {
    componentType: ?ComponentType = null,
    count: ?usize = null,
    type: ?[]const u8 = null,
    normalized: bool = false,
    bufferView: ?Index = null,
    byteOffset: usize = 0,
    extras: ?RawExtras = null,
};

const RawBufferView = struct {
    buffer: ?Index = null,
    byteLength: ?usize = null,
    byteOffset: usize = 0,
    byteStride: ?usize = null,
    target: ?Target = null,
    extras: ?RawExtras = null,
};

const RawBuffer = struct {
    uri: ?[]const u8 = null,
    byteLength: ?usize = null,
    extras: ?RawExtras = null,
};

const RawTextureInfo = struct {
    index: ?Index = null,
    texCoord: i32 = 0,
};

const RawMaterial = struct {
    name: ?[]const u8 = null,
    pbrMetallicRoughness: ?struct {
        baseColorFactor: [4]f32 = .{ 1, 1, 1, 1 },
        metallicFactor: f32 = 1,
        roughnessFactor: f32 = 1,
        baseColorTexture: ?RawTextureInfo = null,
        metallicRoughnessTexture: ?RawTextureInfo = null,
    } = null,
    normalTexture: ?struct {
        index: ?Index = null,
        texCoord: i32 = 0,
        scale: f32 = 1,
    } = null,
    emissiveTexture: ?RawTextureInfo = null,
    occlusionTexture: ?struct {
        index: ?Index = null,
        texCoord: i32 = 0,
        strength: f32 = 1,
    } = null,
    alphaMode: ?[]const u8 = null,
    doubleSided: bool = false,
    alphaCutoff: f32 = 0.5,
    emissiveFactor: [3]f32 = .{ 0, 0, 0 },
    extensions: ?struct {
        KHR_materials_emissive_strength: ?struct {
            emissiveStrength: f32 = 1.0,
        } = null,
        KHR_materials_ior: ?struct {
            ior: f32 = 1.5,
        } = null,
        KHR_materials_transmission: ?struct {
            transmissionFactor: f32 = 0.0,
            transmissionTexture: ?RawTextureInfo = null,
        } = null,
        KHR_materials_volume: ?struct {
            thicknessFactor: f32 = 0.0,
            thicknessTexture: ?RawTextureInfo = null,
            attenuationDistance: f32 = math.inf(f32),
            attenuationColor: [3]f32 = .{ 1, 1, 1 },
        } = null,
        KHR_materials_dispersion: ?struct {
            dispersion: f32 = 0.0,
        } = null,
    } = null,
    extras: ?RawExtras = null,
};

const RawTexture = struct {
    source: ?Index = null,
    sampler: ?Index = null,
    extensions: ?struct {
        EXT_texture_webp: ?struct {
            source: ?Index = null,
        } = null,
    } = null,
    extras: ?RawExtras = null,
};

const RawAnimation = struct {
    name: ?[]const u8 = null,
    samplers: []const struct {
        input: ?Index = null,
        output: ?Index = null,
        interpolation: ?[]const u8 = null,
        extras: ?RawExtras = null,
    } = &.{},
    channels: []const struct {
        sampler: ?Index = null,
        target: ?struct {
            node: ?Index = null,
            path: ?[]const u8 = null,
        } = null,
        extras: ?RawExtras = null,
    } = &.{},
    extras: ?RawExtras = null,
};

const RawSampler = struct {
    magFilter: ?MagFilter = null,
    minFilter: ?MinFilter = null,
    wrapS: WrapMode = .repeat,
    wrapT: ?WrapMode = null,
    wrapt: WrapMode = .repeat,
    extras: ?RawExtras = null,
};

const RawImage = struct {
    name: ?[]const u8 = null,
    uri: ?[]const u8 = null,
    mimeType: ?[]const u8 = null,
    bufferView: ?Index = null,
    extras: ?RawExtras = null,
};

const RawRootExtensions = struct {
    KHR_lights_punctual: ?struct {
        lights: []const struct {
            name: ?[]const u8 = null,
            color: [3]f32 = .{ 1, 1, 1 },
            intensity: f32 = 1,
            type: ?[]const u8 = null,
            range: f32 = math.inf(f32),
            spot: ?struct {
                innerConeAngle: f32 = 0,
                outerConeAngle: f32 = math.pi / @as(f32, 4),
            } = null,
            extras: ?RawExtras = null,
        } = &.{},
    } = null,
};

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

    try gltf.parseGlb(glb_buf);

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

    try gltf.parseGlb(glb_buf);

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

test "gltf refAllDecls" {
    std.testing.refAllDecls(@This());
}
