const std = @import("std");
const Io = std.Io;

/// Zero-copy read-only OS memory-mapped file (`.glb`, `.gltf`, `.bin`).
/// Eliminates heap allocation and kernel-to-user buffer copies when reading binary buffers.
/// The mapped slice is page-aligned (automatically satisfying glTF's `align(4)` requirement).
pub const MappedFile = @This();

pub const Options = struct {
    /// If true, asks the OS to prefault pages ahead of time (best when reading the entire `.bin`/`.glb`).
    /// If false, pages are faulted lazily on demand (best when inspecting only metadata or a subset of buffers).
    populate: bool = false,
};

file: ?Io.File = null,
map: ?Io.File.MemoryMap = null,
len: usize = 0,

/// Open and memory-map a file read-only relative to `dir`.
pub fn open(dir: Io.Dir, io: Io, sub_path: []const u8, options: Options) !MappedFile {
    const file = try dir.openFile(io, sub_path, .{ .mode = .read_only });
    errdefer file.close(io);

    const file_len: usize = @intCast(try file.length(io));
    if (file_len == 0) {
        return .{ .file = file, .map = null, .len = 0 };
    }

    const mm = try file.createMemoryMap(io, .{
        .len = file_len,
        .protection = .{ .read = true, .write = false },
        .populate = options.populate,
    });

    return .{
        .file = file,
        .map = mm,
        .len = file_len,
    };
}

/// Returns the mapped file contents as a 4-byte-aligned slice ready for `Gltf.parse`
/// and `Gltf.getSliceFromBufferView` / `Gltf.getDataFromBufferView`.
pub inline fn bytes(self: *const MappedFile) []align(4) const u8 {
    if (self.map) |mm| {
        return mm.memory[0..self.len];
    }
    return &.{};
}

/// Unmap memory and close the underlying OS file handle.
pub fn close(self: *MappedFile, io: Io) void {
    if (self.map) |*mm| {
        mm.destroy(io);
        self.map = null;
    }
    if (self.file) |f| {
        f.close(io);
        self.file = null;
    }
    self.len = 0;
}
