//
// Mostly taken from `zalgebra`. I didn't wanted to import the all library.
//

pub const Mat4 = [4][4]f32;
pub const Vec3 = [3]f32;
pub const Quat = [4]f32;
pub const identity = Mat4{
    .{ 1, 0, 0, 0 },
    .{ 0, 1, 0, 0 },
    .{ 0, 0, 1, 0 },
    .{ 0, 0, 0, 1 },
};

/// Return 4x4 matrix from given all transform components; `translation`, `rotation` and `scale`.
/// The final order is T * R * S.
pub fn recompose(translation: Vec3, rotation: Quat, scale: Vec3) Mat4 {
    const x = rotation[0];
    const y = rotation[1];
    const z = rotation[2];
    const w = rotation[3];

    const x2 = x + x;
    const y2 = y + y;
    const z2 = z + z;

    const xx = x * x2;
    const xy = x * y2;
    const xz = x * z2;
    const yy = y * y2;
    const yz = y * z2;
    const zz = z * z2;
    const wx = w * x2;
    const wy = w * y2;
    const wz = w * z2;

    const sx = scale[0];
    const sy = scale[1];
    const sz = scale[2];

    return .{
        .{ (1.0 - (yy + zz)) * sx, (xy + wz) * sx, (xz - wy) * sx, 0.0 },
        .{ (xy - wz) * sy, (1.0 - (xx + zz)) * sy, (yz + wx) * sy, 0.0 },
        .{ (xz + wy) * sz, (yz - wx) * sz, (1.0 - (xx + yy)) * sz, 0.0 },
        .{ translation[0], translation[1], translation[2], 1.0 },
    };
}

/// Matrices' multiplication (column-major).
/// Produce a new matrix from given two matrices using SIMD vectors.
pub fn mul(left: Mat4, right: Mat4) Mat4 {
    const Vec4 = @Vector(4, f32);
    const l0: Vec4 = left[0];
    const l1: Vec4 = left[1];
    const l2: Vec4 = left[2];
    const l3: Vec4 = left[3];

    var result: Mat4 = undefined;
    inline for (0..4) |col| {
        const r = right[col];
        const c = l0 * @as(Vec4, @splat(r[0])) +
            l1 * @as(Vec4, @splat(r[1])) +
            l2 * @as(Vec4, @splat(r[2])) +
            l3 * @as(Vec4, @splat(r[3]));
        result[col] = c;
    }

    return result;
}
