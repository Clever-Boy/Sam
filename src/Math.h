// Sam — Math.h
// One shared math library for the whole engine (Phase 1 extraction).
// Column-major Mat4, matching GLSL/MSL mat4 layout so a Mat4 can be
// uploaded as-is. Vulkan clip space: NDC z in [0,1], y flipped vs OpenGL.
#pragma once
#include <cmath>
#include <cstdint>

namespace sam {

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3 operator+(Vec3 o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(Vec3 o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};
inline float Dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 Cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
struct Vec4 {
    float x = 0, y = 0, z = 0, w = 0;
    Vec4 operator+(Vec4 o) const { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
    Vec4 operator-(Vec4 o) const { return {x - o.x, y - o.y, z - o.z, w - o.w}; }
    Vec4 operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
};
inline float Length(Vec3 a) { return std::sqrt(Dot(a, a)); }
inline Vec3 Normalize(Vec3 a) { float l = Length(a); return l > 0 ? a * (1.0f / l) : a; }

struct Mat4 {
    float m[16] = {}; // column-major: m[col*4 + row]
    static Mat4 Identity() {
        Mat4 r; r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f; return r;
    }
    static Mat4 Translation(Vec3 t) {
        Mat4 r = Identity(); r.m[12] = t.x; r.m[13] = t.y; r.m[14] = t.z; return r;
    }
    static Mat4 RotationY(float rad) {
        Mat4 r = Identity();
        float c = std::cos(rad), s = std::sin(rad);
        r.m[0] = c; r.m[8] = s; r.m[2] = -s; r.m[10] = c; return r;
    }
    static Mat4 RotationX(float rad) {
        Mat4 r = Identity();
        float c = std::cos(rad), s = std::sin(rad);
        r.m[5] = c; r.m[9] = s; r.m[6] = -s; r.m[10] = c; return r;
    }
    static Mat4 Scale(Vec3 s) {
        Mat4 r = Identity(); r.m[0] = s.x; r.m[5] = s.y; r.m[10] = s.z; return r;
    }
    static Mat4 RotationZ(float rad) {
        Mat4 r = Identity();
        float c = std::cos(rad), s = std::sin(rad);
        r.m[0] = c; r.m[4] = -s; r.m[1] = s; r.m[5] = c; return r;
    }
    // Right-handed view matrix (camera looks down -Z), like Wicked's LH
    // setup mirrored: Sam keeps RH world, Vulkan NDC handled in projection.
    static Mat4 LookAt(Vec3 eye, Vec3 target, Vec3 up) {
        Vec3 f = Normalize(target - eye);
        Vec3 r = Normalize(Cross(f, up));
        Vec3 u = Cross(r, f);
        Mat4 v = Identity();
        v.m[0] = r.x; v.m[4] = r.y; v.m[8] = r.z;
        v.m[1] = u.x; v.m[5] = u.y; v.m[9] = u.z;
        v.m[2] = -f.x; v.m[6] = -f.y; v.m[10] = -f.z;
        v.m[12] = -Dot(r, eye); v.m[13] = -Dot(u, eye); v.m[14] = Dot(f, eye);
        return v;
    }
    // Perspective with z in [0,1] (Vulkan and Metal both). flipY=true is
    // Vulkan (NDC y down, m[5] negative); flipY=false is Metal (y up).
    static Mat4 Perspective(float fovYRad, float aspect, float zNear, float zFar,
                            bool flipY = true) {
        float t = 1.0f / std::tan(fovYRad * 0.5f);
        Mat4 p;
        p.m[0] = t / aspect;
        p.m[5] = flipY ? -t : t;
        p.m[10] = zFar / (zNear - zFar);
        p.m[11] = -1.0f;
        p.m[14] = (zFar * zNear) / (zNear - zFar);
        return p;
    }
};
inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int col = 0; col < 4; ++col)
        for (int row = 0; row < 4; ++row) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[col * 4 + k];
            r.m[col * 4 + row] = s;
        }
    return r;
}
// Transform a point (w=1), returns xyz before perspective divide via w out.
inline Vec3 TransformPoint(const Mat4& m, Vec3 p, float* wOut = nullptr) {
    float x = m.m[0] * p.x + m.m[4] * p.y + m.m[8] * p.z + m.m[12];
    float y = m.m[1] * p.x + m.m[5] * p.y + m.m[9] * p.z + m.m[13];
    float z = m.m[2] * p.x + m.m[6] * p.y + m.m[10] * p.z + m.m[14];
    float w = m.m[3] * p.x + m.m[7] * p.y + m.m[11] * p.z + m.m[15];
    if (wOut) *wOut = w;
    return {x, y, z};
}

} // namespace sam
