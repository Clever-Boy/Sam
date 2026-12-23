// Sam — Cube.h: Phase 1 lit-cube geometry (24 verts, 36 indices) +
// Phase 3 pyramid (second mesh so instanced batching has two meshes
// to group; 16 verts, 18 indices).
#pragma once
#include "GraphicsDevice.h"
#include <array>

namespace sam {

inline std::array<Vertex, 24> MakeCubeVertices() {
    // One quad per face so each face carries its own flat normal.
    struct Face { float n[3]; float c[3]; float v[4][3]; };
    const float h = 0.5f;
    const Face faces[6] = {
        {{0, 0, 1},  {1, 1, 1}, {{-h,-h, h},{ h,-h, h},{ h, h, h},{-h, h, h}}}, // +Z
        {{0, 0,-1},  {1, 1, 1}, {{ h,-h,-h},{-h,-h,-h},{-h, h,-h},{ h, h,-h}}}, // -Z
        {{1, 0, 0},  {1, 1, 1}, {{ h,-h, h},{ h,-h,-h},{ h, h,-h},{ h, h, h}}}, // +X
        {{-1, 0, 0}, {1, 1, 1}, {{-h,-h,-h},{-h,-h, h},{-h, h, h},{-h, h,-h}}}, // -X
        {{0, 1, 0},  {1, 1, 1}, {{-h, h, h},{ h, h, h},{ h, h,-h},{-h, h,-h}}}, // +Y
        {{0,-1, 0},  {1, 1, 1}, {{-h,-h,-h},{ h,-h,-h},{ h,-h, h},{-h,-h, h}}}, // -Y
    };
    std::array<Vertex, 24> verts{};
    for (int f = 0; f < 6; ++f)
        for (int i = 0; i < 4; ++i) {
            Vertex& v = verts[f * 4 + i];
            for (int k = 0; k < 3; ++k) {
                v.pos[k] = faces[f].v[i][k];
                v.normal[k] = faces[f].n[k];
                v.color[k] = faces[f].c[k];
            }
            v.uv[0] = (i == 1 || i == 2) ? 1.0f : 0.0f;
            v.uv[1] = (i >= 2) ? 1.0f : 0.0f;
        }
    return verts;
}
inline std::array<uint32_t, 36> MakeCubeIndices() {
    std::array<uint32_t, 36> idx{};
    for (uint32_t f = 0; f < 6; ++f) {
        uint32_t b = f * 4;
        uint32_t tri[6] = {b, b + 1, b + 2, b, b + 2, b + 3};
        for (int i = 0; i < 6; ++i) idx[f * 6 + i] = tri[i];
    }
    return idx;
}


// Square pyramid: apex + 4 base corners, flat-shaded (one quad of verts
// per side face, base as one quad). Winding CCW from outside, matching
// the cube (Vulkan CLOCKWISE front face after the y-flip, Metal CCW).
inline std::array<Vertex, 16> MakePyramidVertices() {
    const float h = 0.5f;
    const float apex[3] = {0, h, 0};
    const float base[4][3] = {{-h,-h, h},{ h,-h, h},{ h,-h,-h},{-h,-h,-h}};
    std::array<Vertex, 16> verts{};
    auto setVert = [&](int i, const float pos[3], Vec3 n, float u, float v) {
        Vertex& vt = verts[i];
        vt.pos[0] = pos[0]; vt.pos[1] = pos[1]; vt.pos[2] = pos[2];
        vt.normal[0] = n.x; vt.normal[1] = n.y; vt.normal[2] = n.z;
        vt.color[0] = vt.color[1] = vt.color[2] = 1.0f;
        vt.uv[0] = u; vt.uv[1] = v;
    };
    for (int f = 0; f < 4; ++f) {
        const float* a = base[f];
        const float* b = base[(f + 1) % 4];
        Vec3 pa{a[0], a[1], a[2]}, pb{b[0], b[1], b[2]}, pt{apex[0], apex[1], apex[2]};
        Vec3 n = Normalize(Cross(pb - pa, pt - pa));
        setVert(f * 3 + 0, a, n, 0, 0);
        setVert(f * 3 + 1, b, n, 1, 0);
        setVert(f * 3 + 2, apex, n, 0.5f, 1);
    }
    // Base quad (normal -Y), verts 12-15.
    setVert(12, base[0], {0, -1, 0}, 0, 0);
    setVert(13, base[3], {0, -1, 0}, 0, 1);
    setVert(14, base[2], {0, -1, 0}, 1, 1);
    setVert(15, base[1], {0, -1, 0}, 1, 0);
    return verts;
}
inline std::array<uint32_t, 18> MakePyramidIndices() {
    std::array<uint32_t, 18> idx{};
    for (uint32_t f = 0; f < 4; ++f) {
        idx[f * 3 + 0] = f * 3 + 0;
        idx[f * 3 + 1] = f * 3 + 1;
        idx[f * 3 + 2] = f * 3 + 2;
    }
    uint32_t base[6] = {12, 13, 14, 12, 14, 15};
    for (int i = 0; i < 6; ++i) idx[12 + i] = base[i];
    return idx;
}

} // namespace sam
