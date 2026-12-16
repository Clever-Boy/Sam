// Sam — Cube.h: Phase 1 lit-cube geometry (24 verts, 36 indices).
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

} // namespace sam
