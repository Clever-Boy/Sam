// Sam — Lighting.h (Phase 4a: Lesson 9 extraction + material bundles)
// Forward+ tiled light culling, mirroring Wicked Engine's
// shaders/lightCullingCS.hlsl + ShaderInterop_Renderer.h constants:
//   SHADER_ENTITY_COUNT = 256, SHADER_ENTITY_TILE_BUCKET_COUNT = 8
//   (8 x uint32 bit buckets = 256 entities), TILED_CULLING_BLOCKSIZE = 32
//   (32x32-pixel tiles), THREADSIZE = 8 (8x8 compute threads per tile),
//   one entityTiles buffer with an opaque block + a transparent block.
// The pixel shader (Wicked: TiledLighting in shadingHF.hlsli) iterates
// only its own tile's buckets via firstbitlow + mask_entity. Directional
// lights are never culled (Wicked keeps them outside the entity range).
//
// Sam simplifications vs Wicked, named:
//  - Entities are lights only (Wicked merges probes+decals and
//    lights+forces into the same buckets; probes land in Phase 5).
//  - No 2.5D depth mask (Harada 2012, 32 slices): Sam has no depth
//    prepass yet, so tile tests are frustum-plane vs sphere only.
//    False positives only, never false negatives.
//  - Opaque and transparent blocks receive identical buckets (Wicked
//    culls them against different depth ranges).
//  - The CPU mirror below (CullLightsCPU) is the reference the GPU
//    kernels (lightculling.comp / cube.metal lightCulling) must match;
//    it also feeds the per-second stats line. Shading itself is GPU.
//  - Materials are per-instance index bundles (Wicked:
//    ObjectPushConstants.materialIndex per subset into a bindless
//    ShaderMaterial array; Sam: materialIndex per instance, same idea).
#pragma once
#include "Math.h"
#include "Scene.h"
#include <cmath>
#include <cstdint>
#include <vector>

namespace sam {

// Wicked ShaderInterop_Renderer.h constants, verbatim values.
inline constexpr uint32_t SHADER_ENTITY_COUNT = 256;
inline constexpr uint32_t SHADER_ENTITY_TILE_BUCKET_COUNT = 8;
inline constexpr uint32_t TILED_CULLING_BLOCKSIZE = 32;
inline constexpr uint32_t TILED_CULLING_THREADSIZE = 8;
// Wicked visibility buffer (Lesson 10): 8x8 analyze tiles.
inline constexpr uint32_t VISIBILITY_BLOCKSIZE = 8;

inline uint32_t TileCount(uint32_t pixels) {
    return (pixels + TILED_CULLING_BLOCKSIZE - 1) / TILED_CULLING_BLOCKSIZE;
}
// entityTiles size in uint32: tiles * buckets * 2 blocks (opaque +
// transparent), Wicked's CreateTiledLightResources formula shape.
inline uint32_t EntityTilesSize(uint32_t tilesX, uint32_t tilesY) {
    return tilesX * tilesY * SHADER_ENTITY_TILE_BUCKET_COUNT * 2;
}

// ------------------------------------------------------------ GPU structs
// Layouts shared byte-for-byte with GLSL (std430) and MSL. vec4/uvec4
// members only, so no padding surprises on any backend.
struct ShaderLight {
    float positionRange[4];   // xyz world position, w = range (cull radius)
    float colorIntensity[4];  // rgb color, w = intensity
    float directionCos[4];    // xyz spot direction, w = cos(outer cone);
                              // w <= -1.5 means point light (no cone)
};
static_assert(sizeof(ShaderLight) == 48);

// Material as a bindless index bundle (Lesson 4's promise): the shader
// reads indices, never binds textures per draw. Index 0 = null
// descriptor (white dummy) for any unset map.
struct ShaderMaterial {
    float baseColor[4];       // rgb tint, a = alpha (transparent queue)
    uint32_t indices[4];      // albedo, emissive, normal, sampler bindless idx
    float params[4];          // roughness, metalness, emissiveStrength, pad
};
static_assert(sizeof(ShaderMaterial) == 48);

struct FrameParams {
    Mat4 viewProjection;
    Mat4 view;
    float cameraPosition[4];  // xyz eye, w = near plane
    float sunDirection[4];    // xyz direction TO the sun, w = far plane
    float sunColor[4];        // rgb * intensity, w unused
    float tileParams[4];      // tileCountX, tileCountY, screenW, screenH
    float cullParams[4];      // tan(fovY/2), aspect, lightCount, debugMode
};
static_assert(sizeof(FrameParams) == 208);

// ------------------------------------------------------- tile sphere test
// One tile = a frustum through the camera: 4 planes through the view
// origin. View space: camera looks down -Z, x right, y up, depth d=-z.
// Tile pixel rect -> NDC edges -> plane coefficients L/R/T/B where the
// boundary is x = L*d etc. Inside tests (signed distance >= -radius):
//   left:   x + L*z >= 0    right: -x - R*z >= 0
//   bottom: y + B*z >= 0    top:   -y - T*z >= 0
// (z is negative in front, hence the signs.) The GPU kernels contain
// this exact math; keep them in sync.
inline bool LightIntersectsTile(Vec3 viewCenter, float radius,
                                uint32_t tileX, uint32_t tileY,
                                float screenW, float screenH,
                                float tanHalfFovY, float aspect,
                                float zNear, float zFar) {
    float depth = -viewCenter.z;
    if (depth + radius < zNear || depth - radius > zFar) return false;
    float px0 = float(tileX * TILED_CULLING_BLOCKSIZE);
    float px1 = std::min(px0 + float(TILED_CULLING_BLOCKSIZE), screenW);
    float py0 = float(tileY * TILED_CULLING_BLOCKSIZE); // y down from top
    float py1 = std::min(py0 + float(TILED_CULLING_BLOCKSIZE), screenH);
    float tanHalfFovX = tanHalfFovY * aspect;
    float L = tanHalfFovX * (px0 / screenW * 2.0f - 1.0f);
    float R = tanHalfFovX * (px1 / screenW * 2.0f - 1.0f);
    float T = tanHalfFovY * (1.0f - py0 / screenH * 2.0f); // top edge, y up
    float B = tanHalfFovY * (1.0f - py1 / screenH * 2.0f);
    auto plane = [&](float nx, float ny, float nz) {
        float inv = 1.0f / std::sqrt(nx * nx + ny * ny + nz * nz);
        return (nx * viewCenter.x + ny * viewCenter.y + nz * viewCenter.z) * inv >=
               -radius;
    };
    return plane(1, 0, L) && plane(-1, 0, -R) && plane(0, 1, B) &&
           plane(0, -1, -T);
}

// CPU mirror of the compute kernel: fills entityTiles (opaque block then
// transparent block, identical in Sam — see header note). Light i sets
// bit i%32 of bucket i/32 in every tile its range sphere touches.
inline std::vector<uint32_t> CullLightsCPU(const FrameParams& params,
                                           const std::vector<ShaderLight>& lights) {
    uint32_t tilesX = (uint32_t)params.tileParams[0];
    uint32_t tilesY = (uint32_t)params.tileParams[1];
    std::vector<uint32_t> tiles(EntityTilesSize(tilesX, tilesY), 0);
    uint32_t count = std::min<uint32_t>((uint32_t)lights.size(), SHADER_ENTITY_COUNT);
    for (uint32_t ty = 0; ty < tilesY; ++ty)
        for (uint32_t tx = 0; tx < tilesX; ++tx) {
            uint32_t flat = ty * tilesX + tx;
            for (uint32_t i = 0; i < count; ++i) {
                const ShaderLight& light = lights[i];
                Vec3 world{light.positionRange[0], light.positionRange[1],
                           light.positionRange[2]};
                Vec3 viewCenter = TransformPoint(params.view, world);
                if (LightIntersectsTile(viewCenter, light.positionRange[3], tx, ty,
                                        params.tileParams[2], params.tileParams[3],
                                        params.cullParams[0], params.cullParams[1],
                                        params.cameraPosition[3],
                                        params.sunDirection[3])) {
                    uint32_t bit = 1u << (i % 32);
                    tiles[flat * SHADER_ENTITY_TILE_BUCKET_COUNT + i / 32] |= bit;
                    tiles[(tilesX * tilesY + flat) * SHADER_ENTITY_TILE_BUCKET_COUNT +
                          i / 32] |= bit; // transparent block
                }
            }
        }
    return tiles;
}

struct TileStats {
    uint32_t totalEntries = 0; // sum of popcounts, opaque block
    uint32_t maxPerTile = 0;
    float avgPerTile = 0;
};
inline TileStats ComputeTileStats(const std::vector<uint32_t>& tiles,
                                  uint32_t tilesX, uint32_t tilesY) {
    TileStats stats;
    for (uint32_t t = 0; t < tilesX * tilesY; ++t) {
        uint32_t n = 0;
        for (uint32_t b = 0; b < SHADER_ENTITY_TILE_BUCKET_COUNT; ++b) {
            uint32_t bucket = tiles[t * SHADER_ENTITY_TILE_BUCKET_COUNT + b];
            while (bucket) { bucket &= bucket - 1; ++n; }
        }
        stats.totalEntries += n;
        stats.maxPerTile = std::max(stats.maxPerTile, n);
    }
    if (tilesX != 0 && tilesY != 0) stats.avgPerTile = float(stats.totalEntries) / float(tilesX * tilesY);
    return stats;
}

// ------------------------------------------------------------- shading
// Wicked lightingHF.hlsli attenuation_pointlight, verbatim shape:
// window = saturate(1 - (d/range)^4)^2, falloff = window / d^2.
inline float AttenuationPointLight(float dist, float range) {
    float ratio = dist / range;
    float window = std::max(0.0f, 1.0f - ratio * ratio * ratio * ratio);
    return window * window / std::max(dist * dist, 0.01f);
}

// CPU mirror of the fragment TiledLighting loop (diffuse + Blinn spec),
// so checks can prove tiled == naive when the tile contains every light
// that reaches the point. The GPU version adds the sun + ambient terms.
inline Vec3 ShadePointLights(Vec3 worldPos, Vec3 normal, Vec3 viewDir,
                             float roughness,
                             const std::vector<ShaderLight>& lights,
                             const uint32_t* buckets /*8, or nullptr = all*/) {
    Vec3 sum{0, 0, 0};
    auto shadeOne = [&](uint32_t i) {
        const ShaderLight& light = lights[i];
        Vec3 toLight{light.positionRange[0] - worldPos.x,
                     light.positionRange[1] - worldPos.y,
                     light.positionRange[2] - worldPos.z};
        float dist = Length(toLight);
        if (dist > light.positionRange[3] || dist < 1e-5f) return;
        Vec3 l = toLight * (1.0f / dist);
        float cone = 1.0f;
        if (light.directionCos[3] > -1.5f) { // spot
            Vec3 dir{light.directionCos[0], light.directionCos[1],
                     light.directionCos[2]};
            float cosAngle = Dot(l * -1.0f, dir);
            cone = std::clamp((cosAngle - light.directionCos[3]) /
                                  std::max(1.0f - light.directionCos[3], 1e-4f),
                              0.0f, 1.0f);
            if (cone <= 0.0f) return;
        }
        float atten = AttenuationPointLight(dist, light.positionRange[3]) * cone *
                      light.colorIntensity[3];
        float diffuse = std::max(Dot(normal, l), 0.0f);
        Vec3 h = Normalize(l + viewDir);
        float shininess = 2.0f / std::max(roughness * roughness, 0.01f);
        float spec = std::pow(std::max(Dot(normal, h), 0.0f), shininess) *
                     (1.0f - roughness) * 0.5f;
        float s = atten * (diffuse + spec);
        sum.x += light.colorIntensity[0] * s;
        sum.y += light.colorIntensity[1] * s;
        sum.z += light.colorIntensity[2] * s;
    };
    if (!buckets) {
        for (uint32_t i = 0; i < lights.size() && i < SHADER_ENTITY_COUNT; ++i)
            shadeOne(i);
    } else {
        // firstbitlow loop, ascending entity order (Wicked's iterator).
        for (uint32_t b = 0; b < SHADER_ENTITY_TILE_BUCKET_COUNT; ++b) {
            uint32_t bucket = buckets[b];
            while (bucket) {
                uint32_t bit = 0;
                while (((bucket >> bit) & 1u) == 0) ++bit; // firstbitlow
                bucket &= bucket - 1;                      // mask_entity
                uint32_t i = b * 32 + bit;
                if (i < lights.size()) shadeOne(i);
            }
        }
    }
    return sum;
}

// ------------------------------------------------- visibility buffer core
// Lesson 10 reference core, integrated now; the GPU prepass/analyze/
// resolve/shade passes are Phase 4b (split logged in the progress log —
// a debug-color toggle would not be a visibility buffer, so Sam does
// not fake one). Wicked packs PrimitiveID as 25-bit meshletIndex +
// 7-bit meshletPrimitiveIndex (globals.hlsli); Sam has no meshlets yet,
// so the 25-bit field holds the instance index — same 32-bit shape,
// same 4 B/px ID buffer (format_idbuffer = R32_UINT in Wicked).
inline uint32_t PackPrimitiveID(uint32_t instanceIndex, uint32_t triangleIndex) {
    return ((instanceIndex & 0x1FFFFFFu) << 7) | (triangleIndex & 0x7Fu);
}
inline uint32_t UnpackInstanceIndex(uint32_t primitiveID) { return primitiveID >> 7; }
inline uint32_t UnpackTriangleIndex(uint32_t primitiveID) { return primitiveID & 0x7Fu; }
inline constexpr uint32_t PRIMITIVE_ID_SKY = 0xFFFFFFFFu;

struct VisibilityAnalyzeResult {
    uint32_t tileCount = 0;
    uint32_t uniformTiles = 0;   // one PrimitiveID across the 8x8 tile
    uint32_t divergentTiles = 0; // mixed: shade path re-reads the ID buffer
    uint32_t skyTiles = 0;
};
// Wicked visibility_analyzeCS.hlsl: one group per 8x8 tile, uniform iff
// WaveActiveAllTrue(id == first). CPU twin over a packed ID buffer.
inline VisibilityAnalyzeResult AnalyzeVisibilityTiles(const std::vector<uint32_t>& ids,
                                                      uint32_t width, uint32_t height) {
    VisibilityAnalyzeResult result;
    uint32_t tilesX = (width + VISIBILITY_BLOCKSIZE - 1) / VISIBILITY_BLOCKSIZE;
    uint32_t tilesY = (height + VISIBILITY_BLOCKSIZE - 1) / VISIBILITY_BLOCKSIZE;
    result.tileCount = tilesX * tilesY;
    for (uint32_t ty = 0; ty < tilesY; ++ty)
        for (uint32_t tx = 0; tx < tilesX; ++tx) {
            uint32_t first = PRIMITIVE_ID_SKY;
            bool uniform = true, allSky = true;
            for (uint32_t y = 0; y < VISIBILITY_BLOCKSIZE; ++y)
                for (uint32_t x = 0; x < VISIBILITY_BLOCKSIZE; ++x) {
                    uint32_t px = std::min(tx * VISIBILITY_BLOCKSIZE + x, width - 1);
                    uint32_t py = std::min(ty * VISIBILITY_BLOCKSIZE + y, height - 1);
                    uint32_t id = ids[py * width + px];
                    if (first == PRIMITIVE_ID_SKY && allSky) first = id;
                    if (id != PRIMITIVE_ID_SKY) allSky = false;
                    if (id != first) uniform = false;
                }
            if (allSky) ++result.skyTiles;
            else if (uniform) ++result.uniformTiles;
            else ++result.divergentTiles;
        }
    return result;
}

// ------------------------------------------------------------ demo lights
// 128 point lights in a 8x4x4 lattice over the Phase 3 field + the sun
// (directional, never culled). Deterministic; main animates a bob.
inline std::vector<ShaderLight> BuildDemoLights() {
    std::vector<ShaderLight> lights;
    for (int iz = 0; iz < 4; ++iz)
        for (int iy = 0; iy < 4; ++iy)
            for (int ix = 0; ix < 8; ++ix) {
                int i = (iz * 4 + iy) * 8 + ix;
                ShaderLight light{};
                light.positionRange[0] = (ix - 3.5f) * 6.0f;
                light.positionRange[1] = 2.5f + iy * 2.0f;
                light.positionRange[2] = (iz - 1.5f) * 12.0f;
                light.positionRange[3] = 9.0f; // range = cull sphere radius
                light.colorIntensity[0] = 0.4f + 0.6f * std::fabs(std::sin(i * 0.37f));
                light.colorIntensity[1] = 0.4f + 0.6f * std::fabs(std::sin(i * 0.53f + 1.0f));
                light.colorIntensity[2] = 0.4f + 0.6f * std::fabs(std::sin(i * 0.71f + 2.0f));
                light.colorIntensity[3] = 14.0f; // intensity (1/d^2 falloff)
                light.directionCos[3] = -2.0f;   // point light, no cone
                lights.push_back(light);
            }
    return lights;
}

// Scene materials -> GPU index bundles.
inline std::vector<ShaderMaterial> BuildShaderMaterials(const Scene& scene) {
    std::vector<ShaderMaterial> out;
    for (const Material& m : scene.materials) {
        ShaderMaterial sm{};
        sm.baseColor[0] = m.baseColor[0];
        sm.baseColor[1] = m.baseColor[1];
        sm.baseColor[2] = m.baseColor[2];
        sm.baseColor[3] = m.baseColor[3];
        sm.indices[0] = m.albedoIndex;
        sm.indices[1] = m.emissiveIndex;
        sm.indices[2] = m.normalIndex;
        sm.indices[3] = 0; // sampler index (one sampler in Sam so far)
        sm.params[0] = m.roughness;
        sm.params[1] = m.metalness;
        sm.params[2] = m.emissiveStrength;
        out.push_back(sm);
    }
    return out;
}

} // namespace sam
