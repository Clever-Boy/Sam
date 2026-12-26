// Sam Phase 4 shaders (MSL) — Metal twins of cube.vert/cube.frag +
// lightculling.comp. Build (CMake does this):
//   xcrun -sdk macosx metal -c cube.metal -o cube.air
//   xcrun -sdk macosx metallib cube.air -o cube.metallib
// Bindless: fragment buffer 1 is the argument buffer (array of
// one-texture structs; entry i = 8-byte gpuResourceID at offset 8*i,
// Metal 3 tier 2; index 0 = 1x1 white dummy = null descriptor).
// Forward+ buffers: vertex buffer 2 = FrameParams; fragment buffers
// 2/3/4/5 = FrameParams / lights / materials / entityTiles; compute
// buffers 0/1/2 = FrameParams / lights / entityTiles. Struct layouts
// match Lighting.h byte-for-byte (vec4 members only).
#include <metal_stdlib>
using namespace metal;

struct FrameParams {
    float4x4 viewProjection;
    float4x4 view;
    float4 cameraPosition; // xyz eye, w near
    float4 sunDirection;   // xyz to sun, w far
    float4 sunColor;
    float4 tileParams;     // tileCountX, tileCountY, screenW, screenH
    float4 cullParams;     // tan(fovY/2), aspect, lightCount, debugMode
};
struct ShaderLight {
    float4 positionRange;
    float4 colorIntensity;
    float4 directionCos; // w <= -1.5: point light
};
struct ShaderMaterial {
    float4 baseColor;
    uint4 indices; // albedo, emissive, normal, sampler bindless indices
    float4 params; // roughness, metalness, emissiveStrength, pad
};

struct VertexIn {
    float3 pos    [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float3 color  [[attribute(2)]];
    float2 uv     [[attribute(3)]];
    float4 instanceModel0 [[attribute(4)]];
    float4 instanceModel1 [[attribute(5)]];
    float4 instanceModel2 [[attribute(6)]];
    float4 instanceModel3 [[attribute(7)]];
    float4 instanceCenterRadius [[attribute(8)]];
    float instanceMaterialIndex [[attribute(9)]];
};

struct VertexOut {
    float4 position [[position]];
    float3 worldPos;
    float3 normal;
    float3 color;
    float2 uv;
    float materialIndex [[flat]];
};

vertex VertexOut cubeVertex(VertexIn in [[stage_in]],
                            constant FrameParams& frame [[buffer(2)]]) {
    float4x4 model = float4x4(in.instanceModel0, in.instanceModel1,
                              in.instanceModel2, in.instanceModel3);
    float4 world = model * float4(in.pos, 1.0);
    VertexOut out;
    out.position = frame.viewProjection * world;
    out.worldPos = world.xyz;
    out.normal = float3x3(model[0].xyz, model[1].xyz, model[2].xyz) * in.normal;
    out.color = in.color;
    out.uv = in.uv;
    out.materialIndex = in.instanceMaterialIndex;
    return out;
}

struct BindlessEntry {
    texture2d<float> tex;
};

// Wicked lightingHF.hlsli attenuation_pointlight.
static float attenuationPointLight(float dist, float range) {
    float ratio = dist / range;
    float window = max(0.0f, 1.0f - ratio * ratio * ratio * ratio);
    return window * window / max(dist * dist, 0.01f);
}

fragment float4 cubeFragment(VertexOut in [[stage_in]],
                             constant BindlessEntry* bindless [[buffer(1)]],
                             constant FrameParams& frame [[buffer(2)]],
                             constant ShaderLight* lights [[buffer(3)]],
                             constant ShaderMaterial* materials [[buffer(4)]],
                             constant uint* entityTiles [[buffer(5)]]) {
    constexpr sampler samp(coord::normalized, address::repeat, filter::linear);
    ShaderMaterial material = materials[uint(in.materialIndex + 0.5f)];
    float4 texel = bindless[material.indices.x].tex.sample(samp, in.uv);
    float3 albedo = texel.rgb * in.color * material.baseColor.rgb;
    float alpha = material.baseColor.a;
    float3 n = normalize(in.normal);
    float3 viewDir = normalize(frame.cameraPosition.xyz - in.worldPos);
    float roughness = material.params.x;

    // in.position.xy is the framebuffer pixel (origin top-left), the
    // same tile space the compute kernel bins into.
    uint2 tile = uint2(in.position.xy) / 32u;
    uint tilesX = uint(frame.tileParams.x);
    uint tilesY = uint(frame.tileParams.y);
    uint flatTile = tile.y * tilesX + tile.x;
    uint blockOffset = alpha < 0.999f ? tilesX * tilesY * 8u : 0u;
    if (frame.cullParams.w > 0.5f) { // tile heatmap debug (key T)
        uint count = 0u;
        for (uint b = 0u; b < 8u; ++b)
            count += uint(popcount(entityTiles[blockOffset + flatTile * 8u + b]));
        float heat = clamp(float(count) / 32.0f, 0.0f, 1.0f);
        return float4(heat, heat * heat, 1.0f - heat, 1.0f);
    }

    float3 lit = albedo * (0.10f + 0.08f * max(n.y, 0.0f));
    float3 sunDir = normalize(frame.sunDirection.xyz);
    float shininess = 2.0f / max(roughness * roughness, 0.01f);
    float sunDiffuse = max(dot(n, sunDir), 0.0f);
    float3 sunH = normalize(sunDir + viewDir);
    float sunSpec = pow(max(dot(n, sunH), 0.0f), shininess) *
                    (1.0f - roughness) * 0.5f;
    lit += albedo * frame.sunColor.rgb * sunDiffuse +
           frame.sunColor.rgb * sunSpec * 0.35f;

    // TiledLighting: only this tile's bucket bits (firstbitlow = ctz).
    uint lightCount = uint(frame.cullParams.z);
    for (uint b = 0u; b < 8u; ++b) {
        uint bucket = entityTiles[blockOffset + flatTile * 8u + b];
        while (bucket != 0u) {
            uint bit = uint(ctz(bucket));
            bucket &= bucket - 1u; // mask_entity
            uint i = b * 32u + bit;
            if (i >= lightCount) continue;
            ShaderLight light = lights[i];
            float3 toLight = light.positionRange.xyz - in.worldPos;
            float dist = length(toLight);
            if (dist > light.positionRange.w || dist < 1e-5f) continue;
            float3 l = toLight / dist;
            float cone = 1.0f;
            if (light.directionCos.w > -1.5f) { // spot
                float cosAngle = dot(-l, light.directionCos.xyz);
                cone = clamp((cosAngle - light.directionCos.w) /
                                 max(1.0f - light.directionCos.w, 1e-4f),
                             0.0f, 1.0f);
                if (cone <= 0.0f) continue;
            }
            float atten = attenuationPointLight(dist, light.positionRange.w) *
                          cone * light.colorIntensity.w;
            float diffuse = max(dot(n, l), 0.0f);
            float3 h = normalize(l + viewDir);
            float spec = pow(max(dot(n, h), 0.0f), shininess) *
                         (1.0f - roughness) * 0.5f;
            lit += (albedo * diffuse + float3(spec)) *
                   light.colorIntensity.rgb * atten;
        }
    }

    if (material.params.z > 0.0f) {
        float3 emissive =
            bindless[material.indices.y].tex.sample(samp, in.uv).rgb;
        lit += emissive * material.params.z;
    }
    return float4(lit, alpha);
}

// Forward+ light culling compute (Wicked lightCullingCS shape): one
// threadgroup per 32x32 tile, 8x8 threads, entities strided by 64 up
// to 256, atomic-or into 8 buckets x2 blocks. Plane math mirrors
// Lighting.h LightIntersectsTile exactly — keep in sync.
static bool lightIntersectsTile(float3 viewCenter, float radius, uint2 tile,
                               constant FrameParams& frame) {
    float depth = -viewCenter.z;
    if (depth + radius < frame.cameraPosition.w ||
        depth - radius > frame.sunDirection.w)
        return false;
    float screenW = frame.tileParams.z;
    float screenH = frame.tileParams.w;
    float px0 = float(tile.x * 32u);
    float px1 = min(px0 + 32.0f, screenW);
    float py0 = float(tile.y * 32u);
    float py1 = min(py0 + 32.0f, screenH);
    float tanHalfY = frame.cullParams.x;
    float tanHalfX = tanHalfY * frame.cullParams.y;
    float L = tanHalfX * (px0 / screenW * 2.0f - 1.0f);
    float R = tanHalfX * (px1 / screenW * 2.0f - 1.0f);
    float T = tanHalfY * (1.0f - py0 / screenH * 2.0f);
    float B = tanHalfY * (1.0f - py1 / screenH * 2.0f);
    if (dot(normalize(float3(1, 0, L)), viewCenter) < -radius) return false;
    if (dot(normalize(float3(-1, 0, -R)), viewCenter) < -radius) return false;
    if (dot(normalize(float3(0, 1, B)), viewCenter) < -radius) return false;
    if (dot(normalize(float3(0, -1, -T)), viewCenter) < -radius) return false;
    return true;
}

kernel void lightCulling(constant FrameParams& frame [[buffer(0)]],
                         constant ShaderLight* lights [[buffer(1)]],
                         device atomic_uint* entityTiles [[buffer(2)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint threadIndex [[thread_index_in_threadgroup]]) {
    uint tilesX = uint(frame.tileParams.x);
    uint tilesY = uint(frame.tileParams.y);
    if (tile.x >= tilesX || tile.y >= tilesY) return;
    uint flatTile = tile.y * tilesX + tile.x;
    if (threadIndex < 8u) {
        atomic_store_explicit(&entityTiles[flatTile * 8u + threadIndex], 0u,
                              memory_order_relaxed);
        atomic_store_explicit(
            &entityTiles[(tilesX * tilesY + flatTile) * 8u + threadIndex], 0u,
            memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    uint lightCount = min(uint(frame.cullParams.z), 256u);
    for (uint i = threadIndex; i < lightCount; i += 64u) {
        ShaderLight light = lights[i];
        float3 viewCenter =
            (frame.view * float4(light.positionRange.xyz, 1.0f)).xyz;
        if (lightIntersectsTile(viewCenter, light.positionRange.w, tile, frame)) {
            uint bit = 1u << (i % 32u);
            atomic_fetch_or_explicit(&entityTiles[flatTile * 8u + i / 32u], bit,
                                     memory_order_relaxed);
            atomic_fetch_or_explicit(
                &entityTiles[(tilesX * tilesY + flatTile) * 8u + i / 32u], bit,
                memory_order_relaxed);
        }
    }
}

// Compute smoke test, run once at startup (Phase 2): dispatch + readback
// must read 42. Kept as the canary for the compute path Phase 4 uses.
kernel void samSmoke(device uint* out [[buffer(0)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid == 0) out[0] = 42;
}
