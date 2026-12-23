// Sam Phase 3 cube shaders (MSL) — the Metal twin of cube.vert/cube.frag.
// Build (CMake does this): xcrun -sdk macosx metal -c cube.metal -o cube.air
//                          xcrun -sdk macosx metallib cube.air -o cube.metallib
// Bindless: the fragment shader receives the argument buffer as an array
// of one-texture structs; entry i is the 8-byte gpuResourceID the CPU
// wrote at byte offset 8*i (Metal 3 direct encoding, argument buffers
// tier 2). Index 0 is the null descriptor: a real 1x1 white dummy, same
// as Sam's Vulkan backend (Wicked uses a true null descriptor on DX12).
// Per-instance data (Phase 3) arrives as instanced vertex attributes
// (buffer 1, InstanceData 96 B); argument buffers index freely, so the
// per-instance bindless index needs no non-uniform qualifier on Metal.
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
    float3 pos    [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float3 color  [[attribute(2)]];
    float2 uv     [[attribute(3)]];
    float4 instanceMvp0 [[attribute(4)]];
    float4 instanceMvp1 [[attribute(5)]];
    float4 instanceMvp2 [[attribute(6)]];
    float4 instanceMvp3 [[attribute(7)]];
    float4 instanceColor [[attribute(8)]]; // rgb + alpha
    float instanceTextureIndex [[attribute(9)]]; // bindless index
};

struct VertexOut {
    float4 position [[position]];
    float3 normal;
    float4 color;
    float2 uv;
    float textureIndex [[flat]];
};

vertex VertexOut cubeVertex(VertexIn in [[stage_in]]) {
    float4x4 mvp = float4x4(in.instanceMvp0, in.instanceMvp1,
                            in.instanceMvp2, in.instanceMvp3);
    VertexOut out;
    out.position = mvp * float4(in.pos, 1.0);
    // Simplification kept from Phase 1: normal via MVP upper 3x3
    // (uniform scale only; demo scene scales uniformly).
    out.normal = float3x3(mvp[0].xyz, mvp[1].xyz, mvp[2].xyz) * in.normal;
    out.color = float4(in.color, 1.0) * in.instanceColor;
    out.uv = in.uv;
    out.textureIndex = in.instanceTextureIndex;
    return out;
}

struct BindlessEntry {
    texture2d<float> tex;
};

fragment float4 cubeFragment(VertexOut in [[stage_in]],
                             constant BindlessEntry* bindless [[buffer(1)]]) {
    constexpr sampler samp(coord::normalized, address::repeat, filter::linear);
    uint index = uint(in.textureIndex + 0.5);
    float4 texel = bindless[index].tex.sample(samp, in.uv);
    float3 n = normalize(in.normal);
    float3 lightDir = normalize(float3(0.5, 0.8, 0.6));
    float diffuse = max(dot(n, lightDir), 0.0);
    float3 lit = texel.rgb * in.color.rgb * (0.25 + 0.75 * diffuse);
    return float4(lit, in.color.a);
}

// Compute smoke test, run once at startup: proves the compute pipeline
// path (MTLComputePipelineState + dispatch + readback) that Forward+
// light culling (Lesson 9), the visibility buffer (Lessons 10-11) and
// the FFT ocean (Lesson 16) will use in later phases.
kernel void samSmoke(device uint* out [[buffer(0)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid == 0) out[0] = 42;
}
