// Sam Phase 2 cube shaders (MSL) — the Metal twin of cube.vert/cube.frag.
// Build (CMake does this): xcrun -sdk macosx metal -c cube.metal -o cube.air
//                          xcrun -sdk macosx metallib cube.air -o cube.metallib
// Bindless: the fragment shader receives the argument buffer as an array
// of one-texture structs; entry i is the 8-byte gpuResourceID the CPU
// wrote at byte offset 8*i (Metal 3 direct encoding, argument buffers
// tier 2). Index 0 is the null descriptor: a real 1x1 white dummy, same
// as Sam's Vulkan backend (Wicked uses a true null descriptor on DX12).
#include <metal_stdlib>
using namespace metal;

struct Push {
    float4x4 mvp;
    packed_float3 color; // packed: matches C++ PushConstants layout (80 B)
    float textureIndex;  // bindless index, uniform per draw
};

struct VertexIn {
    float3 pos    [[attribute(0)]];
    float3 normal [[attribute(1)]];
    float3 color  [[attribute(2)]];
    float2 uv     [[attribute(3)]];
};

struct VertexOut {
    float4 position [[position]];
    float3 normal;
    float3 color;
    float2 uv;
};

vertex VertexOut cubeVertex(VertexIn in [[stage_in]],
                            constant Push& push [[buffer(1)]]) {
    VertexOut out;
    out.position = push.mvp * float4(in.pos, 1.0);
    // Phase 1 simplification, kept: normal via MVP upper 3x3 (uniform scale).
    out.normal = float3x3(push.mvp[0].xyz, push.mvp[1].xyz, push.mvp[2].xyz) * in.normal;
    out.color = in.color;
    out.uv = in.uv;
    return out;
}

struct BindlessEntry {
    texture2d<float> tex;
};

fragment float4 cubeFragment(VertexOut in [[stage_in]],
                             constant Push& push [[buffer(0)]],
                             constant BindlessEntry* bindless [[buffer(1)]]) {
    constexpr sampler samp(coord::normalized, address::repeat, filter::linear);
    uint index = uint(push.textureIndex + 0.5);
    float4 texel = bindless[index].tex.sample(samp, in.uv);
    float3 n = normalize(in.normal);
    float3 lightDir = normalize(float3(0.5, 0.8, 0.6));
    float diffuse = max(dot(n, lightDir), 0.0);
    float3 lit = texel.rgb * in.color * push.color * (0.25 + 0.75 * diffuse);
    return float4(lit, 1.0);
}

// Compute smoke test, run once at startup: proves the compute pipeline
// path (MTLComputePipelineState + dispatch + readback) that Forward+
// light culling (Lesson 9), the visibility buffer (Lessons 10-11) and
// the FFT ocean (Lesson 16) will use in later phases.
kernel void samSmoke(device uint* out [[buffer(0)]],
                     uint tid [[thread_position_in_grid]]) {
    if (tid == 0) out[0] = 42;
}
