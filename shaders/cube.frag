#version 450
#extension GL_EXT_nonuniform_qualifier : enable
// Sam Phase 3 fragment shader: bindless texture + one directional
// light. The bindless index now arrives per instance (flat varying),
// so indexing is non-uniform across the draw: nonuniformEXT marks it.
// Sampled-image non-uniform indexing is supported on UHD 620-class
// hardware (uniform buffers / storage images are not — Sam avoids
// those); the device enables shaderSampledImageArrayNonUniformIndexing
// when present and main falls back to index 0 when it is not.
layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec4 fragColor;
layout(location = 2) in vec2 fragUv;
layout(location = 3) in flat float fragTextureIndex;

layout(set = 0, binding = 0) uniform sampler2D bindless_textures[];

layout(location = 0) out vec4 outColor;

void main() {
    vec4 texel = texture(
        bindless_textures[nonuniformEXT(int(fragTextureIndex + 0.5))], fragUv);
    vec3 n = normalize(fragNormal);
    vec3 lightDir = normalize(vec3(0.5, 0.8, 0.6));
    float diffuse = max(dot(n, lightDir), 0.0);
    vec3 lit = texel.rgb * fragColor.rgb * (0.25 + 0.75 * diffuse);
    outColor = vec4(lit, fragColor.a);
}
