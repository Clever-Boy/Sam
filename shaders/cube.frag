#version 450
// Sam Phase 1 cube fragment shader: bindless texture + one directional light.
// The bindless index arrives via push constants, uniform across the draw,
// so no non-uniform indexing is required (UHD 620 lacks it for some types).
layout(location = 0) in vec3 fragNormal;
layout(location = 1) in vec3 fragColor;
layout(location = 2) in vec2 fragUv;

layout(set = 0, binding = 0) uniform sampler2D bindless_textures[];

layout(push_constant) uniform Push {
    mat4 mvp;
    vec3 color;
    float textureIndex;
} push;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 texel = texture(bindless_textures[int(push.textureIndex + 0.5)], fragUv);
    vec3 n = normalize(fragNormal);
    vec3 lightDir = normalize(vec3(0.5, 0.8, 0.6));
    float diffuse = max(dot(n, lightDir), 0.0);
    vec3 lit = texel.rgb * fragColor * push.color * (0.25 + 0.75 * diffuse);
    outColor = vec4(lit, 1.0);
}
