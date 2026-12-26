#version 450
#extension GL_EXT_nonuniform_qualifier : enable
// Sam Phase 4 fragment shader: Forward+ TiledLighting (Wicked
// shadingHF.hlsli shape). The compute kernel (lightculling.comp) binned
// up to 256 lights into 8 uint32 buckets per 32x32 tile; this shader
// iterates only its own tile's buckets with findLSB (firstbitlow) and
// bucket &= bucket - 1 (mask_entity). The directional sun is never
// culled. Materials are bindless index bundles (binding 2): albedo /
// emissive / normal indices into bindless_textures[] (binding 4),
// sampled non-uniformly (per-instance material).
layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec3 fragColor;
layout(location = 3) in vec2 fragUv;
layout(location = 4) in flat float fragMaterialIndex;

layout(set = 0, binding = 4) uniform sampler2D bindless_textures[];
layout(std430, set = 0, binding = 0) readonly buffer FrameParamsBuffer {
    mat4 viewProjection;
    mat4 view;
    vec4 cameraPosition;
    vec4 sunDirection;
    vec4 sunColor;
    vec4 tileParams;
    vec4 cullParams;
} frame;
struct ShaderLight {
    vec4 positionRange;
    vec4 colorIntensity;
    vec4 directionCos; // w <= -1.5: point light
};
layout(std430, set = 0, binding = 1) readonly buffer LightsBuffer {
    ShaderLight lights[];
};
struct ShaderMaterial {
    vec4 baseColor;
    uvec4 indices; // albedo, emissive, normal, sampler
    vec4 params;   // roughness, metalness, emissiveStrength, pad
};
layout(std430, set = 0, binding = 2) readonly buffer MaterialsBuffer {
    ShaderMaterial materials[];
};
layout(std430, set = 0, binding = 3) readonly buffer EntityTilesBuffer {
    uint entityTiles[]; // opaque block, then transparent block
};

layout(location = 0) out vec4 outColor;

// Wicked lightingHF.hlsli attenuation_pointlight.
float attenuationPointLight(float dist, float range) {
    float ratio = dist / range;
    float window = max(0.0, 1.0 - ratio * ratio * ratio * ratio);
    return window * window / max(dist * dist, 0.01);
}

void main() {
    ShaderMaterial material = materials[int(fragMaterialIndex + 0.5)];
    vec4 texel = texture(
        bindless_textures[nonuniformEXT(int(material.indices.x))], fragUv);
    vec3 albedo = texel.rgb * fragColor * material.baseColor.rgb;
    float alpha = material.baseColor.a;
    vec3 n = normalize(fragNormal);
    vec3 viewDir = normalize(frame.cameraPosition.xyz - fragWorldPos);
    float roughness = material.params.x;

    uvec2 tile = uvec2(gl_FragCoord.xy) / 32u;
    uint tilesX = uint(frame.tileParams.x);
    uint tilesY = uint(frame.tileParams.y);
    uint flatTile = tile.y * tilesX + tile.x;
    uint blockOffset = alpha < 0.999 ? tilesX * tilesY * 8u : 0u;
    // Tile debug (key T): heatmap of lights binned into this tile —
    // the direct visual proof the compute culling ran.
    if (frame.cullParams.w > 0.5) {
        uint count = 0u;
        for (uint b = 0u; b < 8u; ++b)
            count += uint(bitCount(entityTiles[blockOffset + flatTile * 8u + b]));
        float heat = clamp(float(count) / 32.0, 0.0, 1.0);
        outColor = vec4(heat, heat * heat, 1.0 - heat, 1.0);
        return;
    }

    // Ambient hemisphere + sun (directional: never tile-culled).
    vec3 lit = albedo * (0.10 + 0.08 * max(n.y, 0.0));
    vec3 sunDir = normalize(frame.sunDirection.xyz);
    float sunDiffuse = max(dot(n, sunDir), 0.0);
    vec3 sunH = normalize(sunDir + viewDir);
    float shininess = 2.0 / max(roughness * roughness, 0.01);
    float sunSpec = pow(max(dot(n, sunH), 0.0), shininess) *
                    (1.0 - roughness) * 0.5;
    lit += albedo * frame.sunColor.rgb * sunDiffuse +
           frame.sunColor.rgb * sunSpec * 0.35;

    // TiledLighting: only this tile's bucket bits.
    uint lightCount = uint(frame.cullParams.z);
    for (uint b = 0u; b < 8u; ++b) {
        uint bucket = entityTiles[blockOffset + flatTile * 8u + b];
        while (bucket != 0u) {
            uint bit = uint(findLSB(bucket)); // firstbitlow
            bucket &= bucket - 1u;            // mask_entity
            uint i = b * 32u + bit;
            if (i >= lightCount) continue;
            ShaderLight light = lights[i];
            vec3 toLight = light.positionRange.xyz - fragWorldPos;
            float dist = length(toLight);
            if (dist > light.positionRange.w || dist < 1e-5) continue;
            vec3 l = toLight / dist;
            float cone = 1.0;
            if (light.directionCos.w > -1.5) { // spot
                float cosAngle = dot(-l, light.directionCos.xyz);
                cone = clamp((cosAngle - light.directionCos.w) /
                                 max(1.0 - light.directionCos.w, 1e-4),
                             0.0, 1.0);
                if (cone <= 0.0) continue;
            }
            float atten = attenuationPointLight(dist, light.positionRange.w) *
                          cone * light.colorIntensity.w;
            float diffuse = max(dot(n, l), 0.0);
            vec3 h = normalize(l + viewDir);
            float spec = pow(max(dot(n, h), 0.0), shininess) *
                         (1.0 - roughness) * 0.5;
            lit += (albedo * diffuse + vec3(spec)) *
                   light.colorIntensity.rgb * atten;
        }
    }

    if (material.params.z > 0.0) {
        vec3 emissive = texture(
            bindless_textures[nonuniformEXT(int(material.indices.y))], fragUv).rgb;
        lit += emissive * material.params.z;
    }
    outColor = vec4(lit, alpha);
}
