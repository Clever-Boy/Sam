#version 450
// Sam Phase 1 cube vertex shader. Compile: glslangValidator -V cube.vert -o cube.vert.spv
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inColor;
layout(location = 3) in vec2 inUv;

layout(push_constant) uniform Push {
    mat4 mvp;
    vec3 color;
    float textureIndex; // bindless index
} push;

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec3 fragColor;
layout(location = 2) out vec2 fragUv;

void main() {
    gl_Position = push.mvp * vec4(inPos, 1.0);
    // Phase 1 simplification: normal via MVP upper 3x3 (uniform scale only).
    fragNormal = mat3(push.mvp) * inNormal;
    fragColor = inColor;
    fragUv = inUv;
}
