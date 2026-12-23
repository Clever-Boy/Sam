#version 450
#extension GL_EXT_nonuniform_qualifier : enable
// Sam Phase 3 vertex shader: per-instance data as instanced attributes
// (locations 4-9, InstanceData 96 B). Wicked instead indirects through
// ShaderMeshInstancePointer into a bindless ShaderMeshInstance array;
// Sam gathers in pointer order on the CPU (named simplification).
// Compile: glslangValidator -V cube.vert -o cube.vert.spv
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inColor;
layout(location = 3) in vec2 inUv;
layout(location = 4) in vec4 inInstanceMvp0;
layout(location = 5) in vec4 inInstanceMvp1;
layout(location = 6) in vec4 inInstanceMvp2;
layout(location = 7) in vec4 inInstanceMvp3;
layout(location = 8) in vec4 inInstanceColor; // rgb + alpha
layout(location = 9) in float inInstanceTextureIndex; // bindless index

layout(location = 0) out vec3 fragNormal;
layout(location = 1) out vec4 fragColor;
layout(location = 2) out vec2 fragUv;
layout(location = 3) out flat float fragTextureIndex;

void main() {
    mat4 mvp = mat4(inInstanceMvp0, inInstanceMvp1, inInstanceMvp2, inInstanceMvp3);
    gl_Position = mvp * vec4(inPos, 1.0);
    // Simplification kept from Phase 1: normal via MVP upper 3x3
    // (uniform scale only; demo scene scales uniformly).
    fragNormal = mat3(mvp) * inNormal;
    fragColor = vec4(inColor, 1.0) * inInstanceColor;
    fragUv = inUv;
    fragTextureIndex = inInstanceTextureIndex;
}
