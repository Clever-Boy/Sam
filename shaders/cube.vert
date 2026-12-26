#version 450
// Sam Phase 4 vertex shader: per-instance model matrix (locations 4-7),
// world center+radius (8), material index (9); camera in the FrameParams
// storage buffer (binding 0). Wicked indirects through
// ShaderMeshInstancePointer into a bindless ShaderMeshInstance array and
// reads the camera from FrameCB; Sam gathers InstanceData in pointer
// order on the CPU (named simplification, Scene.h).
// Compile: glslangValidator -V cube.vert -o cube.vert.spv
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inColor;
layout(location = 3) in vec2 inUv;
layout(location = 4) in vec4 inInstanceModel0;
layout(location = 5) in vec4 inInstanceModel1;
layout(location = 6) in vec4 inInstanceModel2;
layout(location = 7) in vec4 inInstanceModel3;
layout(location = 8) in vec4 inInstanceCenterRadius;
layout(location = 9) in float inInstanceMaterialIndex;

layout(std430, set = 0, binding = 0) readonly buffer FrameParamsBuffer {
    mat4 viewProjection;
    mat4 view;
    vec4 cameraPosition; // xyz eye, w near
    vec4 sunDirection;   // xyz to sun, w far
    vec4 sunColor;
    vec4 tileParams;     // tileCountX, tileCountY, screenW, screenH
    vec4 cullParams;     // tan(fovY/2), aspect, lightCount, debugMode
} frame;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec3 fragColor;
layout(location = 3) out vec2 fragUv;
layout(location = 4) out flat float fragMaterialIndex;

void main() {
    mat4 model = mat4(inInstanceModel0, inInstanceModel1,
                      inInstanceModel2, inInstanceModel3);
    vec4 world = model * vec4(inPos, 1.0);
    gl_Position = frame.viewProjection * world;
    fragWorldPos = world.xyz;
    // Uniform scale only in the demo scene, so mat3(model) is a valid
    // normal matrix up to scale (normalized in the fragment shader).
    fragNormal = mat3(model) * inNormal;
    fragColor = inColor;
    fragUv = inUv;
    fragMaterialIndex = inInstanceMaterialIndex;
}
