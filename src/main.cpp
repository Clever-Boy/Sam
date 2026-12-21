// Sam — main.cpp: lit cubes in a GLFW window (Phase 1 Vulkan, Phase 2 Metal).
// The scene/renderer code is backend-agnostic: only the device type and
// the clip-space y flip differ per platform.
// Three rotating cubes: checker texture via bindless index, plain color
// via the index-0 null descriptor, and a third tint — one PSO, JIT-compiled
// at the first draw, three push-constant draws per frame.
#include <GLFW/glfw3.h>
#include "Cube.h"
#if defined(__APPLE__)
#include "MetalDevice.h"
#else
#include "VulkanDevice.h"
#endif
#include <cstdio>
#include <memory>

int main() {
    if (!glfwInit()) { std::fprintf(stderr, "GLFW init failed\n"); return 1; }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1280, 720, "Sam — lit cubes",
                                          nullptr, nullptr);
    if (!window) { std::fprintf(stderr, "window creation failed\n"); return 1; }

    #if defined(__APPLE__)
    std::unique_ptr<sam::GraphicsDevice> device = std::make_unique<sam::MetalDevice>();
#else
    std::unique_ptr<sam::GraphicsDevice> device = std::make_unique<sam::VulkanDevice>();
#endif
    std::string error;
    if (!device->Initialize(window, error)) {
        std::fprintf(stderr, "\n%s\n", error.c_str());
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
    std::printf("[Sam] %s, bindless capacity %u\n", device->Caps().deviceName.c_str(),
                device->BindlessCapacity());

    auto verts = sam::MakeCubeVertices();
    auto indices = sam::MakeCubeIndices();
    sam::BufferHandle vb = device->CreateBuffer(
        {sizeof(verts), false}, verts.data());
    sam::BufferHandle ib = device->CreateBuffer(
        {sizeof(indices), true}, indices.data());

    // 4x4 checkerboard -> bindless index 1 (index 0 is the null descriptor).
    uint8_t checker[4 * 4 * 4];
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x) {
            uint8_t v = ((x + y) % 2) ? 230 : 60;
            uint8_t* p = &checker[(y * 4 + x) * 4];
            p[0] = p[1] = p[2] = v; p[3] = 255;
        }
    sam::TextureHandle checkerTex = device->CreateTextureRGBA8(4, 4, checker);
    std::printf("[Sam] checker texture at bindless index %u\n", checkerTex);

    sam::PipelineStateDesc pso;
    pso.vertexShader = "cube.vert";
    pso.fragmentShader = "cube.frag";
    sam::PipelineHandle pipeline = device->CreatePipeline(pso); // deferred

    struct CubeInstance { sam::Vec3 pos; float color[3]; float tex; float speed; };
    CubeInstance cubes[3] = {
        {{-1.6f, 0, 0}, {1.0f, 0.55f, 0.25f}, (float)checkerTex, 0.9f},
        {{0.0f, 0, 0},  {0.35f, 0.75f, 1.0f}, 0.0f, 1.3f},  // null descriptor
        {{1.6f, 0, 0},  {0.55f, 1.0f, 0.45f}, (float)checkerTex, 0.6f},
    };

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        if (!device->BeginFrame()) continue; // minimized / swapchain rebuilt
        float t = (float)glfwGetTime();
        int w = 0, h = 0;
        glfwGetFramebufferSize(window, &w, &h);
        float aspect = h > 0 ? (float)w / (float)h : 16.0f / 9.0f;
        sam::Mat4 proj = sam::Mat4::Perspective(1.0472f, aspect, 0.1f, 100.0f,
                                                device->FlipClipY());
        sam::Mat4 view = sam::Mat4::LookAt({0, 1.2f, 5.0f}, {0, 0, 0}, {0, 1, 0});

        sam::CommandList* cmd = device->BeginCommandList();
        device->BindPipeline(cmd, pipeline);
        device->BindVertexBuffer(cmd, vb);
        device->BindIndexBuffer(cmd, ib);
        for (const CubeInstance& cube : cubes) {
            sam::Mat4 model = sam::Mat4::Translation(cube.pos) *
                              sam::Mat4::RotationY(t * cube.speed) *
                              sam::Mat4::RotationX(t * cube.speed * 0.6f);
            sam::PushConstants push;
            push.mvp = proj * view * model;
            push.color[0] = cube.color[0];
            push.color[1] = cube.color[1];
            push.color[2] = cube.color[2];
            push.textureIndex = cube.tex;
            device->DrawIndexed(cmd, 36, push);
        }
        device->SubmitCommandLists({cmd});
        device->EndFrame();
    }
    device->Shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
