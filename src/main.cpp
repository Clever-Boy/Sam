// Sam — main.cpp: Phase 3 scene (ECS + jobs + culling + render queue).
// Hundreds of instanced cubes/pyramids through either backend; the
// scene/renderer code is backend-agnostic, only the device type and
// clip-space y flip differ per platform.
//
// Frame order follows Wicked's: update transforms (job dispatch) ->
// visibility (parallel frustum cull, stream compaction) -> render
// queues (64-bit sort keys) -> instanced batches (one
// DrawIndexedInstanced per batch subset) -> present. Stats print once
// per second so the draw-call reduction is visible in the console.
#include <GLFW/glfw3.h>
#include "Cube.h"
#include "Scene.h"
#if defined(__APPLE__)
#include "MetalDevice.h"
#else
#include "VulkanDevice.h"
#endif
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

int main() {
    if (!glfwInit()) { std::fprintf(stderr, "GLFW init failed\n"); return 1; }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1280, 720, "Sam — scene (Phase 3)",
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

    // Two meshes: cube (mesh 0) and pyramid (mesh 1).
    auto cubeVerts = sam::MakeCubeVertices();
    auto cubeIdx = sam::MakeCubeIndices();
    auto pyrVerts = sam::MakePyramidVertices();
    auto pyrIdx = sam::MakePyramidIndices();
    struct GpuMesh { sam::BufferHandle vb, ib; };
    GpuMesh gpuMeshes[2] = {
        {device->CreateBuffer({sizeof(cubeVerts), false, false}, cubeVerts.data()),
         device->CreateBuffer({sizeof(cubeIdx), true, false}, cubeIdx.data())},
        {device->CreateBuffer({sizeof(pyrVerts), false, false}, pyrVerts.data()),
         device->CreateBuffer({sizeof(pyrIdx), true, false}, pyrIdx.data())},
    };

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
#if !defined(__APPLE__)
    // Per-instance bindless index needs non-uniform sampled-image
    // indexing; without it, fall back to the null descriptor for all
    // (uniform index 0) instead of sampling garbage.
    if (!device->Caps().nonUniformSampledImages) {
        std::printf("[Sam] no non-uniform sampled-image indexing: "
                    "checker disabled (null descriptor)\n");
        checkerTex = 0;
    }
#endif

    // Two PSOs: opaque and transparent (blend, no depth write). Both
    // JIT-compile at their first draw through the shared cache.
    sam::PipelineStateDesc opaqueDesc;
    opaqueDesc.vertexShader = "cube.vert";
    opaqueDesc.fragmentShader = "cube.frag";
    sam::PipelineHandle opaquePipeline = device->CreatePipeline(opaqueDesc);
    sam::PipelineStateDesc transparentDesc = opaqueDesc;
    transparentDesc.blend = true;
    transparentDesc.depthWrite = false;
    sam::PipelineHandle transparentPipeline = device->CreatePipeline(transparentDesc);

    sam::Scene scene;
    sam::BuildDemoScene(scene, (float)checkerTex);
    std::printf("[Sam] scene: %zu objects (ECS transforms + objects, "
                "aabb_objects stream)\n", scene.objects.GetCount());

    // Per-frame instance buffer ring: BUFFERCOUNT copies, so the GPU
    // never reads a buffer the CPU is rewriting (Wicked double-buffers
    // its instance allocation the same way).
    const uint32_t maxInstances = (uint32_t)scene.objects.GetCount();
    sam::BufferHandle instanceBuffers[sam::BUFFERCOUNT];
    for (uint32_t i = 0; i < sam::BUFFERCOUNT; ++i)
        instanceBuffers[i] = device->CreateBuffer(
            {sizeof(sam::InstanceData) * maxInstances, false, true}, nullptr);

    sam::Visibility visibility;
    sam::RenderQueue opaqueQueue, transparentQueue;
    std::vector<sam::InstanceData> instanceData;
    instanceData.reserve(maxInstances);
    double lastStats = 0, lastTime = glfwGetTime();

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        if (!device->BeginFrame()) continue; // minimized / swapchain rebuilt
        double now = glfwGetTime();
        float dt = (float)(now - lastTime);
        lastTime = now;
        float t = (float)now;
        int w = 0, h = 0;
        glfwGetFramebufferSize(window, &w, &h);
        float aspect = h > 0 ? (float)w / (float)h : 16.0f / 9.0f;

        // Slow orbit so frustum culling visibly changes the counts.
        sam::Vec3 eye{std::sin(t * 0.15f) * 30.0f, 14.0f, std::cos(t * 0.15f) * 30.0f};
        sam::Mat4 proj = sam::Mat4::Perspective(1.0472f, aspect, 0.1f, 200.0f,
                                                device->FlipClipY());
        sam::Mat4 view = sam::Mat4::LookAt(eye, {0, 0, 0}, {0, 1, 0});
        sam::Mat4 viewProj = proj * view;

        // 1. Update: spin, then transform system (job dispatch + Wait).
        for (size_t i = 0; i < scene.objects.GetCount(); ++i) {
            const sam::ObjectComponent& obj = scene.objects[i];
            sam::TransformComponent* tr =
                scene.transforms.GetComponent(obj.transformEntity);
            if (tr) tr->rotationEuler.y += dt * obj.spinSpeed;
        }
        sam::jobsystem::context ctx;
        scene.RunTransformUpdateSystem(ctx);

        // 2. Visibility: parallel frustum cull into visibleObjects.
        visibility.frustum.Create(viewProj);
        sam::UpdateVisibility(scene, visibility);

        // 3. Render queues: sort_bits per frame, 64-bit keys, opaque
        //    front-to-back grouped by mesh, transparent back-to-front.
        sam::QueueFillStats fill = sam::FillRenderQueues(
            scene, visibility, eye, opaqueQueue, transparentQueue);

        // 4. Instanced batches + gather InstanceData in pointer order.
        sam::BatchResult opaqueBatches =
            sam::BuildInstancedBatches(scene, opaqueQueue, 0);
        sam::BatchResult transparentBatches = sam::BuildInstancedBatches(
            scene, transparentQueue, (uint32_t)opaqueBatches.instances.size());
        instanceData.clear();
        auto gather = [&](const sam::BatchResult& result) {
            for (const sam::ShaderMeshInstancePointer& poi : result.instances) {
                uint32_t objectIndex = poi.GetInstanceIndex();
                const sam::ObjectComponent& obj = scene.objects[objectIndex];
                const sam::TransformComponent* tr =
                    scene.transforms.GetComponent(obj.transformEntity);
                sam::InstanceData inst{};
                inst.mvp = viewProj * (tr ? tr->matrix : sam::Mat4::Identity());
                inst.color[0] = obj.color[0];
                inst.color[1] = obj.color[1];
                inst.color[2] = obj.color[2];
                inst.color[3] = obj.color[3];
                inst.textureIndex = obj.textureIndex;
                instanceData.push_back(inst);
            }
        };
        gather(opaqueBatches);
        gather(transparentBatches);

        uint32_t slot = (uint32_t)(device->FrameCount() % sam::BUFFERCOUNT);
        if (!instanceData.empty())
            device->UpdateBuffer(instanceBuffers[slot], instanceData.data(),
                                 sizeof(sam::InstanceData) * instanceData.size());

        // 5. Draw: one DrawIndexedInstanced per batch subset.
        sam::CommandList* cmd = device->BeginCommandList();
        device->BindInstanceBuffer(cmd, instanceBuffers[slot]);
        uint32_t drawCalls = 0;
        auto drawBatches = [&](const sam::BatchResult& result,
                               sam::PipelineHandle pipeline) {
            device->BindPipeline(cmd, pipeline);
            for (const sam::InstancedBatch& batch : result.batches) {
                const sam::Mesh& mesh = scene.meshes[batch.meshIndex];
                device->BindVertexBuffer(cmd, gpuMeshes[batch.meshIndex].vb);
                device->BindIndexBuffer(cmd, gpuMeshes[batch.meshIndex].ib);
                uint32_t subsets = (uint32_t)mesh.subsets.size();
                if (batch.lod > 0 && subsets > 1) subsets = 1;
                for (uint32_t s = 0; s < subsets; ++s) {
                    device->DrawIndexedInstanced(
                        cmd, mesh.subsets[s].indexCount, batch.instanceCount,
                        mesh.subsets[s].indexOffset, batch.dataOffset);
                    ++drawCalls;
                }
            }
        };
        drawBatches(opaqueBatches, opaquePipeline);
        drawBatches(transparentBatches, transparentPipeline);
        device->SubmitCommandLists({cmd});
        device->EndFrame();

        if (now - lastStats >= 1.0) {
            lastStats = now;
            std::printf("[Sam] objects %zu, visible %zu, occluded-skipped %u, "
                        "opaque %zu -> %zu batches, transparent %zu -> %zu "
                        "batches, draw calls %u\n",
                        scene.objects.GetCount(), visibility.visibleObjects.size(),
                        fill.occludedSkipped, opaqueQueue.size(),
                        opaqueBatches.batches.size(), transparentQueue.size(),
                        transparentBatches.batches.size(), drawCalls);
        }
    }
    sam::jobsystem::ShutDown();
    device->Shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
