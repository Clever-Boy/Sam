// Sam — main.cpp: Phase 4a lighting (Forward+ tiled light culling in
// GPU compute + materials as bindless index bundles) over the Phase 3
// scene. Hundreds of instanced cubes/pyramids, 128 point lights binned
// into 32x32 tiles by a compute kernel, fragment shader iterates only
// its tile's 8 bucket words. Press T for the tile heatmap debug view
// (lights per tile) — the visual proof the culling ran.
//
// Frame order follows Wicked's: update transforms (job dispatch) ->
// visibility (parallel frustum cull, stream compaction) -> render
// queues (64-bit sort keys) -> instanced batches -> tiled light
// culling compute -> draws -> present. Stats print once per second,
// including CPU-mirror tile stats (Lighting.h CullLightsCPU) so the
// numbers can be checked against the heatmap.
#include <GLFW/glfw3.h>
#include "Cube.h"
#include "Lighting.h"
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
    GLFWwindow* window = glfwCreateWindow(1280, 720, "Sam — Forward+ lighting (Phase 4a)",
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
    sam::BuildDemoScene(scene, checkerTex);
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

    // Phase 4 Forward+ buffers. Materials are static storage (index
    // bundles); frame params / lights / entityTiles ring BUFFERCOUNT
    // copies like the instance buffer. entityTiles is sized for up to
    // 3840x2160 (120x68 tiles x 8 buckets x 2 blocks x 4 B = 522 KB).
    auto shaderMaterials = sam::BuildShaderMaterials(scene);
    sam::BufferHandle materialsBuffer = device->CreateBuffer(
        {sizeof(sam::ShaderMaterial) * shaderMaterials.size(), false, false, true},
        shaderMaterials.data());
    std::vector<sam::ShaderLight> lights = sam::BuildDemoLights();
    const uint32_t maxTilesX = sam::TileCount(3840), maxTilesY = sam::TileCount(2160);
    sam::BufferHandle frameParamsBuffers[sam::BUFFERCOUNT];
    sam::BufferHandle lightsBuffers[sam::BUFFERCOUNT];
    sam::BufferHandle entityTilesBuffers[sam::BUFFERCOUNT];
    for (uint32_t i = 0; i < sam::BUFFERCOUNT; ++i) {
        frameParamsBuffers[i] = device->CreateBuffer(
            {sizeof(sam::FrameParams), false, true, true}, nullptr);
        lightsBuffers[i] = device->CreateBuffer(
            {sizeof(sam::ShaderLight) * sam::SHADER_ENTITY_COUNT, false, true, true},
            nullptr);
        entityTilesBuffers[i] = device->CreateBuffer(
            {sizeof(uint32_t) * sam::EntityTilesSize(maxTilesX, maxTilesY),
             false, true, true},
            nullptr);
    }
    std::printf("[Sam] %zu point lights + sun, %zu materials (bindless bundles); "
                "press T for tile heatmap\n",
                lights.size(), shaderMaterials.size());
    bool tileDebug = false, tWasDown = false;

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
                inst.model = tr ? tr->matrix : sam::Mat4::Identity();
                sam::Vec3 center = tr ? tr->translation : sam::Vec3{};
                float scale = tr ? std::max({tr->scale.x, tr->scale.y, tr->scale.z})
                                 : 1.0f;
                inst.centerRadius[0] = center.x;
                inst.centerRadius[1] = center.y;
                inst.centerRadius[2] = center.z;
                inst.centerRadius[3] = obj.radius * scale;
                inst.materialIndex = (float)obj.materialIndex;
                instanceData.push_back(inst);
            }
        };
        gather(opaqueBatches);
        gather(transparentBatches);

        uint32_t slot = (uint32_t)(device->FrameCount() % sam::BUFFERCOUNT);
        if (!instanceData.empty())
            device->UpdateBuffer(instanceBuffers[slot], instanceData.data(),
                                 sizeof(sam::InstanceData) * instanceData.size());

        // 5. Forward+ setup: animate lights (gentle bob), fill
        // FrameParams, upload, dispatch the tiled-culling compute
        // kernel. Tile space is framebuffer pixels, origin top-left,
        // on both backends (gl_FragCoord / Metal position.xy).
        bool tDown = glfwGetKey(window, GLFW_KEY_T) == GLFW_PRESS;
        if (tDown && !tWasDown) {
            tileDebug = !tileDebug;
            std::printf("[Sam] tile heatmap %s\n", tileDebug ? "ON" : "OFF");
        }
        tWasDown = tDown;
        for (size_t i = 0; i < lights.size(); ++i)
            lights[i].positionRange[1] =
                2.5f + float((i / 8) % 4) * 2.0f +
                0.6f * std::sin(t * 1.3f + float(i) * 0.7f);
        const float fovY = 1.0472f, zNear = 0.1f, zFar = 200.0f;
        sam::FrameParams params{};
        params.viewProjection = viewProj;
        params.view = view;
        params.cameraPosition[0] = eye.x;
        params.cameraPosition[1] = eye.y;
        params.cameraPosition[2] = eye.z;
        params.cameraPosition[3] = zNear;
        sam::Vec3 sunDir = sam::Normalize({0.5f, 0.8f, 0.6f});
        params.sunDirection[0] = sunDir.x;
        params.sunDirection[1] = sunDir.y;
        params.sunDirection[2] = sunDir.z;
        params.sunDirection[3] = zFar;
        params.sunColor[0] = 0.55f; params.sunColor[1] = 0.52f;
        params.sunColor[2] = 0.45f;
        uint32_t tilesX = sam::TileCount((uint32_t)std::max(w, 1));
        uint32_t tilesY = sam::TileCount((uint32_t)std::max(h, 1));
        params.tileParams[0] = (float)tilesX;
        params.tileParams[1] = (float)tilesY;
        params.tileParams[2] = (float)std::max(w, 1);
        params.tileParams[3] = (float)std::max(h, 1);
        params.cullParams[0] = std::tan(fovY * 0.5f);
        params.cullParams[1] = aspect;
        params.cullParams[2] = (float)lights.size();
        params.cullParams[3] = tileDebug ? 1.0f : 0.0f;
        device->UpdateBuffer(frameParamsBuffers[slot], &params, sizeof(params));
        device->UpdateBuffer(lightsBuffers[slot], lights.data(),
                             sizeof(sam::ShaderLight) * lights.size());

        sam::CommandList* cmd = device->BeginCommandList();
        sam::GraphicsDevice::FrameBuffers frameBuffers;
        frameBuffers.frameParams = frameParamsBuffers[slot];
        frameBuffers.lights = lightsBuffers[slot];
        frameBuffers.materials = materialsBuffer;
        frameBuffers.entityTiles = entityTilesBuffers[slot];
        frameBuffers.tileCountX = tilesX;
        frameBuffers.tileCountY = tilesY;
        device->DispatchTiledLightCulling(cmd, frameBuffers);

        // 6. Draw: one DrawIndexedInstanced per batch subset.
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
            // CPU mirror of the compute kernel, once a second: the
            // tile numbers the GPU buckets should reproduce (heatmap).
            auto cpuTiles = sam::CullLightsCPU(params, lights);
            sam::TileStats tileStats =
                sam::ComputeTileStats(cpuTiles, tilesX, tilesY);
            std::printf("[Sam] objects %zu, visible %zu, occluded-skipped %u, "
                        "opaque %zu -> %zu batches, transparent %zu -> %zu "
                        "batches, draw calls %u | lights %zu, tiles %ux%u, "
                        "avg %.1f lights/tile, max %u (CPU mirror)\n",
                        scene.objects.GetCount(), visibility.visibleObjects.size(),
                        fill.occludedSkipped, opaqueQueue.size(),
                        opaqueBatches.batches.size(), transparentQueue.size(),
                        transparentBatches.batches.size(), drawCalls,
                        lights.size(), tilesX, tilesY, tileStats.avgPerTile,
                        tileStats.maxPerTile);
        }
    }
    sam::jobsystem::ShutDown();
    device->Shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
