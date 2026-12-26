// Sam Phases 1-4a — CPU-side checks (the lessons' reference checks, kept as
// tests). No GPU, no Vulkan headers:  g++ -std=c++17 -O2 -Wall -Wextra
// tests/cpu_checks.cpp -o cpu_checks -pthread && ./cpu_checks
#include "../src/Cube.h"
#include "../src/Lighting.h"
#include "../src/Scene.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>

using namespace sam;
static int failures = 0;
static void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}
static bool Near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) < eps; }

int main() {
    // --- Capability verdict: UHD 620-class limits (vulkan.gpuinfo.org
    // HD 620 report: sampledImages 1800, per-stage 200, per-set 6160).
    DeviceCaps uhd;
    uhd.deviceName = "Intel(R) UHD Graphics 620";
    uhd.driverVersion = "test";
    uhd.apiMajor = 1; uhd.apiMinor = 2;
    uhd.descriptorIndexing = true; uhd.updateAfterBind = true;
    uhd.maxDescriptorSetSampledImages = 1800;
    uhd.maxPerStageSampledImages = 200;
    uhd.maxPerSetDescriptors = 6160;
    CapabilityVerdict v = EvaluateCapability(uhd);
    Check(v.ok && v.bindlessCapacity == 200,
          "UHD620 clamp: 500000 -> 200 (per-stage limit binds), got " +
              std::to_string(v.bindlessCapacity));
    DeviceCaps old = uhd; old.apiMinor = 0; // pre-1.2 driver
    CapabilityVerdict bad = EvaluateCapability(old);
    Check(!bad.ok && bad.message.find("update your graphics driver") != std::string::npos,
          "Vulkan 1.0 verdict fails with plain driver-update guidance");

    // --- Bindless table: index 0 null, lowest-first, deferred recycle.
    BindlessTable table(200);
    uint32_t a = table.Allocate(), b = table.Allocate();
    Check(a == 1 && b == 2, "bindless allocates lowest first: 1, 2");
    table.QueueFree(0, 0); // null descriptor must survive
    table.QueueFree(a, 4); // freed in frame 4
    Check(table.Collect(6).empty(), "f=4 not recycled at F=6 (4+3 > 6)");
    auto recycled = table.Collect(7);
    Check(recycled.size() == 1 && recycled[0] == 1, "f=4 recycled at F=7 (4+3 <= 7)");
    Check(table.Allocate() == 1, "recycled index 1 handed out again");

    // --- Deferred destroy: same f + 3 <= F rule.
    DeferredDestroy<int> destroyer;
    destroyer.Queue(42, 0);
    int destroyed = 0;
    destroyer.Collect(2, [&](int) { ++destroyed; });
    Check(destroyed == 0, "deferred destroy holds at F=2");
    destroyer.Collect(3, [&](int x) { destroyed += x; });
    Check(destroyed == 42, "deferred destroy drains at F=3");

    // --- PSO cache: JIT miss, hit, render-pass variant miss.
    PipelineCache<int> cache;
    PipelineStateDesc desc; desc.vertexShader = "cube.vert"; desc.fragmentShader = "cube.frag";
    int compiles = 0;
    auto compile = [&] { return ++compiles; };
    cache.GetOrCompile(desc, 111, compile);
    cache.GetOrCompile(desc, 111, compile);
    cache.GetOrCompile(desc, 222, compile); // same PSO, HDR render pass
    Check(cache.Misses() == 2 && cache.Hits() == 1 && cache.Size() == 2,
          "PSO cache: 2 JIT compiles (2 render passes), 1 hit");

    // --- Command lists: deterministic submit order.
    CommandList l0{0, {{CommandType::BindPipeline, 1, 0}, {CommandType::DrawIndexed, 36, 0}}};
    CommandList l1{1, {{CommandType::BindPipeline, 2, 0}, {CommandType::DrawIndexed, 36, 0}}};
    auto flat = FlattenSubmit({&l1, &l0}); // caller-chosen order wins
    Check(flat.size() == 4 && flat[0].a == 2 && flat[2].a == 1,
          "submit flattens in caller order, not thread order");

    // --- Math: Vulkan projection of a point 5 units ahead.
    Mat4 proj = Mat4::Perspective(1.0472f, 16.0f / 9.0f, 0.1f, 100.0f);
    Mat4 view = Mat4::LookAt({0, 0, 0}, {0, 0, -1}, {0, 1, 0});
    float w = 0;
    Vec3 clip = TransformPoint(proj * view, {0, 0, -5}, &w);
    Check(Near(clip.x / w, 0) && Near(clip.y / w, 0) && clip.z / w > 0 && clip.z / w < 1,
          "center point projects to NDC (0,0,z in [0,1])");
    Vec3 up = TransformPoint(proj * view, {0, 1, -5}, &w);
    Check(up.y / w < 0, "point above camera has negative NDC y (Vulkan y-down flip)");

    // --- Cube geometry.
    auto verts = MakeCubeVertices();
    auto idx = MakeCubeIndices();
    bool normalsUnit = true, idxInRange = true;
    for (auto& vt : verts)
        normalsUnit &= Near(Length({vt.normal[0], vt.normal[1], vt.normal[2]}), 1.0f);
    for (uint32_t i : idx) idxInRange &= i < 24;
    Check(verts.size() == 24 && idx.size() == 36 && normalsUnit && idxInRange,
          "cube: 24 verts, 36 indices, unit normals, indices in range");
    Check(sizeof(InstanceData) == 96, "instance data 96 B (model + center/radius + material index)");


    // --- Phase 2 Metal capability verdict (pure logic, no GPU here).
    MetalCaps m6;
    m6.deviceName = "Apple M6 (test)"; m6.osMajor = 27; m6.osMinor = 2;
    m6.gpuFamilyApple = 9; m6.argumentBufferTier = 2;
    m6.maxBufferLength = 1ull << 34;
    CapabilityVerdict mv = EvaluateMetalCapability(m6);
    Check(mv.ok && mv.bindlessCapacity == 65536,
          "Metal verdict: tier 2 + macOS 27 -> bindless capacity 65536 (512 KB argument buffer)");
    MetalCaps tier1 = m6; tier1.argumentBufferTier = 1;
    CapabilityVerdict tv = EvaluateMetalCapability(tier1);
    Check(!tv.ok && tv.message.find("update macOS") != std::string::npos,
          "Metal tier 1 verdict fails with plain macOS-update guidance");
    MetalCaps oldOs = m6; oldOs.osMajor = 12; oldOs.osMinor = 6;
    Check(!EvaluateMetalCapability(oldOs).ok,
          "macOS 12 verdict fails below the 13 baseline");

    // --- Metal clip space: y up (no flip), z still [0,1].
    Mat4 projMetal = Mat4::Perspective(1.0472f, 16.0f / 9.0f, 0.1f, 100.0f, false);
    Vec3 upMetal = TransformPoint(projMetal * view, {0, 1, -5}, &w);
    Check(upMetal.y / w > 0, "point above camera has positive NDC y (Metal y-up)");
    Check(offsetof(InstanceData, materialIndex) == 80,
          "instance layout: materialIndex at byte 80 (attribute location 9)");


    // --- Phase 3: ECS (Lesson 6). Swap-with-last Remove keeps lookup true.
    {
        ecs::ComponentManager<int> mgr;
        ecs::Entity e1 = ecs::CreateEntity(), e2 = ecs::CreateEntity(),
                    e3 = ecs::CreateEntity();
        mgr.Create(e1) = 10; mgr.Create(e2) = 20; mgr.Create(e3) = 30;
        mgr.Remove(e1); // e3's component swaps into slot 0
        Check(mgr.GetCount() == 2 && *mgr.GetComponent(e3) == 30 &&
                  *mgr.GetComponent(e2) == 20 && mgr.GetComponent(e1) == nullptr,
              "ECS Remove: swap-with-last, lookup re-pointed, dense arrays");
        Check(e1 != ecs::INVALID_ENTITY && e2 > e1 && e3 > e2,
              "ECS CreateEntity: atomic counter from INVALID_ENTITY+1");
    }

    // --- Phase 3: job system (Lesson 6). Dispatch + shared memory + Wait.
    {
        std::vector<int> squares(1000, 0);
        jobsystem::context ctx;
        jobsystem::Dispatch(ctx, 1000, small_subtask_groupsize,
                            [&](jobsystem::JobArgs args) {
                                squares[args.jobIndex] = (int)args.jobIndex * (int)args.jobIndex;
                            });
        jobsystem::Wait(ctx);
        long long sum = 0;
        for (int v : squares) sum += v;
        Check(sum == 332833500LL && !jobsystem::IsBusy(ctx),
              "jobs Dispatch/Wait: 1000 jobs in 256-groups, sum of squares exact");
        // Shared memory: each group counts its own jobs in sharedmemory.
        std::atomic<int> groupTotal{0};
        jobsystem::context ctx2;
        jobsystem::Dispatch(ctx2, 200, CULL_GROUP_SIZE,
                            [&](jobsystem::JobArgs args) {
                                uint32_t& count = *(uint32_t*)args.sharedmemory;
                                if (args.isFirstJobInGroup) count = 0;
                                ++count;
                                if (args.isLastJobInGroup) groupTotal += (int)count;
                            },
                            sizeof(uint32_t));
        jobsystem::Wait(ctx2);
        Check(groupTotal == 200, "jobs sharedmemory: per-group counts sum to 200");
    }

    // --- Phase 3: frustum (Lesson 7). Camera at origin looking -Z.
    {
        Frustum frustum;
        frustum.Create(Mat4::Perspective(1.0472f, 16.0f / 9.0f, 0.1f, 100.0f));
        AABB inside{{-0.5f, -0.5f, -5.5f}, {0.5f, 0.5f, -4.5f}};
        AABB behind{{-0.5f, -0.5f, 4.5f}, {0.5f, 0.5f, 5.5f}};
        AABB straddle{{4.5f, -0.5f, -5.5f}, {5.5f, 0.5f, -4.5f}};
        AABB farBox{{-0.5f, -0.5f, -150.5f}, {0.5f, 0.5f, -149.5f}};
        Check(frustum.CheckBox(inside) == Frustum::BOX_FRUSTUM_INSIDE &&
                  frustum.CheckBox(behind) == Frustum::BOX_FRUSTUM_OUTSIDE &&
                  frustum.CheckBox(straddle) == Frustum::BOX_FRUSTUM_INTERSECTS &&
                  frustum.CheckBox(farBox) == Frustum::BOX_FRUSTUM_OUTSIDE,
              "frustum CheckBox: inside/outside/straddle/far three-state");
        Check(frustum.CheckBoxFast(inside) && !frustum.CheckBoxFast(behind) &&
                  frustum.CheckBoxFast(straddle) && !frustum.CheckBoxFast(farBox),
              "frustum CheckBoxFast (p-vertex) agrees on the same boxes");
    }

    // --- Phase 3: occlusion history (Lesson 7). 32 invisible frames drain
    // ~0u to 0; one visible query refills the newest bit.
    {
        OcclusionResult occ;
        for (int i = 0; i < 31; ++i) UpdateOcclusionResult(occ, false);
        bool notYet = !occ.IsOccluded();
        UpdateOcclusionResult(occ, false); // 32nd invisible frame
        bool drained = occ.IsOccluded();
        UpdateOcclusionResult(occ, true);
        Check(notYet && drained && !occ.IsOccluded(),
              "occlusion history: occluded only after 32 invisible frames, refills in 1");
    }

    // --- Phase 3: sort keys + half float + pointer pack (Lesson 8).
    {
        Check(FloatToHalf(123.456f) == 0x57b7 &&
                  Near(HalfToFloat(0x57b7), 123.4375f, 1e-3f),
              "half float: 123.456 -> 0x57b7 -> 123.438 (RenderBatch distance)");
        ShaderMeshInstancePointer poi;
        poi.Create(0x123456, 3, 1.0f);
        Check(poi.GetInstanceIndex() == 0x123456 && (poi.data >> 24) == 0xF3,
              "ShaderMeshInstancePointer: 24-bit index + 4-bit camera + 4-bit dither");
        Check(sizeof(RenderBatch) == 16 && sizeof(ObjectPushConstants) == 16,
              "RenderBatch and ObjectPushConstants are 16 B (Wicked sizes)");
    }

    // --- Phase 3: demo scene end to end (576 objects, fixed camera).
    // Same numbers main.cpp prints at this pose: culling + queues +
    // batching verified, parallel cull set == serial cull set.
    {
        Scene scene;
        BuildDemoScene(scene, 1);
        jobsystem::context ctx;
        scene.RunTransformUpdateSystem(ctx);
        Vec3 eye{0, 14, 30};
        Mat4 viewProj = Mat4::Perspective(1.0472f, 16.0f / 9.0f, 0.1f, 200.0f) *
                        Mat4::LookAt(eye, {0, 0, 0}, {0, 1, 0});
        Visibility vis;
        vis.frustum.Create(viewProj);
        UpdateVisibility(scene, vis);
        std::vector<uint32_t> parallel = vis.visibleObjects;
        std::sort(parallel.begin(), parallel.end());
        std::vector<uint32_t> serial = UpdateVisibilitySerial(scene, vis.frustum);
        Check(scene.objects.GetCount() == 576 && parallel.size() == 506 &&
                  parallel == serial,
              "scene cull: 576 objects -> 506 visible, parallel set == serial set");

        RenderQueue opaqueQueue, transparentQueue;
        QueueFillStats fill =
            FillRenderQueues(scene, vis, eye, opaqueQueue, transparentQueue);
        Check(opaqueQueue.size() == 460 && transparentQueue.size() == 46 &&
                  fill.occludedSkipped == 0,
              "queue fill: 460 opaque + 46 transparent, 0 occluded-skipped");
        bool opaqueSorted = std::is_sorted(opaqueQueue.batches.begin(),
                                           opaqueQueue.batches.end());
        bool transparentBackToFront = true;
        for (size_t i = 1; i < transparentQueue.batches.size(); ++i)
            transparentBackToFront &= transparentQueue.batches[i - 1].GetDistance() >=
                                      transparentQueue.batches[i].GetDistance();
        Check(opaqueSorted && transparentBackToFront,
              "sort keys: opaque ascending (mesh-grouped), transparent back-to-front");

        BatchResult opaqueBatches = BuildInstancedBatches(scene, opaqueQueue, 0);
        BatchResult transparentBatches = BuildInstancedBatches(
            scene, transparentQueue, (uint32_t)opaqueBatches.instances.size());
        Check(opaqueBatches.batches.size() == 2 && opaqueBatches.drawCalls == 2 &&
                  opaqueBatches.instances.size() == 460,
              "opaque batching: 460 instances -> 2 batches -> 2 draws (cube 307 + pyramid 153)");
        Check(transparentBatches.batches.size() == 23 &&
                  transparentBatches.drawCalls == 23 &&
                  transparentBatches.instances.size() == 46,
              "transparent batching: 46 instances -> 23 batches (depth order limits merging)");
        Check(opaqueBatches.batches[0].instanceCount == 307 &&
                  opaqueBatches.batches[1].dataOffset == 307 &&
                  transparentBatches.batches[0].dataOffset == 460,
              "batch dataOffsets: contiguous instance ranges (firstInstance)");
        // Pointer array resolves back to objects of the batch's mesh.
        bool pointersOk = true;
        for (const InstancedBatch& batch : opaqueBatches.batches)
            for (uint32_t i = 0; i < batch.instanceCount; ++i) {
                uint32_t objectIndex =
                    opaqueBatches.instances[batch.dataOffset + i].GetInstanceIndex();
                pointersOk &= scene.objects[objectIndex].meshIndex == batch.meshIndex;
            }
        Check(pointersOk, "instance pointers resolve to the flushed batch's mesh");
        Check(ComputeSortBits(scene.meshes[0], scene.materials, 0) == 65,
              "sort_bits: opaque cube = shadertype bit0 | blendmode bit0 = 65");
    }

    // --- Phase 4a: Forward+ tiled light culling (Lesson 9). Camera at
    // origin looking -Z, 1280x720 -> 40x23 tiles, entityTiles =
    // 40*23*8*2 = 14720 uints = 58,880 B (Wicked formula shape).
    {
        FrameParams params{};
        params.view = Mat4::Identity();
        params.cameraPosition[3] = 0.1f;   // near
        params.sunDirection[3] = 200.0f;   // far
        params.tileParams[0] = (float)TileCount(1280);
        params.tileParams[1] = (float)TileCount(720);
        params.tileParams[2] = 1280.0f;
        params.tileParams[3] = 720.0f;
        params.cullParams[0] = std::tan(1.0472f * 0.5f);
        params.cullParams[1] = 16.0f / 9.0f;
        Check(TileCount(1280) == 40 && TileCount(720) == 23 &&
                  EntityTilesSize(40, 23) == 14720,
              "tiles: 1280x720 -> 40x23, entityTiles 14720 uints (58,880 B)");

        auto makeLight = [](Vec3 pos, float range) {
            ShaderLight light{};
            light.positionRange[0] = pos.x;
            light.positionRange[1] = pos.y;
            light.positionRange[2] = pos.z;
            light.positionRange[3] = range;
            light.colorIntensity[0] = light.colorIntensity[1] =
                light.colorIntensity[2] = 1.0f;
            light.colorIntensity[3] = 10.0f;
            light.directionCos[3] = -2.0f; // point
            return light;
        };
        std::vector<ShaderLight> lights;
        lights.push_back(makeLight({0, 0, -10}, 3.0f));   // 0: center, small
        lights.push_back(makeLight({0, 0, 10}, 3.0f));    // 1: behind camera
        lights.push_back(makeLight({0, 0, -10}, 100.0f)); // 2: covers all
        for (int i = 3; i < 40; ++i) // fill past one bucket (bit packing)
            lights.push_back(makeLight({-20.0f + i, 5.0f, -30.0f}, 6.0f));
        auto tiles = CullLightsCPU(params, lights);
        auto has = [&](uint32_t tx, uint32_t ty, uint32_t light) {
            uint32_t flat = ty * 40 + tx;
            return (tiles[flat * 8 + light / 32] >> (light % 32)) & 1u;
        };
        bool behindAbsent = true, hugeEverywhere = true;
        for (uint32_t ty = 0; ty < 23; ++ty)
            for (uint32_t tx = 0; tx < 40; ++tx) {
                behindAbsent &= !has(tx, ty, 1);
                hugeEverywhere &= has(tx, ty, 2);
            }
        Check(has(20, 11, 0) && !has(0, 0, 0) && !has(39, 22, 0),
              "tile cull: center light in center tile only, not corners");
        Check(behindAbsent && hugeEverywhere,
              "tile cull: behind-camera light absent everywhere, range-100 light in all 920 tiles");
        // Transparent block mirrors opaque block (Sam simplification).
        bool blocksMatch = true;
        for (size_t i = 0; i < tiles.size() / 2; ++i)
            blocksMatch &= tiles[i] == tiles[i + tiles.size() / 2];
        Check(blocksMatch, "entityTiles: transparent block == opaque block");

        // No false negatives: sample points on each light sphere; any
        // sample projecting into a tile must have that light binned.
        bool noFalseNegatives = true;
        for (uint32_t li = 0; li < lights.size(); ++li) {
            Vec3 c{lights[li].positionRange[0], lights[li].positionRange[1],
                   lights[li].positionRange[2]};
            float r = lights[li].positionRange[3];
            for (int s = 0; s < 512; ++s) {
                float theta = s * 2.39996f; // golden-angle spiral
                float y = 1.0f - 2.0f * (s + 0.5f) / 512.0f;
                float ring = std::sqrt(std::max(0.0f, 1.0f - y * y));
                Vec3 p{c.x + r * ring * std::cos(theta), c.y + r * y,
                       c.z + r * ring * std::sin(theta)};
                if (p.z > -0.1f) continue; // behind near plane
                float ndcX = (p.x / -p.z) / (params.cullParams[0] * params.cullParams[1]);
                float ndcY = (p.y / -p.z) / params.cullParams[0];
                if (std::fabs(ndcX) > 1 || std::fabs(ndcY) > 1) continue;
                uint32_t tx = (uint32_t)((ndcX * 0.5f + 0.5f) * 1280.0f) / 32;
                uint32_t ty = (uint32_t)((0.5f - ndcY * 0.5f) * 720.0f) / 32;
                if (tx < 40 && ty < 23 && !has(tx, ty, li))
                    noFalseNegatives = false;
            }
        }
        Check(noFalseNegatives,
              "tile cull: no false negatives over 512 sphere samples/light");

        // Tiled shading == naive shading at a point whose tile bucket
        // contains every light reaching it (center tile, origin-ish).
        Vec3 pos{0, 0, -12}, normal{0, 0, 1}, viewDir{0, 0, 1}; // 2 units from light 0
        Vec3 naive = ShadePointLights(pos, normal, viewDir, 0.5f, lights, nullptr);
        uint32_t centerFlat = 11 * 40 + 20;
        Vec3 tiled = ShadePointLights(pos, normal, viewDir, 0.5f, lights,
                                      &tiles[centerFlat * 8]);
        Check(Near(naive.x, tiled.x, 1e-5f) && Near(naive.y, tiled.y, 1e-5f) &&
                  naive.x > 0,
              "TiledLighting == naive all-lights shading at the center tile");
        // Attenuation: Wicked window/d^2 — 0 at range, positive inside.
        Check(AttenuationPointLight(9.0f, 9.0f) == 0.0f &&
                  AttenuationPointLight(1.0f, 9.0f) > 0.9f,
              "attenuation_pointlight: window hits 0 at range, ~1/d^2 inside");
    }

    // --- Phase 4a: demo lights + material bundles over the real scene.
    {
        Scene scene;
        BuildDemoScene(scene, 1);
        auto materials = BuildShaderMaterials(scene);
        bool bundlesOk = materials.size() == 9 &&
                         materials[0].indices[0] == 1 &&  // checker albedo
                         materials[1].indices[0] == 0 &&  // null descriptor
                         materials[8].baseColor[3] == 0.45f;
        bool objectMaterialsOk = true;
        for (size_t i = 0; i < scene.objects.GetCount(); ++i) {
            const ObjectComponent& o = scene.objects[i];
            objectMaterialsOk &= o.materialIndex < materials.size() &&
                                 (o.transparent == (o.materialIndex == 8));
        }
        Check(bundlesOk && objectMaterialsOk,
              "materials: 9 bindless bundles (checker/null/transparent), objects reference them");
        auto lights = BuildDemoLights();
        Check(lights.size() == 128 && lights.size() <= SHADER_ENTITY_COUNT &&
                  sizeof(ShaderLight) == 48 && sizeof(ShaderMaterial) == 48 &&
                  sizeof(FrameParams) == 208,
              "demo lights: 128 point lights (<= 256 entities), GPU struct sizes 48/48/208");
        // Tile stats at the demo pose: culling must actually cut work.
        FrameParams params{};
        Vec3 eye{0, 14, 30};
        params.view = Mat4::LookAt(eye, {0, 0, 0}, {0, 1, 0});
        params.cameraPosition[3] = 0.1f;
        params.sunDirection[3] = 200.0f;
        params.tileParams[0] = 40; params.tileParams[1] = 23;
        params.tileParams[2] = 1280; params.tileParams[3] = 720;
        params.cullParams[0] = std::tan(1.0472f * 0.5f);
        params.cullParams[1] = 16.0f / 9.0f;
        auto tiles = CullLightsCPU(params, lights);
        TileStats stats = ComputeTileStats(tiles, 40, 23);
        std::printf("      demo pose tiles: avg %.1f lights/tile, max %u, "
                    "total %u vs naive %u tile-lights\n",
                    stats.avgPerTile, stats.maxPerTile, stats.totalEntries,
                    40u * 23u * 128u);
        Check(stats.avgPerTile > 0 && stats.avgPerTile < 64 &&
                  stats.maxPerTile <= 128,
              "demo pose: avg lights/tile well under naive 128 (culling cuts work)");
    }

    // --- Phase 4a: visibility-buffer reference core (Lesson 10; GPU
    // passes are Phase 4b). Pack/unpack + 8x8 analyze classification.
    {
        uint32_t id = PackPrimitiveID(12345, 67);
        Check(UnpackInstanceIndex(id) == 12345 && UnpackTriangleIndex(id) == 67,
              "PrimitiveID pack: 25-bit instance + 7-bit triangle (Wicked shape)");
        std::vector<uint32_t> ids(16 * 16, PRIMITIVE_ID_SKY);
        for (uint32_t y = 0; y < 8; ++y)       // top-left tile: uniform
            for (uint32_t x = 0; x < 8; ++x) ids[y * 16 + x] = PackPrimitiveID(3, 1);
        for (uint32_t y = 0; y < 8; ++y)       // top-right tile: divergent
            for (uint32_t x = 8; x < 16; ++x)
                ids[y * 16 + x] = PackPrimitiveID(x < 12 ? 3 : 4, 1);
        auto analyze = AnalyzeVisibilityTiles(ids, 16, 16);
        Check(analyze.tileCount == 4 && analyze.uniformTiles == 1 &&
                  analyze.divergentTiles == 1 && analyze.skyTiles == 2,
              "visibility analyze: 1 uniform + 1 divergent + 2 sky of 4 tiles");
    }
    jobsystem::ShutDown();

    std::printf(failures ? "\n%d CHECK(S) FAILED\n" : "\nALL CHECKS PASS\n", failures);
    return failures ? 1 : 0;
}
