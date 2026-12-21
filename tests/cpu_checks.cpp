// Sam Phases 1-2 — CPU-side checks (the lessons' reference checks, kept as
// tests). No GPU, no Vulkan headers:  g++ -std=c++17 -O2 -Wall -Wextra
// tests/cpu_checks.cpp -o cpu_checks && ./cpu_checks
#include "../src/Cube.h"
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
    Check(sizeof(PushConstants) == 80, "push constants 80 B (<= 128 B guaranteed)");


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
    Check(offsetof(PushConstants, textureIndex) == 76,
          "push layout: textureIndex at byte 76 (MSL packed_float3 twin)");

    std::printf(failures ? "\n%d CHECK(S) FAILED\n" : "\nALL CHECKS PASS\n", failures);
    return failures ? 1 : 0;
}
