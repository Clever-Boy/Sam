// Sam — Scene.h (Phase 3: Lessons 6-8 extraction)
// One shared scene core: ECS component managers + job system (Lesson 6),
// frustum + occlusion culling (Lesson 7), render-queue 64-bit sort keys
// + instanced batches (Lesson 8). Names/structures/constants mirror
// Wicked Engine (wiECS.h, wiJobSystem.h, wiPrimitive.h Frustum/AABB,
// wiScene_Components.h OcclusionResult, wiRenderer.cpp RenderBatch /
// RenderQueue / InstancedBatch, ShaderInterop_Renderer.h
// ShaderMeshInstancePointer / ObjectPushConstants). Simplifications vs
// Wicked are named inline; the big ones:
//  - TransformComponent uses Euler angles (Wicked: quaternion + hierarchy
//    parent chain in RunTransformUpdateSystem; Sam has no hierarchy yet).
//  - Occlusion: the 32-frame OcclusionResult history and the DrawScene
//    skip are integrated and unit-checked, but the GPU query pass
//    (OcclusionCulling_Render/Resolve, OCCLUSION_BINARY query heap) is
//    NOT yet — Sam's GraphicsDevice has no query-heap API. History
//    starts at ~0u (visible), so nothing is wrongly culled; query
//    issuance lands when the device gains queries.
//  - Instancing: Wicked uploads a ShaderMeshInstancePointer buffer and
//    the vertex shader indirects into a 256-byte ShaderMeshInstance
//    array via ObjectPushConstants.instance_offset. Sam builds the same
//    pointer array on the CPU and gathers 96-byte InstanceData records
//    in pointer order into a per-frame instance buffer read as vertex
//    attributes. Same batching/draw counts, one less indirection.
#pragma once
#include "ECS.h"
#include "GraphicsDevice.h"
#include "JobSystem.h"
#include "Math.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace sam {

// Wicked: wiScene.cpp small_subtask_groupsize = 256u — the group size for
// per-component job dispatches (transforms, objects, meshes...).
inline constexpr uint32_t small_subtask_groupsize = 256u;

// ------------------------------------------------------------- half float
// Wicked stores RenderBatch::distance as a 16-bit float
// (XMConvertFloatToHalf): ~3 decimal digits, max 65504 — plenty for a
// sort key, half the size of a float.
inline uint16_t FloatToHalf(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = int32_t((bits >> 23) & 0xFFu) - 112; // re-bias 127 -> 15
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) return uint16_t(sign);            // underflow: flush to 0
    if (exp >= 31) return uint16_t(sign | 0x7C00u); // overflow: clamp to inf
    uint32_t rounded = mant + 0xFFFu + ((mant >> 13) & 1u); // round-nearest-even
    if (rounded & 0x800000u) { rounded = 0; exp += 1; }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    return uint16_t(sign | (uint32_t(exp) << 10) | (rounded >> 13));
}
inline float HalfToFloat(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u) << 16);
    int32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { // subnormal half -> normalize
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp -= 1; }
            mant &= 0x3FFu;
            bits = sign | (uint32_t(exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | (uint32_t(exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ------------------------------------------------------------------- AABB
// Wicked: wi::primitive::AABB — _min/_max plus layerMask; default it is
// INVALID (min = +max float) so an uninitialized box culls out.
struct AABB {
    Vec3 mn{1e30f, 1e30f, 1e30f};
    Vec3 mx{-1e30f, -1e30f, -1e30f};
    uint32_t layerMask = ~0u;

    bool IsValid() const { return mn.x <= mx.x && mn.y <= mx.y && mn.z <= mx.z; }
    Vec3 Center() const {
        return {(mn.x + mx.x) * 0.5f, (mn.y + mx.y) * 0.5f, (mn.z + mx.z) * 0.5f};
    }
    Vec3 Corner(int i) const {
        return {(i & 1) ? mx.x : mn.x, (i & 2) ? mx.y : mn.y, (i & 4) ? mx.z : mn.z};
    }
};

// ---------------------------------------------------------------- Frustum
// Wicked: wi::primitive::Frustum — 6 planes extracted from the
// view-projection matrix, inside = signed distance >= 0 to every plane.
// Sam's clip space is z in [0,1] (Vulkan/Metal) instead of Wicked's
// reversed-Z LH, so the near plane is row2 (z >= 0) and far is
// row3 - row2 (z <= w); the y-flip only swaps top/bottom naming.
struct Frustum {
    Vec4 planes[6] = {}; // near, far, left, right, top, bottom

    void Create(const Mat4& viewProjection) {
        // Rows of the column-major matrix: row r = m[r], m[4+r], ...
        auto row = [&](int r) {
            return Vec4{viewProjection.m[r], viewProjection.m[4 + r],
                        viewProjection.m[8 + r], viewProjection.m[12 + r]};
        };
        auto normalizePlane = [](Vec4 p) {
            float len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            return len > 0.0f ? p * (1.0f / len) : p;
        };
        planes[0] = normalizePlane(row(2));            // near:  z >= 0
        planes[1] = normalizePlane(row(3) - row(2));   // far:   z <= w
        planes[2] = normalizePlane(row(3) + row(0));   // left:  x >= -w
        planes[3] = normalizePlane(row(3) - row(0));   // right: x <= w
        planes[4] = normalizePlane(row(3) - row(1));   // top:   y <= w
        planes[5] = normalizePlane(row(3) + row(1));   // bottom: y >= -w
    }

    bool CheckPoint(Vec3 p) const {
        for (int i = 0; i < 6; ++i)
            if (planes[i].x * p.x + planes[i].y * p.y + planes[i].z * p.z +
                    planes[i].w <
                0.0f)
                return false;
        return true;
    }

    enum BoxFrustumIntersect { BOX_FRUSTUM_OUTSIDE, BOX_FRUSTUM_INTERSECTS, BOX_FRUSTUM_INSIDE };
    // Full test: all 8 corners against all 6 planes (Wicked's CheckBox).
    BoxFrustumIntersect CheckBox(const AABB& box) const {
        if (!box.IsValid()) return BOX_FRUSTUM_OUTSIDE;
        int totalIn = 0;
        for (int p = 0; p < 6; ++p) {
            int inCount = 8, ptIn = 1;
            for (int i = 0; i < 8; ++i) {
                Vec3 c = box.Corner(i);
                if (planes[p].x * c.x + planes[p].y * c.y + planes[p].z * c.z +
                        planes[p].w <
                    0.0f) {
                    ptIn = 0;
                    --inCount;
                }
            }
            if (inCount == 0) return BOX_FRUSTUM_OUTSIDE;
            totalIn += ptIn;
        }
        return totalIn == 6 ? BOX_FRUSTUM_INSIDE : BOX_FRUSTUM_INTERSECTS;
    }

    // Fast test (Wicked's CheckBoxFast): per plane, test only the corner
    // farthest along the plane normal (the p-vertex). If even that corner
    // is behind the plane, the whole box is outside. 6 dot products.
    bool CheckBoxFast(const AABB& box) const {
        if (!box.IsValid()) return false;
        for (int p = 0; p < 6; ++p) {
            const Vec4& pl = planes[p];
            Vec3 furthest{pl.x < 0.0f ? box.mn.x : box.mx.x,
                          pl.y < 0.0f ? box.mn.y : box.mx.y,
                          pl.z < 0.0f ? box.mn.z : box.mx.z};
            if (pl.x * furthest.x + pl.y * furthest.y + pl.z * furthest.z + pl.w < 0.0f)
                return false;
        }
        return true;
    }
};

// ----------------------------------------------------------- OcclusionResult
// Wicked: wiScene_Components.h OcclusionResult. One query slot per frame
// buffer (BUFFERCOUNT = 2); history starts at ~0u (visible) and
// IsOccluded() is conservative: culled only when invisible in ALL of the
// last 32 frames. Sam integrates the history + skip; the GPU query pass
// that feeds it is deferred (see header note).
struct OcclusionResult {
    int occlusionQueries[BUFFERCOUNT] = {-1, -1};
    uint32_t occlusionHistory = ~0u; // 32-bit -> 32 frame history
    constexpr bool IsOccluded() const { return occlusionHistory == 0; }
};
// Wicked: Scene::UpdateOcclusionResult — shift the history and fold in
// the read-back query result (visible -> set the newest bit).
inline void UpdateOcclusionResult(OcclusionResult& occlusion, bool queryVisible) {
    occlusion.occlusionHistory <<= 1u;
    if (queryVisible) occlusion.occlusionHistory |= 1u;
}

// --------------------------------------------------------------- components
// Wicked: TransformComponent (translation / rotation quaternion / scale /
// matrix). Sam: Euler rotation, no hierarchy yet (named simplification).
struct TransformComponent {
    Vec3 translation{0, 0, 0};
    Vec3 rotationEuler{0, 0, 0}; // radians, applied Y then X then Z
    Vec3 scale{1, 1, 1};
    Mat4 matrix = Mat4::Identity();
    void UpdateTransform() {
        matrix = Mat4::Translation(translation) * Mat4::RotationY(rotationEuler.y) *
                 Mat4::RotationX(rotationEuler.x) * Mat4::RotationZ(rotationEuler.z) *
                 Mat4::Scale(scale);
    }
};

// Material (Phase 4: a bindless index bundle, Lighting.h ShaderMaterial
// is the GPU twin). Wicked: MaterialComponent with SHADERTYPE/BLENDMODE
// enums + texture slots resolved to bindless indices; Sam stores the
// indices directly (0 = null descriptor for any unset map).
struct Material {
    uint32_t shaderType = 0;  // 0 = PBR-ish opaque
    uint32_t blendMode = 0;   // 0 = opaque, 1 = alpha blend
    bool doubleSided = false;
    bool alphaTest = false;
    int customShaderID = -1;  // -1 = none
    float baseColor[4] = {1, 1, 1, 1}; // rgb tint, a = alpha
    uint32_t albedoIndex = 0;           // bindless index (0 = white dummy)
    uint32_t emissiveIndex = 0;
    uint32_t normalIndex = 0;
    float roughness = 0.6f;
    float metalness = 0.0f;
    float emissiveStrength = 0.0f;
};
struct MeshSubset {
    uint32_t materialIndex = 0;
    uint32_t indexOffset = 0;
    uint32_t indexCount = 0;
};
struct Mesh {
    std::string name;
    bool doubleSided = false;
    float tessellationFactor = 0.0f;
    std::vector<MeshSubset> subsets; // lod 0: all; lod >0: first only (Sam)
};

// Wicked: ObjectComponent — references a mesh, carries sort_priority and
// the per-frame sort_bits (valid one frame only, recomputed in queue
// fill). Sam adds the demo fields (color/texture/spin) that Phase 4
// materials will replace.
struct ObjectComponent {
    ecs::Entity transformEntity = ecs::INVALID_ENTITY;
    uint32_t meshIndex = 0;
    uint32_t sort_bits = 0;      // computed per frame, one frame only
    uint32_t sort_priority = 0;  // 4 bits in SortBits
    uint8_t lod = 0;
    uint8_t userStencilRef = 0;
    bool transparent = false;
    float radius = 0.87f;        // bounding-sphere radius (unit cube diag/2)
    uint32_t materialIndex = 0;  // Phase 4: ShaderMaterial bundle index
    float spinSpeed = 0;
    OcclusionResult occlusion;
};

// SortBits — wiScene.cpp: the 24-bit state summary packed per object per
// frame from mesh + subset materials. Fields are BITMASKS OR-ed across
// subsets, not single values.
union SortBits {
    struct {
        uint32_t shadertype : 6;
        uint32_t blendmode : 3;
        uint32_t doublesided : 1;
        uint32_t tessellation : 1;
        uint32_t alphatest : 1;
        uint32_t customshader : 8;
        uint32_t sort_priority : 4;
        uint32_t unused : 8;
    } bits;
    uint32_t value;
};
static_assert(sizeof(SortBits) == sizeof(uint32_t));

inline uint32_t ComputeSortBits(const Mesh& mesh, const std::vector<Material>& materials,
                                uint32_t sort_priority) {
    SortBits sort_bits = {};
    sort_bits.bits.tessellation = mesh.tessellationFactor > 0;
    sort_bits.bits.doublesided = mesh.doubleSided;
    sort_bits.bits.sort_priority = sort_priority & 0xFu;
    for (const MeshSubset& subset : mesh.subsets) {
        const Material& material = materials[subset.materialIndex];
        if (material.shaderType < 6) sort_bits.bits.shadertype |= 1u << material.shaderType;
        if (material.blendMode < 3) sort_bits.bits.blendmode |= 1u << material.blendMode;
        sort_bits.bits.doublesided |= material.doubleSided;
        sort_bits.bits.alphatest |= material.alphaTest;
        if (material.customShaderID >= 0)
            sort_bits.bits.customshader |= 1u << (uint32_t(material.customShaderID) & 7u);
    }
    return sort_bits.value & 0xFFFFFFu;
}

// -------------------------------------------------------------------- Scene
class Scene {
public:
    ecs::ComponentManager<TransformComponent> transforms;
    ecs::ComponentManager<ObjectComponent> objects;
    // Wicked keeps one flat AABB stream per component type
    // (Scene::aabb_objects etc.): index i of the stream is object i, so
    // the cull loop streams one array with no indirection.
    std::vector<AABB> aabb_objects;
    std::vector<Mesh> meshes;
    std::vector<Material> materials;

    // Creates entity + transform + object, keeps aabb_objects aligned.
    // Returns the object index (== aabb_objects index).
    uint32_t AddObject(const TransformComponent& transform, const ObjectComponent& object) {
        ecs::Entity entity = ecs::CreateEntity();
        transforms.Create(entity) = transform;
        ObjectComponent obj = object;
        obj.transformEntity = entity;
        objects.Create(entity) = obj;
        aabb_objects.emplace_back();
        return (uint32_t)objects.GetCount() - 1;
    }

    // Wicked: Scene::RunTransformUpdateSystem — Dispatch over transforms
    // with small_subtask_groupsize, then Wait. Sam also refreshes the
    // aabb_objects stream in the same system (Wicked updates AABBs in
    // its object system; same data flow).
    void RunTransformUpdateSystem(jobsystem::context& ctx) {
        jobsystem::Dispatch(ctx, (uint32_t)transforms.GetCount(),
                            small_subtask_groupsize,
                            [this](jobsystem::JobArgs args) {
                                transforms[args.jobIndex].UpdateTransform();
                            });
        jobsystem::Wait(ctx);
        jobsystem::Dispatch(ctx, (uint32_t)objects.GetCount(),
                            small_subtask_groupsize,
                            [this](jobsystem::JobArgs args) {
                                const ObjectComponent& obj = objects[args.jobIndex];
                                const TransformComponent* t =
                                    transforms.GetComponent(obj.transformEntity);
                                if (!t) return;
                                float r = obj.radius * std::max({t->scale.x, t->scale.y, t->scale.z});
                                AABB& aabb = aabb_objects[args.jobIndex];
                                aabb.mn = t->translation - Vec3{r, r, r};
                                aabb.mx = t->translation + Vec3{r, r, r};
                            });
        jobsystem::Wait(ctx);
    }
};

// ---------------------------------------------------------------- Visibility
// Wicked: wiRenderer.h Visibility + UpdateVisibility. Parallel cull:
// per-group stream compaction in job shared memory, ONE atomic fetch_add
// per group (not per object) to claim its slice of visibleObjects.
struct Visibility {
    uint32_t layerMask = ~0u;
    Frustum frustum;
    std::vector<uint32_t> visibleObjects;
    std::atomic<uint32_t> object_counter{0};

    void Clear() {
        visibleObjects.clear();
        object_counter.store(0, std::memory_order_relaxed);
    }
};

// Wicked UpdateVisibility uses groupSize = 63 (groupIndex must fit the
// uint8_t stream-compaction element; static_assert in the real code).
inline constexpr uint32_t CULL_GROUP_SIZE = 63;
static_assert(CULL_GROUP_SIZE <= 256);

inline void UpdateVisibility(Scene& scene, Visibility& vis) {
    vis.Clear();
    const uint32_t object_loop = (uint32_t)scene.objects.GetCount();
    vis.visibleObjects.resize(object_loop);
    struct StreamCompaction {
        uint8_t list[CULL_GROUP_SIZE];
        uint32_t count;
    };
    jobsystem::context ctx;
    jobsystem::Dispatch(
        ctx, object_loop, CULL_GROUP_SIZE,
        [&](jobsystem::JobArgs args) {
            StreamCompaction& stream_compaction =
                *(StreamCompaction*)args.sharedmemory;
            if (args.isFirstJobInGroup) stream_compaction.count = 0;
            const AABB& aabb = scene.aabb_objects[args.jobIndex];
            if ((aabb.layerMask & vis.layerMask) && vis.frustum.CheckBoxFast(aabb))
                stream_compaction.list[stream_compaction.count++] =
                    (uint8_t)args.groupIndex;
            if (args.isLastJobInGroup && stream_compaction.count > 0) {
                // One atomic per group claims the output slice.
                uint32_t prev_count = vis.object_counter.fetch_add(
                    stream_compaction.count, std::memory_order_relaxed);
                uint32_t groupOffset = args.groupID * CULL_GROUP_SIZE;
                for (uint32_t i = 0; i < stream_compaction.count; ++i)
                    vis.visibleObjects[prev_count + i] =
                        groupOffset + stream_compaction.list[i];
            }
        },
        sizeof(StreamCompaction));
    jobsystem::Wait(ctx);
    vis.visibleObjects.resize(vis.object_counter.load(std::memory_order_relaxed));
}

// Serial twin, for checks (parallel must produce the same visible SET;
// order differs — groups claim slices in completion order, as in Wicked).
inline std::vector<uint32_t> UpdateVisibilitySerial(const Scene& scene,
                                                    const Frustum& frustum,
                                                    uint32_t layerMask = ~0u) {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < scene.objects.GetCount(); ++i) {
        const AABB& aabb = scene.aabb_objects[i];
        if ((aabb.layerMask & layerMask) && frustum.CheckBoxFast(aabb))
            out.push_back(i);
    }
    return out;
}

// --------------------------------------------------------------- RenderBatch
// Wicked: wiRenderer.cpp RenderBatch — "a direct reference to a
// renderable instance", 16 bytes, distance as half float.
struct alignas(16) RenderBatch {
    uint32_t meshIndex = 0;
    uint32_t instanceIndex = 0;
    uint32_t distance : 16;
    uint32_t camera_mask : 16;
    uint32_t lod_override : 8; // 0xFF = use the object's own lod
    uint32_t sort_bits : 24;   // sorting only, reduces pipeline changes

    void Create(uint32_t meshIndex_, uint32_t instanceIndex_, float distance_,
                uint32_t sort_bits_, uint16_t camera_mask_ = 0xFFFF,
                uint8_t lod_override_ = 0xFF) {
        meshIndex = meshIndex_;
        instanceIndex = instanceIndex_;
        distance = FloatToHalf(distance_);
        sort_bits = sort_bits_ & 0xFFFFFFu;
        camera_mask = camera_mask_;
        lod_override = lod_override_;
    }
    float GetDistance() const { return HalfToFloat(uint16_t(distance)); }
    uint32_t GetMeshIndex() const { return meshIndex; }
    uint32_t GetInstanceIndex() const { return instanceIndex; }

    // Opaque key (wiRenderer.cpp): sort_bits > meshIndex > lod > distance
    // — "priority is set to mesh index to have more instancing", distance
    // last for front-to-back Z. Member order low->high is sort priority.
    uint64_t OpaqueKey() const {
        return (uint64_t(sort_bits) << 40) | (uint64_t(meshIndex) << 24) |
               (uint64_t(lod_override) << 16) | uint64_t(distance);
    }
    // Transparent key: distance on top, std::greater gives back-to-front
    // for correct alpha blending; mesh index second for instancing.
    uint64_t TransparentKey() const {
        return (uint64_t(distance) << 48) | (uint64_t(sort_bits) << 24) |
               (uint64_t(meshIndex) << 8) | uint64_t(lod_override);
    }
    bool operator<(const RenderBatch& o) const { return OpaqueKey() < o.OpaqueKey(); }
    bool operator>(const RenderBatch& o) const {
        return TransparentKey() > o.TransparentKey();
    }
};
static_assert(sizeof(RenderBatch) == 16);

// Wicked: RenderQueue (one per thread in the real engine:
// `static thread_local RenderQueue renderQueue;` — Sam: one, named).
struct RenderQueue {
    std::vector<RenderBatch> batches;
    void init() { batches.clear(); }
    void add(uint32_t meshIndex, uint32_t instanceIndex, float distance,
             uint32_t sort_bits, uint16_t camera_mask = 1,
             uint8_t lod_override = 0xFF) {
        batches.emplace_back().Create(meshIndex, instanceIndex, distance, sort_bits,
                                      camera_mask, lod_override);
    }
    void sort_transparent() {
        std::sort(batches.begin(), batches.end(), std::greater<RenderBatch>());
    }
    void sort_opaque() {
        std::sort(batches.begin(), batches.end(), std::less<RenderBatch>());
    }
    bool empty() const { return batches.empty(); }
    size_t size() const { return batches.size(); }
};

// ShaderMeshInstancePointer — ShaderInterop_Renderer.h: one 32-bit word
// per drawn instance (24-bit instance index, 4-bit camera, 4-bit dither).
struct ShaderMeshInstancePointer {
    uint32_t data = 0;
    void Create(uint32_t instanceIndex, uint32_t camera_index = 0, float dither = 0) {
        data = (instanceIndex & 0xFFFFFFu) | ((camera_index & 0xFu) << 24u) |
               ((uint32_t(dither * 15.0f) & 0xFu) << 28u);
    }
    uint32_t GetInstanceIndex() const { return data & 0xFFFFFFu; }
};

// ObjectPushConstants — ShaderInterop_Renderer.h, 16 bytes, sent per
// flushed batch in Wicked (instances = bindless descriptor of the
// pointer buffer). Sam keeps the struct for shape; its draw call takes
// instance_offset as firstInstance instead (see header note).
struct ObjectPushConstants {
    uint32_t geometryIndex = 0;
    uint32_t materialIndex : 24;
    uint32_t samplerIndex : 8;
    int instances = 0;
    uint32_t instance_offset = 0;
};
static_assert(sizeof(ObjectPushConstants) == 16);

// ------------------------------------------------------------ instanced batch
// Wicked: RenderMeshes walks the SORTED queue, merges consecutive
// same-mesh/lod/stencil batches into one InstancedBatch, one
// DrawIndexedInstanced per subset.
struct InstancedBatch {
    uint32_t meshIndex = ~0u;
    uint32_t instanceCount = 0;
    uint32_t dataOffset = 0; // in instances, into the pointer array
    uint8_t userStencilRefOverride = 0;
    uint8_t lod = 0;
};
struct BatchResult {
    std::vector<InstancedBatch> batches;
    std::vector<ShaderMeshInstancePointer> instances; // pointer array
    uint32_t drawCalls = 0; // batches x subsets (lod-clamped)
};

inline BatchResult BuildInstancedBatches(const Scene& scene, const RenderQueue& queue,
                                         uint32_t dataOffsetBase = 0) {
    BatchResult result;
    result.instances.reserve(queue.size());
    InstancedBatch current;
    uint32_t instanceCount = 0;
    auto flush = [&]() {
        if (current.instanceCount == 0) return;
        const Mesh& mesh = scene.meshes[current.meshIndex];
        // Sam simplification of MeshComponent::GetLODSubsetRange():
        // lod > 0 draws the first subset only.
        uint32_t subsets = (uint32_t)mesh.subsets.size();
        if (current.lod > 0 && subsets > 1) subsets = 1;
        result.drawCalls += subsets;
        result.batches.push_back(current);
    };
    for (const RenderBatch& batch : queue.batches) {
        const ObjectComponent& instance = scene.objects[batch.GetInstanceIndex()];
        const uint8_t lod = batch.lod_override == 0xFF ? instance.lod
                                                       : (uint8_t)batch.lod_override;
        if (batch.GetMeshIndex() != current.meshIndex ||
            instance.userStencilRef != current.userStencilRefOverride ||
            lod != current.lod) {
            flush();
            current = InstancedBatch{};
            current.meshIndex = batch.GetMeshIndex();
            current.dataOffset = dataOffsetBase + instanceCount;
            current.userStencilRefOverride = instance.userStencilRef;
            current.lod = lod;
        }
        ShaderMeshInstancePointer poi;
        poi.Create(batch.GetInstanceIndex(), 0, 0.0f);
        result.instances.push_back(poi);
        current.instanceCount += 1;
        instanceCount += 1;
    }
    flush();
    return result;
}

// DrawScene queue fill (wiRenderer.cpp): visible objects -> opaque /
// transparent queues. Occluded objects stay in visibleObjects and are
// skipped here (Wicked's DrawScene occlusion skip). sort_bits is
// recomputed per frame, valid one frame only.
struct QueueFillStats {
    uint32_t occludedSkipped = 0;
};
inline QueueFillStats FillRenderQueues(Scene& scene, const Visibility& vis,
                                       Vec3 cameraPos, RenderQueue& opaque,
                                       RenderQueue& transparent) {
    QueueFillStats stats;
    opaque.init();
    transparent.init();
    for (uint32_t objectIndex : vis.visibleObjects) {
        ObjectComponent& obj = scene.objects[objectIndex];
        if (obj.occlusion.IsOccluded()) {
            ++stats.occludedSkipped;
            continue;
        }
        obj.sort_bits = ComputeSortBits(scene.meshes[obj.meshIndex], scene.materials,
                                        obj.sort_priority);
        float distance = Length(scene.aabb_objects[objectIndex].Center() - cameraPos);
        // Main pass leaves lod_override at 0xFF (object's own lod); only
        // shadow/envmap passes pass an explicit lod (Lesson 8 subtlety).
        if (obj.transparent)
            transparent.add(obj.meshIndex, objectIndex, distance, obj.sort_bits);
        else
            opaque.add(obj.meshIndex, objectIndex, distance, obj.sort_bits);
    }
    opaque.sort_opaque();
    transparent.sort_transparent();
    return stats;
}

// --------------------------------------------------------------- demo scene
// Deterministic field of hundreds of instances for Phase 3 (shared by
// main.cpp and the CPU checks so the numbers in the lesson are the
// numbers the checks verify). Mesh 0 = cube (36 indices), mesh 1 =
// pyramid (18 indices); every 11th object is transparent.
inline void BuildDemoScene(Scene& scene, uint32_t checkerTextureIndex) {
    // Phase 4 material palette: 8 opaque bundles (alternating checker /
    // null-descriptor albedo, varied tint + roughness) + 1 transparent.
    // Objects pick by index, so one instanced batch shades many materials
    // — the bindless-bundle point. Subsets still reference material 0 for
    // sort_bits (per-subset materials are Wicked's model; Sam's
    // per-instance index is the named simplification).
    scene.materials.clear();
    for (int i = 0; i < 8; ++i) {
        Material m;
        m.baseColor[0] = 0.35f + 0.6f * std::fabs(std::sin(i * 0.91f));
        m.baseColor[1] = 0.35f + 0.6f * std::fabs(std::sin(i * 1.37f + 1.0f));
        m.baseColor[2] = 0.35f + 0.6f * std::fabs(std::sin(i * 1.73f + 2.0f));
        m.baseColor[3] = 1.0f;
        m.albedoIndex = (i % 2 == 0) ? checkerTextureIndex : 0;
        m.roughness = 0.25f + 0.09f * i; // 0.25 .. 0.88: spec highlight sweep
        scene.materials.push_back(m);
    }
    Material glass;
    glass.blendMode = 1;
    glass.baseColor[0] = 0.55f; glass.baseColor[1] = 0.75f;
    glass.baseColor[2] = 0.95f; glass.baseColor[3] = 0.45f;
    glass.albedoIndex = checkerTextureIndex;
    glass.roughness = 0.15f;
    scene.materials.push_back(glass); // index 8: transparent
    Mesh cube; cube.name = "cube"; cube.subsets = {{0, 0, 36}};
    Mesh pyramid; pyramid.name = "pyramid"; pyramid.subsets = {{0, 0, 18}};
    scene.meshes = {cube, pyramid};

    const int grid = 24; // 24x24 = 576 objects
    for (int gz = 0; gz < grid; ++gz) {
        for (int gx = 0; gx < grid; ++gx) {
            int i = gz * grid + gx;
            TransformComponent t;
            t.translation = {(gx - grid / 2) * 2.2f,
                             0.6f + 0.5f * std::sin(gx * 0.7f) * std::cos(gz * 0.6f),
                             (gz - grid / 2) * 2.2f};
            t.rotationEuler = {0, i * 0.37f, 0};
            float s = 0.7f + 0.3f * std::sin(i * 1.7f);
            t.scale = {s, s, s};
            ObjectComponent o;
            o.meshIndex = (i % 3 == 0) ? 1 : 0; // every 3rd is a pyramid
            o.transparent = (i % 11 == 4);
            if (o.transparent) {
                // Transparent objects use the blend material via a
                // dedicated mesh entry would fork batching; instead the
                // queue split + blend PSO carry it (Phase 4 materials
                // make this per-subset). sort_bits still differ via
                // sort_priority below.
                o.sort_priority = 1;
            }
            o.materialIndex = o.transparent ? 8u : uint32_t(i % 8);
            o.spinSpeed = 0.3f + 0.02f * (i % 17);
            scene.AddObject(t, o);
        }
    }
}

} // namespace sam
