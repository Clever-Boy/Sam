// Sam — GraphicsDevice.h
// Backend-agnostic device interface + the CPU-side core mechanisms
// extracted from Lessons 2-5. Inspired by Wicked Engine's wiGraphics /
// wiGraphicsDevice (Janos Turanszki): same names where practical
// (BUFFERCOUNT, BINDLESS_RESOURCE_CAPACITY, PipelineHash, destroyer
// queues, free_bindless_res). Simplifications vs Wicked are named inline.
#pragma once
#include "Math.h"
#include <cstdint>
#include <cstring>
#include <functional>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sam {

// Wicked: BUFFERCOUNT = 2 frames in flight; FRAMECOUNT counts submitted
// frames. Deferred destroy drains when front.second + BUFFERCOUNT <
// FRAMECOUNT, i.e. a resource freed in frame f is destroyed once
// f + 3 <= F. Sam keeps both numbers and that exact rule.
inline constexpr uint32_t BUFFERCOUNT = 2;
// Wicked's bindless heap size. Sam CLAMPS this to queried device limits:
// an Intel UHD 620 reports maxDescriptorSetSampledImages 1800 and only
// 200 per stage, so 500000 would never allocate there.
inline constexpr uint32_t BINDLESS_RESOURCE_CAPACITY = 500000;
inline constexpr uint32_t BINDLESS_SAMPLER_CAPACITY = 256;

// ---------------------------------------------------------------- capability
// Filled by the backend from vkGetPhysicalDeviceProperties2/Features2
// (Vulkan) or GPU-family/OS queries (Metal, Phase 2). Pure data so the
// verdict logic is CPU-testable without a GPU.
struct DeviceCaps {
    std::string deviceName = "unknown GPU";
    std::string driverVersion = "unknown";
    uint32_t apiMajor = 0, apiMinor = 0;
    bool descriptorIndexing = false;      // runtime arrays + partially bound
    bool updateAfterBind = false;
    bool nonUniformSampledImages = false; // per-instance bindless index
    uint32_t maxDescriptorSetSampledImages = 0;
    uint32_t maxPerStageSampledImages = 0;
    uint32_t maxPerSetDescriptors = 0;
};

struct CapabilityVerdict {
    bool ok = false;
    uint32_t bindlessCapacity = 0; // clamped table size when ok
    std::string message;           // plain-language report / guidance
};

// Sam baseline: Vulkan 1.2 (descriptor indexing is core there).
inline CapabilityVerdict EvaluateCapability(const DeviceCaps& caps) {
    CapabilityVerdict v;
    auto fail = [&](const std::string& why) {
        v.ok = false;
        v.message = "Sam cannot start on '" + caps.deviceName + "' (driver " +
                    caps.driverVersion + "): " + why +
                    " Sam needs Vulkan 1.2 with descriptor indexing. "
                    "Please update your graphics driver from your GPU "
                    "vendor (Intel/AMD/NVIDIA) and try again. Sam never "
                    "installs drivers itself.";
        return v;
    };
    if (caps.apiMajor < 1 || (caps.apiMajor == 1 && caps.apiMinor < 2))
        return fail("it reports Vulkan " + std::to_string(caps.apiMajor) + "." +
                    std::to_string(caps.apiMinor) + ", below the 1.2 baseline.");
    if (!caps.descriptorIndexing)
        return fail("descriptor indexing (bindless) is not supported.");
    // The binding constraint is the smallest of Wicked's capacity and the
    // device limits. Per-stage matters: our bindless array is sampled in
    // the fragment shader, so maxPerStageSampledImages caps it too.
    uint32_t cap = BINDLESS_RESOURCE_CAPACITY;
    if (caps.maxDescriptorSetSampledImages) cap = std::min(cap, caps.maxDescriptorSetSampledImages);
    if (caps.maxPerStageSampledImages) cap = std::min(cap, caps.maxPerStageSampledImages);
    if (caps.maxPerSetDescriptors) cap = std::min(cap, caps.maxPerSetDescriptors);
    if (cap < 16)
        return fail("bindless table would clamp to only " + std::to_string(cap) + " entries.");
    v.ok = true;
    v.bindlessCapacity = cap;
    v.message = caps.deviceName + " (driver " + caps.driverVersion + "), Vulkan " +
                std::to_string(caps.apiMajor) + "." + std::to_string(caps.apiMinor) +
                ": bindless capacity clamped " +
                std::to_string(BINDLESS_RESOURCE_CAPACITY) + " -> " + std::to_string(cap) + ".";
    return v;
}

// ------------------------------------------------------- Metal capability
// Phase 2: the macOS twin of EvaluateCapability. Sam's Metal baseline is
// macOS 13 + argument buffers tier 2 (Metal 3 direct gpuResourceID
// encoding; tier 2 = Apple6/Mac2 families and later, so every Apple
// Silicon Mac qualifies). Wicked's current Metal backend targets
// Metal 4 / macOS 26 — Sam deliberately baselines lower (named
// simplification). Pure data in, verdict out: CPU-testable, no GPU.
struct MetalCaps {
    std::string deviceName = "unknown GPU";
    uint32_t osMajor = 0, osMinor = 0;
    uint32_t gpuFamilyApple = 0;    // highest Apple family reported (7 = M1)
    uint32_t argumentBufferTier = 0; // 0 = none, 1, 2
    uint64_t maxBufferLength = 0;
};
// Argument-buffer entries are 8-byte resource IDs. Sam caps the table at
// 65536 entries (512 KB argument buffer) in Phase 2 — residency is
// declared per live texture with useResources, so a Wicked-sized
// 500000-entry table would mostly be dead weight until Phase 4 materials.
inline constexpr uint32_t METAL_BINDLESS_CAPACITY = 65536;
inline CapabilityVerdict EvaluateMetalCapability(const MetalCaps& caps) {
    CapabilityVerdict v;
    auto fail = [&](const std::string& why) {
        v.ok = false;
        v.message = "Sam cannot start on '" + caps.deviceName + "' (macOS " +
                    std::to_string(caps.osMajor) + "." + std::to_string(caps.osMinor) +
                    "): " + why +
                    " Sam needs macOS 13 or later on an Apple Silicon Mac "
                    "(argument buffers tier 2). Please update macOS in "
                    "System Settings and try again. Sam never installs "
                    "updates itself.";
        return v;
    };
    if (caps.osMajor < 13)
        return fail("macOS is below the 13 baseline.");
    if (caps.argumentBufferTier < 2)
        return fail("argument buffers tier 2 (bindless) is not supported.");
    uint64_t cap = METAL_BINDLESS_CAPACITY;
    if (caps.maxBufferLength) cap = std::min<uint64_t>(cap, caps.maxBufferLength / 8);
    if (cap < 16)
        return fail("bindless table would clamp to only " + std::to_string(cap) + " entries.");
    v.ok = true;
    v.bindlessCapacity = static_cast<uint32_t>(cap);
    v.message = caps.deviceName + ", macOS " + std::to_string(caps.osMajor) + "." +
                std::to_string(caps.osMinor) + ", Apple GPU family " +
                std::to_string(caps.gpuFamilyApple) +
                "+, argument buffers tier 2: bindless capacity " +
                std::to_string(v.bindlessCapacity) + " (" +
                std::to_string(v.bindlessCapacity * 8 / 1024) + " KB argument buffer).";
    return v;
}

// ---------------------------------------------------------------- bindless
// Lesson 4: index 0 is a permanent null descriptor (never freed, so a
// shader indexing 0 samples a valid dummy instead of crashing). Indices
// come from a free list pre-filled descending so the lowest is handed out
// first (Wicked's free_bindless_res), and return only through the
// destroyer queue under the f + 3 <= F rule.
class BindlessTable {
public:
    explicit BindlessTable(uint32_t capacity) : capacity_(capacity) {
        for (uint32_t i = capacity; i-- > 1;) free_.push_back(i);
    }
    uint32_t Capacity() const { return capacity_; }
    uint32_t Allocate() { // 0 = table full (also the null descriptor)
        if (free_.empty()) return 0;
        uint32_t idx = free_.back(); free_.pop_back();
        ++live_;
        return idx;
    }
    void QueueFree(uint32_t index, uint64_t frame) {
        if (index == 0) return; // null descriptor is never freed
        destroyer_.emplace(frame, index);
    }
    // Returns indices actually recycled this call.
    std::vector<uint32_t> Collect(uint64_t frameCount) {
        std::vector<uint32_t> recycled;
        while (!destroyer_.empty() && destroyer_.front().first + 3 <= frameCount) {
            uint32_t idx = destroyer_.front().second; destroyer_.pop();
            free_.push_back(idx);
            --live_;
            recycled.push_back(idx);
        }
        return recycled;
    }
    uint32_t LiveCount() const { return live_; }

private:
    uint32_t capacity_;
    std::vector<uint32_t> free_;
    std::queue<std::pair<uint64_t, uint32_t>> destroyer_; // destroyer_bindless_res
    uint32_t live_ = 0;
};

// ---------------------------------------------------------- deferred destroy
// Lesson 3: the GPU lags the CPU by up to BUFFERCOUNT frames, so nothing
// is destroyed the frame it is released. Same f + 3 <= F drain rule.
template <typename T>
class DeferredDestroy {
public:
    void Queue(T value, uint64_t frame) { queue_.emplace(frame, std::move(value)); }
    // Calls destroy(value) for every entry old enough; returns the count.
    template <typename Fn>
    size_t Collect(uint64_t frameCount, Fn&& destroy) {
        size_t n = 0;
        while (!queue_.empty() && queue_.front().first + 3 <= frameCount) {
            destroy(std::move(queue_.front().second));
            queue_.pop();
            ++n;
        }
        return n;
    }
    size_t Pending() const { return queue_.size(); }

private:
    std::queue<std::pair<uint64_t, T>> queue_;
};

// --------------------------------------------------------------------- PSO
// Lesson 5: PipelineStateDesc is pointers to state in Wicked; Sam's Phase 1
// desc is value state + shader names (simplification: fixed vertex layout
// position/normal/color, no InputLayout, no tessellation/mesh stages yet).
enum class CullMode : uint8_t { None, Front, Back };
enum class PrimitiveTopology : uint8_t { TriangleList, TriangleStrip };

struct PipelineStateDesc {
    std::string vertexShader;   // SPIR-V file stem, e.g. "cube.vert"
    std::string fragmentShader; // e.g. "cube.frag"
    CullMode cullMode = CullMode::Back;
    bool depthTest = true;
    bool depthWrite = true;
    bool blend = false; // Phase 3: alpha blend (transparent queue)
    PrimitiveTopology topology = PrimitiveTopology::TriangleList;
    uint64_t Hash() const { // FNV-1a over the desc
        uint64_t h = 1469598103934665603ull;
        auto mix = [&](const void* p, size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
        };
        mix(vertexShader.data(), vertexShader.size());
        mix(fragmentShader.data(), fragmentShader.size());
        mix(&cullMode, 1); mix(&depthTest, 1); mix(&depthWrite, 1); mix(&blend, 1); mix(&topology, 1);
        return h;
    }
};

// Wicked's PipelineHash shape: {pso, renderpass_hash}. The render-pass
// formats are part of the key because a VkPipeline is only valid for
// compatible render passes — the same desc under an HDR pass is a
// different compiled pipeline (Lesson 5's second JIT variant).
struct PipelineHash {
    uint64_t pso = 0;             // desc hash (Wicked: the PSO pointer)
    uint64_t renderpass_hash = 0; // color/depth format + sample count hash
    bool operator==(const PipelineHash& o) const {
        return pso == o.pso && renderpass_hash == o.renderpass_hash;
    }
};
struct PipelineHashHasher {
    size_t operator()(const PipelineHash& k) const {
        return static_cast<size_t>(k.pso * 1099511628211ull ^ k.renderpass_hash);
    }
};

// JIT-at-draw cache: BindPipelineState only records intent; the first
// Draw with a given PipelineHash compiles (pipelines_global in Wicked;
// Sam merges global + per-worker maps in Phase 1 — named simplification).
template <typename Compiled>
class PipelineCache {
public:
    // Returns the compiled pipeline, compiling via fn on a miss.
    const Compiled& GetOrCompile(const PipelineStateDesc& desc, uint64_t renderpassHash,
                                 const std::function<Compiled()>& compile) {
        PipelineHash key{desc.Hash(), renderpassHash};
        auto it = cache_.find(key);
        if (it != cache_.end()) { ++hits_; return it->second; }
        ++misses_;
        return cache_.emplace(key, compile()).first->second;
    }
    uint64_t Hits() const { return hits_; }
    uint64_t Misses() const { return misses_; }
    size_t Size() const { return cache_.size(); }

private:
    std::unordered_map<PipelineHash, Compiled, PipelineHashHasher> cache_;
    uint64_t hits_ = 0, misses_ = 0;
};

// ------------------------------------------------------------ command lists
// Lesson 2: recording mutates a linear command buffer, so each thread
// records its own list; only submit is serialized, in a deterministic
// order chosen by the caller. The backend records real VkCommandBuffers;
// this recorded-command mirror is what the CPU checks verify.
enum class CommandType : uint8_t { BindPipeline, BindVertexBuffer, BindIndexBuffer, BindInstanceBuffer, DrawIndexed, DrawIndexedInstanced, DispatchCompute };
struct RecordedCommand {
    CommandType type;
    uint32_t a = 0, b = 0; // pipeline/buffer id, index count, ...
};
struct CommandList {
    uint32_t threadIndex = 0;
    std::vector<RecordedCommand> commands;
};
// Deterministic submit: lists play back exactly in the order given.
inline std::vector<RecordedCommand> FlattenSubmit(const std::vector<const CommandList*>& lists) {
    std::vector<RecordedCommand> out;
    for (const CommandList* l : lists)
        out.insert(out.end(), l->commands.begin(), l->commands.end());
    return out;
}

// ------------------------------------------------------------------ handles
using BufferHandle = uint32_t;
using TextureHandle = uint32_t;  // == bindless index
using PipelineHandle = uint32_t;
inline constexpr uint32_t INVALID_HANDLE = 0;

struct BufferDesc {
    uint64_t size = 0;
    bool indexBuffer = false;
    // Phase 3: host-visible, rewritable every frame (instance buffer
    // ring). Static buffers go through staging to device-local memory.
    bool dynamic = false;
    // Phase 4: shader storage buffer (lights / materials / entityTiles /
    // frame params). Dynamic+storage = host-visible ring buffer the
    // compute kernel and fragment shader read; static+storage = staged
    // to device-local (materials). Vulkan usage STORAGE_BUFFER; Metal
    // buffers are storage by nature.
    bool storage = false;
};
struct Vertex { // Phase 1 fixed layout (see PipelineStateDesc note)
    float pos[3];
    float normal[3];
    float color[3];
    float uv[2];
};
// Phase 3 per-instance record, read as instanced vertex attributes
// (locations 4-9). Wicked's ShaderMeshInstance is 256 bytes in a
// bindless buffer reached via ShaderMeshInstancePointer indirection;
// Sam gathers these 96-byte records in pointer order instead (named
// simplification, Scene.h). Phase 4: materialIndex selects a
// ShaderMaterial bundle whose albedo/emissive indices sample the
// bindless array non-uniformly (sampled-image non-uniform indexing is
// supported on UHD 620-class hardware; storage buffers are fixed
// bindings, never non-uniformly indexed). Metal argument buffers
// index freely.
struct InstanceData {
    Mat4 model;               // Phase 4: world matrix (was MVP; the
                              // camera moved to FrameParams so the
                              // fragment shader gets world position
                              // for Forward+ point/spot lighting)
    float centerRadius[4];    // world center xyz + bounding radius
    float materialIndex;      // into the ShaderMaterial bundle array
    float pad[3];
};
static_assert(sizeof(InstanceData) == 96);

// ------------------------------------------------------------- device iface
// One interface, one backend file per API — the decision that lets the
// Metal backend (Phase 2) slot in without forking the renderer, exactly
// how Wicked carries DX12 and Vulkan.
class GraphicsDevice {
public:
    virtual ~GraphicsDevice() = default;
    // nativeWindow: GLFWwindow* for Vulkan; NSWindow* for Metal later.
    // On failure returns false and fills error with plain guidance.
    virtual bool Initialize(void* nativeWindow, std::string& error) = 0;
    virtual void Shutdown() = 0;
    virtual const DeviceCaps& Caps() const = 0;
    virtual uint32_t BindlessCapacity() const = 0;
    // Clip-space y direction: Vulkan NDC y points down (flip in the
    // projection), Metal/OpenGL y points up. z is [0,1] on both.
    virtual bool FlipClipY() const { return true; }

    virtual BufferHandle CreateBuffer(const BufferDesc& desc, const void* data) = 0;
    // Rewrite a dynamic buffer (host-visible). Caller rings BUFFERCOUNT
    // copies so the GPU never reads a buffer being written.
    virtual void UpdateBuffer(BufferHandle buffer, const void* data, uint64_t size) = 0;
    // Uploads RGBA8, registers it in the bindless table, returns its index.
    virtual TextureHandle CreateTextureRGBA8(uint32_t w, uint32_t h, const uint8_t* pixels) = 0;
    // Deferred: nothing compiles until the first draw (JIT-at-draw).
    virtual PipelineHandle CreatePipeline(const PipelineStateDesc& desc) = 0;

    virtual bool BeginFrame() = 0; // false: skip frame (e.g. minimized)
    virtual CommandList* BeginCommandList() = 0;
    virtual void BindPipeline(CommandList* cmd, PipelineHandle pipeline) = 0;
    virtual void BindVertexBuffer(CommandList* cmd, BufferHandle buffer) = 0;
    virtual void BindIndexBuffer(CommandList* cmd, BufferHandle buffer) = 0;
    virtual void BindInstanceBuffer(CommandList* cmd, BufferHandle buffer) = 0;
    // One DrawIndexedInstanced per InstancedBatch subset (Lesson 8):
    // firstInstance = the batch's dataOffset into the instance buffer.
    virtual void DrawIndexedInstanced(CommandList* cmd, uint32_t indexCount,
                                      uint32_t instanceCount, uint32_t firstIndex,
                                      uint32_t firstInstance) = 0;
    // Phase 4 Forward+: storage buffers bound for the frame. The backend
    // runs the tiled light-culling compute kernel (one 8x8-thread group
    // per 32x32 tile, Wicked lightCullingCS shape) writing entityTiles,
    // then binds frameParams/lights/materials/entityTiles for the draws
    // that follow. Must be called before the first draw of the frame
    // (compute runs before the render pass / render encoder opens).
    struct FrameBuffers {
        BufferHandle frameParams = INVALID_HANDLE;
        BufferHandle lights = INVALID_HANDLE;
        BufferHandle materials = INVALID_HANDLE;
        BufferHandle entityTiles = INVALID_HANDLE;
        uint32_t tileCountX = 0, tileCountY = 0;
    };
    virtual void DispatchTiledLightCulling(CommandList* cmd,
                                           const FrameBuffers& buffers) = 0;
    virtual void SubmitCommandLists(const std::vector<CommandList*>& lists) = 0;
    virtual void EndFrame() = 0; // submit + present
    virtual uint64_t FrameCount() const = 0; // FRAMECOUNT
};

} // namespace sam
