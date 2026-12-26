// Sam — VulkanDevice.h: the Vulkan GraphicsDevice backend (Windows/Linux).
// Mirrors Wicked Engine's Vulkan backend shape where practical; Phase 1
// simplifications are named in VulkanDevice.cpp.
#pragma once
#include "GraphicsDevice.h"
#include <memory>
#include <unordered_map>

struct VkInstance_T; struct VkSurfaceKHR_T; struct VkPhysicalDevice_T;
struct VkDevice_T; struct VkQueue_T; struct VkSwapchainKHR_T;
struct VkRenderPass_T; struct VkDescriptorSetLayout_T;
struct VkDescriptorPool_T; struct VkDescriptorSet_T; struct VkSampler_T;
struct VkPipelineLayout_T; struct VkPipeline_T; struct VkCommandPool_T;
struct VkCommandBuffer_T; struct VkSemaphore_T; struct VkFence_T;
struct VkBuffer_T; struct VkDeviceMemory_T; struct VkImage_T;
struct VkImageView_T; struct VkFramebuffer_T;
using VkInstance = VkInstance_T*; using VkSurfaceKHR = VkSurfaceKHR_T*;
using VkPhysicalDevice = VkPhysicalDevice_T*; using VkDevice = VkDevice_T*;
using VkQueue = VkQueue_T*; using VkSwapchainKHR = VkSwapchainKHR_T*;
using VkRenderPass = VkRenderPass_T*;
using VkDescriptorSetLayout = VkDescriptorSetLayout_T*;
using VkDescriptorPool = VkDescriptorPool_T*;
using VkDescriptorSet = VkDescriptorSet_T*; using VkSampler = VkSampler_T*;
using VkPipelineLayout = VkPipelineLayout_T*; using VkPipeline = VkPipeline_T*;
using VkCommandPool = VkCommandPool_T*; using VkCommandBuffer = VkCommandBuffer_T*;
using VkSemaphore = VkSemaphore_T*; using VkFence = VkFence_T*;
using VkBuffer = VkBuffer_T*; using VkDeviceMemory = VkDeviceMemory_T*;
using VkImage = VkImage_T*; using VkImageView = VkImageView_T*;
using VkFramebuffer = VkFramebuffer_T*;

namespace sam {

class VulkanDevice final : public GraphicsDevice {
public:
    bool Initialize(void* nativeWindow, std::string& error) override;
    void Shutdown() override;
    const DeviceCaps& Caps() const override { return caps_; }
    uint32_t BindlessCapacity() const override {
        return bindless_ ? bindless_->Capacity() : 0;
    }
    BufferHandle CreateBuffer(const BufferDesc& desc, const void* data) override;
    void UpdateBuffer(BufferHandle buffer, const void* data, uint64_t size) override;
    TextureHandle CreateTextureRGBA8(uint32_t w, uint32_t h, const uint8_t* pixels) override;
    PipelineHandle CreatePipeline(const PipelineStateDesc& desc) override;
    bool BeginFrame() override;
    CommandList* BeginCommandList() override;
    void BindPipeline(CommandList* cmd, PipelineHandle pipeline) override;
    void BindVertexBuffer(CommandList* cmd, BufferHandle buffer) override;
    void BindIndexBuffer(CommandList* cmd, BufferHandle buffer) override;
    void BindInstanceBuffer(CommandList* cmd, BufferHandle buffer) override;
    void DrawIndexedInstanced(CommandList* cmd, uint32_t indexCount,
                              uint32_t instanceCount, uint32_t firstIndex,
                              uint32_t firstInstance) override;
    void DispatchTiledLightCulling(CommandList* cmd,
                                   const FrameBuffers& buffers) override;
    void SubmitCommandLists(const std::vector<CommandList*>& lists) override;
    void EndFrame() override;
    uint64_t FrameCount() const override { return frameCount_; }

private:
    struct GpuBuffer { VkBuffer buffer = nullptr; VkDeviceMemory memory = nullptr; void* mapped = nullptr; uint64_t size = 0; };
    struct GpuTexture { VkImage image = nullptr; VkDeviceMemory memory = nullptr; VkImageView view = nullptr; };

    bool CreateSwapchain(std::string& error);
    void DestroySwapchain();
    bool CreateRenderPass(std::string& error);
    GpuBuffer CreateRawBuffer(uint64_t size, uint32_t usage, uint32_t memProps);
    void DestroyRawBuffer(GpuBuffer& b);
    VkCommandBuffer BeginOneTime();
    void EndOneTime(VkCommandBuffer cmd);
    VkPipeline CompilePipeline(const PipelineStateDesc& desc);
    void EnsureRenderPass(); // Phase 4: render pass begins at first draw,
                             // after the light-culling compute dispatch
    void WriteBindlessDescriptor(uint32_t index, VkImageView view);

    void* window_ = nullptr;
    DeviceCaps caps_;
    std::unique_ptr<BindlessTable> bindless_;

    VkInstance instance_ = nullptr;
    VkSurfaceKHR surface_ = nullptr;
    VkPhysicalDevice physical_ = nullptr;
    VkDevice device_ = nullptr;
    VkQueue graphicsQueue_ = nullptr;
    uint32_t queueFamily_ = 0;

    VkSwapchainKHR swapchain_ = nullptr;
    uint32_t swapFormat_ = 0, depthFormat_ = 0;
    uint32_t extentW_ = 0, extentH_ = 0;
    std::vector<VkImage> swapImages_;
    std::vector<VkImageView> swapViews_;
    std::vector<VkFramebuffer> framebuffers_;
    GpuTexture depth_;
    VkRenderPass renderPass_ = nullptr;
    uint64_t renderpassHash_ = 0;

    VkDescriptorSetLayout setLayout_ = nullptr;
    VkDescriptorPool descriptorPool_ = nullptr;
    // Phase 4: one descriptor set per frame slot — bindings 1-4
    // (frameParams/lights/materials/entityTiles storage buffers) are
    // rewritten each frame, so the set must ring with the buffers.
    VkDescriptorSet descriptorSets_[BUFFERCOUNT] = {};
    VkPipeline computePipeline_ = nullptr; // lightculling.comp, lazy
    bool renderPassActive_ = false;
    VkSampler sampler_ = nullptr;
    VkPipelineLayout pipelineLayout_ = nullptr;

    VkCommandPool pools_[BUFFERCOUNT] = {};
    VkCommandBuffer commandBuffers_[BUFFERCOUNT] = {};
    VkSemaphore imageAvailable_[BUFFERCOUNT] = {};
    VkSemaphore renderFinished_[BUFFERCOUNT] = {};
    VkFence inFlight_[BUFFERCOUNT] = {};
    uint32_t slot_ = 0, imageIndex_ = 0;
    uint64_t frameCount_ = 0; // FRAMECOUNT
    bool frameActive_ = false;

    std::unordered_map<BufferHandle, GpuBuffer> buffers_;
    std::vector<GpuTexture> textures_; // index 0 = null-descriptor dummy
    std::vector<PipelineStateDesc> pipelineDescs_; // 1-based
    PipelineCache<VkPipeline> pipelineCache_;
    std::vector<VkPipeline> compiledPipelines_;
    BufferHandle nextBuffer_ = 1;

    CommandList currentList_;
    PipelineHandle pendingPipeline_ = INVALID_HANDLE;
    bool dirtyPso_ = false; // Wicked: dirty_pso, resolved at Draw (predraw)
};

} // namespace sam
