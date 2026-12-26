// Sam — VulkanDevice.cpp
// Phase 1 Vulkan backend. Named simplifications vs Wicked Engine:
//  * one combined-image-sampler bindless array (Wicked's Vulkan backend
//    keeps a BindlessDescriptorHeap per resource type);
//  * index 0 holds a real 1x1 white dummy texture (Wicked leaves a null
//    descriptor; writing a dummy is valid everywhere, incl. partially
//    bound tables, and samples identically);
//  * one primary command buffer per frame slot — per-thread recording is
//    in the interface + CPU checks, secondary command buffers land when
//    the scene phase needs parallel recording;
//  * uploads wait idle (init-time only); a staging ring comes later;
//  * fixed vertex layout, no InputLayout (see GraphicsDevice.h).
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include "VulkanDevice.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace sam {
namespace {

bool Ok(VkResult r, const char* what) {
    if (r != VK_SUCCESS) std::fprintf(stderr, "[Sam] %s failed (VkResult %d)\n", what, (int)r);
    return r == VK_SUCCESS;
}
std::vector<char> LoadSpv(const std::string& stem) {
    std::vector<std::string> prefixes;
#ifdef SAM_SHADER_DIR
    prefixes.push_back(std::string(SAM_SHADER_DIR) + "/");
#endif
    prefixes.push_back("shaders/");
    prefixes.push_back("../shaders/");
    for (const std::string& p : prefixes) {
        std::ifstream f(p + stem + ".spv", std::ios::binary | std::ios::ate);
        if (!f) continue;
        std::vector<char> data((size_t)f.tellg());
        f.seekg(0);
        f.read(data.data(), (std::streamsize)data.size());
        return data;
    }
    std::fprintf(stderr, "[Sam] shader not found: %s.spv (build compiles GLSL to SPIR-V)\n",
                 stem.c_str());
    return {};
}

} // namespace

// ------------------------------------------------------------------ helpers
VulkanDevice::GpuBuffer VulkanDevice::CreateRawBuffer(uint64_t size, uint32_t usage,
                                                      uint32_t memProps) {
    GpuBuffer out;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size; info.usage = usage; info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!Ok(vkCreateBuffer(device_, &info, nullptr, &out.buffer), "vkCreateBuffer")) return out;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(physical_, &props);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) &&
            (props.memoryTypes[i].propertyFlags & memProps) == memProps) { type = i; break; }
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size; alloc.memoryTypeIndex = type;
    Ok(vkAllocateMemory(device_, &alloc, nullptr, &out.memory), "vkAllocateMemory");
    vkBindBufferMemory(device_, out.buffer, out.memory, 0);
    return out;
}
void VulkanDevice::DestroyRawBuffer(GpuBuffer& b) {
    if (b.mapped) vkUnmapMemory(device_, b.memory); // dynamic buffers
    if (b.buffer) vkDestroyBuffer(device_, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(device_, b.memory, nullptr);
    b = {};
}
VkCommandBuffer VulkanDevice::BeginOneTime() {
    VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    info.commandPool = pools_[0]; info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    info.commandBufferCount = 1;
    VkCommandBuffer cmd = nullptr;
    vkAllocateCommandBuffers(device_, &info, &cmd);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin);
    return cmd;
}
void VulkanDevice::EndOneTime(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
    vkQueueSubmit(graphicsQueue_, 1, &submit, VK_NULL_HANDLE);
    vkQueueWaitIdle(graphicsQueue_); // init-time uploads only (see header note)
    vkFreeCommandBuffers(device_, pools_[0], 1, &cmd);
}
void VulkanDevice::WriteBindlessDescriptor(uint32_t index, VkImageView view) {
    VkDescriptorImageInfo imageInfo{sampler_, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    // Phase 4: descriptor sets ring per frame slot; the bindless table
    // (binding 0) is identical in every set.
    for (uint32_t s = 0; s < BUFFERCOUNT; ++s) {
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = descriptorSets_[s]; write.dstBinding = 4; // bindless last
        write.dstArrayElement = index;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.descriptorCount = 1; write.pImageInfo = &imageInfo;
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

// --------------------------------------------------------------- initialize
bool VulkanDevice::Initialize(void* nativeWindow, std::string& error) {
    window_ = nativeWindow;
    uint32_t extCount = 0;
    const char** exts = glfwGetRequiredInstanceExtensions(&extCount);
    if (!exts) {
        error = "Sam could not get Vulkan window extensions. Please update "
                "your graphics driver and try again.";
        return false;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Sam"; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo instInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instInfo.pApplicationInfo = &app;
    instInfo.enabledExtensionCount = extCount;
    instInfo.ppEnabledExtensionNames = exts;
    if (!Ok(vkCreateInstance(&instInfo, nullptr, &instance_), "vkCreateInstance")) {
        error = "Sam could not create a Vulkan 1.2 instance. Your graphics "
                "driver is likely too old — please update it from your GPU "
                "vendor (Intel/AMD/NVIDIA) and try again.";
        return false;
    }
    if (!Ok(glfwCreateWindowSurface(instance_, (GLFWwindow*)window_, nullptr, &surface_),
            "glfwCreateWindowSurface")) {
        error = "Sam could not create a window surface for Vulkan.";
        return false;
    }

    // Pick the best device that passes the capability verdict.
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance_, &deviceCount, nullptr);
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance_, &deviceCount, devices.data());
    std::string bestFailure;
    int bestScore = -1;
    for (VkPhysicalDevice phys : devices) {
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        vkGetPhysicalDeviceProperties2(phys, &props2);
        const VkPhysicalDeviceProperties& props = props2.properties;
        VkPhysicalDeviceVulkan12Features f12{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        VkPhysicalDeviceFeatures2 feats2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        feats2.pNext = &f12;
        vkGetPhysicalDeviceFeatures2(phys, &feats2);

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &qCount, queues.data());
        int family = -1;
        for (uint32_t i = 0; i < qCount; ++i) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(phys, i, surface_, &present);
            if ((queues[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) { family = (int)i; break; }
        }
        if (family < 0) continue;

        DeviceCaps caps;
        caps.deviceName = props.deviceName;
        caps.driverVersion = std::to_string(VK_VERSION_MAJOR(props.driverVersion)) + "." +
                             std::to_string(VK_VERSION_MINOR(props.driverVersion)) + "." +
                             std::to_string(VK_VERSION_PATCH(props.driverVersion));
        caps.apiMajor = VK_VERSION_MAJOR(props.apiVersion);
        caps.apiMinor = VK_VERSION_MINOR(props.apiVersion);
        caps.descriptorIndexing = f12.runtimeDescriptorArray &&
                                  f12.descriptorBindingPartiallyBound &&
                                  f12.descriptorBindingVariableDescriptorCount;
        caps.updateAfterBind = f12.descriptorBindingSampledImageUpdateAfterBind;
        caps.nonUniformSampledImages = f12.shaderSampledImageArrayNonUniformIndexing;
        caps.maxDescriptorSetSampledImages = props.limits.maxDescriptorSetSampledImages;
        caps.maxPerStageSampledImages = props.limits.maxPerStageDescriptorSampledImages;
        caps.maxPerSetDescriptors = props.limits.maxDescriptorSetSampledImages +
                                    props.limits.maxDescriptorSetUniformBuffers;
        CapabilityVerdict verdict = EvaluateCapability(caps);
        if (!verdict.ok) { if (bestFailure.empty()) bestFailure = verdict.message; continue; }
        int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 2 : 1;
        if (score > bestScore) {
            bestScore = score; physical_ = phys; queueFamily_ = (uint32_t)family;
            caps_ = caps;
            bindless_ = std::make_unique<BindlessTable>(verdict.bindlessCapacity);
            std::fprintf(stderr, "[Sam] %s\n", verdict.message.c_str());
        }
    }
    if (!physical_) {
        error = bestFailure.empty()
            ? "Sam found no Vulkan GPU. Please update your graphics driver."
            : bestFailure;
        return false;
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = queueFamily_; queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    VkPhysicalDeviceVulkan12Features enable12{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    enable12.runtimeDescriptorArray = VK_TRUE;
    enable12.descriptorBindingPartiallyBound = VK_TRUE;
    enable12.descriptorBindingVariableDescriptorCount = VK_TRUE;
    enable12.descriptorBindingSampledImageUpdateAfterBind =
        caps_.updateAfterBind ? VK_TRUE : VK_FALSE;
    // Phase 3: per-instance bindless texture index (varying) needs
    // non-uniform sampled-image indexing; UHD 620-class reports support
    // it for sampled images (not for uniform buffers/storage images).
    enable12.shaderSampledImageArrayNonUniformIndexing =
        caps_.nonUniformSampledImages ? VK_TRUE : VK_FALSE;
    VkPhysicalDeviceFeatures2 enable2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    enable2.pNext = &enable12;
    const char* deviceExts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    deviceInfo.pNext = &enable2;
    deviceInfo.queueCreateInfoCount = 1; deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = 1; deviceInfo.ppEnabledExtensionNames = deviceExts;
    if (!Ok(vkCreateDevice(physical_, &deviceInfo, nullptr, &device_), "vkCreateDevice")) {
        error = "Sam could not create a Vulkan device on '" + caps_.deviceName +
                "'. Please update your graphics driver and try again.";
        return false;
    }
    vkGetDeviceQueue(device_, queueFamily_, 0, &graphicsQueue_);

    // Command pools / buffers / sync, one slot per frame in flight.
    for (uint32_t i = 0; i < BUFFERCOUNT; ++i) {
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamily_;
        vkCreateCommandPool(device_, &poolInfo, nullptr, &pools_[i]);
        VkCommandBufferAllocateInfo cbInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbInfo.commandPool = pools_[i]; cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbInfo.commandBufferCount = 1;
        vkAllocateCommandBuffers(device_, &cbInfo, &commandBuffers_[i]);
        VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(device_, &semInfo, nullptr, &imageAvailable_[i]);
        vkCreateSemaphore(device_, &semInfo, nullptr, &renderFinished_[i]);
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(device_, &fenceInfo, nullptr, &inFlight_[i]);
    }

    // Bindless descriptor set: one runtime array, capacity clamped to the
    // device limits (200 on a UHD 620, not Wicked's 500000).
    uint32_t capacity = bindless_->Capacity();
    VkDescriptorBindingFlags bindingFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
        (caps_.updateAfterBind ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT : 0);
    // Bindings 0-3 (Phase 4): storage buffers frameParams / lights /
    // materials / entityTiles. Binding 4: bindless sampled images —
    // LAST, because Vulkan requires the variable-descriptor-count
    // binding to be the highest-numbered binding in the layout.
    // Storage-buffer indexing is by fixed binding (no non-uniform
    // indexing needed — the UHD 620 limitation Sam avoids).
    VkDescriptorSetLayoutBinding bindings[5]{};
    const VkShaderStageFlags storageStages[4] = {
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
            VK_SHADER_STAGE_COMPUTE_BIT, // 0 frameParams
        VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, // 1 lights
        VK_SHADER_STAGE_FRAGMENT_BIT,                               // 2 materials
        VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT, // 3 entityTiles
    };
    for (uint32_t i = 0; i < 4; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = storageStages[i];
    }
    bindings[4].binding = 4;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[4].descriptorCount = capacity;
    bindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorBindingFlags bindingFlagsArr[5] = {0, 0, 0, 0, bindingFlags};
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = 5; flagsInfo.pBindingFlags = bindingFlagsArr;
    VkDescriptorSetLayoutCreateInfo layoutInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.flags = caps_.updateAfterBind
        ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT : 0;
    layoutInfo.bindingCount = 5; layoutInfo.pBindings = bindings;
    vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr, &setLayout_);

    VkDescriptorPoolSize poolSizes[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, capacity * BUFFERCOUNT},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * BUFFERCOUNT},
    };
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = caps_.updateAfterBind
        ? VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT : 0;
    poolInfo.maxSets = BUFFERCOUNT; poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_);
    uint32_t capacities[BUFFERCOUNT];
    VkDescriptorSetLayout layouts[BUFFERCOUNT];
    for (uint32_t s = 0; s < BUFFERCOUNT; ++s) {
        capacities[s] = capacity;
        layouts[s] = setLayout_;
    }
    VkDescriptorSetVariableDescriptorCountAllocateInfo varInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO};
    varInfo.descriptorSetCount = BUFFERCOUNT; varInfo.pDescriptorCounts = capacities;
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.pNext = &varInfo; setInfo.descriptorPool = descriptorPool_;
    setInfo.descriptorSetCount = BUFFERCOUNT; setInfo.pSetLayouts = layouts;
    if (!Ok(vkAllocateDescriptorSets(device_, &setInfo, descriptorSets_),
            "vkAllocateDescriptorSets (bindless)")) {
        error = "Sam could not allocate its bindless table (" +
                std::to_string(capacity) + " entries) on '" + caps_.deviceName +
                "'. Please update your graphics driver and try again.";
        return false;
    }
    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR; samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_REPEAT;
    vkCreateSampler(device_, &samplerInfo, nullptr, &sampler_);

    VkPipelineLayoutCreateInfo pipeLayoutInfo{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipeLayoutInfo.setLayoutCount = 1; pipeLayoutInfo.pSetLayouts = &setLayout_;
    // Phase 3: no push constants - per-instance data rides instanced
    // vertex attributes (Wicked uses ObjectPushConstants + pointer
    // indirection; Sam's simplification is named in Scene.h).
    vkCreatePipelineLayout(device_, &pipeLayoutInfo, nullptr, &pipelineLayout_);

    if (!CreateRenderPass(error)) return false;
    if (!CreateSwapchain(error)) return false;

    // Index 0: permanent null descriptor (1x1 white dummy, see header note).
    const uint8_t white[4] = {255, 255, 255, 255};
    textures_.push_back({});
    TextureHandle dummy = CreateTextureRGBA8(1, 1, white); // allocates index 1...
    // ...so move it to slot 0 and hand index 1 back: 0 must stay reserved.
    textures_[0] = textures_.back(); textures_.pop_back();
    WriteBindlessDescriptor(0, textures_[0].view);
    bindless_->QueueFree(dummy, 0);
    bindless_->Collect(3); // recycle index 1 immediately (nothing sampled it)
    pipelineDescs_.push_back({}); // pipeline handles are 1-based
    return true;
}

// ------------------------------------------------------- swapchain / passes
bool VulkanDevice::CreateRenderPass(std::string& error) {
    VkSurfaceFormatKHR chosen{VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &fmtCount, formats.data());
    for (auto& f : formats)
        if (f.format == VK_FORMAT_B8G8R8A8_SRGB &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) chosen = f;
    swapFormat_ = chosen.format;
    depthFormat_ = VK_FORMAT_D32_SFLOAT;
    VkFormatProperties depthProps;
    vkGetPhysicalDeviceFormatProperties(physical_, VK_FORMAT_D32_SFLOAT, &depthProps);
    if (!(depthProps.optimalTilingFeatures &
          VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
        depthFormat_ = VK_FORMAT_D24_UNORM_S8_UINT;

    VkAttachmentDescription attachments[2]{};
    attachments[0].format = (VkFormat)swapFormat_; attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    attachments[1].format = (VkFormat)depthFormat_; attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1; subpass.pColorAttachments = &colorRef;
    subpass.pDepthStencilAttachment = &depthRef;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL; dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = dep.srcStageMask;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    info.attachmentCount = 2; info.pAttachments = attachments;
    info.subpassCount = 1; info.pSubpasses = &subpass;
    info.dependencyCount = 1; info.pDependencies = &dep;
    if (!Ok(vkCreateRenderPass(device_, &info, nullptr, &renderPass_), "vkCreateRenderPass")) {
        error = "Sam could not create its render pass.";
        return false;
    }
    renderpassHash_ = ((uint64_t)swapFormat_ << 32) | depthFormat_;
    return true;
}

bool VulkanDevice::CreateSwapchain(std::string& error) {
    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps);
    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        int w = 0, h = 0;
        glfwGetFramebufferSize((GLFWwindow*)window_, &w, &h);
        extent.width = std::clamp((uint32_t)w, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp((uint32_t)h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) { error = "window minimized"; return false; }
    extentW_ = extent.width; extentH_ = extent.height;
    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount && imageCount > caps.maxImageCount) imageCount = caps.maxImageCount;

    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = surface_; info.minImageCount = imageCount;
    info.imageFormat = (VkFormat)swapFormat_;
    info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    info.imageExtent = extent; info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR; // vsync, always available
    info.clipped = VK_TRUE;
    if (!Ok(vkCreateSwapchainKHR(device_, &info, nullptr, &swapchain_), "vkCreateSwapchainKHR")) {
        error = "Sam could not create a swapchain.";
        return false;
    }
    uint32_t count = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, nullptr);
    swapImages_.resize(count);
    vkGetSwapchainImagesKHR(device_, swapchain_, &count, swapImages_.data());

    // Depth image matching the swapchain extent.
    VkImageCreateInfo depthInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    depthInfo.imageType = VK_IMAGE_TYPE_2D; depthInfo.format = (VkFormat)depthFormat_;
    depthInfo.extent = {extentW_, extentH_, 1}; depthInfo.mipLevels = 1;
    depthInfo.arrayLayers = 1; depthInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    depthInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    depthInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    depthInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCreateImage(device_, &depthInfo, nullptr, &depth_.image);
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, depth_.image, &req);
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(physical_, &memProps);
    uint32_t type = 0;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            type = i; break;
        }
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size; alloc.memoryTypeIndex = type;
    vkAllocateMemory(device_, &alloc, nullptr, &depth_.memory);
    vkBindImageMemory(device_, depth_.image, depth_.memory, 0);
    VkImageViewCreateInfo depthView{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    depthView.image = depth_.image; depthView.viewType = VK_IMAGE_VIEW_TYPE_2D;
    depthView.format = (VkFormat)depthFormat_;
    depthView.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vkCreateImageView(device_, &depthView, nullptr, &depth_.view);

    swapViews_.resize(count); framebuffers_.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = swapImages_[i]; viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = (VkFormat)swapFormat_;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device_, &viewInfo, nullptr, &swapViews_[i]);
        VkImageView attachments[2] = {swapViews_[i], depth_.view};
        VkFramebufferCreateInfo fbInfo{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbInfo.renderPass = renderPass_; fbInfo.attachmentCount = 2;
        fbInfo.pAttachments = attachments;
        fbInfo.width = extentW_; fbInfo.height = extentH_; fbInfo.layers = 1;
        vkCreateFramebuffer(device_, &fbInfo, nullptr, &framebuffers_[i]);
    }
    return true;
}
void VulkanDevice::DestroySwapchain() {
    for (auto fb : framebuffers_) vkDestroyFramebuffer(device_, fb, nullptr);
    for (auto v : swapViews_) vkDestroyImageView(device_, v, nullptr);
    framebuffers_.clear(); swapViews_.clear(); swapImages_.clear();
    if (depth_.view) vkDestroyImageView(device_, depth_.view, nullptr);
    if (depth_.image) vkDestroyImage(device_, depth_.image, nullptr);
    if (depth_.memory) vkFreeMemory(device_, depth_.memory, nullptr);
    depth_ = {};
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = nullptr;
}

// ---------------------------------------------------------------- resources
BufferHandle VulkanDevice::CreateBuffer(const BufferDesc& desc, const void* data) {
    if (desc.dynamic) {
        // Host-visible + coherent, persistently mapped: the per-frame
        // instance buffer ring (caller rings BUFFERCOUNT copies).
        GpuBuffer gpu = CreateRawBuffer(
            desc.size,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                (desc.storage ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0),
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        vkMapMemory(device_, gpu.memory, 0, desc.size, 0, &gpu.mapped);
        if (data) std::memcpy(gpu.mapped, data, (size_t)desc.size);
        gpu.size = desc.size;
        BufferHandle handle = nextBuffer_++;
        buffers_[handle] = gpu;
        return handle;
    }
    GpuBuffer staging = CreateRawBuffer(
        desc.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* mapped = nullptr;
    vkMapMemory(device_, staging.memory, 0, desc.size, 0, &mapped);
    std::memcpy(mapped, data, (size_t)desc.size);
    vkUnmapMemory(device_, staging.memory);
    GpuBuffer gpu = CreateRawBuffer(
        desc.size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            (desc.indexBuffer ? VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                              : VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) |
            (desc.storage ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT : 0),
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkCommandBuffer cmd = BeginOneTime();
    VkBufferCopy copy{0, 0, desc.size};
    vkCmdCopyBuffer(cmd, staging.buffer, gpu.buffer, 1, &copy);
    EndOneTime(cmd);
    DestroyRawBuffer(staging);
    BufferHandle handle = nextBuffer_++;
    buffers_[handle] = gpu;
    return handle;
}

void VulkanDevice::UpdateBuffer(BufferHandle buffer, const void* data, uint64_t size) {
    auto it = buffers_.find(buffer);
    if (it == buffers_.end() || !it->second.mapped) return;
    std::memcpy(it->second.mapped, data, (size_t)std::min(size, it->second.size));
}

TextureHandle VulkanDevice::CreateTextureRGBA8(uint32_t w, uint32_t h,
                                               const uint8_t* pixels) {
    uint32_t index = bindless_->Allocate();
    if (index == 0) {
        std::fprintf(stderr, "[Sam] bindless table full (%u entries)\n", bindless_->Capacity());
        return INVALID_HANDLE;
    }
    uint64_t size = (uint64_t)w * h * 4;
    GpuBuffer staging = CreateRawBuffer(
        size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* mapped = nullptr;
    vkMapMemory(device_, staging.memory, 0, size, 0, &mapped);
    std::memcpy(mapped, pixels, (size_t)size);
    vkUnmapMemory(device_, staging.memory);

    GpuTexture tex;
    VkImageCreateInfo imageInfo{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType = VK_IMAGE_TYPE_2D; imageInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    imageInfo.extent = {w, h, 1}; imageInfo.mipLevels = 1; imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT; imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    vkCreateImage(device_, &imageInfo, nullptr, &tex.image);
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, tex.image, &req);
    VkPhysicalDeviceMemoryProperties memProps;
    vkGetPhysicalDeviceMemoryProperties(physical_, &memProps);
    uint32_t type = 0;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
        if ((req.memoryTypeBits & (1u << i)) &&
            (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            type = i; break;
        }
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size; alloc.memoryTypeIndex = type;
    vkAllocateMemory(device_, &alloc, nullptr, &tex.memory);
    vkBindImageMemory(device_, tex.image, tex.memory, 0);

    VkCommandBuffer cmd = BeginOneTime();
    auto barrier = [&](VkImageLayout from, VkImageLayout to, VkAccessFlags src,
                       VkAccessFlags dst, VkPipelineStageFlags srcStage,
                       VkPipelineStageFlags dstStage) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = from; b.newLayout = to;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = tex.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = src; b.dstAccessMask = dst;
        vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
    };
    barrier(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {w, h, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, tex.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    barrier(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    EndOneTime(cmd);
    DestroyRawBuffer(staging);

    VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    viewInfo.image = tex.image; viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCreateImageView(device_, &viewInfo, nullptr, &tex.view);
    if (textures_.size() <= index) textures_.resize(index + 1);
    textures_[index] = tex;
    WriteBindlessDescriptor(index, tex.view);
    return index;
}

PipelineHandle VulkanDevice::CreatePipeline(const PipelineStateDesc& desc) {
    pipelineDescs_.push_back(desc); // deferred: compiles at first draw
    return (PipelineHandle)pipelineDescs_.size() - 1;
}

VkPipeline VulkanDevice::CompilePipeline(const PipelineStateDesc& desc) {
    auto makeModule = [&](const std::string& stem) {
        std::vector<char> code = LoadSpv(stem);
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize = code.size();
        info.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule module = nullptr;
        Ok(vkCreateShaderModule(device_, &info, nullptr, &module), "vkCreateShaderModule");
        return module;
    };
    VkShaderModule vert = makeModule(desc.vertexShader);
    VkShaderModule frag = makeModule(desc.fragmentShader);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = frag;
    stages[1].pName = "main";

    // Binding 0: per-vertex. Binding 1: per-instance InstanceData
    // (Phase 4): model as 4 vec4 columns (locations 4-7), world
    // center+radius (8), material index (9).
    VkVertexInputBindingDescription bindings[2] = {
        {0, (uint32_t)sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX},
        {1, (uint32_t)sizeof(InstanceData), VK_VERTEX_INPUT_RATE_INSTANCE},
    };
    VkVertexInputAttributeDescription attrs[10] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 12},
        {2, 0, VK_FORMAT_R32G32B32_SFLOAT, 24},
        {3, 0, VK_FORMAT_R32G32_SFLOAT, 36},
        {4, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
        {5, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
        {6, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 32},
        {7, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 48},
        {8, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 64},
        {9, 1, VK_FORMAT_R32_SFLOAT, 80},
    };
    VkPipelineVertexInputStateCreateInfo vertexInput{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vertexInput.vertexBindingDescriptionCount = 2;
    vertexInput.pVertexBindingDescriptions = bindings;
    vertexInput.vertexAttributeDescriptionCount = 10;
    vertexInput.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo assembly{
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = desc.topology == PrimitiveTopology::TriangleStrip
        ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo viewport{
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1; viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = desc.cullMode == CullMode::Back ? VK_CULL_MODE_BACK_BIT
                      : desc.cullMode == CullMode::Front ? VK_CULL_MODE_FRONT_BIT
                                                         : VK_CULL_MODE_NONE;
    // CLOCKWISE because the projection's y-flip reverses winding.
    raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo multisample{
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo depth{
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = desc.depthTest ? VK_TRUE : VK_FALSE;
    depth.depthWriteEnable = desc.depthWrite ? VK_TRUE : VK_FALSE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    if (desc.blend) { // transparent queue: standard alpha over
        blendAttachment.blendEnable = VK_TRUE;
        blendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        blendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        blendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    VkPipelineColorBlendStateCreateInfo blend{
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1; blend.pAttachments = &blendAttachment;
    VkDynamicState dynamicStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2; dynamic.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    info.stageCount = 2; info.pStages = stages;
    info.pVertexInputState = &vertexInput; info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport; info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample; info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend; info.pDynamicState = &dynamic;
    info.layout = pipelineLayout_; info.renderPass = renderPass_; info.subpass = 0;
    VkPipeline pipeline = nullptr;
    Ok(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline),
       "vkCreateGraphicsPipelines");
    vkDestroyShaderModule(device_, vert, nullptr);
    vkDestroyShaderModule(device_, frag, nullptr);
    compiledPipelines_.push_back(pipeline);
    std::fprintf(stderr, "[Sam] PSO JIT-compiled at draw (cache misses=%llu hits=%llu)\n",
                 (unsigned long long)pipelineCache_.Misses() + 1,
                 (unsigned long long)pipelineCache_.Hits());
    return pipeline;
}

// -------------------------------------------------------------------- frame
bool VulkanDevice::BeginFrame() {
    vkWaitForFences(device_, 1, &inFlight_[slot_], VK_TRUE, UINT64_MAX);
    VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX,
                                       imageAvailable_[slot_], VK_NULL_HANDLE, &imageIndex_);
    if (r == VK_ERROR_OUT_OF_DATE_KHR) {
        vkDeviceWaitIdle(device_);
        DestroySwapchain();
        std::string err;
        CreateSwapchain(err); // minimized: fails, retried next frame
        return false;
    }
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) return false;
    vkResetFences(device_, 1, &inFlight_[slot_]);
    bindless_->Collect(frameCount_); // destroyer queues drain here

    VkCommandBuffer cmd = commandBuffers_[slot_];
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(cmd, &begin);
    // Phase 4: the render pass does NOT begin here — the Forward+
    // light-culling compute dispatch must record first (compute cannot
    // run inside a render pass). EnsureRenderPass() begins it at the
    // first draw.
    renderPassActive_ = false;
    frameActive_ = true;
    return true;
}
void VulkanDevice::EnsureRenderPass() {
    if (renderPassActive_) return;
    VkCommandBuffer cmd = commandBuffers_[slot_];
    VkClearValue clears[2]{};
    clears[0].color = {{0.08f, 0.10f, 0.16f, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rp{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rp.renderPass = renderPass_; rp.framebuffer = framebuffers_[imageIndex_];
    rp.renderArea = {{0, 0}, {extentW_, extentH_}};
    rp.clearValueCount = 2; rp.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{0, 0, (float)extentW_, (float)extentH_, 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, {extentW_, extentH_}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &scissor);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_,
                            0, 1, &descriptorSets_[slot_], 0, nullptr);
    renderPassActive_ = true;
}
void VulkanDevice::DispatchTiledLightCulling(CommandList* cmd,
                                             const FrameBuffers& buffers) {
    cmd->commands.push_back({CommandType::DispatchCompute, buffers.tileCountX,
                             buffers.tileCountY});
    if (!frameActive_ || renderPassActive_) return; // must precede draws
    // Rewrite this slot's storage-buffer descriptors (the slot fence was
    // waited in BeginFrame, so the set is not in use).
    const BufferHandle handles[4] = {buffers.frameParams, buffers.lights,
                                     buffers.materials, buffers.entityTiles};
    VkDescriptorBufferInfo bufferInfos[4]{};
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        bufferInfos[i].buffer = buffers_[handles[i]].buffer;
        bufferInfos[i].offset = 0;
        bufferInfos[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descriptorSets_[slot_];
        writes[i].dstBinding = i; // 0 frameParams, 1 lights, 2 materials, 3 tiles
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].descriptorCount = 1;
        writes[i].pBufferInfo = &bufferInfos[i];
    }
    vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);

    if (!computePipeline_) { // lazy compile, like the graphics PSO cache
        std::vector<char> code = LoadSpv("lightculling.comp");
        VkShaderModuleCreateInfo moduleInfo{
            VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = code.size();
        moduleInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());
        VkShaderModule module = nullptr;
        Ok(vkCreateShaderModule(device_, &moduleInfo, nullptr, &module),
           "vkCreateShaderModule (lightculling)");
        VkComputePipelineCreateInfo info{
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.layout = pipelineLayout_;
        Ok(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr,
                                    &computePipeline_),
           "vkCreateComputePipelines (lightculling)");
        vkDestroyShaderModule(device_, module, nullptr);
        std::fprintf(stderr, "[Sam] light-culling compute pipeline compiled\n");
    }
    VkCommandBuffer vkCmd = commandBuffers_[slot_];
    vkCmdBindPipeline(vkCmd, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline_);
    vkCmdBindDescriptorSets(vkCmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout_,
                            0, 1, &descriptorSets_[slot_], 0, nullptr);
    // One workgroup per 32x32 tile (Wicked ComputeTiledLightCulling
    // dispatch shape: (tileCount.x, tileCount.y, camera_count=1)).
    vkCmdDispatch(vkCmd, buffers.tileCountX, buffers.tileCountY, 1);
    // entityTiles writes must be visible to the fragment shader.
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(vkCmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
}
CommandList* VulkanDevice::BeginCommandList() {
    currentList_.commands.clear();
    currentList_.threadIndex = 0;
    return &currentList_;
}
void VulkanDevice::BindPipeline(CommandList* cmd, PipelineHandle pipeline) {
    cmd->commands.push_back({CommandType::BindPipeline, pipeline, 0});
    if (pipeline != pendingPipeline_) { pendingPipeline_ = pipeline; dirtyPso_ = true; }
}
void VulkanDevice::BindVertexBuffer(CommandList* cmd, BufferHandle buffer) {
    cmd->commands.push_back({CommandType::BindVertexBuffer, buffer, 0});
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commandBuffers_[slot_], 0, 1, &buffers_[buffer].buffer, &offset);
}
void VulkanDevice::BindIndexBuffer(CommandList* cmd, BufferHandle buffer) {
    cmd->commands.push_back({CommandType::BindIndexBuffer, buffer, 0});
    vkCmdBindIndexBuffer(commandBuffers_[slot_], buffers_[buffer].buffer, 0,
                         VK_INDEX_TYPE_UINT32);
}
void VulkanDevice::BindInstanceBuffer(CommandList* cmd, BufferHandle buffer) {
    cmd->commands.push_back({CommandType::BindInstanceBuffer, buffer, 0});
    VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(commandBuffers_[slot_], 1, 1, &buffers_[buffer].buffer, &offset);
}
void VulkanDevice::DrawIndexedInstanced(CommandList* cmd, uint32_t indexCount,
                                        uint32_t instanceCount, uint32_t firstIndex,
                                        uint32_t firstInstance) {
    cmd->commands.push_back({CommandType::DrawIndexedInstanced, indexCount, instanceCount});
    EnsureRenderPass(); // Phase 4: after compute, before first draw
    if (dirtyPso_) { // predraw: pso_validate - JIT compile on cache miss
        const PipelineStateDesc& desc = pipelineDescs_[pendingPipeline_];
        VkPipeline pipeline = pipelineCache_.GetOrCompile(
            desc, renderpassHash_, [&] { return CompilePipeline(desc); });
        vkCmdBindPipeline(commandBuffers_[slot_], VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        dirtyPso_ = false;
    }
    // One draw per InstancedBatch subset; firstInstance is the batch's
    // dataOffset (Wicked: ObjectPushConstants.instance_offset).
    vkCmdDrawIndexed(commandBuffers_[slot_], indexCount, instanceCount,
                     firstIndex, 0, firstInstance);
}
void VulkanDevice::SubmitCommandLists(const std::vector<CommandList*>& lists) {
    // Phase 1: recording already went into the frame's primary buffer;
    // this validates the deterministic submit order (Lesson 2). Real
    // per-thread secondary buffers arrive with the scene phase.
    std::vector<const CommandList*> constLists(lists.begin(), lists.end());
    (void)FlattenSubmit(constLists);
}
void VulkanDevice::EndFrame() {
    if (!frameActive_) return;
    VkCommandBuffer cmd = commandBuffers_[slot_];
    EnsureRenderPass(); // a frame with no draws still clears + presents
    vkCmdEndRenderPass(cmd);
    renderPassActive_ = false;
    vkEndCommandBuffer(cmd);
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = 1; submit.pWaitSemaphores = &imageAvailable_[slot_];
    submit.pWaitDstStageMask = &waitStage;
    submit.commandBufferCount = 1; submit.pCommandBuffers = &cmd;
    submit.signalSemaphoreCount = 1; submit.pSignalSemaphores = &renderFinished_[slot_];
    vkQueueSubmit(graphicsQueue_, 1, &submit, inFlight_[slot_]);
    VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    present.waitSemaphoreCount = 1; present.pWaitSemaphores = &renderFinished_[slot_];
    present.swapchainCount = 1; present.pSwapchains = &swapchain_;
    present.pImageIndices = &imageIndex_;
    VkResult r = vkQueuePresentKHR(graphicsQueue_, &present);
    if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
        vkDeviceWaitIdle(device_);
        DestroySwapchain();
        std::string err;
        CreateSwapchain(err);
    }
    frameActive_ = false;
    ++frameCount_; // FRAMECOUNT
    slot_ = (slot_ + 1) % BUFFERCOUNT;
}

void VulkanDevice::Shutdown() {
    if (!device_) return;
    vkDeviceWaitIdle(device_);
    for (auto& [handle, buf] : buffers_) DestroyRawBuffer(buf);
    buffers_.clear();
    for (auto& tex : textures_) {
        if (tex.view) vkDestroyImageView(device_, tex.view, nullptr);
        if (tex.image) vkDestroyImage(device_, tex.image, nullptr);
        if (tex.memory) vkFreeMemory(device_, tex.memory, nullptr);
    }
    textures_.clear();
    if (computePipeline_) vkDestroyPipeline(device_, computePipeline_, nullptr);
    for (VkPipeline p : compiledPipelines_) vkDestroyPipeline(device_, p, nullptr);
    compiledPipelines_.clear();
    DestroySwapchain();
    if (renderPass_) vkDestroyRenderPass(device_, renderPass_, nullptr);
    if (pipelineLayout_) vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    if (sampler_) vkDestroySampler(device_, sampler_, nullptr);
    if (descriptorPool_) vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    if (setLayout_) vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    for (uint32_t i = 0; i < BUFFERCOUNT; ++i) {
        vkDestroySemaphore(device_, imageAvailable_[i], nullptr);
        vkDestroySemaphore(device_, renderFinished_[i], nullptr);
        vkDestroyFence(device_, inFlight_[i], nullptr);
        vkDestroyCommandPool(device_, pools_[i], nullptr);
    }
    vkDestroyDevice(device_, nullptr); device_ = nullptr;
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (instance_) vkDestroyInstance(instance_, nullptr);
    instance_ = nullptr;
}

} // namespace sam
