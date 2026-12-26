// Sam — MetalDevice.h: the native Metal GraphicsDevice backend (macOS).
// Phase 2. Mirrors the shape of Wicked Engine's per-API backends
// (GraphicsDevice_Vulkan / _DX12 / _Metal behind one interface), but
// targets classic Metal 3 argument buffers with a macOS 13 baseline
// instead of Wicked's current Metal 4 path — a named simplification so
// Sam runs on any Apple Silicon Mac, not only macOS 26+.
// Implementation is Objective-C++ (MetalDevice.mm); this header is pure
// C++ so main.cpp never sees an ObjC type.
#pragma once
#include "GraphicsDevice.h"
#include <memory>

namespace sam {

class MetalDevice final : public GraphicsDevice {
public:
    MetalDevice();
    ~MetalDevice() override;

    // nativeWindow: GLFWwindow* (the .mm resolves it to NSWindow via
    // glfwGetCocoaWindow). On failure fills error with plain guidance.
    bool Initialize(void* nativeWindow, std::string& error) override;
    void Shutdown() override;
    const DeviceCaps& Caps() const override { return caps_; }
    uint32_t BindlessCapacity() const override { return bindlessCapacity_; }
    bool FlipClipY() const override { return false; } // Metal NDC y is up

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
    struct Impl; // all ObjC/Metal objects live here (MetalDevice.mm)
    std::unique_ptr<Impl> impl_;
    DeviceCaps caps_;
    uint32_t bindlessCapacity_ = 0;
    uint64_t frameCount_ = 0; // FRAMECOUNT
};

} // namespace sam
