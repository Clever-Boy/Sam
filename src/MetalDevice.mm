// Sam — MetalDevice.mm: native Metal backend (Phase 2, macOS 13+).
// Objective-C++ with ARC (CMake sets -fobjc-arc for this file).
//
// How the Phase 1 mechanisms map onto Metal:
//  - Bindless (Lesson 4): one argument buffer = plain MTLBuffer of
//    8-byte gpuResourceIDs, written directly (Metal 3, tier 2). Index 0
//    is a 1x1 white dummy (the null descriptor). Live textures are
//    declared resident per draw with useResources — Metal does not track
//    indirect references for you. Wicked's DX12/Vulkan heaps are the
//    same idea with descriptor slots instead of resource IDs.
//  - PSO cache (Lesson 5): CreatePipeline only records the desc;
//    MTLRenderPipelineState compiles at the first draw through the same
//    PipelineCache/PipelineHash (renderpass_hash = color+depth formats).
//  - Command lists (Lesson 2): one MTLCommandBuffer + render encoder
//    per frame in Phase 2 (per-thread recording stays interface + CPU
//    checks, same simplification as the Vulkan backend). BUFFERCOUNT=2
//    frames in flight via a dispatch semaphore signalled on completion.
//  - Deferred destroy (Lesson 3): BindlessTable recycle rule f+3<=F is
//    shared code; there is no destroy API yet, so nothing queues.
//  - Compute: a smoke kernel runs at startup (dispatch + readback = 42)
//    proving the path Lessons 9/10/16 systems will use.
// Named simplifications vs Wicked: classic Metal 3 argument buffers, not
// Metal 4 argument tables; one shader library (cube.metallib) with fixed
// entry points instead of per-desc shader files; shared-storage buffers
// (unified memory) instead of staged private uploads; no heaps/residency
// sets yet.
#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#include "MetalDevice.h"
#include <algorithm>
#include <cstdio>
#include <cstring>

#ifndef SAM_SHADER_DIR
#define SAM_SHADER_DIR "shaders"
#endif

namespace sam {

struct MetalDevice::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    CAMetalLayer* layer = nil;
    NSWindow* window = nil;
    id<MTLLibrary> library = nil;

    std::unique_ptr<BindlessTable> bindless;
    id<MTLBuffer> argumentBuffer = nil; // capacity * 8 bytes of resource IDs
    std::vector<id<MTLTexture>> textures; // by bindless index; 0 = dummy
    std::vector<id<MTLTexture>> liveTextures; // for useResources residency

    std::vector<id<MTLBuffer>> buffers; // 1-based handles
    std::vector<PipelineStateDesc> pipelineDescs; // 1-based
    PipelineCache<uint32_t> pipelineCache; // -> index into compiledPipelines
    std::vector<id<MTLRenderPipelineState>> compiledPipelines;
    std::vector<id<MTLDepthStencilState>> compiledDepthStates;

    dispatch_semaphore_t frameSemaphore = nil;
    id<CAMetalDrawable> drawable = nil;
    id<MTLCommandBuffer> commandBuffer = nil;
    id<MTLRenderCommandEncoder> encoder = nil;
    // Phase 4: render encoder opens lazily at first draw, after the
    // light-culling compute encoder has run on the same command buffer.
    MTLRenderPassDescriptor* passDesc = nil;
    uint32_t frameW = 0, frameH = 0;
    id<MTLComputePipelineState> lightCullingPso = nil;
    FrameBuffers frameBuffers; // bound storage buffers for this frame

    void EnsureRenderEncoder() {
        if (encoder) return;
        encoder = [commandBuffer renderCommandEncoderWithDescriptor:passDesc];
        [encoder setViewport:(MTLViewport){0, 0, (double)frameW, (double)frameH,
                                           0.0, 1.0}];
        // Metal NDC y is up and the cube faces are CCW from outside, so
        // front = counter-clockwise (Vulkan needed CLOCKWISE).
        [encoder setFrontFacingWinding:MTLWindingCounterClockwise];
    }
    id<MTLTexture> depthTexture = nil;
    uint32_t depthW = 0, depthH = 0;
    uint64_t renderpassHash = 0;

    CommandList currentList;
    PipelineHandle pendingPipeline = INVALID_HANDLE;
    bool dirtyPso = false; // Wicked: dirty_pso, resolved at Draw (predraw)
    BufferHandle boundVertex = INVALID_HANDLE;
    BufferHandle boundIndex = INVALID_HANDLE;
    BufferHandle boundInstance = INVALID_HANDLE;
    bool frameActive = false;

    void WriteBindless(uint32_t index, id<MTLTexture> texture) {
        uint64_t* ids = static_cast<uint64_t*>(argumentBuffer.contents);
        ids[index] = texture.gpuResourceID._impl;
    }
    id<MTLTexture> MakeTexture(uint32_t w, uint32_t h, const uint8_t* pixels) {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:w
                                                              height:h
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead;
        desc.storageMode = MTLStorageModeShared; // unified memory; see header note
        id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
        [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
               mipmapLevel:0
                 withBytes:pixels
               bytesPerRow:w * 4];
        return tex;
    }
};

MetalDevice::MetalDevice() : impl_(std::make_unique<Impl>()) {}
MetalDevice::~MetalDevice() { Shutdown(); }

bool MetalDevice::Initialize(void* nativeWindow, std::string& error) {
    Impl& im = *impl_;
    im.device = MTLCreateSystemDefaultDevice();
    if (!im.device) {
        error = "Sam cannot start: no Metal device found. Sam needs an "
                "Apple Silicon Mac running macOS 13 or later.";
        return false;
    }

    // --- Startup capability check (Phase 2 twin of the Vulkan check).
    MetalCaps mc;
    mc.deviceName = im.device.name.UTF8String;
    NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
    mc.osMajor = (uint32_t)os.majorVersion;
    mc.osMinor = (uint32_t)os.minorVersion;
    // MTLArgumentBuffersTier1 = 0, Tier2 = 1 in the enum; store the
    // human tier number (1/2) the capability verdict compares against.
    mc.argumentBufferTier = (uint32_t)im.device.argumentBuffersSupport + 1;
    mc.maxBufferLength = im.device.maxBufferLength;
    // Highest Apple family we can name; newer silicon reports at least
    // the newest family this SDK knows, so this is a floor, not exact.
    if (@available(macOS 15.0, *)) {
        if ([im.device supportsFamily:MTLGPUFamilyApple9]) mc.gpuFamilyApple = 9;
    }
    if (mc.gpuFamilyApple == 0) {
        if (@available(macOS 14.0, *)) {
            if ([im.device supportsFamily:MTLGPUFamilyApple8]) mc.gpuFamilyApple = 8;
        }
    }
    if (mc.gpuFamilyApple == 0 && [im.device supportsFamily:MTLGPUFamilyApple7])
        mc.gpuFamilyApple = 7;
    CapabilityVerdict verdict = EvaluateMetalCapability(mc);
    if (!verdict.ok) { error = verdict.message; return false; }
    std::printf("[Sam] %s\n", verdict.message.c_str());

    caps_.deviceName = mc.deviceName;
    caps_.driverVersion = "macOS " + std::to_string(mc.osMajor) + "." +
                          std::to_string(mc.osMinor);
    caps_.apiMajor = 3; caps_.apiMinor = 0; // Metal 3 baseline
    caps_.descriptorIndexing = true;
    caps_.updateAfterBind = true;
    bindlessCapacity_ = verdict.bindlessCapacity;

    im.queue = [im.device newCommandQueue];

    // --- Shader library: precompiled metallib shipped next to the binary
    // (the SPIR-V equivalent; end users need no SDK).
    NSString* libPath = [NSString stringWithFormat:@"%s/cube.metallib", SAM_SHADER_DIR];
    NSError* nsError = nil;
    im.library = [im.device newLibraryWithURL:[NSURL fileURLWithPath:libPath]
                                        error:&nsError];
    if (!im.library) {
        error = "Sam cannot start: could not load cube.metallib from " +
                std::string(SAM_SHADER_DIR) +
                ". Rebuild with CMake so the Metal shaders compile "
                "(xcrun metal/metallib), then run again.";
        return false;
    }

    // --- Compute smoke test: dispatch + readback, must read 42.
    {
        id<MTLFunction> fn = [im.library newFunctionWithName:@"samSmoke"];
        id<MTLComputePipelineState> pso =
            [im.device newComputePipelineStateWithFunction:fn error:&nsError];
        id<MTLBuffer> out = [im.device newBufferWithLength:4
                                                   options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [im.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:out offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        uint32_t value = *static_cast<uint32_t*>(out.contents);
        if (!pso || value != 42) {
            error = "Sam cannot start: Metal compute smoke test failed "
                    "(expected 42, got " + std::to_string(value) + ").";
            return false;
        }
        std::printf("[Sam] Metal compute smoke test: PASS (42)\n");
    }

    // --- Bindless argument buffer + index-0 dummy.
    im.bindless = std::make_unique<BindlessTable>(bindlessCapacity_);
    im.argumentBuffer = [im.device newBufferWithLength:bindlessCapacity_ * 8
                                               options:MTLResourceStorageModeShared];
    im.textures.assign(bindlessCapacity_, nil);
    const uint8_t white[4] = {255, 255, 255, 255};
    im.textures[0] = im.MakeTexture(1, 1, white);
    im.WriteBindless(0, im.textures[0]);
    im.liveTextures.push_back(im.textures[0]);

    // --- Window layer: GLFW owns the NSWindow, we attach a CAMetalLayer.
    im.window = glfwGetCocoaWindow(static_cast<GLFWwindow*>(nativeWindow));
    if (!im.window) { error = "Sam cannot start: no Cocoa window."; return false; }
    im.layer = [CAMetalLayer layer];
    im.layer.device = im.device;
    im.layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    im.layer.framebufferOnly = YES;
    im.layer.contentsScale = im.window.backingScaleFactor;
    im.window.contentView.wantsLayer = YES;
    im.window.contentView.layer = im.layer;

    im.frameSemaphore = dispatch_semaphore_create(BUFFERCOUNT);
    // renderpass_hash: color format | depth format (Lesson 5 key part).
    im.renderpassHash = ((uint64_t)MTLPixelFormatBGRA8Unorm << 32) |
                        (uint64_t)MTLPixelFormatDepth32Float;
    return true;
}

void MetalDevice::Shutdown() {
    if (!impl_) return;
    impl_->encoder = nil;
    impl_->commandBuffer = nil;
    impl_->drawable = nil;
    // ARC releases the rest when Impl is destroyed/reset by the owner.
}

BufferHandle MetalDevice::CreateBuffer(const BufferDesc& desc, const void* data) {
    Impl& im = *impl_;
    // Shared storage (unified memory): static and dynamic buffers are
    // the same object on Metal; dynamic ones are rewritten per frame
    // via UpdateBuffer, ringed BUFFERCOUNT-deep by the caller.
    id<MTLBuffer> buffer = data
        ? [im.device newBufferWithBytes:data
                                 length:desc.size
                                options:MTLResourceStorageModeShared]
        : [im.device newBufferWithLength:desc.size
                                 options:MTLResourceStorageModeShared];
    if (im.buffers.empty()) im.buffers.push_back(nil); // handle 0 = invalid
    im.buffers.push_back(buffer);
    return (BufferHandle)im.buffers.size() - 1;
}

void MetalDevice::UpdateBuffer(BufferHandle buffer, const void* data, uint64_t size) {
    Impl& im = *impl_;
    if (buffer == INVALID_HANDLE || buffer >= im.buffers.size()) return;
    id<MTLBuffer> buf = im.buffers[buffer];
    std::memcpy(buf.contents, data, (size_t)std::min<uint64_t>(size, buf.length));
}

TextureHandle MetalDevice::CreateTextureRGBA8(uint32_t w, uint32_t h,
                                               const uint8_t* pixels) {
    Impl& im = *impl_;
    uint32_t index = im.bindless->Allocate();
    if (index == 0) return 0; // table full: index 0 dummy still samples
    im.textures[index] = im.MakeTexture(w, h, pixels);
    im.WriteBindless(index, im.textures[index]);
    im.liveTextures.push_back(im.textures[index]);
    return index;
}

PipelineHandle MetalDevice::CreatePipeline(const PipelineStateDesc& desc) {
    Impl& im = *impl_;
    if (im.pipelineDescs.empty()) im.pipelineDescs.emplace_back(); // 0 = invalid
    im.pipelineDescs.push_back(desc); // deferred: compiles at first draw
    return (PipelineHandle)im.pipelineDescs.size() - 1;
}

bool MetalDevice::BeginFrame() {
    Impl& im = *impl_;
    CGSize size = im.window.contentView.bounds.size;
    CGFloat scale = im.window.backingScaleFactor;
    uint32_t w = (uint32_t)(size.width * scale);
    uint32_t h = (uint32_t)(size.height * scale);
    if (w == 0 || h == 0) return false; // minimized
    im.layer.contentsScale = scale;
    im.layer.drawableSize = CGSizeMake(w, h);

    dispatch_semaphore_wait(im.frameSemaphore, DISPATCH_TIME_FOREVER);
    im.drawable = [im.layer nextDrawable];
    if (!im.drawable) {
        dispatch_semaphore_signal(im.frameSemaphore);
        return false;
    }

    if (!im.depthTexture || im.depthW != w || im.depthH != h) {
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                               width:w
                                                              height:h
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget;
        desc.storageMode = MTLStorageModePrivate;
        im.depthTexture = [im.device newTextureWithDescriptor:desc];
        im.depthW = w; im.depthH = h;
    }

    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = im.drawable.texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(0.05, 0.07, 0.10, 1.0);
    pass.depthAttachment.texture = im.depthTexture;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionDontCare;
    pass.depthAttachment.clearDepth = 1.0;

    im.commandBuffer = [im.queue commandBuffer];
    // Phase 4: render encoder deferred to first draw so the Forward+
    // compute encoder can run first on this command buffer (encoders
    // on one MTLCommandBuffer execute in creation order — the barrier
    // between compute writes and fragment reads is implicit).
    im.passDesc = pass;
    im.frameW = w; im.frameH = h;
    im.encoder = nil;
    im.frameActive = true;
    return true;
}

CommandList* MetalDevice::BeginCommandList() {
    impl_->currentList = CommandList{};
    return &impl_->currentList;
}

void MetalDevice::BindPipeline(CommandList* cmd, PipelineHandle pipeline) {
    impl_->pendingPipeline = pipeline;
    impl_->dirtyPso = true; // resolved at Draw, like Wicked's predraw
    cmd->commands.push_back({CommandType::BindPipeline, pipeline, 0});
}
void MetalDevice::BindVertexBuffer(CommandList* cmd, BufferHandle buffer) {
    impl_->boundVertex = buffer;
    cmd->commands.push_back({CommandType::BindVertexBuffer, buffer, 0});
}
void MetalDevice::BindIndexBuffer(CommandList* cmd, BufferHandle buffer) {
    impl_->boundIndex = buffer;
    cmd->commands.push_back({CommandType::BindIndexBuffer, buffer, 0});
}
void MetalDevice::BindInstanceBuffer(CommandList* cmd, BufferHandle buffer) {
    impl_->boundInstance = buffer;
    cmd->commands.push_back({CommandType::BindInstanceBuffer, buffer, 0});
}

void MetalDevice::DispatchTiledLightCulling(CommandList* cmd,
                                            const FrameBuffers& buffers) {
    Impl& im = *impl_;
    cmd->commands.push_back(
        {CommandType::DispatchCompute, buffers.tileCountX, buffers.tileCountY});
    im.frameBuffers = buffers; // bound again at draw time (vertex/fragment)
    if (!im.frameActive || im.encoder) return; // must precede draws
    if (!im.lightCullingPso) { // lazy compile, like the graphics PSO cache
        NSError* err = nil;
        id<MTLFunction> fn = [im.library newFunctionWithName:@"lightCulling"];
        im.lightCullingPso =
            [im.device newComputePipelineStateWithFunction:fn error:&err];
        if (!im.lightCullingPso)
            std::fprintf(stderr, "[Sam] lightCulling PSO failed: %s\n",
                         err.localizedDescription.UTF8String);
        else
            std::printf("[Sam] light-culling compute pipeline compiled\n");
    }
    if (!im.lightCullingPso) return;
    id<MTLComputeCommandEncoder> enc = [im.commandBuffer computeCommandEncoder];
    [enc setComputePipelineState:im.lightCullingPso];
    [enc setBuffer:im.buffers[buffers.frameParams] offset:0 atIndex:0];
    [enc setBuffer:im.buffers[buffers.lights] offset:0 atIndex:1];
    [enc setBuffer:im.buffers[buffers.entityTiles] offset:0 atIndex:2];
    // One threadgroup per 32x32 tile, 8x8 threads (Wicked THREADSIZE).
    [enc dispatchThreadgroups:MTLSizeMake(buffers.tileCountX, buffers.tileCountY, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc endEncoding];
}

void MetalDevice::DrawIndexedInstanced(CommandList* cmd, uint32_t indexCount,
                                       uint32_t instanceCount, uint32_t firstIndex,
                                       uint32_t firstInstance) {
    Impl& im = *impl_;
    cmd->commands.push_back({CommandType::DrawIndexedInstanced, indexCount, instanceCount});
    if (!im.frameActive || im.pendingPipeline == INVALID_HANDLE) return;
    im.EnsureRenderEncoder(); // Phase 4: after compute, before first draw
    const PipelineStateDesc& desc = im.pipelineDescs[im.pendingPipeline];

    if (im.dirtyPso) { // predraw: JIT-compile on first use (Lesson 5)
        uint32_t compiled = im.pipelineCache.GetOrCompile(
            desc, im.renderpassHash, [&]() -> uint32_t {
                MTLRenderPipelineDescriptor* pd =
                    [[MTLRenderPipelineDescriptor alloc] init];
                pd.vertexFunction = [im.library newFunctionWithName:@"cubeVertex"];
                pd.fragmentFunction = [im.library newFunctionWithName:@"cubeFragment"];
                pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                if (desc.blend) { // transparent queue: alpha over
                    pd.colorAttachments[0].blendingEnabled = YES;
                    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
                    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                }
                // Fixed vertex layout (both backends): buffer 0 per-vertex
                // pos/normal/color float3 + uv float2, stride 44; buffer 1
                // per-instance InstanceData (Phase 4): model columns float4
                // x4, center+radius float4, material index float, stride 96.
                MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
                vd.attributes[0].format = MTLVertexFormatFloat3;
                vd.attributes[0].offset = 0;
                vd.attributes[1].format = MTLVertexFormatFloat3;
                vd.attributes[1].offset = 12;
                vd.attributes[2].format = MTLVertexFormatFloat3;
                vd.attributes[2].offset = 24;
                vd.attributes[3].format = MTLVertexFormatFloat2;
                vd.attributes[3].offset = 36;
                for (int i = 0; i < 4; ++i) vd.attributes[i].bufferIndex = 0;
                vd.layouts[0].stride = sizeof(Vertex);
                for (int i = 0; i < 4; ++i) {
                    vd.attributes[4 + i].format = MTLVertexFormatFloat4;
                    vd.attributes[4 + i].offset = i * 16;
                    vd.attributes[4 + i].bufferIndex = 1;
                }
                vd.attributes[8].format = MTLVertexFormatFloat4;
                vd.attributes[8].offset = 64;
                vd.attributes[8].bufferIndex = 1;
                vd.attributes[9].format = MTLVertexFormatFloat;
                vd.attributes[9].offset = 80;
                vd.attributes[9].bufferIndex = 1;
                vd.layouts[1].stride = sizeof(InstanceData);
                vd.layouts[1].stepFunction = MTLVertexStepFunctionPerInstance;
                vd.layouts[1].stepRate = 1;
                pd.vertexDescriptor = vd;
                NSError* err = nil;
                id<MTLRenderPipelineState> pso =
                    [im.device newRenderPipelineStateWithDescriptor:pd error:&err];
                if (!pso)
                    std::fprintf(stderr, "[Sam] pipeline compile failed: %s\n",
                                 err.localizedDescription.UTF8String);
                MTLDepthStencilDescriptor* dd =
                    [[MTLDepthStencilDescriptor alloc] init];
                dd.depthCompareFunction = desc.depthTest ? MTLCompareFunctionLess
                                                        : MTLCompareFunctionAlways;
                dd.depthWriteEnabled = desc.depthWrite;
                im.compiledPipelines.push_back(pso);
                im.compiledDepthStates.push_back(
                    [im.device newDepthStencilStateWithDescriptor:dd]);
                std::printf("[Sam] PSO JIT-compiled at first draw (cache miss)\n");
                return (uint32_t)im.compiledPipelines.size() - 1;
            });
        [im.encoder setRenderPipelineState:im.compiledPipelines[compiled]];
        [im.encoder setDepthStencilState:im.compiledDepthStates[compiled]];
        [im.encoder setCullMode:desc.cullMode == CullMode::Back ? MTLCullModeBack
                                 : desc.cullMode == CullMode::Front ? MTLCullModeFront
                                                                    : MTLCullModeNone];
        im.dirtyPso = false;
    }

    [im.encoder setVertexBuffer:im.buffers[im.boundVertex] offset:0 atIndex:0];
    [im.encoder setVertexBuffer:im.buffers[im.boundInstance] offset:0 atIndex:1];
    // Phase 4 Forward+ storage buffers (see cube.metal buffer indices).
    if (im.frameBuffers.frameParams != INVALID_HANDLE) {
        [im.encoder setVertexBuffer:im.buffers[im.frameBuffers.frameParams]
                             offset:0 atIndex:2];
        [im.encoder setFragmentBuffer:im.buffers[im.frameBuffers.frameParams]
                               offset:0 atIndex:2];
        [im.encoder setFragmentBuffer:im.buffers[im.frameBuffers.lights]
                               offset:0 atIndex:3];
        [im.encoder setFragmentBuffer:im.buffers[im.frameBuffers.materials]
                               offset:0 atIndex:4];
        [im.encoder setFragmentBuffer:im.buffers[im.frameBuffers.entityTiles]
                               offset:0 atIndex:5];
    }
    [im.encoder setFragmentBuffer:im.argumentBuffer offset:0 atIndex:1];
    // Residency: Metal must be told which textures the argument buffer
    // references indirectly, or validation/GPU faults follow.
    [im.encoder useResources:reinterpret_cast<const id<MTLResource>*>(im.liveTextures.data())
                       count:im.liveTextures.size()
                       usage:MTLResourceUsageRead
                      stages:MTLRenderStageFragment];
    // One draw per InstancedBatch subset; baseInstance is the batch's
    // dataOffset (Wicked: ObjectPushConstants.instance_offset).
    [im.encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexCount:indexCount
                             indexType:MTLIndexTypeUInt32
                           indexBuffer:im.buffers[im.boundIndex]
                     indexBufferOffset:firstIndex * sizeof(uint32_t)
                         instanceCount:instanceCount
                            baseVertex:0
                          baseInstance:firstInstance];
}

void MetalDevice::SubmitCommandLists(const std::vector<CommandList*>&) {
    // Phase 2 encodes draws immediately into the frame's single encoder
    // (same simplification as Vulkan's one primary command buffer);
    // per-thread MTLCommandBuffers arrive with the Phase 3 job system.
}

void MetalDevice::EndFrame() {
    Impl& im = *impl_;
    if (!im.frameActive) return;
    im.EnsureRenderEncoder(); // a frame with no draws still clears+presents
    [im.encoder endEncoding];
    dispatch_semaphore_t sem = im.frameSemaphore;
    [im.commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
        dispatch_semaphore_signal(sem);
    }];
    [im.commandBuffer presentDrawable:im.drawable];
    [im.commandBuffer commit];
    im.encoder = nil;
    im.commandBuffer = nil;
    im.drawable = nil;
    im.frameActive = false;
    ++frameCount_; // FRAMECOUNT
    im.bindless->Collect(frameCount_); // f+3<=F recycle (nothing queued yet)
}

} // namespace sam
