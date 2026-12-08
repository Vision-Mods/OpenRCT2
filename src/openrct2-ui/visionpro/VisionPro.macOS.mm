/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

// The headset's renderer (VisionPro.h). The drawing engines hand each finished frame over as palette indices
// (SubmitFrame); a thread of its own draws the newest one at the headset's rate, whatever rate the game runs at.
//
// The headset sees textured quads placed in the room, drawn with depth: the park as a diorama on a table in front
// of the player, one card a sprite (VisionProScene.h), and behind it the game's frame on a screen, for its windows.
// The game thread paints the park into cards and sprites new to the atlas each frame; the headset's thread colours
// the atlas with the game's palette (so palette animation, such as water, plays) and draws the newest cards.

#if defined(__APPLE__) && defined(ENABLE_VISIONPRO)

    #include "VisionPro.h"

    #include "VisionProBridge.h"
    #include "VisionProScene.h"

    #import <AppKit/AppKit.h>
    #import <Metal/Metal.h>
    #include <atomic>
    #include <mutex>
    #include <openrct2/Diagnostic.h>
    #include <os/log.h>
    #include <pthread.h>
    #include <simd/simd.h>

using namespace OpenRCT2;

// VisionPro.swift: adds Window › Show on Apple Vision Pro (main thread)
extern "C" void openrct2_visionpro_install_menu(void);

namespace
{
    // In metres, placed for the player's first pose of each session: the diorama on a table in front, the screen
    // behind it and above, clear of the diorama's tallest things
    constexpr float kDioramaSize = 1.2f;
    constexpr float kDioramaDistance = 1.3f;
    constexpr float kDioramaDrop = 0.55f;
    constexpr float kScreenWidth = 2.0f;
    constexpr float kScreenDistance = 3.0f;
    constexpr float kScreenRise = 0.45f;
    constexpr int kAtlasMipLevels = 4; // as deep as the padding between the atlas's sprites keeps them apart

    // ---------- Frames from the game ----------

    // The game writes a slot no one reads and publishes it as the newest; the headset reads the newest.
    // Four slots: one newest, up to three still read by frames in flight.
    constexpr int kSlotCount = 4;

    struct FrameSlot
    {
        id<MTLTexture> indices; // R8Uint
        Drawing::GamePalette palette{};
        uint64_t sequence = 0;
        int readers = 0;
    };

    std::mutex gFramesMutex;
    FrameSlot gSlots[kSlotCount];
    int gNewestSlot = -1;
    uint64_t gSequence = 0;

    id<MTLDevice> gDevice; // the headset layer's, set before gDrawing
    std::atomic<bool> gDrawing{ false };

    // ---------- The park from the game ----------

    // The newest scene, and every atlas upload of its generation the headset has not taken yet
    std::mutex gSceneMutex;
    std::shared_ptr<Ui::VisionPro::Scene> gNewestScene;
    std::vector<Ui::VisionPro::AtlasUpload> gPendingUploads;
    std::vector<uint8_t> gPendingBytes;
    uint32_t gPendingGeneration = 0;
    bool gSceneTaken = true; // the game paints the next scene once the headset has taken the last one
    std::atomic<bool> gAtlasLost{ false }; // a new session's atlas starts empty

    Ui::VisionPro::SceneBuilder& Builder() // main thread
    {
        static Ui::VisionPro::SceneBuilder builder;
        return builder;
    }

    // ---------- The headset ----------

    NSString* const kShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

// The game's frame: palette indices to colour, into a mipmapped sRGB texture
struct FullscreenOut { float4 position [[position]]; };

vertex FullscreenOut frame_vertex(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return { float4(p * 2 - 1, 0, 1) };
}

float3 linear_colour(uchar4 bgra) {
    float3 c = float3(bgra.zyx) / 255.0;
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

fragment float4 frame_fragment(FullscreenOut in [[stage_in]], texture2d<uint> indices [[texture(0)]],
                               constant uchar4* palette [[buffer(0)]]) {
    return float4(linear_colour(palette[indices.read(uint2(in.position.xy)).r]), 1);
}

// The sprite atlas: the same, premultiplied, where index 0 is transparent
fragment float4 atlas_fragment(FullscreenOut in [[stage_in]], texture2d<uint> indices [[texture(0)]],
                               constant uchar4* palette [[buffer(0)]]) {
    uint index = indices.read(uint2(in.position.xy)).r;
    return index == 0 ? float4(0) : float4(linear_colour(palette[index]), 1);
}

// A sprite's card in the diorama (SceneCard), in game units
struct Card {
    packed_float3 origin;
    packed_float3 right;
    packed_float3 down;
    packed_ushort4 atlas;
    uint flags;
    packed_float3 tintAdd;
    packed_float3 tintMultiply;
};
struct CardUniforms { float4x4 modelViewProjection; float halfExtent; uint layer; };
struct CardOut {
    float4 position [[position]];
    float2 uv;
    float2 ground;
    uint flags [[flat]];
    float3 tintAdd [[flat]];
    float3 tintMultiply [[flat]];
    uint layer [[render_target_array_index]];
};

vertex CardOut card_vertex(uint vid [[vertex_id]], uint iid [[instance_id]], device const Card* cards [[buffer(0)]],
                           constant CardUniforms& u [[buffer(1)]]) {
    Card card = cards[iid];
    float2 pixels = float2(vid & 1, vid >> 1) * float2(card.atlas.zw);
    float3 p = float3(card.origin) + float3(card.right) * pixels.x + float3(card.down) * pixels.y;
    CardOut out;
    out.position = u.modelViewProjection * float4(p, 1);
    out.uv = (float2(card.atlas.xy) + pixels) / float(ATLAS_SIZE);
    out.ground = p.xz;
    out.flags = card.flags;
    out.tintAdd = float3(card.tintAdd);
    out.tintMultiply = float3(card.tintMultiply);
    out.layer = u.layer;
    return out;
}

// Cards on the ground stop at the diorama's edges
bool outside(CardOut in, constant CardUniforms& u) {
    return (in.flags & 1) != 0 && any(abs(in.ground) > u.halfExtent);
}

fragment float4 card_fragment(CardOut in [[stage_in]], texture2d<float> atlas [[texture(0)]], sampler s [[sampler(0)]],
                              constant CardUniforms& u [[buffer(1)]]) {
    if (outside(in, u)) discard_fragment();
    float4 c = atlas.sample(s, in.uv);
    if (c.a < 0.5) discard_fragment();
    return float4(c.rgb / c.a, 1);
}

// Translucent cards (water, glass) filter what is behind them: destination × multiply + add, by dual-source blending
struct TintOut { float4 add [[color(0), index(0)]]; float4 multiply [[color(0), index(1)]]; };

fragment TintOut card_tint_fragment(CardOut in [[stage_in]], texture2d<float> atlas [[texture(0)]],
                                    sampler s [[sampler(0)]], constant CardUniforms& u [[buffer(1)]]) {
    if (outside(in, u)) discard_fragment();
    float coverage = atlas.sample(s, in.uv).a;
    if (coverage < 0.02) discard_fragment();
    return { float4(in.tintAdd * coverage, 0), float4(mix(float3(1), in.tintMultiply, coverage), 1) };
}

// A textured quad in the room, x and y in -0.5...0.5 of its model
struct QuadUniforms { float4x4 modelViewProjection; uint layer; };
struct QuadOut { float4 position [[position]]; float2 uv; uint layer [[render_target_array_index]]; };

vertex QuadOut quad_vertex(uint vid [[vertex_id]], constant QuadUniforms& u [[buffer(0)]]) {
    float2 uv = float2(vid & 1, vid >> 1);
    return { u.modelViewProjection * float4(uv.x - 0.5, 0.5 - uv.y, 0, 1), uv, u.layer };
}

fragment float4 quad_fragment(QuadOut in [[stage_in]], texture2d<float> texture [[texture(0)]], sampler s [[sampler(0)]]) {
    float4 c = texture.sample(s, in.uv);
    if (c.a < 0.5) discard_fragment();
    return c;
}
)";

    struct QuadUniforms
    {
        simd_float4x4 modelViewProjection;
        uint32_t layer;
    };

    struct CardUniforms
    {
        simd_float4x4 modelViewProjection;
        float halfExtent;
        uint32_t layer;
    };

    enum class PipelineKind : uint64_t
    {
        quad,
        card,
        cardTint,
    };

    // Where the head's pose puts things: its position and its heading across the floor
    struct Heading
    {
        simd_float3 position, forward, right;
    };

    Heading HeadingOf(simd_float4x4 head)
    {
        simd_float3 forward = -head.columns[2].xyz;
        forward.y = 0;
        forward = simd_length(forward) > 1e-3f ? simd_normalize(forward) : simd_make_float3(0, 0, -1);
        return { head.columns[3].xyz, forward, simd_cross(forward, simd_make_float3(0, 1, 0)) };
    }

    bool gSceneAdded = false; // main thread

    // Also to the unified log (subsystem io.openrct2.visionpro), next to the system's RemoteCompositor messages
    os_log_t VisionProLog()
    {
        static os_log_t log = os_log_create("io.openrct2.visionpro", "renderer");
        return log;
    }

    void LogInfo(NSString* message)
    {
        LOG_INFO("[Vision Pro] %s", message.UTF8String);
        os_log(VisionProLog(), "%{public}s", message.UTF8String);
    }

    void LogError(NSString* message)
    {
        LOG_ERROR("[Vision Pro] %s", message.UTF8String);
        os_log_error(VisionProLog(), "%{public}s", message.UTF8String);
    }

    class API_AVAILABLE(macos(26.0)) Renderer
    {
        id<MTLDevice> _device;
        id<MTLCommandQueue> _queue;
        id<MTLLibrary> _library;
        id<MTLRenderPipelineState> _framePipeline;
        id<MTLRenderPipelineState> _atlasPipeline;
        NSMutableDictionary<NSNumber*, id<MTLRenderPipelineState>>* _pipelines = [NSMutableDictionary dictionary];
        id<MTLDepthStencilState> _depthState;
        id<MTLDepthStencilState> _depthTestState; // tested, not written: translucent cards
        id<MTLSamplerState> _sampler;
        id<MTLSamplerState> _atlasSampler;

        id<MTLTexture> _screen; // the newest frame, in colour
        uint64_t _shownSequence = 0;

        // The park: its newest cards, and the sprites they show as palette indices and in colour
        std::shared_ptr<Ui::VisionPro::Scene> _scene;
        id<MTLBuffer> _cards;
        id<MTLTexture> _atlasIndices;
        id<MTLTexture> _atlasColours;
        uint32_t _atlasGeneration = 0;
        uint32_t _atlasUsedHeight = 0;
        Drawing::GamePalette _atlasPalette{};

        bool _placed = false;
        simd_float4x4 _placedFor; // the head's pose the screen was placed for

    public:
        bool Setup(id<MTLDevice> device)
        {
            _device = device;
            NSError* error = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.preprocessorMacros = @{ @"ATLAS_SIZE" : @(Ui::VisionPro::kAtlasSize) };
            _library = [device newLibraryWithSource:kShaderSource options:options error:&error];
            if (_library == nil)
            {
                LogError([NSString stringWithFormat:@"No shader library: %@", error.localizedDescription]);
                return false;
            }

            MTLRenderPipelineDescriptor* frame = [MTLRenderPipelineDescriptor new];
            frame.vertexFunction = [_library newFunctionWithName:@"frame_vertex"];
            frame.fragmentFunction = [_library newFunctionWithName:@"frame_fragment"];
            frame.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
            _framePipeline = [device newRenderPipelineStateWithDescriptor:frame error:&error];
            if (_framePipeline == nil)
            {
                LogError([NSString stringWithFormat:@"No frame pipeline: %@", error.localizedDescription]);
                return false;
            }

            MTLRenderPipelineDescriptor* atlas = [MTLRenderPipelineDescriptor new];
            atlas.vertexFunction = frame.vertexFunction;
            atlas.fragmentFunction = [_library newFunctionWithName:@"atlas_fragment"];
            atlas.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm_sRGB;
            _atlasPipeline = [device newRenderPipelineStateWithDescriptor:atlas error:&error];
            if (_atlasPipeline == nil)
            {
                LogError([NSString stringWithFormat:@"No atlas pipeline: %@", error.localizedDescription]);
                return false;
            }

            MTLDepthStencilDescriptor* depth = [MTLDepthStencilDescriptor new];
            depth.depthCompareFunction = MTLCompareFunctionGreater; // reverse Z
            depth.depthWriteEnabled = YES;
            _depthState = [device newDepthStencilStateWithDescriptor:depth];
            depth.depthWriteEnabled = NO;
            _depthTestState = [device newDepthStencilStateWithDescriptor:depth];

            MTLSamplerDescriptor* sampler = [MTLSamplerDescriptor new];
            sampler.minFilter = MTLSamplerMinMagFilterLinear;
            sampler.magFilter = MTLSamplerMinMagFilterLinear;
            sampler.mipFilter = MTLSamplerMipFilterLinear;
            sampler.maxAnisotropy = 8;
            sampler.sAddressMode = MTLSamplerAddressModeClampToEdge;
            sampler.tAddressMode = MTLSamplerAddressModeClampToEdge;
            _sampler = [device newSamplerStateWithDescriptor:sampler];
            // Sprites keep their pixels up close
            sampler.magFilter = MTLSamplerMinMagFilterNearest;
            sampler.lodMaxClamp = kAtlasMipLevels - 1;
            _atlasSampler = [device newSamplerStateWithDescriptor:sampler];

            using Ui::VisionPro::kAtlasSize;
            MTLTextureDescriptor* indices = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint
                                                                                               width:kAtlasSize
                                                                                              height:kAtlasSize
                                                                                           mipmapped:NO];
            indices.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            indices.storageMode = MTLStorageModePrivate;
            _atlasIndices = [device newTextureWithDescriptor:indices];
            MTLTextureDescriptor* colours = [MTLTextureDescriptor
                texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                             width:kAtlasSize
                                            height:kAtlasSize
                                         mipmapped:YES];
            colours.mipmapLevelCount = kAtlasMipLevels;
            colours.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            colours.storageMode = MTLStorageModePrivate;
            _atlasColours = [device newTextureWithDescriptor:colours];

            _queue = [device newCommandQueue];
            return _depthState != nil && _depthTestState != nil && _sampler != nil && _atlasSampler != nil
                && _atlasIndices != nil && _atlasColours != nil && _queue != nil;
        }

        void Run(cp_layer_renderer_t layer, ar_device_t arDevice)
        {
            ar_session_t session = ar_session_create_with_device(arDevice);
            ar_world_tracking_configuration_t configuration = ar_world_tracking_configuration_create();
            ar_world_tracking_provider_t worldTracking = ar_world_tracking_provider_create(configuration);
            ar_data_providers_t providers = ar_data_providers_create();
            ar_data_providers_add_data_provider(providers, worldTracking);
            ar_session_run(session, providers);

            LogInfo(@"Headset connected");
            uint64_t frames = 0;
            for (;;)
            {
                @autoreleasepool
                {
                    cp_layer_renderer_state state = cp_layer_renderer_get_state(layer);
                    if (state == cp_layer_renderer_state_invalidated)
                        break;
                    if (state == cp_layer_renderer_state_paused)
                    {
                        cp_layer_renderer_wait_until_running(layer);
                        continue;
                    }

                    cp_frame_t frame = cp_layer_renderer_query_next_frame(layer);
                    if (frame == nullptr)
                        continue;
                    cp_frame_timing_t timing = cp_frame_predict_timing(frame);
                    if (timing == nullptr)
                        continue;
                    cp_frame_start_update(frame);
                    cp_frame_end_update(frame);
                    cp_time_wait_until(cp_frame_timing_get_optimal_input_time(timing));

                    cp_drawable_array_t drawables = cp_frame_query_drawables(frame);
                    size_t drawableCount = cp_drawable_array_get_count(drawables);
                    // The space is closing: a frame without drawables takes no submission
                    if (drawableCount == 0)
                        continue;

                    cp_frame_start_submission(frame);
                    id<MTLCommandBuffer> commandBuffer = [_queue commandBuffer];
                    UpdateScreen(commandBuffer);
                    UpdateScene(commandBuffer);
                    for (size_t i = 0; i < drawableCount; i++)
                    {
                        Draw(cp_drawable_array_get_drawable(drawables, i), worldTracking, commandBuffer);
                    }
                    [commandBuffer commit];
                    cp_frame_end_submission(frame);

                    if (frames++ == 0)
                        LogInfo(@"First frame for the headset");
                }
            }

            // Let frames in flight release their slots before the game stops submitting
            id<MTLCommandBuffer> last = [_queue commandBuffer];
            [last commit];
            [last waitUntilCompleted];
            ar_session_stop(session);
            LogInfo([NSString stringWithFormat:@"Headset disconnected after %llu frames", frames]);
        }

    private:
        // Colours the newest frame from the game into _screen when there is a new one
        void UpdateScreen(id<MTLCommandBuffer> commandBuffer)
        {
            int slotIndex = -1;
            id<MTLTexture> indices;
            Drawing::GamePalette palette;
            {
                std::lock_guard lock(gFramesMutex);
                if (gNewestSlot >= 0 && gSlots[gNewestSlot].sequence != _shownSequence)
                {
                    slotIndex = gNewestSlot;
                    FrameSlot& slot = gSlots[slotIndex];
                    slot.readers++;
                    indices = slot.indices;
                    palette = slot.palette;
                    _shownSequence = slot.sequence;
                }
            }
            if (slotIndex < 0)
                return;

            [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
              std::lock_guard lock(gFramesMutex);
              gSlots[slotIndex].readers--;
            }];

            if (_screen == nil || _screen.width != indices.width || _screen.height != indices.height)
            {
                MTLTextureDescriptor* descriptor = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                 width:indices.width
                                                height:indices.height
                                             mipmapped:YES];
                descriptor.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                descriptor.storageMode = MTLStorageModePrivate;
                _screen = [_device newTextureWithDescriptor:descriptor];
            }

            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
            pass.colorAttachments[0].texture = _screen;
            pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:pass];
            [encoder setRenderPipelineState:_framePipeline];
            [encoder setFragmentTexture:indices atIndex:0];
            [encoder setFragmentBytes:palette.data() length:sizeof(palette) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder endEncoding];

            id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
            [blit generateMipmapsForTexture:_screen];
            [blit endEncoding];
        }

        // Takes the newest scene from the game, with the sprites new to the atlas, and colours the atlas when its
        // sprites or the palette changed
        void UpdateScene(id<MTLCommandBuffer> commandBuffer)
        {
            std::shared_ptr<Ui::VisionPro::Scene> scene;
            std::vector<Ui::VisionPro::AtlasUpload> uploads;
            std::vector<uint8_t> bytes;
            uint32_t generation;
            {
                std::lock_guard lock(gSceneMutex);
                if (gNewestScene != nullptr && gNewestScene != _scene)
                    scene = gNewestScene;
                uploads.swap(gPendingUploads);
                bytes.swap(gPendingBytes);
                generation = gPendingGeneration;
                gSceneTaken = true;
            }

            bool recolour = false;
            if (generation != _atlasGeneration)
            {
                // A new atlas: empty, so that around its sprites it is transparent
                MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
                pass.colorAttachments[0].texture = _atlasIndices;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                [[commandBuffer renderCommandEncoderWithDescriptor:pass] endEncoding];
                _atlasGeneration = generation;
                _atlasUsedHeight = 0;
                recolour = true;
            }

            if (!uploads.empty())
            {
                id<MTLBuffer> staging = [_device newBufferWithBytes:bytes.data()
                                                             length:bytes.size()
                                                            options:MTLResourceStorageModeShared];
                id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
                for (const auto& upload : uploads)
                {
                    [blit copyFromBuffer:staging
                               sourceOffset:upload.offset
                          sourceBytesPerRow:upload.width
                        sourceBytesPerImage:static_cast<NSUInteger>(upload.width) * upload.height
                                 sourceSize:MTLSizeMake(upload.width, upload.height, 1)
                                  toTexture:_atlasIndices
                           destinationSlice:0
                           destinationLevel:0
                          destinationOrigin:MTLOriginMake(upload.x, upload.y, 0)];
                    _atlasUsedHeight = std::max<uint32_t>(_atlasUsedHeight, upload.y + upload.height);
                }
                [blit endEncoding];
                recolour = true;
            }

            if (scene != nullptr)
            {
                _scene = scene;
                _cards = scene->cards.empty() ? nil
                                              : [_device newBufferWithBytes:scene->cards.data()
                                                                     length:scene->cards.size() * sizeof(scene->cards[0])
                                                                    options:MTLResourceStorageModeShared];
                if (std::memcmp(scene->palette.data(), _atlasPalette.data(), sizeof(_atlasPalette)) != 0)
                {
                    _atlasPalette = scene->palette;
                    recolour = true;
                }
            }

            if (!recolour || _atlasUsedHeight == 0)
                return;

            // Only the rows in use, padding below included
            const uint32_t height = std::min(_atlasUsedHeight + 8, Ui::VisionPro::kAtlasSize);
            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
            pass.colorAttachments[0].texture = _atlasColours;
            pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:pass];
            const double atlasSize = Ui::VisionPro::kAtlasSize;
            [encoder setViewport:{ 0, 0, atlasSize, static_cast<double>(height), 0, 1 }];
            [encoder setRenderPipelineState:_atlasPipeline];
            [encoder setFragmentTexture:_atlasIndices atIndex:0];
            [encoder setFragmentBytes:_atlasPalette.data() length:sizeof(_atlasPalette) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder endEncoding];

            id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
            [blit generateMipmapsForTexture:_atlasColours];
            [blit endEncoding];
        }

        // Upright, facing the head, ahead of it and above its height: the head's position and heading only
        static simd_float4x4 ScreenModel(simd_float4x4 head, float aspect)
        {
            Heading heading = HeadingOf(head);
            simd_float3 up = { 0, 1, 0 };
            simd_float3 centre = heading.position + heading.forward * kScreenDistance + up * kScreenRise;
            return simd_float4x4{ {
                simd_make_float4(heading.right * kScreenWidth, 0),
                simd_make_float4(up * (kScreenWidth / aspect), 0),
                simd_make_float4(-heading.forward, 0),
                simd_make_float4(centre, 1),
            } };
        }

        // Game units to the room: the diorama on a table ahead of the head and below it, its game camera's side
        // facing the head
        static simd_float4x4 DioramaModel(simd_float4x4 head, float halfExtent)
        {
            Heading heading = HeadingOf(head);
            simd_float3 up = { 0, 1, 0 };
            simd_float3 centre = heading.position + heading.forward * kDioramaDistance - up * kDioramaDrop;
            float scale = kDioramaSize / (halfExtent * 2);
            return simd_float4x4{ {
                simd_make_float4(heading.right * scale, 0),
                simd_make_float4(up * scale, 0),
                simd_make_float4(-heading.forward * scale, 0),
                simd_make_float4(centre, 1),
            } };
        }

        id<MTLRenderPipelineState> Pipeline(PipelineKind kind, MTLPixelFormat colour, MTLPixelFormat depth)
        {
            NSNumber* key = @(static_cast<uint64_t>(kind) << 48 | static_cast<uint64_t>(colour) << 24
                              | static_cast<uint64_t>(depth));
            id<MTLRenderPipelineState> pipeline = _pipelines[key];
            if (pipeline != nil)
                return pipeline;

            MTLRenderPipelineDescriptor* descriptor = [MTLRenderPipelineDescriptor new];
            switch (kind)
            {
                case PipelineKind::quad:
                    descriptor.vertexFunction = [_library newFunctionWithName:@"quad_vertex"];
                    descriptor.fragmentFunction = [_library newFunctionWithName:@"quad_fragment"];
                    break;
                case PipelineKind::card:
                    descriptor.vertexFunction = [_library newFunctionWithName:@"card_vertex"];
                    descriptor.fragmentFunction = [_library newFunctionWithName:@"card_fragment"];
                    break;
                case PipelineKind::cardTint:
                {
                    descriptor.vertexFunction = [_library newFunctionWithName:@"card_vertex"];
                    descriptor.fragmentFunction = [_library newFunctionWithName:@"card_tint_fragment"];
                    MTLRenderPipelineColorAttachmentDescriptor* attachment = descriptor.colorAttachments[0];
                    attachment.blendingEnabled = YES;
                    attachment.rgbBlendOperation = MTLBlendOperationAdd;
                    attachment.sourceRGBBlendFactor = MTLBlendFactorOne;
                    attachment.destinationRGBBlendFactor = MTLBlendFactorSource1Color;
                    attachment.alphaBlendOperation = MTLBlendOperationAdd;
                    attachment.sourceAlphaBlendFactor = MTLBlendFactorZero;
                    attachment.destinationAlphaBlendFactor = MTLBlendFactorOne;
                    break;
                }
            }
            descriptor.colorAttachments[0].pixelFormat = colour;
            descriptor.depthAttachmentPixelFormat = depth;
            descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
            NSError* error = nil;
            pipeline = [_device newRenderPipelineStateWithDescriptor:descriptor error:&error];
            if (pipeline == nil)
            {
                LogError([NSString stringWithFormat:@"No pipeline %llu: %@", static_cast<uint64_t>(kind),
                                                    error.localizedDescription]);
                return nil;
            }
            _pipelines[key] = pipeline;
            return pipeline;
        }

        // The scene for one view, once placed: the diorama's opaque cards, the screen, then the translucent cards
        void EncodeScene(id<MTLRenderCommandEncoder> encoder, simd_float4x4 viewProjection, uint32_t slice,
                         MTLPixelFormat colourFormat, MTLPixelFormat depthFormat)
        {
            if (!_placed)
                return;
            [encoder setCullMode:MTLCullModeNone];

            const bool drawCards = _cards != nil && _scene->atlasGeneration == _atlasGeneration;
            const NSUInteger opaqueCount = drawCards ? _scene->opaqueCount : 0;
            const NSUInteger translucentCount = drawCards ? _scene->cards.size() - _scene->opaqueCount : 0;
            CardUniforms cardUniforms = {};
            if (drawCards)
            {
                cardUniforms = { simd_mul(viewProjection, DioramaModel(_placedFor, _scene->halfExtent)),
                                 _scene->halfExtent, slice };
            }
            auto bindCards = [&] {
                [encoder setVertexBuffer:_cards offset:0 atIndex:0];
                [encoder setVertexBytes:&cardUniforms length:sizeof(cardUniforms) atIndex:1];
                [encoder setFragmentBytes:&cardUniforms length:sizeof(cardUniforms) atIndex:1];
                [encoder setFragmentTexture:_atlasColours atIndex:0];
                [encoder setFragmentSamplerState:_atlasSampler atIndex:0];
            };

            id<MTLRenderPipelineState> cardPipeline = opaqueCount > 0
                ? Pipeline(PipelineKind::card, colourFormat, depthFormat)
                : nil;
            if (cardPipeline != nil)
            {
                bindCards();
                [encoder setRenderPipelineState:cardPipeline];
                [encoder setDepthStencilState:_depthState];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip
                            vertexStart:0
                            vertexCount:4
                          instanceCount:opaqueCount
                           baseInstance:0];
            }

            id<MTLRenderPipelineState> quadPipeline = _screen != nil
                ? Pipeline(PipelineKind::quad, colourFormat, depthFormat)
                : nil;
            if (quadPipeline != nil)
            {
                float aspect = static_cast<float>(_screen.width) / static_cast<float>(_screen.height);
                QuadUniforms uniforms = { simd_mul(viewProjection, ScreenModel(_placedFor, aspect)), slice };
                [encoder setRenderPipelineState:quadPipeline];
                [encoder setDepthStencilState:_depthState];
                [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:0];
                [encoder setFragmentTexture:_screen atIndex:0];
                [encoder setFragmentSamplerState:_sampler atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            }

            id<MTLRenderPipelineState> tintPipeline = translucentCount > 0
                ? Pipeline(PipelineKind::cardTint, colourFormat, depthFormat)
                : nil;
            if (tintPipeline != nil)
            {
                bindCards();
                [encoder setRenderPipelineState:tintPipeline];
                [encoder setDepthStencilState:_depthTestState];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip
                            vertexStart:0
                            vertexCount:4
                          instanceCount:translucentCount
                           baseInstance:opaqueCount];
            }
        }

        void Draw(cp_drawable_t drawable, ar_world_tracking_provider_t worldTracking, id<MTLCommandBuffer> commandBuffer)
        {
            cp_frame_timing_t timing = cp_drawable_get_frame_timing(drawable);
            ar_device_anchor_t anchor = ar_device_anchor_create();
            CFTimeInterval presentation = cp_time_to_cf_time_interval(cp_frame_timing_get_presentation_time(timing));
            bool tracked = ar_world_tracking_provider_query_device_anchor_at_timestamp(worldTracking, presentation, anchor)
                == ar_device_anchor_query_status_success;
            simd_float4x4 head = tracked ? ar_anchor_get_origin_from_anchor_transform(anchor) : matrix_identity_float4x4;
            if (tracked)
            {
                cp_drawable_set_device_anchor(drawable, anchor);
                if (!_placed)
                {
                    _placedFor = head;
                    _placed = true;
                }
            }

            size_t viewCount = cp_drawable_get_view_count(drawable);
            size_t textureCount = cp_drawable_get_texture_count(drawable);
            size_t rateMapCount = cp_drawable_get_rasterization_rate_map_count(drawable);
            // One pass a texture: a layered layout has one texture of two slices, a dedicated one two textures,
            // a shared one one texture that both views' viewports lie in
            for (size_t t = 0; t < textureCount; t++)
            {
                id<MTLTexture> colour = cp_drawable_get_color_texture(drawable, t);
                id<MTLTexture> depth = cp_drawable_get_depth_texture(drawable, t);
                MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
                pass.colorAttachments[0].texture = colour;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                pass.depthAttachment.texture = depth;
                pass.depthAttachment.loadAction = MTLLoadActionClear;
                pass.depthAttachment.storeAction = MTLStoreActionStore;
                pass.depthAttachment.clearDepth = 0;
                pass.renderTargetArrayLength = colour.textureType == MTLTextureType2DArray ? colour.arrayLength : 1;
                if (t < rateMapCount)
                    pass.rasterizationRateMap = cp_drawable_get_rasterization_rate_map(drawable, t);

                id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:pass];
                for (size_t v = 0; v < viewCount; v++)
                {
                    cp_view_t view = cp_drawable_get_view(drawable, v);
                    cp_view_texture_map_t map = cp_view_get_view_texture_map(view);
                    if (cp_view_texture_map_get_texture_index(map) != t)
                        continue;

                    simd_float4x4 eye = simd_mul(head, cp_view_get_transform(view));
                    simd_float4x4 viewProjection = simd_mul(
                        cp_drawable_compute_projection(drawable, cp_axis_direction_convention_right_up_back, v),
                        simd_inverse(eye));
                    [encoder setViewport:cp_view_texture_map_get_viewport(map)];
                    EncodeScene(encoder, viewProjection, static_cast<uint32_t>(cp_view_texture_map_get_slice_index(map)),
                                colour.pixelFormat, depth.pixelFormat);
                }
                [encoder endEncoding];
            }
            cp_drawable_encode_present(drawable, commandBuffer);
        }
    };

    struct API_AVAILABLE(macos(26.0)) RenderArguments
    {
        cp_layer_renderer_t layer;
        ar_device_t device;
    };

    API_AVAILABLE(macos(26.0)) void* RenderThread(void* argument)
    {
        pthread_setname_np("openrct2-visionpro");
        @autoreleasepool
        {
            RenderArguments* arguments = static_cast<RenderArguments*>(argument);
            cp_layer_renderer_t layer = arguments->layer;
            ar_device_t device = arguments->device;
            delete arguments;

            Renderer renderer;
            if (!renderer.Setup(cp_layer_renderer_get_device(layer)))
                return nullptr;

            {
                std::lock_guard lock(gFramesMutex);
                gNewestSlot = -1;
            }
            {
                std::lock_guard lock(gSceneMutex);
                gNewestScene = nullptr;
                gPendingUploads.clear();
                gPendingBytes.clear();
                gSceneTaken = true;
            }
            gAtlasLost.store(true);
            gDevice = cp_layer_renderer_get_device(layer);
            gDrawing.store(true, std::memory_order_release);
            renderer.Run(layer, device);
            gDrawing.store(false, std::memory_order_release);
        }
        return nullptr;
    }
} // namespace



void openrct2_visionpro_render(cp_layer_renderer_t layer, ar_device_t device)
{
    LogInfo(@"Headset layer received");
    if (gDrawing.load())
    {
        LogError(@"A second headset layer while one is drawn for: ignored");
        return;
    }
    auto* arguments = new RenderArguments{ layer, device };
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_USER_INTERACTIVE, 0);
    pthread_t thread;
    if (pthread_create(&thread, &attributes, RenderThread, arguments) != 0)
    {
        LogError(@"No render thread for the headset");
        delete arguments;
        return;
    }
    pthread_detach(thread);
}

bool openrct2_visionpro_is_drawing(void)
{
    return gDrawing.load();
}

void openrct2_visionpro_scene_added(void)
{
    gSceneAdded = true;
}

void openrct2_visionpro_log(bool error, const char* message)
{
    NSString* text = @(message);
    error ? LogError(text) : LogInfo(text);
}

namespace OpenRCT2::Ui::VisionPro
{
    // Paints the park into the headset's next scene, once it has taken the last one (main thread)
    static void SubmitScene();

    void Install()
    {
        openrct2_visionpro_install_menu();
    }

    void RunScene()
    {
        // A wait longer than zero: a zero-timeout poll returns before the before-waiting observers run. It returns
        // as soon as a source fires, and at most a millisecond later otherwise.
        if (gSceneAdded)
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.001, true);
    }

    bool IsDrawing()
    {
        return gDrawing.load(std::memory_order_acquire);
    }

    void SubmitFrame(
        const Drawing::PaletteIndex* bits, uint32_t width, uint32_t height, uint32_t stride,
        const Drawing::GamePalette& palette)
    {
        if (width == 0 || height == 0 || !IsDrawing())
            return;

        int slotIndex = -1;
        {
            std::lock_guard lock(gFramesMutex);
            for (int i = 0; i < kSlotCount; i++)
            {
                if (i != gNewestSlot && gSlots[i].readers == 0)
                {
                    slotIndex = i;
                    break;
                }
            }
        }
        // Every other slot is still read by the headset: it gets the next frame instead
        if (slotIndex < 0)
            return;

        // No one reads a slot that is neither the newest nor has readers: written outside the lock
        @autoreleasepool
        {
            FrameSlot& slot = gSlots[slotIndex];
            if (slot.indices == nil || slot.indices.width != width || slot.indices.height != height
                || slot.indices.device != gDevice)
            {
                MTLTextureDescriptor* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint
                                                                                                      width:width
                                                                                                     height:height
                                                                                                  mipmapped:NO];
                descriptor.usage = MTLTextureUsageShaderRead;
                descriptor.storageMode = MTLStorageModeShared;
                slot.indices = [gDevice newTextureWithDescriptor:descriptor];
                if (slot.indices == nil)
                    return;
            }
            [slot.indices replaceRegion:MTLRegionMake2D(0, 0, width, height) mipmapLevel:0 withBytes:bits bytesPerRow:stride];
            slot.palette = palette;

            std::lock_guard lock(gFramesMutex);
            slot.sequence = ++gSequence;
            gNewestSlot = slotIndex;
        }

        SubmitScene();
    }

    static void SubmitScene()
    {
        {
            std::lock_guard lock(gSceneMutex);
            if (!gSceneTaken)
                return;
        }

        auto& builder = Builder();
        if (gAtlasLost.exchange(false))
            builder.ResetAtlas();
        auto scene = std::make_shared<Ui::VisionPro::Scene>();
        std::vector<Ui::VisionPro::AtlasUpload> uploads;
        std::vector<uint8_t> bytes;
        if (!builder.Build(*scene, uploads, bytes))
        {
            // Sprites drawn for an atlas no one will see
            if (!uploads.empty())
                builder.ResetAtlas();
            return;
        }

        std::lock_guard lock(gSceneMutex);
        if (scene->atlasGeneration != gPendingGeneration)
        {
            gPendingUploads.clear();
            gPendingBytes.clear();
            gPendingGeneration = scene->atlasGeneration;
        }
        const size_t base = gPendingBytes.size();
        for (auto& upload : uploads)
        {
            upload.offset += base;
            gPendingUploads.push_back(upload);
        }
        gPendingBytes.insert(gPendingBytes.end(), bytes.begin(), bytes.end());
        gNewestScene = std::move(scene);
        gSceneTaken = false;
    }
} // namespace OpenRCT2::Ui::VisionPro


#endif
