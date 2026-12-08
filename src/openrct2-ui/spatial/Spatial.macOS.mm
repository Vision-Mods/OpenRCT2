/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

// The park in 3D (Spatial.h), for the headset and for the Mac's own window. The drawing engines hand each finished
// frame over as palette indices (SubmitFrame), together with the main view's paint recorded while that frame was
// painted (SpatialScene.h).
//
// Both show the game's frame as a screen given depth, in three layers:
// - the park: the main view's sprites, one card each, drawn in the order the game drew them, each sunk behind the
//   screen's surface as far as it is from the game's camera, scaled down (kDepthStrength). The order decides what
//   covers what, exactly as in 2D; depth only adds parallax, so the cards are drawn without a depth test (but
//   still write depth, which the compositor reprojects with). Each card lies along the rays from where the eye
//   was placed, so from there it lines up with the 2D frame; the screen's main view is a window onto them, so
//   nothing shows outside it. The park is drawn as palette indices, so glass and water remap what is behind them
//   exactly as in 2D, and is coloured last: through the weather's gloom, the frame's palette and its LightFX light.
// - the flat layer, on the surface: every pixel the game's windows drew (SpatialWindows.h), so what a window
//   leaves transparent shows the park, and under them what the main view drew over its park that is not a
//   sprite: floating money text, rain and snow.
// - the pointer, just in front of the surface (the headset's; the Mac has its own).
//
// The headset (Renderer) draws on a thread of its own at its own rate, whatever rate the game runs at, from where
// the player's head is. The Mac (DesktopView) draws on the main thread over the game's window while the camera
// moves, from an eye that leans with the camera's motion (DesktopCamera.h); at rest it shows the 2D frame.

#if defined(__APPLE__) && defined(ENABLE_SPATIAL)

    #include "Spatial.h"

    #include "DesktopCamera.h"
    #include "VisionProBridge.h"
    #include "SpatialScene.h"
    #include "SpatialWindows.h"

    #import <AppKit/AppKit.h>
    #import <Metal/Metal.h>
    #import <QuartzCore/QuartzCore.h>
    #include <SDL_syswm.h>
    #include <array>
    #include <atomic>
    #include <cstring>
    #include <mutex>
    #include <openrct2/Context.h>
    #include <openrct2/Diagnostic.h>
    #include <openrct2/config/Config.h>
    #include <openrct2/Input.h>
    #include <openrct2/drawing/IDrawingEngine.h>
    #include <openrct2/drawing/LightFX.h>
    #include <openrct2/drawing/RenderTarget.h>
    #include <openrct2/drawing/WeatherDrawer.h>
    #include <openrct2/interface/Viewport.h>
    #include <openrct2/interface/Window.h>
    #include <openrct2/interface/WindowBase.h>
    #include <openrct2/ui/WindowManager.h>
    #include <openrct2/world/Weather.h>
    #include <os/log.h>
    #include <pthread.h>
    #include <simd/simd.h>

using namespace OpenRCT2;

// VisionPro.swift (main thread): adds Window › Show on Apple Vision Pro; closes the space, then calls
// openrct2_visionpro_space_closed
extern "C" void openrct2_visionpro_install_menu(void);
extern "C" void openrct2_visionpro_close_space(void);

// Over the game's window, drawn into while the Mac shows the park in 3D: lets every event through to the game
@interface OpenRCT2ParallaxView : NSView
@end

@implementation OpenRCT2ParallaxView

- (instancetype)initWithFrame:(NSRect)frame
{
    if ((self = [super initWithFrame:frame]))
    {
        self.wantsLayer = YES;
        self.layerContentsRedrawPolicy = NSViewLayerContentsRedrawNever;
        self.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        self.hidden = YES;
    }
    return self;
}

- (CALayer*)makeBackingLayer
{
    return [CAMetalLayer layer];
}

- (NSView*)hitTest:(NSPoint)point
{
    return nil;
}

@end

namespace
{
    // In metres, placed for the player's first pose of each session: ahead of the head and a little above it. The
    // Mac's eye rests as far in front of its window, square to it.
    constexpr float kScreenWidth = 2.0f;
    constexpr float kScreenDistance = 2.5f;
    constexpr float kScreenRise = 0.1f;
    // How much of the park's real depth (at the screen's scale) it gets, and the most it sinks
    constexpr float kDepthStrength = 0.2f;
    constexpr float kMaxPush = 0.6f;
    // How far the pointer floats in front of the surface, in metres
    constexpr float kPointerLift = 0.004f;

    // The pointer: an arrow, '#' outline and '.' fill, drawn kPointerTexels texels a pixel so it stays sharp
    constexpr const char* kArrow[] = {
        "#           ", "##          ", "#.#         ", "#..#        ", "#...#       ", "#....#      ",
        "#.....#     ", "#......#    ", "#.......#   ", "#........#  ", "#.....##### ", "#..#..#     ",
        "#.# #..#    ", "##  #..#    ", "#    #..#   ", "     #..#   ", "      ##    ",
    };
    constexpr uint32_t kArrowRows = sizeof(kArrow) / sizeof(kArrow[0]);
    constexpr uint32_t kArrowColumns = 12;
    constexpr uint32_t kPointerTexels = 4;

    // ---------- Frames from the game ----------

    // Where the main view lies in a frame and what it shows
    struct FrameView
    {
        bool present = false;
        float x = 0, y = 0, width = 0, height = 0; // frame pixels
        float viewX = 0, viewY = 0;                // its top left in the view (Viewport::viewPos)
        float viewPerPixel = 1;
    };

    // A frame's layers as textures, for a renderer to read
    struct FrameTextures
    {
        id<MTLTexture> indices;   // R8Uint
        id<MTLTexture> lights;    // R8Unorm: LightFX's light
        bool hasLights = false;
        id<MTLTexture> interface; // R8Uint: 1 where the game's interface covers the pixel
        id<MTLTexture> overlay;   // R8Uint: what the main view drew over its park, 0 where it drew nothing
        bool hasOverlay = false;
        Drawing::GamePalette palette{};
        Drawing::GamePalette lightPalette{};
    };

    // The game writes a slot no one reads and publishes it as the newest; the headset reads the newest.
    // Four slots: one newest, up to three still read by frames in flight.
    constexpr int kSlotCount = 4;

    struct FrameSlot
    {
        FrameTextures textures;
        simd_float2 pointer = { 0, 0 }; // frame pixels
        bool pointerShown = false;
        FrameView view;
        std::shared_ptr<const Ui::Spatial::Scene> scene; // the main view as this frame painted it
        uint64_t sequence = 0;
        int readers = 0;
    };

    std::mutex gFramesMutex;
    FrameSlot gSlots[kSlotCount];
    int gNewestSlot = -1;
    uint64_t gSequence = 0;

    id<MTLDevice> gDevice; // the headset layer's, set before gDrawing
    std::atomic<bool> gDrawing{ false };
    std::atomic<bool> gRenderThreadRunning{ false }; // until the thread has let go of the layer
    std::atomic<bool> gSpaceClosed{ false };

    // ---------- The atlas from the game ----------

    // Every atlas upload of its generation a renderer has not taken yet, while it collects them. The game adds a
    // frame's uploads before it hands over the frame, and the renderer takes them after it takes a frame.
    class AtlasFeed
    {
        std::mutex _mutex;
        std::vector<Ui::Spatial::AtlasUpload> _uploads;
        std::vector<uint8_t> _bytes;
        uint32_t _generation = 0;

    public:
        std::atomic<bool> collecting{ false };

        void Add(const std::vector<Ui::Spatial::AtlasUpload>& uploads, const std::vector<uint8_t>& bytes,
                 uint32_t generation)
        {
            std::lock_guard lock(_mutex);
            if (generation != _generation)
            {
                _uploads.clear();
                _bytes.clear();
                _generation = generation;
            }
            const size_t base = _bytes.size();
            for (auto upload : uploads)
            {
                upload.offset += base;
                _uploads.push_back(upload);
            }
            _bytes.insert(_bytes.end(), bytes.begin(), bytes.end());
        }

        // Returns the uploads' generation
        uint32_t Take(std::vector<Ui::Spatial::AtlasUpload>& uploads, std::vector<uint8_t>& bytes)
        {
            std::lock_guard lock(_mutex);
            uploads.swap(_uploads);
            bytes.swap(_bytes);
            _uploads.clear();
            _bytes.clear();
            return _generation;
        }

        void Clear()
        {
            std::lock_guard lock(_mutex);
            _uploads.clear();
            _bytes.clear();
        }
    };

    AtlasFeed gHeadsetFeed;
    AtlasFeed gDesktopFeed;
    std::atomic<bool> gAtlasLost{ false }; // a new headset session's atlas starts empty

    // Whether the Mac's window shows the park in 3D this frame (DesktopView; main thread)
    bool DesktopWantsFrame();

    bool IsActive() // main thread
    {
        // Both: the desktop's decision is made once a frame
        const bool desktop = DesktopWantsFrame();
        return gDrawing.load(std::memory_order_acquire) || desktop;
    }

    Ui::Spatial::SceneRecorder& Recorder() // main thread
    {
        static Ui::Spatial::SceneRecorder recorder(IsActive);
        return recorder;
    }

    // ---------- Drawing ----------

    NSString* const kShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

// Palette indices to colour
struct FullscreenOut { float4 position [[position]]; };

vertex FullscreenOut fullscreen_vertex(uint vid [[vertex_id]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return { float4(p * 2 - 1, 0, 1) };
}

float3 linear_colour(float3 c) {
    return select(pow((c + 0.055) / 1.055, 2.4), c / 12.92, c <= 0.04045);
}

// A palette index's colour, lit as the Mac's frame lights it (LightFx::RenderToTexture): its light colour added in
// proportion to the pixel's light (0...255), in sRGB
float3 lit_colour(uint index, float light, constant uchar4* palette, constant uchar4* lightPalette) {
    float3 c = float3(palette[index].zyx) / 255.0;
    if (light > 0) c = min(c + float3(lightPalette[index].zyx) / 255.0 * (light * 6.0 / 256.0), 1.0);
    return linear_colour(c);
}

// The flat layer: the frame where the interface covers it, else what the main view drew over its park (money
// text, rain and snow)
struct FlatLayers { uint lit; uint overlay; };

fragment float4 flat_fragment(FullscreenOut in [[stage_in]], texture2d<uint> indices [[texture(0)]],
                              texture2d<float> lights [[texture(1)]], constant uchar4* palette [[buffer(0)]],
                              constant uchar4* lightPalette [[buffer(1)]], constant FlatLayers& layers [[buffer(2)]],
                              texture2d<uint> interface [[texture(2)]], texture2d<uint> overlay [[texture(3)]]) {
    uint2 p = uint2(in.position.xy);
    uint index = indices.read(p).r;
    if (interface.read(p).r == 0) {
        index = layers.overlay != 0 ? overlay.read(p).r : 0;
        if (index == 0) return float4(0);
    }
    float light = layers.lit != 0 ? round(lights.read(p).r * 255) : 0;
    return float4(lit_colour(index, light, palette, lightPalette), 1);
}

// The screen's model: x and y in -0.5...0.5 across the frame, z in metres towards the head
struct ParkUniforms {
    float4x4 modelViewProjection;
    float4 mainView;   // the main view in the frame's uv: left, top, right, bottom
    float4 mapping;    // frame uv a view unit, and the scene's view position from the main view's, in view units
    float4 placedEye;  // where the head was when the screen was placed
    float4 eye;        // this view's eye
    float2 push;       // metres a unit of depth, and the most
    uint layer;
};

// A point of the frame sunk push metres behind the surface, along the ray from where the head was placed: from
// there it is where the frame has it
float3 sink(float2 uv, float push, constant ParkUniforms& u) {
    float3 e = u.placedEye.xyz;
    float3 p = float3(uv.x - 0.5, 0.5 - uv.y, 0);
    return e + (p - e) * (1 + push / e.z);
}

// Seen through the main view: where the ray from the eye crosses the surface
bool outside_view(float3 p, constant ParkUniforms& u) {
    float3 e = u.eye.xyz;
    if (e.z <= p.z) return false;
    float2 hit = e.xy + (p.xy - e.xy) * (e.z / (e.z - p.z));
    float2 uv = float2(hit.x + 0.5, 0.5 - hit.y);
    return any(uv < u.mainView.xy) || any(uv > u.mainView.zw);
}

// A sprite's card (SceneCard)
struct Card {
    packed_float2 view;
    float depth;
    packed_float2 depthStep;
    packed_ushort4 atlas;
    uint flags;
    uint remap;
    uint remapSize;
};
struct CardOut {
    float4 position [[position]];
    float3 model;
    float2 texel; // in the atlas
    float2 frame; // in the frame's uv, where the 2D frame has it
    uint flags [[flat]];
    uint remap [[flat]];
    uint remapSize [[flat]];
    uint layer [[render_target_array_index]];
};

vertex CardOut card_vertex(uint vid [[vertex_id]], uint iid [[instance_id]], device const Card* cards [[buffer(0)]],
                           constant ParkUniforms& u [[buffer(1)]]) {
    Card card = cards[iid];
    float2 pixels = float2(vid & 1, vid >> 1) * float2(card.atlas.zw);
    // From the scene's view position, in whole pixels (exact): an image's cards in neighbouring columns meet at the
    // same point and compute it identically, so a slope or wall stays seamless across the columns as the eye moves
    float2 at = float2(card.view) + pixels;
    float depth = card.depth + dot(float2(card.depthStep), at);
    float2 uv = u.mainView.xy + (u.mapping.zw + at) * u.mapping.xy;
    float3 p = sink(uv, clamp(-depth * u.push.x, 0.0, u.push.y), u);
    CardOut out;
    out.position = u.modelViewProjection * float4(p, 1);
    out.model = p;
    out.texel = float2(card.atlas.xy) + pixels;
    out.frame = uv;
    out.flags = card.flags;
    out.remap = card.remap;
    out.remapSize = card.remapSize;
    out.layer = u.layer;
    return out;
}

// The park is palette indices until its last pass colours it, so blended cards remap the index behind them as the
// game does. Each pixel keeps the four atlas texels around it (taps) and how far it lies between them, so that the
// last pass filters them as sharp bilinear: each texel a crisp square when magnified, its edges smoothed over one
// screen pixel, and plain bilinear once a texel is a screen pixel or less (the sprites' padding keeps them apart).
struct Taps { uint4 index; float2 f; };

uint atlas_index(texture2d<uint> atlas, int2 p) {
    return atlas.read(uint2(clamp(p, int2(0), int2(ATLAS_SIZE - 1)))).r;
}

Taps atlas_taps(texture2d<uint> atlas, float2 texel) {
    float2 t = texel - 0.5;
    float2 base = floor(t);
    float2 f = clamp((t - base - 0.5) / max(fwidth(texel), float2(1e-4)) + 0.5, 0.0, 1.0);
    int2 i = int2(base);
    return { uint4(atlas_index(atlas, i), atlas_index(atlas, i + int2(1, 0)), atlas_index(atlas, i + int2(0, 1)),
                   atlas_index(atlas, i + int2(1, 1))), f };
}

float4 tap_weights(float2 f) {
    return float4((1 - f.x) * (1 - f.y), f.x * (1 - f.y), (1 - f.x) * f.y, f.x * f.y);
}

// The covered tap that weighs most (index 0 is transparent); 0 when the sprite covers less than a fifth of the pixel.
// Not half: where two sprites meet each covers about half of an edge pixel, and at half both can fail by turns as
// the eye moves, opening a flickering crack
uint nearest_covered(Taps t) {
    float4 w = tap_weights(t.f) * float4(t.index != 0);
    if (w.x + w.y + w.z + w.w < 0.2) return 0;
    return w.x >= max(w.y, max(w.z, w.w)) ? t.index.x : w.y >= max(w.z, w.w) ? t.index.y : w.z >= w.w ? t.index.z : t.index.w;
}

uint pack_taps(uint4 i) { return i.x | (i.y << 8) | (i.z << 16) | (i.w << 24); }
uint4 unpack_taps(uint p) { return uint4(p & 255, (p >> 8) & 255, (p >> 16) & 255, p >> 24); }

// The park's attachments, read and written by each fragment (programmable blending). Within a column the cards
// draw in the game's order, blended ones too; between columns, which only overlap seen from off where the screen was
// placed, the nearer wins. The cards come column by column, so a pixel keeps the column it is in (column) and what
// the columns before it came to (park); a new column takes over from it if it ends nearer. ParkResolve ends the last.
// Both: x the taps, y the filter's x and y and the light (8 bits each), w the depth (reverse z: greater is nearer).
struct ParkTargets {
    uint4 column [[color(1)]]; // z: the column + 1, 0 before any
    uint4 park [[color(2)]];   // z: 0 nothing, 1 the backing, 2 the cards
};

void end_column(thread ParkTargets& t) {
    if (t.column.z != 0 && as_type<float>(t.column.w) >= as_type<float>(t.park.w))
        t.park = uint4(t.column.xy, 2, t.column.w);
}

// A card. An opaque one covers what its column drew before it. A blended one (glass, water, see-through, ghosts)
// remaps it through its palette map, in the game's order as the frame does, so it never fights what it lies on; where
// its column drew nothing (its edge, seen from aside) it remaps what the columns before came to, when in front of it.
fragment ParkTargets card_fragment(CardOut in [[stage_in]], ParkTargets t, texture2d<uint> atlas [[texture(0)]],
                                   texture2d<float> lights [[texture(1)]], sampler linear [[sampler(0)]],
                                   constant ParkUniforms& u [[buffer(0)]], device const uchar* remaps [[buffer(1)]]) {
    if (outside_view(in.model, u)) discard_fragment();
    Taps taps = atlas_taps(atlas, in.texel);
    uint nearest = nearest_covered(taps);
    if (nearest == 0) discard_fragment();

    uint column = (in.flags >> COLUMN_SHIFT) + 1;
    if ((in.flags & BLENDED) != 0) {
        uint map = (in.flags & BLEND_SOURCE) != 0 ? (nearest - 1) * 256 : 0;
        if (map + 256 > in.remapSize) discard_fragment(); // a map the game does not have
        if (t.column.z != column) {
            end_column(t);
            if (t.park.z != 2 || in.position.z < as_type<float>(t.park.w)) discard_fragment();
            t.column = uint4(t.park.xy, column, t.park.w);
        }
        device const uchar* remap = remaps + in.remap + map;
        uint4 behind = unpack_taps(t.column.x);
        uint4 remapped = uint4(remap[behind.x], remap[behind.y], remap[behind.z], remap[behind.w]);
        t.column.x = pack_taps(select(remapped, behind, remapped == 0)); // a remap to 0 leaves it
        return t;
    }

    // Where the sprite is transparent, its nearest covered texel, as unpremultiplying would
    taps.index = select(taps.index, uint4(nearest), taps.index == 0);
    if (t.column.z != column) {
        end_column(t);
        t.column.z = column;
    }
    uint2 f = uint2(round(taps.f * 255));
    uint light = uint(round(lights.sample(linear, in.frame).r * 255));
    t.column.x = pack_taps(taps.index);
    t.column.y = f.x | (f.y << 8) | (light << 16);
    t.column.w = as_type<uint>(in.position.z);
    return t;
}

struct ParkOut { uint4 park [[color(2)]]; };

// Behind every card, black, wider than the main view so it fills the view from any side
struct BackingOut {
    float4 position [[position]];
    float3 model;
    uint layer [[render_target_array_index]];
};

vertex BackingOut backing_vertex(uint vid [[vertex_id]], constant ParkUniforms& u [[buffer(1)]]) {
    float2 size = u.mainView.zw - u.mainView.xy;
    float2 corner = float2(vid & 1, vid >> 1) * 2 - 0.5;
    float3 p = sink(u.mainView.xy + corner * size, u.push.y, u);
    return { u.modelViewProjection * float4(p, 1), p, u.layer };
}

fragment ParkOut backing_fragment(BackingOut in [[stage_in]], constant ParkUniforms& u [[buffer(0)]]) {
    if (outside_view(in.model, u)) discard_fragment();
    return { uint4(0, 0, 1, as_type<uint>(in.position.z)) };
}

// Over the whole view (its viewport is this view's)
struct ResolveOut { float4 position [[position]]; uint layer [[render_target_array_index]]; };

vertex ResolveOut resolve_vertex(uint vid [[vertex_id]], constant uint& layer [[buffer(0)]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    return { float4(p * 2 - 1, 0, 1), layer };
}

// Ends the last column, and gives the park its depth (for blended cards, and the compositor's reprojection)
struct ResolveTargets {
    uint4 park [[color(2)]];
    float depth [[depth(any)]];
};

fragment ResolveTargets resolve_fragment(ResolveOut in [[stage_in]], ParkTargets t) {
    end_column(t);
    return { t.park, as_type<float>(t.park.w) };
}

// The park in colour: each tap through the weather's gloom, coloured with the frame's palette, lit, and filtered
fragment float4 park_colour_fragment(ResolveOut in [[stage_in]], uint4 park [[color(2)]],
                                     constant uchar4* palette [[buffer(0)]], constant uchar4* lightPalette [[buffer(1)]],
                                     constant uchar* gloom [[buffer(2)]]) {
    if (park.z == 0) discard_fragment();
    if (park.z == 1) return float4(0, 0, 0, 1);
    uint4 taps = unpack_taps(park.x);
    float4 w = tap_weights(float2(park.y & 255, (park.y >> 8) & 255) / 255.0);
    float light = float((park.y >> 16) & 255);
    float3 c = w.x * lit_colour(gloom[taps.x], light, palette, lightPalette)
             + w.y * lit_colour(gloom[taps.y], light, palette, lightPalette)
             + w.z * lit_colour(gloom[taps.z], light, palette, lightPalette)
             + w.w * lit_colour(gloom[taps.w], light, palette, lightPalette);
    return float4(c, 1);
}

// A flat, premultiplied layer over a rectangle of the frame: the frame, or the pointer
struct OverlayUniforms {
    float4x4 modelViewProjection;
    float4 rect; // in the frame's uv
    float z;
    uint layer;
};
struct OverlayOut { float4 position [[position]]; float2 uv; uint layer [[render_target_array_index]]; };

vertex OverlayOut overlay_vertex(uint vid [[vertex_id]], constant OverlayUniforms& u [[buffer(0)]]) {
    float2 corner = float2(vid & 1, vid >> 1);
    float2 at = mix(u.rect.xy, u.rect.zw, corner);
    return { u.modelViewProjection * float4(at.x - 0.5, 0.5 - at.y, u.z, 1), corner, u.layer };
}

fragment float4 overlay_fragment(OverlayOut in [[stage_in]], texture2d<float> colour [[texture(0)]],
                                 sampler s [[sampler(0)]]) {
    float4 c = colour.sample(s, in.uv);
    if (c.a < 0.25) discard_fragment(); // its depth only where it mostly covers
    return c;
}

// The Mac's flat layer, magnified onto its window: sharp bilinear, so each frame pixel stays a crisp square with its
// edges smoothed over one window pixel
fragment float4 overlay_sharp_fragment(OverlayOut in [[stage_in]], texture2d<float> colour [[texture(0)]],
                                       sampler s [[sampler(0)]]) {
    float2 size = float2(colour.get_width(), colour.get_height());
    float2 texel = in.uv * size;
    float2 t = texel - 0.5;
    float2 base = floor(t);
    float2 f = clamp((t - base - 0.5) / max(fwidth(texel), float2(1e-4)) + 0.5, 0.0, 1.0);
    return colour.sample(s, (base + 0.5 + f) / size, level(0));
}
)";

    struct ParkUniforms
    {
        simd_float4x4 modelViewProjection;
        simd_float4 mainView, mapping, placedEye, eye;
        simd_float2 push;
        uint32_t layer;
    };

    struct FlatLayers
    {
        uint32_t lit, overlay;
    };

    struct OverlayUniforms
    {
        simd_float4x4 modelViewProjection;
        simd_float4 rect;
        float z;
        uint32_t layer;
    };

    enum class Blending
    {
        none,
        premultiplied,
    };

    // The headset pass's colour attachments past the drawable's own (ParkTargets in the shaders): memoryless
    constexpr MTLPixelFormat kParkTargetFormats[] = {
        MTLPixelFormatRGBA32Uint, // the current column
        MTLPixelFormatRGBA32Uint, // the columns before it, and finally the park
    };
    constexpr size_t kParkTargetCount = std::size(kParkTargetFormats);
    // A layer pipeline's writes: bit n for colour attachment n
    constexpr uint32_t kWritesColour = 0b001;
    constexpr uint32_t kWritesCards = 0b110;
    constexpr uint32_t kWritesPark = 0b100;

    constexpr std::array<uint8_t, 256> IdentityMap()
    {
        std::array<uint8_t, 256> map{};
        for (size_t i = 0; i < map.size(); i++)
            map[i] = static_cast<uint8_t>(i);
        return map;
    }
    constexpr std::array<uint8_t, 256> kIdentityMap = IdentityMap();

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

    // Also to the unified log (subsystem io.openrct2.spatial), next to the system's RemoteCompositor messages
    os_log_t SpatialLog()
    {
        static os_log_t log = os_log_create("io.openrct2.spatial", "renderer");
        return log;
    }

    void LogInfo(NSString* message)
    {
        LOG_INFO("[3D] %s", message.UTF8String);
        os_log(SpatialLog(), "%{public}s", message.UTF8String);
    }

    void LogError(NSString* message)
    {
        LOG_ERROR("[3D] %s", message.UTF8String);
        os_log_error(SpatialLog(), "%{public}s", message.UTF8String);
    }

    // A frame as the game drew it, for a renderer to show
    struct FrameInput
    {
        id<MTLTexture> indices;   // R8Uint: the frame
        id<MTLTexture> interface; // R8Uint: 1 where the game's interface covers the pixel
        id<MTLTexture> overlay;   // R8Uint: what the main view drew over its park; nil for nothing
        id<MTLTexture> lights;    // R8Unorm: LightFX's light; nil for none
        Drawing::GamePalette palette{};
        Drawing::GamePalette lightPalette{};
        FrameView view;
        std::shared_ptr<const Ui::Spatial::Scene> scene; // the main view as this frame painted it
    };

    // The park and the interface of the newest frame, ready to draw into a pass from any eye: the headset's and the
    // Mac's own (DesktopView) each have one. Its atlas takes the sprites the game adds from a feed of its own.
    class SceneRenderer
    {
        id<MTLDevice> _device;
        id<MTLCommandQueue> _queue;
        id<MTLLibrary> _library;
        id<MTLRenderPipelineState> _flatPipeline;
        NSMutableDictionary<NSString*, id<MTLRenderPipelineState>>* _layerPipelines = [NSMutableDictionary dictionary];
        id<MTLDepthStencilState> _alwaysState; // drawn in order, depth written
        id<MTLDepthStencilState> _keepState;   // everywhere, depth kept
        id<MTLSamplerState> _sampler;
        id<MTLTexture> _noOverlay; // 1×1, for frames without
        id<MTLTexture> _noLights;
        AtlasFeed* _feed = nullptr;

        // The newest frame: its interface in colour, where its main view is, and its park's cards
        id<MTLTexture> _flat;
        FrameView _frameView;
        Drawing::GamePalette _palette{};
        Drawing::GamePalette _lightPalette{};
        id<MTLTexture> _lights; // the newest frame's light, or _noLights
        std::shared_ptr<const Ui::Spatial::Scene> _scene;
        id<MTLBuffer> _cards;
        std::shared_ptr<const std::vector<uint8_t>> _remapSource;
        id<MTLBuffer> _remaps;

        // The sprites the cards show, as palette indices
        id<MTLTexture> _atlas;
        uint32_t _atlasGeneration = 0;

        id<MTLTexture> _parkTargets[kParkTargetCount]; // as large as the pass's colour texture

        // writes: for a pass with the park's targets, the colour attachments written (kWrites…); 0 for a pass of the
        // colour attachment alone
        id<MTLRenderPipelineState> MakePipeline(NSString* vertex, NSString* fragment, MTLPixelFormat colour,
                                                MTLPixelFormat depth, Blending blending = Blending::none,
                                                uint32_t writes = 0)
        {
            MTLRenderPipelineDescriptor* descriptor = [MTLRenderPipelineDescriptor new];
            descriptor.vertexFunction = [_library newFunctionWithName:vertex];
            descriptor.fragmentFunction = [_library newFunctionWithName:fragment];
            if (writes != 0)
            {
                for (size_t i = 0; i <= kParkTargetCount; i++)
                {
                    MTLRenderPipelineColorAttachmentDescriptor* target = descriptor.colorAttachments[i];
                    target.pixelFormat = i == 0 ? colour : kParkTargetFormats[i - 1];
                    target.writeMask = (writes >> i) & 1 ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
                }
            }
            MTLRenderPipelineColorAttachmentDescriptor* attachment = descriptor.colorAttachments[0];
            attachment.pixelFormat = colour;
            switch (blending)
            {
                case Blending::none:
                    break;
                case Blending::premultiplied:
                    attachment.blendingEnabled = YES;
                    attachment.sourceRGBBlendFactor = MTLBlendFactorOne;
                    attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
                    attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
                    break;
            }
            descriptor.depthAttachmentPixelFormat = depth;
            descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
            NSError* error = nil;
            id<MTLRenderPipelineState> pipeline = [_device newRenderPipelineStateWithDescriptor:descriptor error:&error];
            if (pipeline == nil)
                LogError([NSString stringWithFormat:@"No %@ pipeline: %@", fragment, error.localizedDescription]);
            return pipeline;
        }

        // A 1×1 texture of 0
        id<MTLTexture> MakeBlank(MTLPixelFormat format)
        {
            MTLTextureDescriptor* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                                  width:1
                                                                                                 height:1
                                                                                              mipmapped:NO];
            descriptor.usage = MTLTextureUsageShaderRead;
            descriptor.storageMode = MTLStorageModeShared;
            id<MTLTexture> texture = [_device newTextureWithDescriptor:descriptor];
            const uint8_t zero = 0;
            [texture replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&zero bytesPerRow:1];
            return texture;
        }

    public:
        bool Setup(id<MTLDevice> device, AtlasFeed& feed)
        {
            _device = device;
            _feed = &feed;
            NSError* error = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.preprocessorMacros = @{
                @"ATLAS_SIZE" : @(Ui::Spatial::kAtlasSize),
                @"COLUMN_SHIFT" : @(Ui::Spatial::kCardColumnShift),
                @"BLENDED" : @(Ui::Spatial::kCardBlended),
                @"BLEND_SOURCE" : @(Ui::Spatial::kCardBlendSource),
            };
            _library = [device newLibraryWithSource:kShaderSource options:options error:&error];
            if (_library == nil)
            {
                LogError([NSString stringWithFormat:@"No shader library: %@", error.localizedDescription]);
                return false;
            }

            _flatPipeline = MakePipeline(@"fullscreen_vertex", @"flat_fragment", MTLPixelFormatRGBA8Unorm_sRGB,
                                         MTLPixelFormatInvalid);

            MTLDepthStencilDescriptor* depth = [MTLDepthStencilDescriptor new];
            depth.depthCompareFunction = MTLCompareFunctionAlways;
            depth.depthWriteEnabled = YES;
            _alwaysState = [device newDepthStencilStateWithDescriptor:depth];
            depth.depthWriteEnabled = NO;
            _keepState = [device newDepthStencilStateWithDescriptor:depth];

            MTLSamplerDescriptor* sampler = [MTLSamplerDescriptor new];
            sampler.minFilter = MTLSamplerMinMagFilterLinear;
            sampler.magFilter = MTLSamplerMinMagFilterLinear;
            sampler.mipFilter = MTLSamplerMipFilterLinear;
            sampler.maxAnisotropy = 8;
            sampler.sAddressMode = MTLSamplerAddressModeClampToEdge;
            sampler.tAddressMode = MTLSamplerAddressModeClampToEdge;
            _sampler = [device newSamplerStateWithDescriptor:sampler];

            using Ui::Spatial::kAtlasSize;
            MTLTextureDescriptor* atlas = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint
                                                                                             width:kAtlasSize
                                                                                            height:kAtlasSize
                                                                                         mipmapped:NO];
            atlas.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            atlas.storageMode = MTLStorageModePrivate;
            _atlas = [device newTextureWithDescriptor:atlas];

            _queue = [device newCommandQueue];
            _noOverlay = MakeBlank(MTLPixelFormatR8Uint);
            _noLights = MakeBlank(MTLPixelFormatR8Unorm);
            _lights = _noLights;
            return _flatPipeline != nil && _alwaysState != nil && _keepState != nil && _sampler != nil && _atlas != nil
                && _queue != nil && _noOverlay != nil && _noLights != nil;
        }

        id<MTLDevice> Device() const
        {
            return _device;
        }

        id<MTLCommandQueue> Queue() const
        {
            return _queue;
        }

        id<MTLSamplerState> Sampler() const
        {
            return _sampler;
        }

        id<MTLDepthStencilState> AlwaysState() const
        {
            return _alwaysState;
        }

        // The newest frame's interface in colour (mipmapped), or nil before the first
        id<MTLTexture> Flat() const
        {
            return _flat;
        }

        simd_float2 FrameSize() const
        {
            return _flat != nil ? simd_make_float2(_flat.width, _flat.height) : simd_make_float2(1, 1);
        }

        // Takes a frame: colours its interface, and takes its cards and palette and the sprites new to the atlas
        void Update(id<MTLCommandBuffer> commandBuffer, const FrameInput& frame)
        {
            _lights = frame.lights != nil ? frame.lights : _noLights;
            _lightPalette = frame.lightPalette;
            _frameView = frame.view;
            ColourFlat(commandBuffer, frame.indices, frame.interface, frame.overlay, frame.palette);
            UpdateAtlas(commandBuffer);
            _palette = frame.palette;

            const auto& scene = frame.scene;
            if (scene != _scene)
            {
                _scene = scene;
                _cards = scene == nullptr || scene->cards.empty()
                    ? nil
                    : [_device newBufferWithBytes:scene->cards.data()
                                           length:scene->cards.size() * sizeof(scene->cards[0])
                                          options:MTLResourceStorageModeShared];
                auto remaps = scene != nullptr ? scene->remaps : nullptr;
                if (remaps != _remapSource)
                {
                    _remapSource = remaps;
                    _remaps = remaps == nullptr || remaps->empty()
                        ? nil
                        : [_device newBufferWithBytes:remaps->data()
                                               length:remaps->size()
                                              options:MTLResourceStorageModeShared];
                }
            }
        }

        // The park's targets for a pass's colour texture: tile memory only, as they live for one pass
        bool EnsureParkTargets(id<MTLTexture> colour)
        {
            for (size_t i = 0; i < kParkTargetCount; i++)
            {
                id<MTLTexture> target = _parkTargets[i];
                if (target != nil && target.width == colour.width && target.height == colour.height
                    && target.arrayLength == colour.arrayLength && target.textureType == colour.textureType)
                    continue;
                MTLTextureDescriptor* descriptor = [MTLTextureDescriptor new];
                descriptor.textureType = colour.textureType;
                descriptor.pixelFormat = kParkTargetFormats[i];
                descriptor.width = colour.width;
                descriptor.height = colour.height;
                descriptor.arrayLength = colour.arrayLength;
                descriptor.usage = MTLTextureUsageRenderTarget;
                descriptor.storageMode = MTLStorageModeMemoryless;
                _parkTargets[i] = [_device newTextureWithDescriptor:descriptor];
                if (_parkTargets[i] == nil)
                    return false;
            }
            return true;
        }

        // Attaches the park's targets (EnsureParkTargets) to a pass, cleared
        void AttachParkTargets(MTLRenderPassDescriptor* pass)
        {
            for (size_t i = 0; i < kParkTargetCount; i++)
            {
                MTLRenderPassColorAttachmentDescriptor* target = pass.colorAttachments[i + 1];
                target.texture = _parkTargets[i];
                target.loadAction = MTLLoadActionClear;
                target.storeAction = MTLStoreActionDontCare;
                target.clearColor = MTLClearColorMake(0, 0, 0, 0); // no column yet, nothing in the park
            }
        }

        // A layer's pipeline for a pass's formats
        id<MTLRenderPipelineState> LayerPipeline(NSString* vertex, NSString* fragment, Blending blending,
                                                 uint32_t writes, MTLPixelFormat colour, MTLPixelFormat depth)
        {
            NSString* key = [NSString stringWithFormat:@"%@/%lu/%lu", fragment, static_cast<unsigned long>(colour),
                                                       static_cast<unsigned long>(depth)];
            id<MTLRenderPipelineState> pipeline = _layerPipelines[key];
            if (pipeline == nil)
            {
                pipeline = MakePipeline(vertex, fragment, colour, depth, blending, writes);
                if (pipeline != nil)
                    _layerPipelines[key] = pipeline;
            }
            return pipeline;
        }

        // A flat layer over a rectangle of the frame (in its uv), z metres in front of the surface
        void EncodeOverlay(id<MTLRenderCommandEncoder> encoder, simd_float4x4 modelViewProjection, uint32_t slice,
                           id<MTLTexture> texture, simd_float4 rect, float z)
        {
            OverlayUniforms uniforms = { modelViewProjection, rect, z, slice };
            [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:0];
            [encoder setFragmentTexture:texture atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }

        // The park behind the main view: a black backing, the cards in the game's order, then the park in colour.
        // The screen's model has x and y in -0.5...0.5 across the frame and z in metres towards the eye; placedEye
        // is where the frame lines up from, and eye is this view's, both in the model.
        void EncodePark(id<MTLRenderCommandEncoder> encoder, simd_float4x4 modelViewProjection, simd_float4 placedEye,
                        simd_float4 eye, uint32_t slice, MTLPixelFormat colourFormat, MTLPixelFormat depthFormat)
        {
            const FrameView& view = _frameView;
            const simd_float2 frameSize = FrameSize();
            if (!view.present || view.width < 1 || view.height < 1)
                return;
            id<MTLRenderPipelineState> backing = LayerPipeline(@"backing_vertex", @"backing_fragment", Blending::none,
                                                               kWritesPark, colourFormat, depthFormat);
            id<MTLRenderPipelineState> cards = LayerPipeline(@"card_vertex", @"card_fragment", Blending::none,
                                                             kWritesCards, colourFormat, depthFormat);
            id<MTLRenderPipelineState> resolve = LayerPipeline(@"resolve_vertex", @"resolve_fragment", Blending::none,
                                                               kWritesPark, colourFormat, depthFormat);
            id<MTLRenderPipelineState> colour = LayerPipeline(@"resolve_vertex", @"park_colour_fragment",
                                                              Blending::none, kWritesColour, colourFormat, depthFormat);
            if (backing == nil || cards == nil || resolve == nil || colour == nil)
                return;
            const bool haveCards = _cards != nil && _scene->atlasGeneration == _atlasGeneration;

            const float sceneX = _scene != nullptr ? _scene->viewX : view.viewX;
            const float sceneY = _scene != nullptr ? _scene->viewY : view.viewY;
            // A unit of depth is sqrt(2) view units
            const float metresPerUnit = kDepthStrength * static_cast<float>(M_SQRT2) / view.viewPerPixel
                * (kScreenWidth / frameSize.x);
            ParkUniforms uniforms = {
                modelViewProjection,
                simd_make_float4(view.x / frameSize.x, view.y / frameSize.y, (view.x + view.width) / frameSize.x,
                                 (view.y + view.height) / frameSize.y),
                simd_make_float4(1 / (view.viewPerPixel * frameSize.x), 1 / (view.viewPerPixel * frameSize.y),
                                 sceneX - view.viewX, sceneY - view.viewY),
                placedEye,
                eye,
                simd_make_float2(metresPerUnit, kMaxPush),
                slice,
            };
            [encoder setDepthStencilState:_alwaysState];
            [encoder setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
            [encoder setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:0];

            [encoder setRenderPipelineState:backing];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

            if (haveCards)
            {
                [encoder setRenderPipelineState:cards];
                [encoder setVertexBuffer:_cards offset:0 atIndex:0];
                [encoder setFragmentTexture:_atlas atIndex:0];
                [encoder setFragmentTexture:_lights atIndex:1];
                [encoder setFragmentSamplerState:_sampler atIndex:0];
                if (_remaps != nil)
                    [encoder setFragmentBuffer:_remaps offset:0 atIndex:1];
                else // no blended cards
                    [encoder setFragmentBytes:kIdentityMap.data() length:kIdentityMap.size() atIndex:1];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip
                            vertexStart:0
                            vertexCount:4
                          instanceCount:_scene->cards.size()];
            }

            [encoder setRenderPipelineState:resolve];
            [encoder setVertexBytes:&slice length:sizeof(slice) atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

            const std::array<uint8_t, 256>& gloom = _scene != nullptr ? _scene->gloom : kIdentityMap;
            [encoder setRenderPipelineState:colour];
            [encoder setDepthStencilState:_keepState]; // the park's, from the resolve
            [encoder setVertexBytes:&slice length:sizeof(slice) atIndex:0];
            [encoder setFragmentBytes:_palette.data() length:sizeof(_palette) atIndex:0];
            [encoder setFragmentBytes:_lightPalette.data() length:sizeof(_lightPalette) atIndex:1];
            [encoder setFragmentBytes:gloom.data() length:gloom.size() atIndex:2];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder setDepthStencilState:_alwaysState];
        }

    private:
        // The flat layer in colour: the interface, and the overlay (nil for none) where it leaves the main view
        void ColourFlat(id<MTLCommandBuffer> commandBuffer, id<MTLTexture> indices, id<MTLTexture> interface,
                        id<MTLTexture> overlay, const Drawing::GamePalette& palette)
        {
            if (_flat == nil || _flat.width != indices.width || _flat.height != indices.height)
            {
                MTLTextureDescriptor* descriptor = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                 width:indices.width
                                                height:indices.height
                                             mipmapped:YES];
                descriptor.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                descriptor.storageMode = MTLStorageModePrivate;
                _flat = [_device newTextureWithDescriptor:descriptor];
            }

            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
            pass.colorAttachments[0].texture = _flat;
            pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:pass];
            [encoder setRenderPipelineState:_flatPipeline];
            [encoder setFragmentTexture:indices atIndex:0];
            [encoder setFragmentTexture:_lights atIndex:1];
            [encoder setFragmentTexture:interface atIndex:2];
            [encoder setFragmentTexture:overlay != nil ? overlay : _noOverlay atIndex:3];
            [encoder setFragmentBytes:palette.data() length:sizeof(palette) atIndex:0];
            [encoder setFragmentBytes:_lightPalette.data() length:sizeof(_lightPalette) atIndex:1];
            const FlatLayers layers = { _lights != _noLights, overlay != nil };
            [encoder setFragmentBytes:&layers length:sizeof(layers) atIndex:2];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [encoder endEncoding];

            id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
            [blit generateMipmapsForTexture:_flat];
            [blit endEncoding];
        }

        // Takes the sprites new to the atlas
        void UpdateAtlas(id<MTLCommandBuffer> commandBuffer)
        {
            std::vector<Ui::Spatial::AtlasUpload> uploads;
            std::vector<uint8_t> bytes;
            const uint32_t generation = _feed->Take(uploads, bytes);

            if (generation != _atlasGeneration)
            {
                // A new atlas: empty, so that around its sprites it is transparent
                MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
                pass.colorAttachments[0].texture = _atlas;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                [[commandBuffer renderCommandEncoderWithDescriptor:pass] endEncoding];
                _atlasGeneration = generation;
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
                                  toTexture:_atlas
                           destinationSlice:0
                           destinationLevel:0
                          destinationOrigin:MTLOriginMake(upload.x, upload.y, 0)];
                }
                [blit endEncoding];
            }
        }
    };

    // The headset's renderer, on a thread of its own: the newest frame on a screen placed in the room
    class API_AVAILABLE(macos(26.0)) Renderer
    {
        SceneRenderer _renderer;
        id<MTLTexture> _pointerTexture;
        simd_float2 _pointer = { 0, 0 };
        bool _pointerShown = false;
        uint64_t _shownSequence = 0;

        bool _placed = false;
        simd_float4x4 _placedFor; // the head's pose the screen was placed for

    public:
        bool Setup(id<MTLDevice> device)
        {
            if (!_renderer.Setup(device, gHeadsetFeed))
                return false;
            _pointerTexture = MakePointerTexture(device);
            return _pointerTexture != nil;
        }

        // The arrow, premultiplied, kPointerTexels texels a pixel and mipmapped
        id<MTLTexture> MakePointerTexture(id<MTLDevice> device)
        {
            constexpr uint32_t width = kArrowColumns * kPointerTexels, height = kArrowRows * kPointerTexels;
            std::vector<uint32_t> texels(width * height, 0);
            for (uint32_t y = 0; y < height; y++)
            {
                for (uint32_t x = 0; x < width; x++)
                {
                    const char c = kArrow[y / kPointerTexels][x / kPointerTexels];
                    texels[y * width + x] = c == '#' ? 0xFF000000u : c == '.' ? 0xFFFFFFFFu : 0; // RGBA, little endian
                }
            }
            MTLTextureDescriptor* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                                                                                  width:width
                                                                                                 height:height
                                                                                              mipmapped:YES];
            descriptor.usage = MTLTextureUsageShaderRead;
            descriptor.storageMode = MTLStorageModeShared;
            id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
            if (texture == nil)
                return nil;
            [texture replaceRegion:MTLRegionMake2D(0, 0, width, height)
                       mipmapLevel:0
                         withBytes:texels.data()
                       bytesPerRow:width * sizeof(uint32_t)];
            id<MTLCommandBuffer> commandBuffer = [_renderer.Queue() commandBuffer];
            id<MTLBlitCommandEncoder> blit = [commandBuffer blitCommandEncoder];
            [blit generateMipmapsForTexture:texture];
            [blit endEncoding];
            [commandBuffer commit];
            return texture;
        }

        void Run(cp_layer_renderer_t layer, ar_device_t arDevice)
        {
            // Progressive immersion presents only through a drawable render context, which needs the layered layout
            if (cp_layer_renderer_configuration_get_layout(cp_layer_renderer_get_configuration(layer))
                != cp_layer_renderer_layout_layered)
            {
                LogError(@"The headset offered no layered layout, which progressive immersion needs: not drawing");
                return;
            }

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
                    id<MTLCommandBuffer> commandBuffer = [_renderer.Queue() commandBuffer];
                    UpdateFrame(commandBuffer);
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
            id<MTLCommandBuffer> last = [_renderer.Queue() commandBuffer];
            [last commit];
            [last waitUntilCompleted];
            ar_session_stop(session);
            LogInfo([NSString stringWithFormat:@"Headset disconnected after %llu frames", frames]);
        }

    private:
        // Takes the newest frame from the game, when there is a new one
        void UpdateFrame(id<MTLCommandBuffer> commandBuffer)
        {
            int slotIndex = -1;
            FrameInput frame;
            {
                std::lock_guard lock(gFramesMutex);
                if (gNewestSlot >= 0 && gSlots[gNewestSlot].sequence != _shownSequence)
                {
                    slotIndex = gNewestSlot;
                    FrameSlot& slot = gSlots[slotIndex];
                    slot.readers++;
                    frame.indices = slot.textures.indices;
                    frame.interface = slot.textures.interface;
                    frame.overlay = slot.textures.hasOverlay ? slot.textures.overlay : nil;
                    frame.lights = slot.textures.hasLights ? slot.textures.lights : nil;
                    frame.lightPalette = slot.textures.lightPalette;
                    frame.palette = slot.textures.palette;
                    frame.scene = slot.scene;
                    frame.view = slot.view;
                    _pointer = slot.pointer;
                    _pointerShown = slot.pointerShown;
                    _shownSequence = slot.sequence;
                }
            }
            if (slotIndex < 0)
                return;

            [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer>) {
              std::lock_guard lock(gFramesMutex);
              gSlots[slotIndex].readers--;
            }];
            _renderer.Update(commandBuffer, frame);
        }

        // Upright, facing the head, ahead of it and above its height: the head's position and heading only. Its
        // model's z is in metres.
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

        // The screen for one view, once placed: the park, then the interface and the pointer in front of it
        void EncodeScene(id<MTLRenderCommandEncoder> encoder, simd_float4x4 viewProjection, simd_float3 eye,
                         uint32_t slice, MTLPixelFormat colourFormat, MTLPixelFormat depthFormat)
        {
            if (!_placed || _renderer.Flat() == nil)
                return;
            const simd_float2 frameSize = _renderer.FrameSize();
            const simd_float4x4 model = ScreenModel(_placedFor, frameSize.x / frameSize.y);
            const simd_float4x4 modelViewProjection = simd_mul(viewProjection, model);
            const simd_float4x4 toModel = simd_inverse(model);
            [encoder setCullMode:MTLCullModeNone];

            _renderer.EncodePark(encoder, modelViewProjection,
                                 simd_mul(toModel, simd_make_float4(_placedFor.columns[3].xyz, 1)),
                                 simd_mul(toModel, simd_make_float4(eye, 1)), slice, colourFormat, depthFormat);

            id<MTLRenderPipelineState> overlay = _renderer.LayerPipeline(
                @"overlay_vertex", @"overlay_fragment", Blending::premultiplied, kWritesColour, colourFormat, depthFormat);
            if (overlay == nil)
                return;
            [encoder setRenderPipelineState:overlay];
            [encoder setDepthStencilState:_renderer.AlwaysState()];
            [encoder setFragmentSamplerState:_renderer.Sampler() atIndex:0];
            _renderer.EncodeOverlay(encoder, modelViewProjection, slice, _renderer.Flat(), simd_make_float4(0, 0, 1, 1), 0);
            if (_pointerShown)
            {
                // As large as the arrow the game's frame had stamped on it
                const float scale = std::max(1.0f, std::floor(frameSize.y / 540));
                const simd_float2 topLeft = _pointer / frameSize;
                const simd_float2 size = simd_make_float2(kArrowColumns, kArrowRows) * scale / frameSize;
                _renderer.EncodeOverlay(encoder, modelViewProjection, slice, _pointerTexture,
                                        simd_make_float4(topLeft, topLeft + size), kPointerLift);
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
            // Before the render context, which uses it; none while the head is not tracked yet
            cp_drawable_set_device_anchor(drawable, tracked ? anchor : nil);
            if (tracked && !_placed)
            {
                _placedFor = head;
                _placed = true;
            }

            size_t viewCount = cp_drawable_get_view_count(drawable);
            size_t textureCount = cp_drawable_get_texture_count(drawable);
            size_t rateMapCount = cp_drawable_get_rasterization_rate_map_count(drawable);
            // Draws the compositor's own effects (the edge of progressive immersion) and ends the pass; a drawable
            // of a progressive space cannot be presented without one
            cp_drawable_render_context_t renderContext = cp_drawable_add_render_context(drawable, commandBuffer);
            // The layered layout (Run): one texture with a slice a view
            for (size_t t = 0; t < textureCount; t++)
            {
                id<MTLTexture> colour = cp_drawable_get_color_texture(drawable, t);
                id<MTLTexture> depth = cp_drawable_get_depth_texture(drawable, t);
                // Without them the pass still ends through the render context, empty
                const bool parkTargets = _renderer.EnsureParkTargets(colour);
                if (!parkTargets)
                    LogError(@"No memory for the park's targets");
                MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
                if (parkTargets)
                    _renderer.AttachParkTargets(pass);
                // The render context draws into the drawable's own colour attachment among others
                pass.supportColorAttachmentMapping = YES;
                pass.colorAttachments[0].texture = colour;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                // The room shows around the screen (progressive immersion)
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                pass.depthAttachment.texture = depth;
                pass.depthAttachment.loadAction = MTLLoadActionClear;
                pass.depthAttachment.storeAction = MTLStoreActionStore;
                pass.depthAttachment.clearDepth = 0;
                pass.renderTargetArrayLength = viewCount; // as the render context requires
                if (t < rateMapCount)
                    pass.rasterizationRateMap = cp_drawable_get_rasterization_rate_map(drawable, t);

                id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:pass];
                for (size_t v = 0; v < viewCount; v++)
                {
                    cp_view_t view = cp_drawable_get_view(drawable, v);
                    cp_view_texture_map_t map = cp_view_get_view_texture_map(view);
                    if (cp_view_texture_map_get_texture_index(map) != t || !parkTargets)
                        continue;

                    simd_float4x4 eye = simd_mul(head, cp_view_get_transform(view));
                    simd_float4x4 viewProjection = simd_mul(
                        cp_drawable_compute_projection(drawable, cp_axis_direction_convention_right_up_back, v),
                        simd_inverse(eye));
                    [encoder setViewport:cp_view_texture_map_get_viewport(map)];
                    EncodeScene(encoder, viewProjection, eye.columns[3].xyz,
                                static_cast<uint32_t>(cp_view_texture_map_get_slice_index(map)), colour.pixelFormat,
                                depth.pixelFormat);
                }
                cp_drawable_render_context_end_encoding(renderContext, encoder); // ends the encoder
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
            {
                gRenderThreadRunning.store(false);
                return nullptr;
            }

            {
                std::lock_guard lock(gFramesMutex);
                gNewestSlot = -1;
                for (auto& slot : gSlots)
                    slot.scene = nullptr;
            }
            gHeadsetFeed.Clear();
            gHeadsetFeed.collecting.store(true);
            gAtlasLost.store(true);
            gDevice = cp_layer_renderer_get_device(layer);
            gDrawing.store(true, std::memory_order_release);
            renderer.Run(layer, device);
            gDrawing.store(false, std::memory_order_release);
            gHeadsetFeed.collecting.store(false);
        }
        gRenderThreadRunning.store(false);
        return nullptr;
    }

    // ---------- The Mac's own 3D view ----------

    // A frame-sized texture the game writes and a renderer reads
    bool EnsureTexture(id<MTLTexture> __strong& texture, id<MTLDevice> device, uint32_t width, uint32_t height,
                       MTLPixelFormat format = MTLPixelFormatR8Uint)
    {
        if (texture != nil && texture.width == width && texture.height == height && texture.device == device
            && texture.pixelFormat == format)
            return true;
        MTLTextureDescriptor* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                              width:width
                                                                                             height:height
                                                                                          mipmapped:NO];
        descriptor.usage = MTLTextureUsageShaderRead;
        descriptor.storageMode = MTLStorageModeShared;
        texture = [device newTextureWithDescriptor:descriptor];
        return texture != nil;
    }

    // A frame's layers as the game made them, once, for every renderer that takes the frame
    struct FrameLayers
    {
        const Drawing::PaletteIndex* bits;
        uint32_t width, height, stride; // stride in pixels
        const uint8_t* interface;       // width * height
        const uint8_t* overlay;         // width * height, or nullptr for nothing
        const uint8_t* lights;          // width * height, or nullptr for none
        Drawing::GamePalette palette;
        Drawing::GamePalette lightPalette;
    };

    bool FillTextures(FrameTextures& textures, id<MTLDevice> device, const FrameLayers& layers)
    {
        const uint32_t width = layers.width, height = layers.height;
        if (!EnsureTexture(textures.indices, device, width, height)
            || !EnsureTexture(textures.interface, device, width, height))
            return false;
        const MTLRegion region = MTLRegionMake2D(0, 0, width, height);
        [textures.indices replaceRegion:region mipmapLevel:0 withBytes:layers.bits bytesPerRow:layers.stride];
        [textures.interface replaceRegion:region mipmapLevel:0 withBytes:layers.interface bytesPerRow:width];
        textures.hasOverlay = layers.overlay != nullptr && EnsureTexture(textures.overlay, device, width, height);
        if (textures.hasOverlay)
            [textures.overlay replaceRegion:region mipmapLevel:0 withBytes:layers.overlay bytesPerRow:width];
        textures.hasLights = layers.lights != nullptr
            && EnsureTexture(textures.lights, device, width, height, MTLPixelFormatR8Unorm);
        if (textures.hasLights)
            [textures.lights replaceRegion:region mipmapLevel:0 withBytes:layers.lights bytesPerRow:width];
        textures.palette = layers.palette;
        textures.lightPalette = layers.lightPalette;
        return true;
    }

    // The window as a screen 2 m across with the eye square in front of it at rest (main thread). It is shown over
    // the game's window only while the eye is away from rest, and drawn the frame the game drew, so it is always
    // the frame the game just painted, in 3D.
    class DesktopView
    {
        SDL_Window* _sdlWindow = nullptr;
        OpenRCT2ParallaxView* _view;
        CAMetalLayer* _layer;
        SceneRenderer _renderer;
        enum class State
        {
            unprepared,
            ready,
            unavailable,
        };
        State _state = State::unprepared;
        bool _enabled = false;
        bool _shown = false;
        FrameTextures _textures;
        id<MTLTexture> _depth; // memoryless, as large as the drawable
        id<MTLCommandBuffer> _lastCommandBuffer;

        Ui::Spatial::DesktopCamera _camera;
        uint64_t _frame = 0, _decidedFrame = UINT64_MAX;
        bool _wanted = false;

        static double Now()
        {
            return CACurrentMediaTime();
        }

        static Ui::Spatial::CameraPose Pose(const WindowBase* main)
        {
            if (main == nullptr || main->viewport == nullptr || main->viewport->width <= 0
                || main->viewport->height <= 0)
                return {};
            const Viewport& viewport = *main->viewport;
            return {
                true,
                viewport.viewPos.x,
                viewport.viewPos.y,
                static_cast<int8_t>(viewport.zoom),
                viewport.rotation,
                viewport.width,
                viewport.height,
                static_cast<float>(viewport.ViewWidth()) / static_cast<float>(viewport.width),
            };
        }

        NSWindow* Window() const
        {
            SDL_SysWMinfo info;
            SDL_VERSION(&info.version);
            if (_sdlWindow == nullptr || !SDL_GetWindowWMInfo(_sdlWindow, &info) || info.subsystem != SDL_SYSWM_COCOA)
                return nil;
            return info.info.cocoa.window;
        }

        // Ready to draw: shaders built and the view over the window, once. False where it cannot (a Mac without
        // an Apple GPU, which the park's programmable blending needs).
        bool Prepare()
        {
            if (_state != State::unprepared)
                return _state == State::ready;
            _state = State::unavailable;
            NSWindow* window = Window();
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (window == nil || !IsSupported(device))
            {
                LogInfo(@"3D parallax needs an Apple GPU: not available");
                return false;
            }
            if (!_renderer.Setup(device, gDesktopFeed))
                return false;

            _view = [[OpenRCT2ParallaxView alloc] initWithFrame:window.contentView.bounds];
            _layer = static_cast<CAMetalLayer*>(_view.layer);
            _layer.device = device;
            _layer.pixelFormat = MTLPixelFormatBGRA8Unorm_sRGB;
            _layer.framebufferOnly = YES;
            _layer.opaque = YES;
            _layer.maximumDrawableCount = 3;
            [window.contentView addSubview:_view];
            _state = State::ready;
            LogInfo(@"3D parallax ready");
            return true;
        }

        // The eye follows the pointer while it is over the park, when the option says so
        void PointAt(const WindowBase* main)
        {
            const CursorState* cursor = ContextGetCursorState();
            if (!Config::Get().general.parallaxFollowsMouse || main == nullptr || main->viewport == nullptr
                || cursor == nullptr || main->viewport->width <= 0 || main->viewport->height <= 0)
            {
                _camera.Point(nullptr, Now());
                return;
            }
            const Viewport& viewport = *main->viewport;
            const ScreenCoordsXY at = cursor->position - viewport.pos;
            const bool overPark = at.x >= 0 && at.y >= 0 && at.x < viewport.width && at.y < viewport.height
                && Ui::GetWindowManager()->FindFromPoint(cursor->position) == main;
            if (!overPark)
            {
                _camera.Point(nullptr, Now());
                return;
            }
            const float position[2] = { 2.0f * at.x / viewport.width - 1, 2.0f * at.y / viewport.height - 1 };
            _camera.Point(position, Now());
        }

        // The park's programmable blending and tile memory need an Apple GPU
        static bool IsSupported(id<MTLDevice> device)
        {
            return device != nil && [device supportsFamily:MTLGPUFamilyApple7];
        }

        // Collects the sprites from a fresh atlas: the game starts it over at its next recording
        void StartFeed()
        {
            gDesktopFeed.Clear();
            Recorder().ResetAtlas();
            gDesktopFeed.collecting.store(true);
        }

        void Hide()
        {
            if (!_shown)
                return;
            _shown = false;
            os_log_debug(SpatialLog(), "3D parallax hidden");
            [CATransaction begin];
            [CATransaction setDisableActions:YES];
            _view.hidden = YES;
            [CATransaction commit];
        }

    public:
        void Install(SDL_Window* window)
        {
            _sdlWindow = window;
            ViewportSetRotateHandler([](int32_t direction) { return Desktop().BeginRotation(direction); });
            SetEnabled(Config::Get().general.parallax);
        }

        static DesktopView& Desktop();

        bool IsAvailable()
        {
            if (_state == State::unprepared)
            {
                static const bool supported = IsSupported(MTLCreateSystemDefaultDevice());
                return supported;
            }
            return _state == State::ready;
        }

        bool IsEnabled() const
        {
            return _enabled && _state == State::ready;
        }

        // Follows the option (Config general.parallax)
        void SetEnabled(bool enabled)
        {
            if (enabled == _enabled)
                return;
            _enabled = enabled;
            if (enabled)
            {
                if (Prepare())
                    StartFeed();
                return;
            }
            // A rotation swinging in is made at once
            if (const int32_t rotation = _camera.FlushRotation(); rotation != 0)
                ViewportRotateAll(rotation);
            gDesktopFeed.collecting.store(false);
            gDesktopFeed.Clear();
            _camera = {};
            Hide();
        }

        // A rotation the player asked for: the eye swings into it and the cut comes a moment later (Update)
        bool BeginRotation(int32_t direction)
        {
            if (!IsEnabled() || WindowGetMain() == nullptr)
                return false;
            _camera.BeginRotation(direction, Now());
            return true;
        }

        // Once a frame, before input: makes a rotation that is due
        void Update()
        {
            _frame++;
            SetEnabled(Config::Get().general.parallax);
            if (!IsEnabled())
                return;
            if (const int32_t rotation = _camera.RotationDue(Now()); rotation != 0)
                ViewportRotateAll(rotation);
        }

        // Whether this frame is shown in 3D, decided once a frame when it first paints
        bool WantsFrame()
        {
            if (_decidedFrame == _frame)
                return _wanted;
            _decidedFrame = _frame;
            _wanted = false;
            if (IsEnabled())
            {
                const WindowBase* main = WindowGetMain();
                // The game moves the camera as it paints: a scroll it has not made, a smooth scroll to a place, a
                // camera following something
                const bool moving = main != nullptr && main->viewport != nullptr
                    && (main->savedViewPos != main->viewport->viewPos
                        || main->flags.has(WindowFlag::scrollingToLocation) || !main->viewportTargetSprite.IsNull());
                PointAt(main);
                _wanted = _camera.Observe(Pose(main), moving);
            }
            if (!_wanted)
                Hide();
            return _wanted;
        }

        // The frame the game just drew, in 3D from where the eye has got to
        void Present(const FrameLayers& layers, const FrameView& view, std::shared_ptr<const Ui::Spatial::Scene> scene)
        {
            const Ui::Spatial::EyeOffset offset = _camera.Advance(Pose(WindowGetMain()), Now());
            // At rest the 3D view is the 2D frame (a jump of the camera moves no eye). The first frame after the
            // headset's atlas was lost has no scene: the 2D frame shows instead.
            const bool atRest = offset.x == 0 && offset.y == 0 && offset.z == 0 && _camera.AtRest();
            if (atRest || scene == nullptr || _state != State::ready)
            {
                Hide();
                return;
            }

            @autoreleasepool
            {
                // The textures are written again only once the GPU has read them
                if (_lastCommandBuffer != nil)
                    [_lastCommandBuffer waitUntilCompleted];
                if (!FillTextures(_textures, _renderer.Device(), layers))
                    return;

                NSWindow* window = _view.window;
                if (window == nil)
                    return;
                // Above the game's own views, which the SDL renderer may have added since
                NSView* content = window.contentView;
                if (content.subviews.lastObject != _view)
                    [content addSubview:_view positioned:NSWindowAbove relativeTo:nil];
                const CGFloat scale = window.backingScaleFactor;
                const CGSize size = CGSizeMake(std::round(content.bounds.size.width * scale),
                                               std::round(content.bounds.size.height * scale));
                if (size.width < 1 || size.height < 1)
                    return;
                if (!CGSizeEqualToSize(_layer.drawableSize, size))
                {
                    _layer.contentsScale = scale;
                    _layer.drawableSize = size;
                }

                id<CAMetalDrawable> drawable = [_layer nextDrawable];
                if (drawable == nil)
                    return;
                id<MTLTexture> colour = drawable.texture;
                if (!_renderer.EnsureParkTargets(colour) || !EnsureDepth(colour))
                    return;

                id<MTLCommandBuffer> commandBuffer = [_renderer.Queue() commandBuffer];
                FrameInput frame;
                frame.indices = _textures.indices;
                frame.interface = _textures.interface;
                frame.overlay = _textures.hasOverlay ? _textures.overlay : nil;
                frame.lights = _textures.hasLights ? _textures.lights : nil;
                frame.palette = _textures.palette;
                frame.lightPalette = _textures.lightPalette;
                frame.view = view;
                frame.scene = std::move(scene);
                _renderer.Update(commandBuffer, frame);

                MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
                _renderer.AttachParkTargets(pass);
                pass.colorAttachments[0].texture = colour;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                pass.depthAttachment.texture = _depth;
                pass.depthAttachment.loadAction = MTLLoadActionClear;
                pass.depthAttachment.storeAction = MTLStoreActionDontCare;
                pass.depthAttachment.clearDepth = 0;
                id<MTLRenderCommandEncoder> encoder = [commandBuffer renderCommandEncoderWithDescriptor:pass];
                EncodeScene(encoder, offset, colour.pixelFormat, _depth.pixelFormat);
                [encoder endEncoding];

                // Shown with its first frame, in step with the window
                const bool show = !_shown;
                _layer.presentsWithTransaction = show;
                if (show)
                {
                    [commandBuffer commit];
                    [commandBuffer waitUntilScheduled];
                    [CATransaction begin];
                    [CATransaction setDisableActions:YES];
                    [drawable present];
                    _view.hidden = NO;
                    [CATransaction commit];
                    _shown = true;
                    os_log_debug(SpatialLog(), "3D parallax shown, eye %.3f %.3f %.3f", offset.x, offset.y, offset.z);
                }
                else
                {
                    [commandBuffer presentDrawable:drawable];
                    [commandBuffer commit];
                }
                _lastCommandBuffer = commandBuffer;
            }
        }

    private:
        bool EnsureDepth(id<MTLTexture> colour)
        {
            if (_depth != nil && _depth.width == colour.width && _depth.height == colour.height)
                return true;
            MTLTextureDescriptor* descriptor =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                   width:colour.width
                                                                  height:colour.height
                                                               mipmapped:NO];
            descriptor.usage = MTLTextureUsageRenderTarget;
            descriptor.storageMode = MTLStorageModeMemoryless;
            _depth = [_renderer.Device() newTextureWithDescriptor:descriptor];
            return _depth != nil;
        }

        // The park seen from the eye through the window, then the interface on the window's surface. The model is
        // the screen's (x and y in -0.5...0.5 across the frame, z in metres), its centre at the origin; the eye
        // rests kScreenDistance in front of it.
        void EncodeScene(id<MTLRenderCommandEncoder> encoder, Ui::Spatial::EyeOffset offset,
                         MTLPixelFormat colourFormat, MTLPixelFormat depthFormat)
        {
            const simd_float2 frameSize = _renderer.FrameSize();
            const float width = kScreenWidth, height = kScreenWidth * frameSize.y / frameSize.x;
            const simd_float3 eye = { offset.x, offset.y, kScreenDistance + offset.z };

            // Through the window from the eye: a point's ray meets the window's plane at x = (ez px - ex pz) /
            // (ez - pz), which spans -w/2...w/2; depth is reverse z (nearer is greater)
            constexpr float kNear = 0.01f;
            const simd_float4x4 projection = simd_float4x4{ {
                simd_make_float4(2 * eye.z / width, 0, 0, 0),
                simd_make_float4(0, 2 * eye.z / height, 0, 0),
                simd_make_float4(-2 * eye.x / width, -2 * eye.y / height, 0, -1),
                simd_make_float4(0, 0, kNear, eye.z),
            } };
            const simd_float4x4 model = simd_matrix(simd_make_float4(width, 0, 0, 0), simd_make_float4(0, height, 0, 0),
                                                    simd_make_float4(0, 0, 1, 0), simd_make_float4(0, 0, 0, 1));
            const simd_float4x4 modelViewProjection = simd_mul(projection, model);
            const simd_float4 placedEye = { 0, 0, kScreenDistance, 1 };
            const simd_float4 eyeInModel = { eye.x / width, eye.y / height, eye.z, 1 };

            [encoder setCullMode:MTLCullModeNone];
            _renderer.EncodePark(encoder, modelViewProjection, placedEye, eyeInModel, 0, colourFormat, depthFormat);

            id<MTLRenderPipelineState> flat = _renderer.LayerPipeline(@"overlay_vertex", @"overlay_sharp_fragment",
                                                                      Blending::premultiplied, kWritesColour,
                                                                      colourFormat, depthFormat);
            if (flat == nil)
                return;
            [encoder setRenderPipelineState:flat];
            [encoder setDepthStencilState:_renderer.AlwaysState()];
            [encoder setFragmentSamplerState:_renderer.Sampler() atIndex:0];
            _renderer.EncodeOverlay(encoder, modelViewProjection, 0, _renderer.Flat(), simd_make_float4(0, 0, 1, 1), 0);
        }
    };

    DesktopView& DesktopView::Desktop()
    {
        static DesktopView desktop;
        return desktop;
    }

    bool DesktopWantsFrame()
    {
        return DesktopView::Desktop().WantsFrame();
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
    gRenderThreadRunning.store(true);
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_set_qos_class_np(&attributes, QOS_CLASS_USER_INTERACTIVE, 0);
    pthread_t thread;
    if (pthread_create(&thread, &attributes, RenderThread, arguments) != 0)
    {
        LogError(@"No render thread for the headset");
        gRenderThreadRunning.store(false);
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

void openrct2_visionpro_space_closed(void)
{
    gSpaceClosed.store(true);
}

void openrct2_visionpro_log(bool error, const char* message)
{
    NSString* text = @(message);
    error ? LogError(text) : LogInfo(text);
}

namespace OpenRCT2::Ui::Spatial
{
    static void RecordPointer(FrameSlot& slot, uint32_t width, uint32_t height);
    static FrameView MainView();
    static std::shared_ptr<const Scene> TakeScene();

    void Install(SDL_Window* window)
    {
        openrct2_visionpro_install_menu();
        ViewportSetPaintRecorder(&Recorder());
        DesktopView::Desktop().Install(window);
    }

    void Update()
    {
        // A wait longer than zero: a zero-timeout poll returns before the before-waiting observers run. It returns
        // as soon as a source fires, and at most a millisecond later otherwise.
        if (gSceneAdded)
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.001, true);
        DesktopView::Desktop().Update();
    }

    bool WantsFrame()
    {
        return IsActive();
    }

    bool IsParallaxAvailable()
    {
        return DesktopView::Desktop().IsAvailable();
    }

    void Shutdown()
    {
        if (!gSceneAdded)
            return;
        // The game loop no longer runs the scene: run it here until the space has closed and the render thread has
        // let go of its layer
        const bool open = gRenderThreadRunning.load();
        if (open)
            LogInfo(@"Closing the headset's space before quitting");
        gSpaceClosed.store(false);
        openrct2_visionpro_close_space();
        const CFAbsoluteTime deadline = CFAbsoluteTimeGetCurrent() + 3;
        while ((!gSpaceClosed.load() || gRenderThreadRunning.load()) && CFAbsoluteTimeGetCurrent() < deadline)
            CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.01, true);
        if (!gSpaceClosed.load() || gRenderThreadRunning.load())
            LogError(@"The headset's space did not close before quitting");
        else if (open)
            LogInfo(@"The headset's space closed");
    }

    // Draws the weather into the overlay as X8WeatherDrawer draws it into the frame
    class OverlayWeatherDrawer final : public Drawing::IWeatherDrawer
    {
        uint8_t* _bits;
        uint32_t _stride;

    public:
        bool drew = false;

        OverlayWeatherDrawer(uint8_t* bits, uint32_t stride)
            : _bits(bits)
            , _stride(stride)
        {
        }

        void Draw(
            Drawing::RenderTarget&, int32_t x, int32_t y, int32_t width, int32_t height, int32_t xStart, int32_t yStart,
            const uint8_t* weatherpattern) override
        {
            const uint8_t* pattern = weatherpattern;
            const uint8_t patternXSpace = *pattern++;
            const uint8_t patternYSpace = *pattern++;
            const uint8_t patternStartXOffset = xStart % patternXSpace;
            const uint8_t patternStartYOffset = yStart % patternYSpace;
            uint8_t patternYPos = patternStartYOffset % patternYSpace;
            uint32_t pixelOffset = _stride * y + x;
            for (; height > 0; height--)
            {
                const uint8_t patternX = pattern[patternYPos * 2];
                if (patternX != 0xFF)
                {
                    const uint32_t end = pixelOffset + width;
                    const uint8_t pixel = pattern[patternYPos * 2 + 1];
                    for (uint32_t offset = pixelOffset
                             + static_cast<uint8_t>(patternX - patternStartXOffset) % patternXSpace;
                         offset < end; offset += patternXSpace)
                    {
                        _bits[offset] = pixel;
                        drew = true;
                    }
                }
                pixelOffset += _stride;
                patternYPos = (patternYPos + 1) % patternYSpace;
            }
        }
    };

    // What the main view drew over its park that is not a sprite: the scene's money text, then rain and snow.
    // False when it drew none.
    static bool BuildOverlay(std::vector<uint8_t>& overlay, const Scene* scene, uint32_t width, uint32_t height)
    {
        const size_t size = static_cast<size_t>(width) * height;
        const bool text = scene != nullptr && !scene->text.empty();
        const bool weather = Weather::hasWeatherEffect();
        if (!text && !weather)
            return false;
        overlay.assign(size, 0);

        if (text)
        {
            const int32_t x0 = std::max(scene->textX, 0);
            const int32_t x1 = std::min<int32_t>(scene->textX + scene->textWidth, width);
            for (int32_t y = std::max(scene->textY, 0); y < std::min<int32_t>(scene->textY + scene->textHeight, height);
                 y++)
            {
                if (x0 < x1)
                    std::memcpy(
                        overlay.data() + static_cast<size_t>(y) * width + x0,
                        scene->text.data() + static_cast<size_t>(y - scene->textY) * scene->textWidth
                            + (x0 - scene->textX),
                        x1 - x0);
            }
        }

        OverlayWeatherDrawer drawer(overlay.data(), width);
        if (weather)
        {
            Drawing::RenderTarget rt{};
            rt.bits = reinterpret_cast<Drawing::PaletteIndex*>(overlay.data());
            rt.width = static_cast<int32_t>(width);
            rt.height = static_cast<int32_t>(height);
            DrawWeather(rt, &drawer);
        }
        return text || drawer.drew;
    }

    void SubmitFrame(
        const Drawing::PaletteIndex* bits, uint32_t width, uint32_t height, uint32_t stride,
        const Drawing::GamePalette& palette, const uint8_t* lights)
    {
        const bool headset = gDrawing.load(std::memory_order_acquire);
        const bool desktop = DesktopWantsFrame();
        if (width == 0 || height == 0 || (!headset && !desktop))
            return;

        // This frame's paint of the main view, whether or not a renderer gets the frame: its sprites are in the
        // atlas from now on
        std::shared_ptr<const Scene> scene = TakeScene();

        // The frame's layers, once for both
        static InterfaceMask interfaceMask;
        static std::vector<uint8_t> mask;
        static std::vector<uint8_t> overlay;
        mask.resize(static_cast<size_t>(width) * height);
        interfaceMask.Build(mask.data(), width, height);
        const bool hasOverlay = BuildOverlay(overlay, scene.get(), width, height);
        const FrameLayers layers = {
            bits,
            width,
            height,
            stride,
            mask.data(),
            hasOverlay ? overlay.data() : nullptr,
            lights,
            palette,
            lights != nullptr ? Drawing::LightFx::GetPalette() : Drawing::GamePalette{},
        };
        const FrameView view = MainView();

        if (headset)
        {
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
            // Every other slot is still read by the headset: it gets the next frame instead. No one reads a slot
            // that is neither the newest nor has readers: written outside the lock.
            if (slotIndex >= 0)
            {
                @autoreleasepool
                {
                    FrameSlot& slot = gSlots[slotIndex];
                    if (FillTextures(slot.textures, gDevice, layers))
                    {
                        slot.scene = scene;
                        slot.view = view;
                        RecordPointer(slot, width, height);
                        std::lock_guard lock(gFramesMutex);
                        slot.sequence = ++gSequence;
                        gNewestSlot = slotIndex;
                    }
                }
            }
        }

        if (desktop)
            DesktopView::Desktop().Present(layers, view, std::move(scene));
    }

    // The main view's newest recording, and the sprites it added to the atlas for the renderers to take. Frames the
    // main view was not painted for keep the last one.
    static std::shared_ptr<const Scene> TakeScene()
    {
        static std::shared_ptr<const Scene> last;
        auto& recorder = Recorder();
        if (gAtlasLost.exchange(false))
        {
            // A new headset session: this frame was recorded into the old atlas
            recorder.ResetAtlas();
            gDesktopFeed.Clear();
            last = nullptr;
            return nullptr;
        }

        std::vector<AtlasUpload> uploads;
        std::vector<uint8_t> bytes;
        uint32_t generation;
        auto scene = recorder.Take(uploads, bytes, generation);
        if (scene != nullptr)
            last = scene;

        for (AtlasFeed* feed : { &gHeadsetFeed, &gDesktopFeed })
        {
            if (feed->collecting.load())
                feed->Add(uploads, bytes, generation);
        }
        return last;
    }

    // The Mac's pointer, which is not in the game's frame (main thread)
    static void RecordPointer(FrameSlot& slot, uint32_t width, uint32_t height)
    {
        const CursorState* cursor = ContextGetCursorState();
        slot.pointerShown = cursor != nullptr && cursor->position.x >= 0 && cursor->position.y >= 0
            && cursor->position.x < static_cast<int32_t>(width) && cursor->position.y < static_cast<int32_t>(height);
        if (slot.pointerShown)
            slot.pointer = simd_make_float2(cursor->position.x, cursor->position.y);
    }

    // Where the main view lies in the frame (main thread)
    static FrameView MainView()
    {
        const WindowBase* main = WindowGetMain();
        if (main == nullptr || main->viewport == nullptr || main->viewport->width <= 0)
            return {};
        const Viewport& viewport = *main->viewport;
        return {
            true,
            static_cast<float>(viewport.pos.x),
            static_cast<float>(viewport.pos.y),
            static_cast<float>(viewport.width),
            static_cast<float>(viewport.height),
            static_cast<float>(viewport.viewPos.x),
            static_cast<float>(viewport.viewPos.y),
            static_cast<float>(viewport.ViewWidth()) / static_cast<float>(viewport.width),
        };
    }
} // namespace OpenRCT2::Ui::Spatial

#endif
