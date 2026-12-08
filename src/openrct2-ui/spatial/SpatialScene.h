/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#pragma once

#ifdef ENABLE_SPATIAL

    #include <array>
    #include <cstdint>
    #include <memory>
    #include <openrct2/interface/Viewport.h>
    #include <vector>

// The main view as the game painted it: every image its paint drew, as a card in a sprite atlas, in the order it
// was drawn, with how far that sprite is from the game's camera. Recorded from the frame's own paint
// (IViewportPaintRecorder), so it matches the frame: its zoom, its culling, its ghosts.
//
// The game paints in narrow columns that each sort on their own, so an image is a card in every column that drew
// it, cropped to that column, in that column's order. The headset keeps that order within a column, so what covers
// what is exactly as in 2D; depth gives parallax, and decides between columns, which only overlap off-axis.
//
// Blended images (glass, water, see-through things, ghosts) remap the palette index behind them through one of the
// game's palette maps, exactly as the frame does: the headset draws the park as palette indices (Scene::remaps).
//
// Depth: the game's view is an orthographic camera 30° above the ground, so a sprite can lie on any plane along its
// pixels' view rays and still look the same from there. Each card takes the plane that suits it: the ground lies on
// its tile's slope, flat things lie flat, walls stand along their side and everything else faces the game's camera
// through the middle of its bounding box. Planes nearly edge-on to the camera are not used, as their depth across
// a sprite has no bound. A point's depth is how far it is towards the camera, in game units across.
namespace OpenRCT2::Ui::Spatial
{
    // Matches Card in Spatial.macOS.mm's shaders
    struct SceneCard
    {
        float view[2];      // the sprite's top-left, in view units from Scene::viewX, viewY
        float depth;        // its plane's depth at Scene::viewX, viewY, from the screen's surface (Scene)
        float depthStep[2]; // how much nearer one pixel to the right and one pixel down
        uint16_t atlas[4];
        uint32_t flags;
        // Blended cards: where the atlas covers, the index behind becomes remaps[remap + index] (Scene::remaps), or
        // with kCardBlendSource remaps[remap + (source - 1) * 256 + index] for the atlas's own index (source); a
        // remap to 0 leaves it
        uint32_t remap;
        uint32_t remapSize; // in bytes
    };
    static_assert(sizeof(SceneCard) == 40);

    // Glass, water and see-through things remap what is behind them rather than covering it (PaletteMap)
    constexpr uint32_t kCardBlended = 1;
    // A blended card's own index picks its map (PaletteMap::Blend)
    constexpr uint32_t kCardBlendSource = 2;
    // The paint column a card was drawn in, in a card's flags from this bit up. The cards are in column order.
    constexpr uint32_t kCardColumnShift = 8;

    // Palette indices (R8, 64 MB): coloured as drawn, so palette animation plays
    constexpr uint32_t kAtlasSize = 8192;

    // Palette indices for a rectangle of the atlas, where 0 is transparent; outside its sprites the atlas stays 0
    struct AtlasUpload
    {
        uint16_t x, y, width, height;
        size_t offset; // in bytes
    };

    struct Scene
    {
        std::vector<SceneCard> cards; // in the order the game drew them
        // The viewport's view position when painted. Depth 0 is the screen's surface: the ground under the bottom
        // of the view, so that what is nearest the player stays on the glass.
        float viewX = 0, viewY = 0;
        uint32_t atlasGeneration = 0;
        // The blended cards' palette maps, of 256 indices each
        std::shared_ptr<const std::vector<uint8_t>> remaps;
        // The weather's gloom over the whole park, after its cards: index to index (identity when there is none)
        std::array<uint8_t, 256> gloom{};
        // The floating money text the view drew over its park, as palette indices where 0 is transparent: the
        // viewport's size at its position in the frame. Empty when it drew none.
        std::vector<uint8_t> text;
        int32_t textX = 0, textY = 0;
        uint32_t textWidth = 0, textHeight = 0;
    };

    class SceneRecorder final : public IViewportPaintRecorder
    {
    public:
        // Records the main view while isActive says so
        explicit SceneRecorder(bool (*isActive)());
        ~SceneRecorder() override;

        // The newest scene since the last take, or nullptr, and the sprites added to the atlas since then, of the
        // atlas's generation. When the atlas fills it starts over under a new generation, and uploads only holds
        // the new generation's.
        std::shared_ptr<const Scene> Take(
            std::vector<AtlasUpload>& uploads, std::vector<uint8_t>& uploadBytes, uint32_t& generation);

        // The atlas was lost (a new headset session): the next recording starts it over
        void ResetAtlas();

        const Viewport* GetRecordedViewport() const override;
        ScreenCoordsXY GetOverscan() const override;
        void OnViewportPainted(
            const Viewport& viewport, const PaintRecordedColumn* columns, size_t columnCount,
            Drawing::FilterPaletteID gloom) override;
        void InvalidateImage(ImageIndex image) override;

    private:
        struct Impl;
        std::unique_ptr<Impl> _impl;
    };
} // namespace OpenRCT2::Ui::Spatial

#endif
