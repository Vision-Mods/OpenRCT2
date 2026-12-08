/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#pragma once

#ifdef ENABLE_VISIONPRO

    #include <cstdint>
    #include <memory>
    #include <openrct2/drawing/PaletteType.h>
    #include <vector>

// The park as a diorama: every sprite the main view paints, placed in 3D as a card in a sprite atlas.
//
// The game's view is an orthographic camera 30° above the ground, so a sprite can lie on any plane along its
// pixels' view rays and still look the same from there. Each card takes the plane that suits it: the ground lies
// on its tile's slope, flat things lie flat, walls stand along their side and everything else faces the game's
// camera through the middle of its bounding box. From any other angle the park gets depth.
//
// The space: game units, x right, y up, z towards the game's camera; the origin is the ground at the middle of
// the main view, and the diorama is the square |x|, |z| <= halfExtent.
namespace OpenRCT2::Ui::VisionPro
{
    // Matches Card in VisionPro.macOS.mm's shaders
    struct SceneCard
    {
        float origin[3]; // the sprite's top-left corner
        float right[3];  // one pixel to the right
        float down[3];   // one pixel down
        uint16_t atlas[4];
        uint32_t flags;
        float tintAdd[3];      // translucent cards: colour = destination * tintMultiply + tintAdd (linear)
        float tintMultiply[3]; //
    };
    static_assert(sizeof(SceneCard) == 72);

    constexpr uint32_t kCardClipToDiorama = 1; // lies on the ground: cut at the diorama's edges

    constexpr uint32_t kAtlasSize = 4096;

    // Palette indices for a rectangle of the atlas; outside its sprites the atlas stays 0 (transparent)
    struct AtlasUpload
    {
        uint16_t x, y, width, height;
        size_t offset; // in bytes
    };

    struct Scene
    {
        std::vector<SceneCard> cards; // opaque ones first, then the translucent ones far to near
        uint32_t opaqueCount = 0;
        float halfExtent = 0;
        uint32_t atlasGeneration = 0;
        Drawing::GamePalette palette{};
    };

    class SceneBuilder
    {
    public:
        SceneBuilder();
        ~SceneBuilder();

        // Paints what the main view shows. Sprites new to the atlas are added to uploads; when the atlas is full it
        // starts over under a new generation, and uploads only holds the new generation's sprites.
        // False when there is no park to show.
        bool Build(Scene& scene, std::vector<AtlasUpload>& uploads, std::vector<uint8_t>& uploadBytes);

        // The atlas was lost (a new headset session): the next Build starts it over
        void ResetAtlas();

    private:
        struct Impl;
        std::unique_ptr<Impl> _impl;
    };
} // namespace OpenRCT2::Ui::VisionPro

#endif
