/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#pragma once

#include "DesktopCamera.h"

#include <cstdint>
#include <memory>
#include <vector>

class JobPool;

namespace OpenRCT2
{
    struct Viewport;
}

namespace OpenRCT2::Drawing
{
    struct RenderTarget;
}

// Draws the main view's scene (SpatialScene.h) in 3D, in software, as palette indices into its pixels.
//
// The game's window is a screen kScreenWidth across with the eye resting kScreenDistance square in front of it. Each
// card is sunk behind the screen's surface as far as it is from the game's camera, scaled down, along the rays from
// where the eye rests, so from there it lines up with the 2D frame; the main view is a window onto the cards, so
// nothing shows outside it. Within a paint column the cards are drawn in the game's order, so what covers what is
// exactly as in 2D; between columns, which only overlap seen from aside, the nearer wins.
namespace OpenRCT2::Ui::Spatial
{
    struct Scene;

    class ParkRenderer
    {
    public:
        ParkRenderer();
        ~ParkRenderer();

        // The scene from an eye offset from where it rests. frameWidth, frameHeight: the game's frame, in pixels,
        // which the screen spans.
        void Draw(
            const Scene& scene, const Viewport& viewport, Drawing::RenderTarget& rt, EyeOffset eye, int32_t frameWidth,
            int32_t frameHeight);

    private:
        struct Placed;

        // Per pixel: the column being drawn (its last index, the column + 1, and how far behind the surface) and
        // what the columns before it came to
        std::vector<uint8_t> _columnIndex;
        std::vector<uint16_t> _column;
        std::vector<float> _columnPush;
        std::vector<uint8_t> _parkIndex; // 0 where only the backing is
        std::vector<float> _parkPush;
        std::vector<Placed> _placed;
        std::unique_ptr<JobPool> _jobs;

        void DrawRows(const Scene& scene, Drawing::RenderTarget& rt, int32_t top, int32_t bottom);
    };
} // namespace OpenRCT2::Ui::Spatial
