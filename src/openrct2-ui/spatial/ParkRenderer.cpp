/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#include "ParkRenderer.h"

#include "SpatialScene.h"

#include <algorithm>
#include <cmath>
#include <openrct2/config/Config.h>
#include <openrct2/core/JobPool.h>
#include <openrct2/drawing/PaletteIndex.h>
#include <openrct2/drawing/RenderTarget.h>
#include <openrct2/interface/Viewport.h>
#include <thread>

namespace OpenRCT2::Ui::Spatial
{
    using namespace OpenRCT2::Drawing;

    namespace
    {
        // In metres: the window, and where the eye rests in front of it
        constexpr double kScreenWidth = 2.0;
        constexpr double kScreenDistance = 2.5;
        // How much of the park's real depth (at the screen's scale) it gets, and the most it sinks
        constexpr double kDepthStrength = 0.2;
        constexpr float kMaxPush = 0.6f;
        // Behind every card
        constexpr auto kBacking = PaletteIndex::pi10;

        struct Point
        {
            double x, y;
        };

        // The homography that takes the unit square's corners (0,0), (1,0), (1,1), (0,1) to a quad's, inverted:
        // pixel to unit square. False for a quad seen edge-on.
        bool QuadToSquare(const Point (&quad)[4], double (&m)[9])
        {
            const double sx = quad[0].x - quad[1].x + quad[2].x - quad[3].x;
            const double sy = quad[0].y - quad[1].y + quad[2].y - quad[3].y;
            const double dx1 = quad[1].x - quad[2].x, dx2 = quad[3].x - quad[2].x;
            const double dy1 = quad[1].y - quad[2].y, dy2 = quad[3].y - quad[2].y;
            const double den = dx1 * dy2 - dx2 * dy1;
            if (std::abs(den) < 1e-9)
                return false;
            const double g = (sx * dy2 - dx2 * sy) / den;
            const double h = (dx1 * sy - sx * dy1) / den;
            const double a = quad[1].x - quad[0].x + g * quad[1].x, b = quad[3].x - quad[0].x + h * quad[3].x;
            const double d = quad[1].y - quad[0].y + g * quad[1].y, e = quad[3].y - quad[0].y + h * quad[3].y;
            const double c = quad[0].x, f = quad[0].y;
            // The adjugate of [a b c; d e f; g h 1]: its inverse up to scale, which the divide cancels
            m[0] = e - f * h;
            m[1] = c * h - b;
            m[2] = b * f - c * e;
            m[3] = f * g - d;
            m[4] = a - c * g;
            m[5] = c * d - a * f;
            m[6] = d * h - e * g;
            m[7] = b * g - a * h;
            m[8] = a * e - b * d;
            return std::abs(a * m[0] + b * m[3] + c * m[6]) > 1e-12;
        }
    } // namespace

    // A card on the screen: from a pixel to its sprite, and the rows and columns of the view it covers
    struct ParkRenderer::Placed
    {
        double toSprite[9];       // pixel centre to the sprite's pixels, scaled by its size
        float push, pushX, pushY; // metres behind the surface at the sprite's top-left, and a sprite pixel on
        int32_t left, top, right, bottom;
        uint32_t card;
    };

    ParkRenderer::ParkRenderer() = default;
    ParkRenderer::~ParkRenderer() = default;

    void ParkRenderer::Draw(
        const Scene& scene, const Viewport& viewport, RenderTarget& rt, EyeOffset eye, int32_t frameWidth, int32_t frameHeight)
    {
        const int32_t width = viewport.width, height = viewport.height;
        if (width <= 0 || height <= 0 || frameWidth <= 0 || frameHeight <= 0)
            return;
        const size_t size = static_cast<size_t>(width) * height;
        _columnIndex.resize(size);
        _column.resize(size);
        _columnPush.resize(size);
        _parkIndex.resize(size);
        _parkPush.resize(size);

        // The view's pixels from the frame's middle, and the eye's, in pixels (y down)
        const double viewPerPixel = static_cast<double>(viewport.ViewWidth()) / width;
        const double pixelsPerMetre = frameWidth / kScreenWidth;
        const Point middle = { frameWidth / 2.0 - viewport.pos.x, frameHeight / 2.0 - viewport.pos.y };
        const Point eyeAt = { eye.x * pixelsPerMetre, -eye.y * pixelsPerMetre };
        const double eyeDistance = kScreenDistance + eye.z;
        // A unit of depth is sqrt(2) view units
        const double metresPerUnit = kDepthStrength * std::sqrt(2.0) / viewPerPixel / pixelsPerMetre;

        // A point of the view sunk push metres behind the surface, along the ray from where the eye rests: where
        // the ray from the eye meets the surface
        const auto project = [&](double viewX, double viewY, double push) -> Point {
            const double qx = viewX / viewPerPixel - middle.x, qy = viewY / viewPerPixel - middle.y;
            const double sink = (kScreenDistance + push) / kScreenDistance;
            const double towards = eyeDistance / (eyeDistance + push);
            return { eyeAt.x + (qx * sink - eyeAt.x) * towards + middle.x,
                     eyeAt.y + (qy * sink - eyeAt.y) * towards + middle.y };
        };

        _placed.clear();
        for (uint32_t i = 0; i < scene.cards.size(); i++)
        {
            const SceneCard& card = scene.cards[i];
            const double w = card.size[0], h = card.size[1];
            constexpr double kCorners[4][2] = { { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 1 } };
            Point quad[4];
            float push[4];
            for (int c = 0; c < 4; c++)
            {
                const double x = card.view[0] + kCorners[c][0] * w, y = card.view[1] + kCorners[c][1] * h;
                const double depth = card.depth + card.depthStep[0] * x + card.depthStep[1] * y;
                push[c] = static_cast<float>(std::clamp(-depth * metresPerUnit, 0.0, static_cast<double>(kMaxPush)));
                quad[c] = project(x, y, push[c]);
            }

            Placed placed;
            const double minX = std::min({ quad[0].x, quad[1].x, quad[2].x, quad[3].x });
            const double maxX = std::max({ quad[0].x, quad[1].x, quad[2].x, quad[3].x });
            const double minY = std::min({ quad[0].y, quad[1].y, quad[2].y, quad[3].y });
            const double maxY = std::max({ quad[0].y, quad[1].y, quad[2].y, quad[3].y });
            placed.left = std::max(static_cast<int32_t>(std::floor(minX)), 0);
            placed.right = std::min(static_cast<int32_t>(std::ceil(maxX)), width);
            placed.top = std::max(static_cast<int32_t>(std::floor(minY)), 0);
            placed.bottom = std::min(static_cast<int32_t>(std::ceil(maxY)), height);
            if (placed.left >= placed.right || placed.top >= placed.bottom || !QuadToSquare(quad, placed.toSprite))
                continue;
            for (int r = 0; r < 3; r++)
            {
                placed.toSprite[r] *= w;
                placed.toSprite[3 + r] *= h;
            }
            placed.push = push[0];
            placed.pushX = static_cast<float>((push[1] - push[0]) / w);
            placed.pushY = static_cast<float>((push[3] - push[0]) / h);
            placed.card = i;
            _placed.push_back(placed);
        }

        // In bands of rows, which share nothing
        const bool multithreading = Config::Get().general.multiThreading;
        if (multithreading && _jobs == nullptr)
            _jobs = std::make_unique<JobPool>();
        else if (!multithreading)
            _jobs.reset();
        const int32_t bands = _jobs != nullptr ? std::clamp<int32_t>(std::thread::hardware_concurrency() * 2, 1, height) : 1;
        const int32_t rowsPerBand = (height + bands - 1) / bands;
        for (int32_t top = 0; top < height; top += rowsPerBand)
        {
            const int32_t bottom = std::min(top + rowsPerBand, height);
            if (_jobs != nullptr)
                _jobs->AddTask([this, &scene, &rt, top, bottom]() { DrawRows(scene, rt, top, bottom); });
            else
                DrawRows(scene, rt, top, bottom);
        }
        if (_jobs != nullptr)
            _jobs->Join();
    }

    void ParkRenderer::DrawRows(const Scene& scene, RenderTarget& rt, int32_t top, int32_t bottom)
    {
        const int32_t width = rt.width;
        const size_t first = static_cast<size_t>(top) * width, last = static_cast<size_t>(bottom) * width;
        std::fill(_column.begin() + first, _column.begin() + last, 0);
        std::fill(_parkIndex.begin() + first, _parkIndex.begin() + last, 0);
        std::fill(_parkPush.begin() + first, _parkPush.begin() + last, kMaxPush);

        // A new column takes over from the columns before it where it ended nearer
        const auto endColumn = [this](size_t i) {
            if (_column[i] != 0 && _columnPush[i] <= _parkPush[i])
            {
                _parkIndex[i] = _columnIndex[i];
                _parkPush[i] = _columnPush[i];
            }
        };

        const uint8_t* remaps = scene.remaps != nullptr ? scene.remaps->data() : nullptr;
        for (const Placed& placed : _placed)
        {
            const int32_t y0 = std::max(placed.top, top), y1 = std::min(placed.bottom, bottom);
            if (y0 >= y1)
                continue;
            const SceneCard& card = scene.cards[placed.card];
            const uint16_t column = static_cast<uint16_t>(std::min<uint32_t>((card.flags >> kCardColumnShift) + 1, UINT16_MAX));
            const bool blended = (card.flags & kCardBlended) != 0;
            if (blended && remaps == nullptr)
                continue;
            const bool blendSource = (card.flags & kCardBlendSource) != 0;
            const double spriteWidth = card.size[0], spriteHeight = card.size[1];
            const uint8_t* sprite = card.pixels;
            const size_t pitch = card.pitch;
            const double* m = placed.toSprite;

            for (int32_t y = y0; y < y1; y++)
            {
                const double py = y + 0.5, px = placed.left + 0.5;
                double u = m[0] * px + m[1] * py + m[2];
                double v = m[3] * px + m[4] * py + m[5];
                double w = m[6] * px + m[7] * py + m[8];
                size_t i = static_cast<size_t>(y) * width + placed.left;
                for (int32_t x = placed.left; x < placed.right; x++, i++, u += m[0], v += m[3], w += m[6])
                {
                    if (w == 0)
                        continue;
                    const double s = u / w, t = v / w;
                    if (!(s >= 0 && t >= 0 && s < spriteWidth && t < spriteHeight))
                        continue;
                    const uint8_t index = sprite[static_cast<size_t>(t) * pitch + static_cast<size_t>(s)];
                    if (index == 0)
                        continue;
                    const float push = placed.push + placed.pushX * static_cast<float>(s)
                        + placed.pushY * static_cast<float>(t);

                    if (blended)
                    {
                        // Remaps what its column drew before it, in the game's order as the frame does; where its
                        // column drew nothing (its edge, seen from aside) what the columns before came to, when in
                        // front of it
                        const uint32_t map = blendSource ? (index - 1) * 256u : 0;
                        if (map + 256 > card.remapSize)
                            continue;
                        if (_column[i] != column)
                        {
                            endColumn(i);
                            if (_parkIndex[i] == 0 || push > _parkPush[i])
                                continue;
                            _column[i] = column;
                            _columnIndex[i] = _parkIndex[i];
                            _columnPush[i] = _parkPush[i];
                        }
                        const uint8_t remapped = remaps[card.remap + map + _columnIndex[i]];
                        if (remapped != 0)
                            _columnIndex[i] = remapped;
                        continue;
                    }

                    if (_column[i] != column)
                    {
                        endColumn(i);
                        _column[i] = column;
                    }
                    _columnIndex[i] = index;
                    _columnPush[i] = push;
                }
            }
        }

        const int32_t stride = rt.LineStride();
        for (int32_t y = top; y < bottom; y++)
        {
            PaletteIndex* row = rt.bits + static_cast<size_t>(y) * stride;
            size_t i = static_cast<size_t>(y) * width;
            for (int32_t x = 0; x < width; x++, i++)
            {
                endColumn(i);
                row[x] = _parkIndex[i] != 0 ? static_cast<PaletteIndex>(_parkIndex[i]) : kBacking;
            }
        }
    }
} // namespace OpenRCT2::Ui::Spatial
