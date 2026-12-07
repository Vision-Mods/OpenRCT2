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

// Which of the frame's pixels belong to the game's interface rather than the park in the main view, so the headset
// can keep the interface on the screen's surface while the park sinks behind it.
//
// Every window but the main one is drawn again, per pixel, so that what a window leaves transparent (around the
// title logo, between the toolbar's buttons) still shows the park. Viewports inside windows are not painted again:
// they count as interface throughout.
namespace OpenRCT2::Drawing
{
    class X8DrawingEngine;
}

namespace OpenRCT2::Ui::VisionPro
{
    // While it lives, the game's interface and text draw into canvases of the headset's own through a software
    // engine of its own (main thread)
    class CanvasDrawing
    {
    public:
        CanvasDrawing();
        ~CanvasDrawing();
        CanvasDrawing(const CanvasDrawing&) = delete;
        CanvasDrawing& operator=(const CanvasDrawing&) = delete;

        // For a canvas's RenderTarget::DrawingEngine
        Drawing::X8DrawingEngine* Engine() const;
    };

    class InterfaceMask
    {
    public:
        InterfaceMask();
        ~InterfaceMask();

        // mask: width * height bytes, 1 where the interface covers the pixel and 0 where the main view shows.
        // Outside the main view counts as interface. Call while the frame's windows are as they were drawn.
        void Build(uint8_t* mask, uint32_t width, uint32_t height);

    private:
        struct Impl;
        std::unique_ptr<Impl> _impl;
    };
} // namespace OpenRCT2::Ui::VisionPro

#endif
