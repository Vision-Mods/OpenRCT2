/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#ifdef ENABLE_VISIONPRO

    #include "VisionProWindows.h"

    #include <algorithm>
    #include <cstring>
    #include <openrct2/Context.h>
    #include <openrct2/drawing/Drawing.String.h>
    #include <openrct2/drawing/LightFX.h>
    #include <openrct2/drawing/RenderTarget.h>
    #include <openrct2/drawing/X8DrawingEngine.h>
    #include <openrct2/interface/Viewport.h>
    #include <openrct2/interface/Window.h>
    #include <openrct2/interface/WindowBase.h>
    #include <vector>

namespace OpenRCT2::Ui::VisionPro
{
    using namespace OpenRCT2::Drawing;

    namespace
    {
        // A window's pixel is its own where drawing it changed either canvas: one starts as 0 and one as 255, so
        // neither a pixel drawn in one of those colours nor one remapped (translucency) back to it goes unseen
        constexpr uint8_t kBlankLow = 0;
        constexpr uint8_t kBlankHigh = 255;

        void FillRect(uint8_t* mask, uint32_t width, uint32_t height, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
        {
            x0 = std::clamp<int32_t>(x0, 0, width);
            x1 = std::clamp<int32_t>(x1, 0, width);
            y0 = std::clamp<int32_t>(y0, 0, height);
            y1 = std::clamp<int32_t>(y1, 0, height);
            if (x0 >= x1)
                return;
            for (int32_t y = y0; y < y1; y++)
                std::memset(mask + static_cast<size_t>(y) * width + x0, 1, x1 - x0);
        }

        // Draws into canvases only. The engine's own BeginDraw would reconfigure LightFX for its empty frame, and
        // its drawing context is out of reach until it draws, so the canvases begin and end the context alone.
        class CanvasEngineX8 final : public X8DrawingEngine
        {
        public:
            using X8DrawingEngine::X8DrawingEngine;

            void BeginCanvas()
            {
                _drawingContext->BeginDraw();
            }

            void EndCanvas()
            {
                _drawingContext->EndDraw();
            }
        };

        CanvasEngineX8& CanvasEngine()
        {
            static std::unique_ptr<CanvasEngineX8> engine;
            if (engine == nullptr)
            {
                engine = std::make_unique<CanvasEngineX8>(GetContext()->GetUiContext());
                // Making a software engine claims LightFX for it; only the game's own engine decides that
                LightFx::SetAvailable(dynamic_cast<X8DrawingEngine*>(GetContext()->GetDrawingEngine()) != nullptr);
            }
            return *engine;
        }
    } // namespace

    CanvasDrawing::CanvasDrawing()
    {
        CanvasEngine().BeginCanvas();
    }

    CanvasDrawing::~CanvasDrawing()
    {
        CanvasEngine().EndCanvas();
    }

    X8DrawingEngine* CanvasDrawing::Engine() const
    {
        return &CanvasEngine();
    }

    struct InterfaceMask::Impl
    {
        std::vector<PaletteIndex> low, high;

        // As the game draws a window (WindowDrawSingle), into one canvas
        void Draw(
            const CanvasDrawing& drawing, WindowBase& window, std::vector<PaletteIndex>& canvas, uint32_t width,
            uint32_t height)
        {
            const int32_t x0 = std::max<int32_t>(window.windowPos.x, 0);
            const int32_t y0 = std::max<int32_t>(window.windowPos.y, 0);
            const int32_t x1 = std::min<int32_t>(window.windowPos.x + window.width, width);
            const int32_t y1 = std::min<int32_t>(window.windowPos.y + window.height, height);
            if (x0 >= x1 || y0 >= y1)
                return;

            RenderTarget frame{};
            frame.bits = canvas.data();
            frame.width = static_cast<int32_t>(width);
            frame.height = static_cast<int32_t>(height);
            frame.zoom_level = ZoomLevel{ 0 };
            frame.DrawingEngine = drawing.Engine();
            RenderTarget rt = frame.Crop({ x0, y0 }, { x1 - x0, y1 - y0 });

            window.onPrepareDraw();
            gCurrentWindowColours[0] = window.colours[0].colour;
            gCurrentWindowColours[1] = window.colours[1].colour;
            gCurrentWindowColours[2] = window.colours[2].colour;
            window.onDraw(rt);
        }
    };

    InterfaceMask::InterfaceMask()
        : _impl(std::make_unique<Impl>())
    {
    }

    InterfaceMask::~InterfaceMask() = default;

    void InterfaceMask::Build(uint8_t* mask, uint32_t width, uint32_t height)
    {
        Impl& impl = *_impl;
        const size_t size = static_cast<size_t>(width) * height;

        // Outside the main view is interface
        std::memset(mask, 1, size);
        const WindowBase* main = WindowGetMain();
        if (main != nullptr && main->viewport != nullptr)
        {
            const Viewport& viewport = *main->viewport;
            for (int32_t y = std::max(viewport.pos.y, 0); y < std::min<int32_t>(viewport.pos.y + viewport.height, height); y++)
            {
                const int32_t x0 = std::clamp<int32_t>(viewport.pos.x, 0, width);
                const int32_t x1 = std::clamp<int32_t>(viewport.pos.x + viewport.width, 0, width);
                if (x0 < x1)
                    std::memset(mask + static_cast<size_t>(y) * width + x0, 0, x1 - x0);
            }
        }

        impl.low.assign(size, static_cast<PaletteIndex>(kBlankLow));
        impl.high.assign(size, static_cast<PaletteIndex>(kBlankHigh));

        // Back to front, as the game draws them; their viewports are not painted again but filled
        bool drew = false;
        const CanvasDrawing drawing;
        WindowVisitEach([&](WindowBase* window) {
            if (window == main || !window->isVisible || window->flags.has(WindowFlag::dead))
                return;
            Viewport* viewport = window->viewport;
            const bool inhibited = viewport != nullptr && viewport->flags.has(ViewportFlag::renderingInhibited);
            if (viewport != nullptr)
                viewport->flags.set(ViewportFlag::renderingInhibited);
            impl.Draw(drawing, *window, impl.low, width, height);
            impl.Draw(drawing, *window, impl.high, width, height);
            if (viewport != nullptr)
            {
                viewport->flags.set(ViewportFlag::renderingInhibited, inhibited);
                FillRect(
                    mask, width, height, viewport->pos.x, viewport->pos.y, viewport->pos.x + viewport->width,
                    viewport->pos.y + viewport->height);
            }
            drew = true;
        });
        if (!drew)
            return;

        const auto* low = reinterpret_cast<const uint8_t*>(impl.low.data());
        const auto* high = reinterpret_cast<const uint8_t*>(impl.high.data());
        for (size_t i = 0; i < size; i++)
            mask[i] |= (low[i] != kBlankLow) | (high[i] != kBlankHigh);
    }
} // namespace OpenRCT2::Ui::VisionPro

#endif
