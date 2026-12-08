/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#include "Spatial.h"

#include "DesktopCamera.h"
#include "ParkRenderer.h"
#include "SpatialScene.h"

#include <chrono>
#include <openrct2/Context.h>
#include <openrct2/config/Config.h>
#include <openrct2/drawing/Drawing.Screen.h>
#include <openrct2/drawing/IDrawingEngine.h>
#include <openrct2/interface/Viewport.h>
#include <openrct2/interface/Window.h>
#include <openrct2/interface/WindowBase.h>

namespace OpenRCT2::Ui::Spatial
{
    namespace
    {
        // How much of the park past the view's edges is recorded too, as a share of its width and height: a leaning
        // eye sees past the edges into the deep (it swings the furthest when the view rotates)
        constexpr double kOverscanX = 0.12;
        constexpr double kOverscanY = 0.08;

        double Now()
        {
            using namespace std::chrono;
            return duration<double>(steady_clock::now().time_since_epoch()).count();
        }

        // Draws the main view in 3D while the eye swings (main thread)
        class Parallax final : public IViewportPaintRecorder
        {
            DesktopCamera _camera;
            std::unique_ptr<SceneRecorder> _recorder;
            std::unique_ptr<ParkRenderer> _renderer;
            Scene _scene;
            bool _enabled = false;
            bool _shown = false; // the last frame drew the main view in 3D

            void SetEnabled(bool enabled)
            {
                if (enabled == _enabled)
                    return;
                _enabled = enabled;
                if (enabled)
                    return;
                // A rotation swinging in is made at once
                if (const int32_t rotation = _camera.FlushRotation(); rotation != 0)
                    ViewportRotateAll(rotation);
                _camera = {};
                _recorder.reset();
                _renderer.reset();
                _scene = {};
                ShowFlat();
            }

            // The 2D view replaces the last 3D frame
            void ShowFlat()
            {
                if (_shown)
                    Drawing::GfxInvalidateScreen();
                _shown = false;
            }

        public:
            void Update()
            {
                SetEnabled(Config::Get().general.parallax && IsParallaxAvailable());
                if (_enabled)
                {
                    if (const int32_t rotation = _camera.RotationDue(Now()); rotation != 0)
                        ViewportRotateAll(rotation);
                }
                if (!_enabled || _camera.AtRest())
                    ShowFlat();
            }

            // A rotation the player asked for: the eye swings into it and the cut comes a moment later (Update)
            bool BeginRotation(int32_t direction)
            {
                if (!_enabled || WindowGetMain() == nullptr)
                    return false;
                _camera.BeginRotation(direction, Now());
                return true;
            }

            // Shown in 3D while the eye swings, which only changes between frames (Update, BeginRotation)
            const Viewport* GetRecordedViewport() override
            {
                const WindowBase* main = WindowGetMain();
                return _enabled && !_camera.AtRest() && main != nullptr ? main->viewport : nullptr;
            }

            ScreenCoordsXY GetOverscan() const override
            {
                const WindowBase* main = WindowGetMain();
                if (main == nullptr || main->viewport == nullptr)
                    return {};
                return { static_cast<int32_t>(main->viewport->width * kOverscanX),
                         static_cast<int32_t>(main->viewport->height * kOverscanY) };
            }

            bool DrawViewport(
                const Viewport& viewport, const PaintRecordedColumn* columns, size_t columnCount,
                Drawing::RenderTarget& rt) override
            {
                const EyeOffset eye = _camera.Eye(Now());
                _shown = false;

                if (_recorder == nullptr)
                    _recorder = std::make_unique<SceneRecorder>();
                _recorder->Record(viewport, columns, columnCount, _scene);
                if (_renderer == nullptr)
                    _renderer = std::make_unique<ParkRenderer>();
                _renderer->Draw(_scene, viewport, rt, eye, ContextGetWidth(), ContextGetHeight());
                _shown = true;
                return true;
            }

            void InvalidateImage(ImageIndex image) override
            {
                if (_recorder != nullptr)
                    _recorder->InvalidateImage(image);
            }
        };

        Parallax& Instance()
        {
            static Parallax parallax;
            return parallax;
        }
    } // namespace

    void Install()
    {
        ViewportSetPaintRecorder(&Instance());
        ViewportSetRotateHandler([](int32_t direction) { return Instance().BeginRotation(direction); });
    }

    void Update()
    {
        Instance().Update();
    }

    bool IsParallaxAvailable()
    {
        return Config::Get().general.drawingEngine != DrawingEngine::openGL;
    }
} // namespace OpenRCT2::Ui::Spatial
