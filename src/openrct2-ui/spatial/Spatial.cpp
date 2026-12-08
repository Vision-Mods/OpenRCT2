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

        CameraPose Pose(const WindowBase* main)
        {
            if (main == nullptr || main->viewport == nullptr || main->viewport->width <= 0 || main->viewport->height <= 0)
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

        // Draws the main view in 3D while the eye is away from rest (main thread)
        class Parallax final : public IViewportPaintRecorder
        {
            DesktopCamera _camera;
            std::unique_ptr<SceneRecorder> _recorder;
            std::unique_ptr<ParkRenderer> _renderer;
            Scene _scene;
            bool _enabled = false;
            bool _shown = false; // the last frame drew the main view in 3D
            uint64_t _frame = 0, _decidedFrame = UINT64_MAX;
            bool _wanted = false;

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
                _frame++;
                SetEnabled(Config::Get().general.parallax && IsParallaxAvailable());
                if (_enabled)
                {
                    _camera.SetFollowsPanZoom(Config::Get().general.parallaxPanZoom);
                    if (const int32_t rotation = _camera.RotationDue(Now()); rotation != 0)
                        ViewportRotateAll(rotation);
                }
            }

            // A rotation the player asked for: the eye swings into it and the cut comes a moment later (Update)
            bool BeginRotation(int32_t direction)
            {
                if (!_enabled || WindowGetMain() == nullptr)
                    return false;
                _camera.BeginRotation(direction, Now());
                return true;
            }

            // Whether this frame is shown in 3D, decided once a frame when it first paints, before the game moves
            // the camera
            const Viewport* GetRecordedViewport() override
            {
                const WindowBase* main = WindowGetMain();
                if (_decidedFrame != _frame)
                {
                    _decidedFrame = _frame;
                    _wanted = false;
                    if (_enabled)
                    {
                        // The game moves the camera as it paints: a scroll it has not made, a smooth scroll to a
                        // place, a camera following something
                        const bool moving = main != nullptr && main->viewport != nullptr
                            && (main->savedViewPos != main->viewport->viewPos
                                || main->flags.has(WindowFlag::scrollingToLocation) || !main->viewportTargetSprite.IsNull());
                        _wanted = _camera.Observe(Pose(main), moving);
                    }
                    if (!_wanted)
                        ShowFlat();
                }
                return _wanted && main != nullptr ? main->viewport : nullptr;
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
                // At rest the 3D view is the 2D one
                const EyeOffset eye = _camera.Advance(Pose(WindowGetMain()), Now());
                _shown = false;
                if (eye.x == 0 && eye.y == 0 && eye.z == 0 && _camera.AtRest())
                    return false;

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
