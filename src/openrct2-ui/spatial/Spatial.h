/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#pragma once

#include <cstdint>
#include <openrct2/drawing/PaletteType.h>

struct SDL_Window;

namespace OpenRCT2::Drawing
{
    enum class PaletteIndex : uint8_t;
}

// The park in 3D, on two displays:
// - an Apple Vision Pro, through a RemoteImmersiveSpace drawn by this Mac (macOS 26+). Window › Show on Apple Vision
//   Pro opens and closes it; the Mac's window keeps showing the game.
// - the Mac's own window, while the camera moves: the eye leans with its motion, so the park parallaxes behind the
//   interface (DesktopCamera.h). Options › Rendering › 3D parallax turns it on and off (Config general.parallax, off by
//   default); it needs an Apple GPU.
namespace OpenRCT2::Ui::Spatial
{
#ifdef ENABLE_SPATIAL
    // Adds the menu items, and the Mac's view over the window. Call once the SDL window (and with it the app's
    // menus) exists.
    void Install(SDL_Window* window);

    // Call once a frame on the main thread, before input. Lets SwiftUI update the headset's scene: SDL only polls
    // the main run loop, which never reaches the before-waiting point where SwiftUI updates its scenes, so this
    // waits on it briefly, once the scene exists. Makes a rotation the Mac's view has swung into.
    void Update();

    // True when this frame goes to the headset or is shown in 3D on the Mac: the drawing engines skip SubmitFrame
    // otherwise.
    bool WantsFrame();

    // Whether this Mac can show 3D parallax in its window (an Apple GPU)
    bool IsParallaxAvailable();

    // Closes the headset's space and waits, briefly, until it has closed: the headset only gives the Mac's display
    // back when the space closes, not when the app quits under it. Call before the app quits (main thread).
    void Shutdown();

    // Hands the finished frame (palette indices, stride in pixels) to the headset and the Mac's view. Copies.
    // With it goes the main view's paint, recorded while the frame was painted (SpatialScene.h). lights: the
    // frame's LightFX intensities (width * height), when the frame was lit.
    void SubmitFrame(
        const Drawing::PaletteIndex* bits, uint32_t width, uint32_t height, uint32_t stride,
        const Drawing::GamePalette& palette, const uint8_t* lights = nullptr);
#else
    inline void Install(SDL_Window*)
    {
    }
    inline void Update()
    {
    }
    inline bool WantsFrame()
    {
        return false;
    }
    inline bool IsParallaxAvailable()
    {
        return false;
    }
    inline void Shutdown()
    {
    }
    inline void SubmitFrame(
        const Drawing::PaletteIndex*, uint32_t, uint32_t, uint32_t, const Drawing::GamePalette&, const uint8_t* = nullptr)
    {
    }
#endif
} // namespace OpenRCT2::Ui::Spatial
