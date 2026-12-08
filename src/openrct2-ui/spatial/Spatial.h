/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#pragma once

// The park in 3D in the game's own window: while the camera rotates, the eye swings with it, so the park parallaxes
// behind the interface (DesktopCamera.h, ParkRenderer.h). At rest it is the usual 2D view. Options › Rendering ›
// 3D parallax turns it on and off (Config general.parallax, off by default). It draws in
// software, into the frame the software drawing engine paints, so it is not available with OpenGL.
namespace OpenRCT2::Ui::Spatial
{
    // Takes over drawing the main view while it is shown in 3D. Call once.
    void Install();

    // Call once a frame on the main thread, before input: follows the option, and makes a rotation the view has
    // swung into
    void Update();

    // Whether the drawing engine can show 3D parallax
    bool IsParallaxAvailable();
} // namespace OpenRCT2::Ui::Spatial
