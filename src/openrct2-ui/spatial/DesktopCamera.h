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

// Where the player's eye is in front of the window while the camera rotates (Spatial.h).
//
// At rest the eye sits square in front of the window, where the park's cards line up with the 2D frame, so the
// game shows the 2D frame. A 90° rotation, which is a cut, swings the eye the way the camera orbits just before the
// cut and back in from the other side just after it, so the cut reads as one continuous turn. Moving the eye is what
// shows the park's depth as parallax.
namespace OpenRCT2::Ui::Spatial
{
    struct EyeOffset
    {
        // Metres from where the eye rests: x right, y up, z towards the player
        float x = 0, y = 0, z = 0;
    };

    class DesktopCamera
    {
    public:
        // Where the eye is at a time in seconds
        EyeOffset Eye(double now) const;

        // True while the eye is at rest, so the 2D frame shows
        bool AtRest() const;

        // A rotation the player asked for: the eye swings into it, and RotationDue says when to cut
        void BeginRotation(int32_t direction, double now);
        // The rotation to make now (its total direction), or 0. Call once a frame, before input.
        int32_t RotationDue(double now);
        // Makes any pending rotation at once, ending the swing (the effect was turned off)
        int32_t FlushRotation();

    private:
        enum class Swing
        {
            none,
            in,
            out,
        };
        Swing _swing = Swing::none;
        double _swingStart = 0;
        double _swingFrom = 0;
        int32_t _swingDirection = 0; // +1 or -1, the way the eye goes
        int32_t _pendingRotation = 0;
    };
} // namespace OpenRCT2::Ui::Spatial
