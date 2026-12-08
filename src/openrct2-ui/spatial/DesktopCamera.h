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

// Where the player's eye is in front of the window while the camera moves (Spatial.h).
//
// At rest the eye sits square in front of the window, where the park's cards line up with the 2D frame, so the
// game shows the 2D frame. A 90° rotation, which is a cut, swings the eye the way the camera orbits just before the cut
// and back in from the other side just after it, so the cut reads as one continuous turn. Optionally panning and
// zooming move it too, springing back once the camera stops: panning leans it sideways, as far as the camera is fast;
// zooming nudges it towards the window or away. Leaning is what shows the park's depth, and moving the eye is what
// makes it parallax.
namespace OpenRCT2::Ui::Spatial
{
    struct EyeOffset
    {
        // Metres from where the eye rests: x right, y up, z towards the player
        float x = 0, y = 0, z = 0;
    };

    // The main view's camera as the game has it
    struct CameraPose
    {
        bool present = false;
        int32_t viewX = 0, viewY = 0; // view units
        int8_t zoom = 0;
        uint8_t rotation = 0;
        int32_t width = 0, height = 0; // frame pixels
        float viewPerPixel = 1;
        bool operator==(const CameraPose&) const = default;
    };

    class DesktopCamera
    {
    public:
        // Whether panning and zooming lean the eye as well as rotating
        void SetFollowsPanZoom(bool follows)
        {
            _panZoom = follows;
        }

        // The camera before the frame updates it, and whether the game is about to move it (a scroll it has not
        // made yet, or a camera following something). Returns whether the 3D view is wanted for this frame: the
        // camera moves, or the eye is away from rest. Call once a frame, before it paints.
        bool Observe(const CameraPose& pose, bool moving);

        // The camera as the frame painted it, at a time in seconds: moves the eye on. Call after Observe wanted the
        // frame.
        EyeOffset Advance(const CameraPose& pose, double now);

        // True once the eye has come to rest and the camera is still
        bool AtRest() const;

        // A rotation the player asked for: the eye swings into it, and RotationDue says when to cut
        void BeginRotation(int32_t direction, double now);
        // The rotation to make now (its total direction), or 0. Call once a frame, before input.
        int32_t RotationDue(double now);
        bool IsRotating() const;
        // Makes any pending rotation at once, ending the swing (the effect was turned off)
        int32_t FlushRotation();

    private:
        struct Axis
        {
            double position = 0, velocity = 0;
        };

        CameraPose _last{}; // as the last frame left it
        bool _haveLast = false;

        double _speedX = 0, _speedY = 0; // smoothed, in widths (heights) of the view a second
        Axis _x, _y, _z;
        bool _panZoom = false;
        double _lastAdvance = 0;
        bool _haveAdvance = false;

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

        double SwingOffset(double now) const;
    };
} // namespace OpenRCT2::Ui::Spatial
