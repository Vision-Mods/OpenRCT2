/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#include "DesktopCamera.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace OpenRCT2::Ui::Spatial
{
    namespace
    {
        // The swing's width (metres, the window being 2 m across and the eye 2.5 m from it), in before the cut and
        // back out after it. The out lasts long enough that its start is as fast as the in's end, so the two read as
        // one movement (ease-in quad, then ease-out quint).
        constexpr double kSwing = 0.45;
        constexpr double kSwingIn = 0.12;
        constexpr double kSwingOut = kSwingIn * 5 / 2;
    } // namespace

    EyeOffset DesktopCamera::Eye(double now) const
    {
        const double t = now - _swingStart;
        double x = 0;
        switch (_swing)
        {
            case Swing::in:
            {
                const double u = std::clamp(t / kSwingIn, 0.0, 1.0);
                x = _swingFrom + (kSwing * _swingDirection - _swingFrom) * u * u;
                break;
            }
            case Swing::out:
            {
                const double u = std::clamp(t / kSwingOut, 0.0, 1.0);
                x = -kSwing * _swingDirection * std::pow(1 - u, 5);
                break;
            }
            case Swing::none:
                break;
        }
        return { static_cast<float>(x), 0, 0 };
    }

    bool DesktopCamera::AtRest() const
    {
        return _swing == Swing::none;
    }

    void DesktopCamera::BeginRotation(int32_t direction, double now)
    {
        if (direction == 0)
            return;
        if (_swing == Swing::in)
        {
            // Another press before the cut: one cut for both
            _pendingRotation += direction;
            return;
        }
        // The camera orbits towards the view's right turning clockwise (+1): the eye goes with it
        _swingFrom = Eye(now).x;
        _swing = Swing::in;
        _swingStart = now;
        _swingDirection = direction > 0 ? 1 : -1;
        _pendingRotation = direction;
    }

    int32_t DesktopCamera::RotationDue(double now)
    {
        if (_swing == Swing::out && now - _swingStart >= kSwingOut)
            _swing = Swing::none;
        if (_swing != Swing::in || now - _swingStart < kSwingIn)
            return 0;
        const int32_t rotation = std::exchange(_pendingRotation, 0);
        _swing = rotation != 0 ? Swing::out : Swing::none;
        _swingStart = now;
        return rotation;
    }

    int32_t DesktopCamera::FlushRotation()
    {
        _swing = Swing::none;
        return std::exchange(_pendingRotation, 0);
    }
} // namespace OpenRCT2::Ui::Spatial
