/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#ifdef ENABLE_SPATIAL

    #include "DesktopCamera.h"

    #include <algorithm>
    #include <cmath>
    #include <utility>

namespace OpenRCT2::Ui::Spatial
{
    namespace
    {
        // Panning: how far the eye leans at most (metres, the window being 2 m across and the eye 2.5 m from it),
        // the speed (view widths a second) that leans it about three quarters of the way, and how stiffly it follows
        constexpr double kMaxLean = 0.3;
        constexpr double kMaxLeanUp = 0.2;
        constexpr double kLeanSpeed = 0.8;
        constexpr double kLeanStiffness = 9;   // rad/s, critically damped
        constexpr double kSpeedSmoothing = 0.1; // seconds
        // A move of more than this (view widths) in a frame is a jump, not a pan
        constexpr double kMaxPanStep = 0.5;

        // Zooming: the nudge a step gives the eye (m/s; it peaks at kZoomKick / (stiffness * e) metres)
        constexpr double kZoomKick = 7.5;
        constexpr double kZoomStiffness = 10;
        constexpr double kMaxZoomOffset = 0.6;

        // Rotating: the swing's width, in before the cut and back out after it. The out lasts long enough that its
        // start is as fast as the in's end, so the two read as one movement (ease-in quad, then ease-out quint).
        constexpr double kSwing = 0.45;
        constexpr double kSwingIn = 0.12;
        constexpr double kSwingOut = kSwingIn * 5 / 2;

        // Following the mouse: the most it leans the eye (gently), how slowly, and how long after the pointer stops
        // the eye drifts back to rest (so the 3D view, which repaints the whole view each frame, is not left on)
        constexpr double kPointerLean = 0.08;
        constexpr double kPointerLeanUp = 0.05;
        constexpr double kPointerStiffness = 3.5;
        constexpr double kPointerRestAfter = 1.5;
        constexpr float kPointerStill = 0.002f;

        constexpr double kMaxStep = 0.1; // seconds: a longer gap between frames is a rest
        constexpr double kRestartStep = 1.0 / 60;
        constexpr double kSubstep = 1.0 / 240;
        constexpr double kRestPosition = 5e-4;
        constexpr double kRestVelocity = 5e-3;
        constexpr double kRestSpeed = 0.01;

        // A critically damped spring towards a target
        void Spring(double& position, double& velocity, double target, double stiffness, double dt)
        {
            const double acceleration = stiffness * stiffness * (target - position) - 2 * stiffness * velocity;
            velocity += acceleration * dt;
            position += velocity * dt;
        }

        bool Settled(double& position, double& velocity, double target)
        {
            if (target != 0 || std::abs(position) > kRestPosition || std::abs(velocity) > kRestVelocity)
                return false;
            position = velocity = 0;
            return true;
        }
    } // namespace

    void DesktopCamera::Point(const float* position, double now)
    {
        if (position == nullptr)
        {
            _pointerKnown = false;
            _pointerTargetX = _pointerTargetY = 0;
            return;
        }
        if (!_pointerKnown || std::abs(position[0] - _pointerLast[0]) > kPointerStill
            || std::abs(position[1] - _pointerLast[1]) > kPointerStill)
        {
            _pointerMoved = now;
            _pointerLast[0] = position[0];
            _pointerLast[1] = position[1];
            _pointerKnown = true;
        }
        const bool resting = now - _pointerMoved > kPointerRestAfter;
        // Towards the pointer: right, and up the screen
        _pointerTargetX = resting ? 0 : kPointerLean * std::clamp(position[0], -1.0f, 1.0f);
        _pointerTargetY = resting ? 0 : -kPointerLeanUp * std::clamp(position[1], -1.0f, 1.0f);
    }

    bool DesktopCamera::Observe(const CameraPose& pose, bool moving)
    {
        const bool wanted = pose.present && (moving || (_haveLast && !(pose == _last)) || !AtRest());
        if (!wanted)
        {
            _last = pose;
            _haveLast = pose.present;
        }
        return wanted;
    }

    EyeOffset DesktopCamera::Advance(const CameraPose& pose, double now)
    {
        // After a rest (no frames were wanted), a frame's worth
        double dt = _haveAdvance ? std::max(now - _lastAdvance, 0.0) : 0;
        if (dt > kMaxStep)
            dt = kRestartStep;
        _lastAdvance = now;
        _haveAdvance = true;

        // How far the camera moved since the last frame, in widths (heights) of the view
        double rawX = 0, rawY = 0;
        if (_haveLast && pose.present && pose.width > 0 && pose.height > 0 && pose.viewPerPixel > 0)
        {
            if (pose.zoom != _last.zoom)
            {
                // Towards the window zooming in, away zooming out
                _z.velocity = std::clamp(
                    _z.velocity + (pose.zoom < _last.zoom ? -kZoomKick : kZoomKick), -2 * kZoomKick, 2 * kZoomKick);
            }
            else if (pose.rotation == _last.rotation && pose.width == _last.width && pose.height == _last.height && dt > 0)
            {
                const double dx = (pose.viewX - _last.viewX) / pose.viewPerPixel / pose.width;
                const double dy = (pose.viewY - _last.viewY) / pose.viewPerPixel / pose.height;
                // A jump (to a place on the map, a loaded park) is no pan
                if (std::abs(dx) <= kMaxPanStep && std::abs(dy) <= kMaxPanStep)
                {
                    const double seconds = std::max(dt, kSubstep);
                    rawX = dx / seconds;
                    rawY = dy / seconds;
                }
            }
        }
        _last = pose;
        _haveLast = pose.present;

        // The camera's speed, smoothed over the frames: input moves it in steps
        const double follow = dt > 0 ? 1 - std::exp(-dt / kSpeedSmoothing) : 0;
        _speedX += (rawX - _speedX) * follow;
        _speedY += (rawY - _speedY) * follow;
        if (std::abs(_speedX) < kRestSpeed && rawX == 0)
            _speedX = 0;
        if (std::abs(_speedY) < kRestSpeed && rawY == 0)
            _speedY = 0;

        // The eye leans the way the camera goes: right, and up the screen as the view moves up it
        const double targetX = kMaxLean * std::tanh(_speedX / kLeanSpeed);
        const double targetY = -kMaxLeanUp * std::tanh(_speedY / kLeanSpeed);
        for (double left = dt; left > 0;)
        {
            const double step = std::min(left, kSubstep);
            Spring(_x.position, _x.velocity, targetX, kLeanStiffness, step);
            Spring(_y.position, _y.velocity, targetY, kLeanStiffness, step);
            Spring(_z.position, _z.velocity, 0, kZoomStiffness, step);
            Spring(_pointerX.position, _pointerX.velocity, _pointerTargetX, kPointerStiffness, step);
            Spring(_pointerY.position, _pointerY.velocity, _pointerTargetY, kPointerStiffness, step);
            left -= step;
        }
        _z.position = std::clamp(_z.position, -kMaxZoomOffset, kMaxZoomOffset);
        Settled(_x.position, _x.velocity, targetX);
        Settled(_y.position, _y.velocity, targetY);
        Settled(_z.position, _z.velocity, 0);
        Settled(_pointerX.position, _pointerX.velocity, _pointerTargetX);
        Settled(_pointerY.position, _pointerY.velocity, _pointerTargetY);

        return { static_cast<float>(_x.position + _pointerX.position + SwingOffset(now)),
                 static_cast<float>(_y.position + _pointerY.position),
                 static_cast<float>(_z.position) };
    }

    bool DesktopCamera::AtRest() const
    {
        return _swing == Swing::none && _speedX == 0 && _speedY == 0 && _x.position == 0 && _x.velocity == 0
            && _y.position == 0 && _y.velocity == 0 && _z.position == 0 && _z.velocity == 0 && _pointerTargetX == 0
            && _pointerTargetY == 0 && _pointerX.position == 0 && _pointerX.velocity == 0 && _pointerY.position == 0
            && _pointerY.velocity == 0;
    }

    double DesktopCamera::SwingOffset(double now) const
    {
        const double t = now - _swingStart;
        switch (_swing)
        {
            case Swing::in:
            {
                const double u = std::clamp(t / kSwingIn, 0.0, 1.0);
                return _swingFrom + (kSwing * _swingDirection - _swingFrom) * u * u;
            }
            case Swing::out:
            {
                const double u = std::clamp(t / kSwingOut, 0.0, 1.0);
                return -kSwing * _swingDirection * std::pow(1 - u, 5);
            }
            case Swing::none:
                break;
        }
        return 0;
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
        _swingFrom = SwingOffset(now);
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

    bool DesktopCamera::IsRotating() const
    {
        return _swing == Swing::in;
    }

    int32_t DesktopCamera::FlushRotation()
    {
        _swing = Swing::none;
        return std::exchange(_pendingRotation, 0);
    }
} // namespace OpenRCT2::Ui::Spatial

#endif
