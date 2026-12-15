/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#pragma once

#include "RendererPluginApi.h"

#include <openrct2/core/StringTypes.h>
#include <vector>

// Shared libraries in the user's "renderers" folder that can draw the main view (RendererPluginApi.h)
namespace OpenRCT2::Ui::RendererPlugins
{
    using Plugin = OpenRCT2RendererPlugin;
    using Option = OpenRCT2RendererOption;

    void Install();
    void Shutdown();

    // Once a frame, before input
    void Update();

    // Loaded the first time this is asked
    const std::vector<const Plugin*>& GetPlugins();

    // The plugin chosen in Options, or nullptr for the built-in renderer
    const Plugin* Selected();

    // The player's choice for one of a plugin's options, else its default
    uint32_t GetOptionChoice(const Plugin& plugin, const Option& option);
    void SetOptionChoice(const Plugin& plugin, const Option& option, uint32_t choice);

    // Only the software drawing engines can use a plugin
    bool IsAvailable();

    u8string GetDirectory();
} // namespace OpenRCT2::Ui::RendererPlugins
