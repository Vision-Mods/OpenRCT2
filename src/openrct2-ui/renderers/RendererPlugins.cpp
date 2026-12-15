/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#include "RendererPlugins.h"

#include <SDL.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <map>
#include <openrct2/Context.h>
#include <openrct2/Diagnostic.h>
#include <openrct2/PlatformEnvironment.h>
#include <openrct2/SpriteIds.h>
#include <openrct2/config/Config.h>
#include <openrct2/core/EnumUtils.hpp>
#include <openrct2/core/Path.hpp>
#include <openrct2/core/String.hpp>
#include <openrct2/drawing/Drawing.Screen.h>
#include <openrct2/drawing/Drawing.Sprite.h>
#include <openrct2/drawing/Drawing.h>
#include <openrct2/drawing/FilterPaletteIds.h>
#include <openrct2/drawing/IDrawingEngine.h>
#include <openrct2/drawing/Palette.h>
#include <openrct2/drawing/RenderTarget.h>
#include <openrct2/interface/Viewport.h>
#include <openrct2/interface/Window.h>
#include <openrct2/interface/WindowBase.h>
#include <openrct2/paint/Paint.h>
#include <openrct2/world/Map.h>
#include <openrct2/world/tile_element/SurfaceElement.h>
#include <openrct2/world/tile_element/TileElement.h>
#include <optional>
#include <tuple>

namespace OpenRCT2::Ui::RendererPlugins
{
    using namespace OpenRCT2::Drawing;

    namespace
    {
        constexpr int32_t kMaxImageSize = 1024;
        constexpr uint32_t kMaxFailures = 60; // in a row, before the plugin is stopped for the session

        uint64_t Bits(ImageId image)
        {
            uint64_t bits;
            static_assert(sizeof(bits) == sizeof(image));
            std::memcpy(&bits, &image, sizeof(bits));
            return bits;
        }

        ImageId FromBits(uint64_t bits)
        {
            ImageId image;
            std::memcpy(&image, &bits, sizeof(image));
            return image;
        }

        // Scrolling text is redrawn in place
        bool IsRedrawn(ImageIndex index)
        {
            return index >= SPR_SCROLLING_TEXT_START && index < SPR_SCROLLING_TEXT_END;
        }

        // ---------- The host ----------

        const G1Element* ImageElement(ImageId image)
        {
            const auto* g1 = GfxGetG1Element(image);
            if (g1 == nullptr || g1->width <= 0 || g1->height <= 0 || g1->width > kMaxImageSize || g1->height > kMaxImageSize
                || g1->offset == nullptr)
                return nullptr;
            return g1;
        }

        // As GfxDrawSpriteGetPalette blends it
        void SetFlags(ImageId image, OpenRCT2RendererImageInfo& info)
        {
            if (IsRedrawn(image.GetIndex()))
                info.flags |= OPENRCT2_RENDERER_IMAGE_CHANGES;
            if (!image.IsBlended())
                return;
            info.flags |= OPENRCT2_RENDERER_IMAGE_BLENDED | (image.HasPrimary() ? OPENRCT2_RENDERER_IMAGE_BLEND_SOURCE : 0);
            if (image.HasSecondary())
                return;
            if (auto index = GetPaletteG1Index(static_cast<FilterPaletteID>(image.GetRemap())))
            {
                const auto* g1 = GfxGetG1Element(*index);
                if (g1 != nullptr && g1->offset != nullptr && g1->width > 0 && g1->height > 0)
                {
                    info.blend_maps = reinterpret_cast<const uint8_t*>(g1->offset);
                    info.blend_maps_size = static_cast<uint32_t>(g1->width * g1->height);
                }
            }
        }

        struct Box
        {
            int32_t left, top, width, height;
        };

        // The pixels an image and the one drawn through it can cover, from (x >> zoom, y >> zoom). Zoomed out, two
        // spare each side for the snapping and the zoomed sprites' rounding.
        std::optional<Box> GetBox(uint64_t image, uint64_t masked, uint32_t zoom, int32_t x, int32_t y)
        {
            const auto* g1 = ImageElement(FromBits(image));
            const auto* colour = masked != 0 ? ImageElement(FromBits(masked)) : g1;
            if (g1 == nullptr || colour == nullptr || zoom > 3)
                return std::nullopt;
            const int32_t spare = zoom == 0 ? 0 : 2, round = (1 << zoom) - 1;
            const int32_t left = x + std::min(g1->xOffset, colour->xOffset) - round;
            const int32_t top = y + std::min(g1->yOffset, colour->yOffset) - round;
            const int32_t right = x + std::max(g1->xOffset + g1->width, colour->xOffset + colour->width) + round;
            const int32_t bottom = y + std::max(g1->yOffset + g1->height, colour->yOffset + colour->height) + round;
            const int32_t x0 = (left >> zoom) - spare, y0 = (top >> zoom) - spare;
            return Box{ x0 - (x >> zoom), y0 - (y >> zoom), (right >> zoom) + spare - x0, (bottom >> zoom) + spare - y0 };
        }

        void Draw(
            uint64_t image, uint64_t masked, uint32_t zoom, int32_t x, int32_t y, const Box& box, uint8_t* pixels,
            uint32_t pitch)
        {
            RenderTarget rt{};
            rt.bits = reinterpret_cast<PaletteIndex*>(pixels);
            rt.x = (x >> zoom) + box.left;
            rt.y = (y >> zoom) + box.top;
            rt.width = box.width;
            rt.height = box.height;
            rt.pitch = static_cast<int32_t>(pitch) - box.width;
            rt.zoom_level = ZoomLevel{ static_cast<int8_t>(zoom) };
            const auto id = FromBits(image);
            if (masked != 0)
                GfxDrawSpriteRawMaskedSoftware(rt, { x, y }, id, FromBits(masked));
            else if (id.IsBlended())
                // Its own indices: where it covers, and which of its maps remaps there
                GfxDrawSpriteSoftware(rt, ImageId(id.GetIndex()), { x, y });
            else
                GfxDrawSpriteSoftware(rt, id, { x, y });
        }

        // Whether zoomed-out images draw nothing, by position modulo the zoom; cleared when images change
        std::map<std::tuple<uint64_t, uint64_t, uint32_t, int32_t, int32_t>, bool> _drawsNothing;

        bool DrawsNothing(uint64_t image, uint64_t masked, uint32_t zoom, int32_t x, int32_t y, const Box& box)
        {
            const int32_t mask = (1 << zoom) - 1;
            const auto key = std::make_tuple(image, masked, zoom, x & mask, y & mask);
            const bool redrawn = IsRedrawn(FromBits(image).GetIndex());
            if (const auto it = _drawsNothing.find(key); it != _drawsNothing.end() && !redrawn)
                return it->second;
            static std::vector<uint8_t> pixels;
            pixels.assign(static_cast<size_t>(box.width) * box.height, 0);
            Draw(image, masked, zoom, x, y, box, pixels.data(), static_cast<uint32_t>(box.width));
            const bool nothing = std::all_of(pixels.begin(), pixels.end(), [](uint8_t index) { return index == 0; });
            if (!redrawn)
                _drawsNothing[key] = nothing;
            return nothing;
        }

        uint32_t GetImage(uint64_t image, uint64_t masked, uint32_t zoom, int32_t x, int32_t y, OpenRCT2RendererImageInfo* info)
        {
            const auto box = GetBox(image, masked, zoom, x, y);
            if (!box.has_value() || info == nullptr || (zoom > 0 && DrawsNothing(image, masked, zoom, x, y, *box)))
                return 0;
            *info = {};
            info->width = static_cast<int16_t>(box->width);
            info->height = static_cast<int16_t>(box->height);
            info->x_offset = static_cast<int16_t>(box->left);
            info->y_offset = static_cast<int16_t>(box->top);
            SetFlags(FromBits(image), *info);
            return 1;
        }

        void DrawImage(uint64_t image, uint64_t masked, uint32_t zoom, int32_t x, int32_t y, uint8_t* pixels, uint32_t pitch)
        {
            const auto box = GetBox(image, masked, zoom, x, y);
            if (box.has_value() && pixels != nullptr && pitch >= static_cast<uint32_t>(box->width))
                Draw(image, masked, zoom, x, y, *box, pixels, pitch);
        }

        int32_t GetLandHeight(int32_t x, int32_t y)
        {
            return TileElementHeight(CoordsXY{ x, y });
        }

        uint32_t GetActiveOptionChoice(const char* optionId);

        // gPalette follows the palette animation
        void GetPalette(uint8_t* rgba)
        {
            if (rgba == nullptr)
                return;
            for (size_t i = 0; i < kGamePaletteSize; i++)
            {
                const auto& colour = gPalette[i];
                rgba[i * 4 + 0] = colour.red;
                rgba[i * 4 + 1] = colour.green;
                rgba[i * 4 + 2] = colour.blue;
                rgba[i * 4 + 3] = i == 0 ? 0 : 255;
            }
        }

        const OpenRCT2RendererHost kHost = {
            sizeof(OpenRCT2RendererHost), GetImage, DrawImage, GetLandHeight, GetActiveOptionChoice, GetPalette,
        };

        // ---------- Plugins ----------

        bool IsValid(const Plugin* plugin)
        {
            if (plugin == nullptr || plugin->struct_size < sizeof(Plugin) || plugin->id == nullptr || plugin->name == nullptr
                || (plugin->options == nullptr && plugin->option_count > 0) || plugin->create == nullptr
                || plugin->destroy == nullptr || plugin->update == nullptr || plugin->begin_rotation == nullptr
                || plugin->wants_viewport == nullptr || plugin->get_overscan == nullptr || plugin->draw_viewport == nullptr
                || plugin->last_error == nullptr)
                return false;
            return std::all_of(plugin->options, plugin->options + plugin->option_count, [](const Option& option) {
                return option.id != nullptr && option.name != nullptr && option.choices != nullptr && option.choice_count >= 2
                    && option.default_choice < option.choice_count
                    && std::all_of(
                           option.choices, option.choices + option.choice_count, [](const char* c) { return c != nullptr; });
            });
        }

        const Plugin* Find(const std::vector<const Plugin*>& plugins, std::string_view id)
        {
            const auto it = std::find_if(plugins.begin(), plugins.end(), [&](const Plugin* p) { return p->id == id; });
            return it != plugins.end() ? *it : nullptr;
        }

        // Every library in the renderers folder that serves this API, kept loaded
        std::vector<const Plugin*> Load()
        {
            std::vector<std::filesystem::path> files;
            std::error_code ec;
            for (auto it = std::filesystem::directory_iterator(std::filesystem::u8path(GetDirectory()), ec);
                 !ec && it != std::filesystem::directory_iterator(); it.increment(ec))
            {
                const auto extension = it->path().extension();
                if (extension == ".dylib" || extension == ".so" || extension == ".dll")
                    files.push_back(it->path());
            }
            std::sort(files.begin(), files.end());

            std::vector<const Plugin*> plugins;
            for (const auto& file : files)
            {
                const auto path = file.u8string();
                void* library = SDL_LoadObject(reinterpret_cast<const char*>(path.c_str()));
                if (library == nullptr)
                {
                    LOG_WARNING("Not using renderer plugin %s: %s", path.c_str(), SDL_GetError());
                    continue;
                }
                const auto entry = reinterpret_cast<OpenRCT2RendererPluginFn>(
                    SDL_LoadFunction(library, OPENRCT2_RENDERER_PLUGIN_SYMBOL));
                const Plugin* plugin = entry != nullptr ? entry(OPENRCT2_RENDERER_API_VERSION) : nullptr;
                const char* problem = !IsValid(plugin)     ? "not a renderer plugin for this version of the game"
                    : Find(plugins, plugin->id) != nullptr ? "another plugin has its id"
                                                           : nullptr;
                if (problem != nullptr)
                {
                    LOG_WARNING("Not using renderer plugin %s: %s", path.c_str(), problem);
                    SDL_UnloadObject(library);
                    continue;
                }
                LOG_INFO("Renderer plugin '%s' (%s) from %s", plugin->name, plugin->id, path.c_str());
                plugins.push_back(plugin);
            }
            return plugins;
        }

        std::string OptionKey(const Plugin& plugin, const Option& option)
        {
            return std::string(plugin.id) + '.' + option.id + '=';
        }

        double Now()
        {
            using namespace std::chrono;
            return duration<double>(steady_clock::now().time_since_epoch()).count();
        }

        const Viewport* MainViewport()
        {
            const WindowBase* main = WindowGetMain();
            return main != nullptr ? main->viewport : nullptr;
        }

        // As painted: the view position snapped to whole pixels, like the paint columns
        OpenRCT2RendererView MakeView(const Viewport& viewport)
        {
            OpenRCT2RendererView view{};
            view.struct_size = sizeof(view);
            view.rotation = viewport.rotation & 3;
            view.zoom = static_cast<int8_t>(viewport.zoom);
            view.view_x = viewport.zoom.ApplyTo(viewport.zoom.ApplyInversedTo(viewport.viewPos.x));
            view.view_y = viewport.zoom.ApplyTo(viewport.zoom.ApplyInversedTo(viewport.viewPos.y));
            view.width = static_cast<uint32_t>(viewport.width);
            view.height = static_cast<uint32_t>(viewport.height);
            return view;
        }

        // ---------- The selected plugin's renderer ----------

        class Active final : public IViewportPaintRecorder
        {
            const Plugin* _plugin = nullptr;
            void* _renderer = nullptr;
            std::string _id;       // Config rendererPlugin as followed
            std::string _failedId; // stopped for the session
            uint32_t _failures = 0;
            bool _wantsViewport = false;
            bool _shown = false; // the last frame was the plugin's
            uint32_t _imageGeneration = 0;
            std::string _savedChoices; // Config rendererPluginOptions as of _choices
            std::vector<uint32_t> _choices;
            std::vector<OpenRCT2RendererPaintedImage> _images;
            std::vector<OpenRCT2RendererColumn> _columns;

            void Stop()
            {
                // A rotation it held back is made at once
                if (_renderer != nullptr)
                    if (const int32_t rotation = _plugin->destroy(_renderer); rotation != 0)
                        ViewportRotateAll(rotation);
                _plugin = nullptr;
                _renderer = nullptr;
                _failures = 0;
                _choices.clear();
                AskWantsViewport();
            }

            void Follow()
            {
                std::string id = IsAvailable() ? Config::Get().general.rendererPlugin : std::string();
                if (id == _failedId)
                    id.clear();
                if (id == _id)
                    return;
                Stop();
                _id = id;
                _plugin = id.empty() ? nullptr : Selected();
                if (_plugin == nullptr)
                    return;
                _renderer = _plugin->create(&kHost);
                if (_renderer == nullptr)
                {
                    LOG_WARNING("Renderer plugin %s didn't start", id.c_str());
                    _plugin = nullptr;
                }
            }

            void AskWantsViewport()
            {
                _wantsViewport = _renderer != nullptr && _plugin->wants_viewport(_renderer) != 0;
                // The game's view replaces the plugin's
                if (!_wantsViewport && _shown)
                    GfxInvalidateScreen();
                _shown = _shown && _wantsViewport;
            }

        public:
            void Update()
            {
                if (_failures >= kMaxFailures)
                {
                    LOG_WARNING("Renderer plugin %s keeps failing: using the built-in renderer", _id.c_str());
                    _failedId = _id;
                }
                Follow();
                if (_renderer != nullptr)
                {
                    const Viewport* viewport = MainViewport();
                    const auto view = viewport != nullptr ? MakeView(*viewport) : OpenRCT2RendererView{};
                    if (const int32_t rotation = _plugin->update(_renderer, viewport != nullptr ? &view : nullptr, Now());
                        rotation != 0)
                        ViewportRotateAll(rotation);
                }
                AskWantsViewport();
            }

            void Shutdown()
            {
                if (_renderer != nullptr)
                    _plugin->destroy(_renderer);
                _plugin = nullptr;
                _renderer = nullptr;
                _wantsViewport = false;
            }

            bool BeginRotation(int32_t direction)
            {
                if (_renderer == nullptr || MainViewport() == nullptr)
                    return false;
                const bool held = _plugin->begin_rotation(_renderer, direction, Now()) != 0;
                AskWantsViewport();
                return held;
            }

            uint32_t GetOptionChoice(const char* optionId)
            {
                if (_plugin == nullptr || optionId == nullptr)
                    return 0;
                const auto& saved = Config::Get().general.rendererPluginOptions;
                if (_choices.size() != _plugin->option_count || saved != _savedChoices)
                {
                    _savedChoices = saved;
                    _choices.clear();
                    for (uint32_t i = 0; i < _plugin->option_count; i++)
                        _choices.push_back(RendererPlugins::GetOptionChoice(*_plugin, _plugin->options[i]));
                }
                for (uint32_t i = 0; i < _plugin->option_count; i++)
                {
                    if (std::strcmp(_plugin->options[i].id, optionId) == 0)
                        return _choices[i];
                }
                return 0;
            }

            const Viewport* GetRecordedViewport() override
            {
                return _wantsViewport ? MainViewport() : nullptr;
            }

            ScreenCoordsXY GetOverscan() const override
            {
                const Viewport* viewport = MainViewport();
                if (_renderer == nullptr || viewport == nullptr)
                    return {};
                int32_t x = 0, y = 0;
                _plugin->get_overscan(
                    _renderer, static_cast<uint32_t>(viewport->width), static_cast<uint32_t>(viewport->height), &x, &y);
                return { std::max(x, 0), std::max(y, 0) };
            }

            bool DrawViewport(
                const Viewport& viewport, const PaintRecordedColumn* columns, size_t columnCount, RenderTarget& rt,
                PaletteIndex background) override
            {
                _shown = false;
                if (_renderer == nullptr)
                    return false;

                _images.clear();
                for (size_t c = 0; c < columnCount; c++)
                {
                    for (const PaintRecordedImage& image : columns[c].Images)
                    {
                        const PaintStruct& ps = *image.Struct;
                        const auto& b = ps.Bounds;
                        OpenRCT2RendererPaintedImage out{};
                        out.image = Bits(image.Image);
                        out.masked = image.IsMasked ? Bits(image.ColourImage) : 0;
                        out.x = image.ScreenPos.x;
                        out.y = image.ScreenPos.y;
                        out.bounds_min[0] = std::min(b.x, b.x_end);
                        out.bounds_min[1] = std::min(b.y, b.y_end);
                        out.bounds_min[2] = std::min(b.z, b.z_end);
                        out.bounds_max[0] = std::max(b.x, b.x_end);
                        out.bounds_max[1] = std::max(b.y, b.y_end);
                        out.bounds_max[2] = std::max(b.z, b.z_end);
                        out.tile_x = ps.MapPos.x;
                        out.tile_y = ps.MapPos.y;
                        const auto* surface = ps.InteractionItem == ViewportInteractionItem::terrain && ps.Element != nullptr
                            ? ps.Element->asSurface()
                            : nullptr;
                        if (surface != nullptr)
                        {
                            out.flags = OPENRCT2_RENDERER_PAINTED_SURFACE;
                            out.base_height = surface->getBaseZ();
                        }
                        _images.push_back(out);
                    }
                }
                _columns.clear();
                size_t first = 0;
                for (size_t c = 0; c < columnCount; c++)
                {
                    const auto count = columns[c].Images.size();
                    _columns.push_back(
                        { columns[c].Left, columns[c].Top, columns[c].Right, columns[c].Bottom, _images.data() + first,
                          static_cast<uint32_t>(count) });
                    first += count;
                }

                const auto view = MakeView(viewport);
                OpenRCT2RendererFrame frame{};
                frame.struct_size = sizeof(frame);
                frame.view = &view;
                frame.columns = _columns.data();
                frame.column_count = static_cast<uint32_t>(_columns.size());
                frame.viewport_x = viewport.pos.x;
                frame.viewport_y = viewport.pos.y;
                frame.frame_width = static_cast<uint32_t>(ContextGetWidth());
                frame.frame_height = static_cast<uint32_t>(ContextGetHeight());
                frame.image_generation = _imageGeneration;
                frame.backing = EnumValue(background);
                const auto pitch = static_cast<uint32_t>(rt.LineStride());
                if (_plugin->draw_viewport(_renderer, &frame, reinterpret_cast<uint8_t*>(rt.bits), pitch, Now()) == 0)
                {
                    if (_failures++ == 0)
                    {
                        const char* error = _plugin->last_error(_renderer);
                        LOG_WARNING("Renderer plugin %s: %s", _id.c_str(), error != nullptr ? error : "failed");
                    }
                    return false;
                }
                _failures = 0;
                _shown = true;
                return true;
            }

            // Scrolling text says it changes itself (OPENRCT2_RENDERER_IMAGE_CHANGES)
            void InvalidateImage(ImageIndex image) override
            {
                if (IsRedrawn(image))
                    return;
                _imageGeneration++;
                _drawsNothing.clear();
            }
        };

        Active& GetActive()
        {
            static Active active;
            return active;
        }

        uint32_t GetActiveOptionChoice(const char* optionId)
        {
            return GetActive().GetOptionChoice(optionId);
        }
    } // namespace

    void Install()
    {
        ViewportSetPaintRecorder(&GetActive());
        ViewportSetRotateHandler([](int32_t direction) { return GetActive().BeginRotation(direction); });
    }

    void Shutdown()
    {
        ViewportSetPaintRecorder(nullptr);
        ViewportSetRotateHandler(nullptr);
        GetActive().Shutdown();
    }

    void Update()
    {
        GetActive().Update();
    }

    const std::vector<const Plugin*>& GetPlugins()
    {
        static const std::vector<const Plugin*> plugins = Load();
        return plugins;
    }

    const Plugin* Selected()
    {
        const auto& id = Config::Get().general.rendererPlugin;
        return id.empty() ? nullptr : Find(GetPlugins(), id);
    }

    uint32_t GetOptionChoice(const Plugin& plugin, const Option& option)
    {
        const auto key = OptionKey(plugin, option);
        for (const auto entry : String::split(Config::Get().general.rendererPluginOptions, ","))
        {
            uint32_t choice{};
            if (String::startsWith(entry, key)
                && std::from_chars(entry.data() + key.size(), entry.data() + entry.size(), choice).ec == std::errc{}
                && choice < option.choice_count)
                return choice;
        }
        return option.default_choice;
    }

    void SetOptionChoice(const Plugin& plugin, const Option& option, uint32_t choice)
    {
        if (choice >= option.choice_count)
            return;
        const auto key = OptionKey(plugin, option);
        std::string saved;
        for (const auto entry : String::split(Config::Get().general.rendererPluginOptions, ","))
        {
            if (!entry.empty() && !String::startsWith(entry, key))
                saved.append(entry).append(",");
        }
        Config::Get().general.rendererPluginOptions = saved + key + std::to_string(choice);
        Config::Save();
    }

    bool IsAvailable()
    {
        return Config::Get().general.drawingEngine != DrawingEngine::openGL;
    }

    u8string GetDirectory()
    {
        auto& env = GetContext()->GetPlatformEnvironment();
        return Path::Combine(env.GetDirectoryPath(DirBase::user), u8"renderers");
    }
} // namespace OpenRCT2::Ui::RendererPlugins
