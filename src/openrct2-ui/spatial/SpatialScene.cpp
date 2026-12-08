/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#ifdef ENABLE_SPATIAL

    #include "SpatialScene.h"

    #include "SpatialWindows.h"

    #include <algorithm>
    #include <cmath>
    #include <cstring>
    #include <functional>
    #include <openrct2/SpriteIds.h>
    #include <openrct2/drawing/Drawing.Sprite.h>
    #include <openrct2/drawing/Drawing.h>
    #include <openrct2/drawing/FilterPaletteIds.h>
    #include <openrct2/drawing/Palette.h>
    #include <openrct2/drawing/RenderTarget.h>
    #include <openrct2/drawing/X8DrawingEngine.h>
    #include <openrct2/interface/Window.h>
    #include <openrct2/interface/WindowBase.h>
    #include <openrct2/paint/Paint.h>
    #include <openrct2/world/Map.h>
    #include <openrct2/world/tile_element/SurfaceElement.h>
    #include <openrct2/world/tile_element/TileElement.h>
    #include <string_view>
    #include <unordered_map>
    #include <unordered_set>

namespace OpenRCT2::Ui::Spatial
{
    using namespace OpenRCT2::Drawing;

    namespace
    {
        // The least a card's plane may face the camera (the cosine between them); 1-unit slopes rising towards the
        // camera face it by 0.23, steep ones by 0
        constexpr double kMinFacing = 0.2;
        // Transparent pixels around each sprite in the atlas, so filtering keeps them apart
        constexpr uint32_t kAtlasPadding = 1;
        constexpr int32_t kMaxSpriteSize = 1024;
        // How much of the park past the view's edges is recorded too, as a share of its width and height: a leaning
        // eye sees past the edges into the deep (the Mac's view swings the furthest, when it rotates)
        constexpr double kOverscanX = 0.12;
        constexpr double kOverscanY = 0.08;

        // ---------- The game's projection in 3D ----------

        struct Vec3
        {
            double x, y, z;
        };
        constexpr Vec3 operator+(Vec3 a, Vec3 b)
        {
            return { a.x + b.x, a.y + b.y, a.z + b.z };
        }
        constexpr Vec3 operator-(Vec3 a, Vec3 b)
        {
            return { a.x - b.x, a.y - b.y, a.z - b.z };
        }
        constexpr Vec3 operator*(Vec3 a, double s)
        {
            return { a.x * s, a.y * s, a.z * s };
        }
        constexpr double Dot(Vec3 a, Vec3 b)
        {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        constexpr Vec3 Cross(Vec3 a, Vec3 b)
        {
            return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x };
        }

        // Screen x = rotated y - x and screen y = (rotated x + y) / 2 - z is an orthographic camera 30° above the
        // ground, where a unit of height is sqrt(2/3) of a unit across. x right, y up, z towards the game's camera.
        constexpr double kInvSqrt2 = 0.70710678118654752;
        constexpr double kCos30 = 0.86602540378443865;
        constexpr double kSin30 = 0.5;
        constexpr double kHeightScale = 0.81649658092772603;
        constexpr Vec3 kTowardsCamera = { 0, kSin30, kCos30 };

        constexpr void Rotate(double& x, double& y, uint8_t rotation)
        {
            const double ox = x, oy = y;
            switch (rotation & 3)
            {
                case 1:
                    x = oy;
                    y = -ox;
                    break;
                case 2:
                    x = -ox;
                    y = -oy;
                    break;
                case 3:
                    x = -oy;
                    y = ox;
                    break;
                default:
                    break;
            }
        }

        Vec3 WorldTo3D(double x, double y, double z, uint8_t rotation)
        {
            Rotate(x, y, rotation);
            return { (y - x) * kInvSqrt2, z * kHeightScale, (x + y) * kInvSqrt2 };
        }

        // The point a view position's ray passes through in the plane of the screen
        constexpr Vec3 RayBase(double sx, double sy)
        {
            return { sx * kInvSqrt2, -sy * kInvSqrt2 * kCos30, sy * kInvSqrt2 * kSin30 };
        }

        struct Plane
        {
            Vec3 normal;
            double distance;
        };

        // The depth where a view position's ray meets the plane (its base has depth 0)
        double DepthOn(const Plane& plane, double sx, double sy)
        {
            const Vec3 base = RayBase(sx, sy);
            return (plane.distance - Dot(plane.normal, base)) / Dot(plane.normal, kTowardsCamera);
        }

        // The depth of the ground at a height (game z units) under a view y
        double GroundDepth(double groundHeight, double viewY)
        {
            return DepthOn({ { 0, 1, 0 }, groundHeight * kHeightScale }, 0, viewY);
        }

        uint64_t Bits(ImageId image)
        {
            uint64_t bits;
            static_assert(sizeof(bits) == sizeof(image));
            std::memcpy(&bits, &image, sizeof(bits));
            return bits;
        }

        // ---------- The atlas ----------

        struct AtlasKey
        {
            uint64_t image;
            uint64_t colour; // a masked image's colour image
            bool operator==(const AtlasKey&) const = default;
        };

        struct AtlasKeyHash
        {
            size_t operator()(const AtlasKey& key) const
            {
                return std::hash<uint64_t>{}(key.image) ^ (std::hash<uint64_t>{}(key.colour) * 0x9E3779B97F4A7C15ull);
            }
        };

        struct AtlasEntry
        {
            uint16_t x = 0, y = 0, width = 0, height = 0;
            bool visible = false; // has pixels
            bool blended = false;
            bool blendSource = false;
            uint32_t remap = 0, remapSize = 0;
            // Scrolling text (IsRedrawn): its pixels when last drawn, and the recording that last compared them
            size_t content = 0;
            uint32_t checked = 0;
        };

        // Scrolling text's images are redrawn in place as it scrolls (ScrollingText::draw), so the same image is new
        // pixels from frame to frame
        bool IsRedrawn(ImageIndex index)
        {
            return index >= SPR_SCROLLING_TEXT_START && index < SPR_SCROLLING_TEXT_END;
        }

        size_t Content(const G1Element& g1)
        {
            if (g1.flags.has(G1Flag::hasRLECompression))
                return 0;
            const std::string_view bytes(
                reinterpret_cast<const char*>(g1.offset), static_cast<size_t>(g1.width) * static_cast<size_t>(g1.height));
            return std::hash<std::string_view>{}(bytes);
        }

        // The identity map, and a palette map as the game stores it (G1 palette elements: one map a row)
        void AppendMap(std::vector<uint8_t>& bytes, const uint8_t* map, size_t length)
        {
            for (size_t i = 0; i < 256; i++)
                bytes.push_back(map != nullptr && i < length ? map[i] : static_cast<uint8_t>(i));
        }

    } // namespace

    struct SceneRecorder::Impl
    {
        bool (*isActive)() = nullptr;

        // The atlas
        std::unordered_map<AtlasKey, AtlasEntry, AtlasKeyHash> entries;
        uint32_t shelfX = 0, shelfY = 0, shelfHeight = 0;
        uint32_t generation = 0;
        uint32_t recording = 0; // counts recordings
        bool resetPending = true;
        // The images the atlas was drawn from: an object loaded after another unloaded takes over its image indices,
        // so when one of them changes (InvalidateImage) the atlas starts over
        std::unordered_set<ImageIndex> cachedIndices;
        bool full = false;

        // The blended images' palette maps (Scene::remaps), each the game's map for a remap colour
        std::vector<uint8_t> remapBytes;
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> remapPlaces; // colour → offset, size
        std::shared_ptr<const std::vector<uint8_t>> remaps;
        bool remapsChanged = false;

        // Money text, drawn into two canvases (InterfaceMask)
        std::vector<PaletteIndex> textLow, textHigh;

        // Taken by Take: the newest scene, and the sprites added since
        std::shared_ptr<const Scene> newest;
        std::vector<AtlasUpload> uploads;
        std::vector<uint8_t> uploadBytes;

        double groundHeight = 0; // game z units: the land under the view, followed smoothly
        bool haveGroundHeight = false;

        // One recording's state
        uint8_t rotation = 0;
        double viewX = 0, viewY = 0;
        double depthOrigin = 0;
        std::vector<SceneCard> cards;
        std::vector<double> terrainHeights;

        void Reset()
        {
            entries.clear();
            cachedIndices.clear();
            shelfX = shelfY = shelfHeight = 0;
            generation++;
            resetPending = false;
            uploads.clear();
            uploadBytes.clear();
            newest.reset(); // of the old atlas
            remapBytes.clear();
            remapPlaces.clear();
            remaps = nullptr;
        }

        static RenderTarget SpriteTarget(PaletteIndex* bits, const G1Element& g1)
        {
            RenderTarget rt{};
            rt.bits = bits;
            rt.x = g1.xOffset;
            rt.y = g1.yOffset;
            rt.width = g1.width;
            rt.height = g1.height;
            rt.zoom_level = ZoomLevel{ 0 };
            return rt;
        }

        // The palette map the game draws a blended image through (GfxDrawSpriteGetPalette): the remap colour's,
        // one map a source index when the image has a primary colour
        void PlaceRemap(AtlasEntry& entry, ImageId image)
        {
            const uint32_t colour = image.HasSecondary() ? UINT32_MAX : image.GetRemap();
            auto it = remapPlaces.find(colour);
            if (it == remapPlaces.end())
            {
                const G1Element* g1 = nullptr;
                if (colour != UINT32_MAX)
                {
                    if (auto index = GetPaletteG1Index(static_cast<FilterPaletteID>(colour)))
                        g1 = GfxGetG1Element(*index);
                }
                const uint32_t offset = static_cast<uint32_t>(remapBytes.size());
                if (g1 == nullptr || g1->offset == nullptr || g1->width <= 0 || g1->height <= 0)
                {
                    AppendMap(remapBytes, nullptr, 0);
                }
                else
                {
                    for (int32_t map = 0; map < g1->height; map++)
                        AppendMap(remapBytes, g1->offset + static_cast<size_t>(map) * g1->width, g1->width);
                }
                it = remapPlaces.emplace(colour, std::pair{ offset, static_cast<uint32_t>(remapBytes.size()) - offset })
                         .first;
                remapsChanged = true;
            }
            entry.blended = true;
            entry.blendSource = image.HasPrimary();
            entry.remap = it->second.first;
            entry.remapSize = it->second.second;
        }

        // Draws the image into the atlas at its entry, to upload
        void Draw(AtlasEntry& entry, ImageId image, ImageId colour, bool masked, const G1Element& g1)
        {
            const size_t offset = uploadBytes.size();
            uploadBytes.resize(offset + static_cast<size_t>(g1.width) * g1.height, 0);
            auto* bits = reinterpret_cast<PaletteIndex*>(uploadBytes.data() + offset);
            RenderTarget rt = SpriteTarget(bits, g1);
            if (masked)
            {
                GfxDrawSpriteRawMaskedSoftware(rt, { 0, 0 }, image, colour);
            }
            else if (image.IsBlended())
            {
                // The atlas holds its own indices, which say where it covers (and with a primary colour, which map
                // remaps there); the card remaps what is behind it
                GfxDrawSpriteSoftware(rt, ImageId(image.GetIndex()), { 0, 0 });
                PlaceRemap(entry, image);
            }
            else
            {
                GfxDrawSpriteSoftware(rt, image, { 0, 0 });
            }
            uploads.push_back({ entry.x, entry.y, entry.width, entry.height, offset });
        }

        // The image's place in the atlas, drawn into it the first time (and scrolling text again whenever it has
        // moved on); nullptr when the atlas is full
        const AtlasEntry* Lookup(ImageId image, ImageId colour, bool masked, const G1Element& g1)
        {
            const AtlasKey key{ Bits(image), masked ? Bits(colour) : 0 };
            const bool redrawn = IsRedrawn(image.GetIndex());
            if (auto it = entries.find(key); it != entries.end())
            {
                AtlasEntry& entry = it->second;
                if (!redrawn || entry.checked == recording)
                    return &entry;
                entry.checked = recording;
                const size_t content = Content(g1);
                if (entry.visible && entry.content == content)
                    return &entry;
                if (entry.visible && entry.width == g1.width && entry.height == g1.height && g1.offset != nullptr)
                {
                    entry.content = content;
                    Draw(entry, image, colour, masked, g1);
                    return &entry;
                }
                entries.erase(it); // another size: placed anew
            }

            AtlasEntry entry;
            entry.checked = recording;
            cachedIndices.insert(image.GetIndex());
            if (masked)
                cachedIndices.insert(colour.GetIndex());
            if (g1.width <= 0 || g1.height <= 0 || g1.width > kMaxSpriteSize || g1.height > kMaxSpriteSize
                || g1.offset == nullptr)
            {
                return &entries.emplace(key, entry).first->second;
            }

            const uint32_t width = g1.width + kAtlasPadding * 2, height = g1.height + kAtlasPadding * 2;
            if (shelfX + width > kAtlasSize)
            {
                shelfY += shelfHeight;
                shelfX = 0;
                shelfHeight = 0;
            }
            if (shelfY + height > kAtlasSize)
            {
                full = true;
                return nullptr;
            }
            entry.x = static_cast<uint16_t>(shelfX + kAtlasPadding);
            entry.y = static_cast<uint16_t>(shelfY + kAtlasPadding);
            entry.width = g1.width;
            entry.height = g1.height;
            entry.visible = true;
            if (redrawn)
                entry.content = Content(g1);
            shelfX += width;
            shelfHeight = std::max(shelfHeight, height);

            Draw(entry, image, colour, masked, g1);
            return &entries.emplace(key, entry).first->second;
        }

        // ---------- Depth ----------

        // The plane a paint struct's images lie on, unless it is nearly edge-on to the camera: then the depth along
        // a view ray through it runs off without bound (a steep slope rising towards the camera is exactly edge-on),
        // and the sprite faces the camera through the middle of the plane instead
        Plane Place(const PaintStruct& ps)
        {
            Vec3 centre;
            Plane plane = PlaceOn(ps, centre);
            const double length = std::sqrt(Dot(plane.normal, plane.normal));
            if (!(std::abs(Dot(plane.normal, kTowardsCamera)) >= kMinFacing * length))
                plane = { kTowardsCamera, Dot(kTowardsCamera, centre) };
            return plane;
        }

        Plane PlaceOn(const PaintStruct& ps, Vec3& centre)
        {
            const auto& b = ps.Bounds;
            const double x0 = std::min(b.x, b.x_end), x1 = std::max(b.x, b.x_end);
            const double y0 = std::min(b.y, b.y_end), y1 = std::max(b.y, b.y_end);
            const double z0 = std::min(b.z, b.z_end), z1 = std::max(b.z, b.z_end);
            centre = WorldTo3D((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, rotation);
            const bool flat = z1 - z0 <= 2;

            // The ground: on its tile's slope (water on the tile lies flat, below)
            const auto* surface = ps.InteractionItem == ViewportInteractionItem::terrain && ps.Element != nullptr
                ? ps.Element->asSurface()
                : nullptr;
            if (surface != nullptr && flat && x1 - x0 >= 28 && y1 - y0 >= 28)
            {
                const auto tile = ps.MapPos;
                const auto baseZ = surface->getBaseZ();
                const auto slope = surface->getSlope();
                constexpr int32_t kCorners[4][2] = { { 0, 0 }, { 31, 0 }, { 31, 31 }, { 0, 31 } };
                Vec3 corners[4];
                for (int i = 0; i < 4; i++)
                {
                    const CoordsXY at{ tile.x + kCorners[i][0], tile.y + kCorners[i][1] };
                    corners[i] = WorldTo3D(at.x, at.y, TileElementHeight(CoordsXYZ{ at, baseZ }, slope), rotation);
                }
                Vec3 normal = Cross(corners[2] - corners[0], corners[3] - corners[1]);
                if (normal.y < 0)
                    normal = normal * -1;
                centre = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25;
                terrainHeights.push_back(baseZ);
                return { normal, Dot(normal, centre) };
            }

            // Flat things lie flat
            if (flat && (x1 - x0 >= 8 || y1 - y0 >= 8))
                return { { 0, 1, 0 }, z1 * kHeightScale };

            // Walls stand along their side
            if (x1 - x0 <= 2 && y1 - y0 >= 8)
            {
                const Vec3 normal = WorldTo3D(1, 0, 0, rotation);
                return { normal, Dot(normal, centre) };
            }
            if (y1 - y0 <= 2 && x1 - x0 >= 8)
            {
                const Vec3 normal = WorldTo3D(0, 1, 0, rotation);
                return { normal, Dot(normal, centre) };
            }

            // Everything else: by the middle of its bounding box
            return { kTowardsCamera, Dot(kTowardsCamera, centre) };
        }

        // A card for the part of the image in a column, which is all the column drew of it
        void Emit(const PaintRecordedImage& image, uint32_t column, const PaintRecordedColumn& bounds)
        {
            const auto* g1 = GfxGetG1Element(image.Image);
            if (g1 == nullptr)
                return;
            const int32_t left = image.ScreenPos.x + g1->xOffset, top = image.ScreenPos.y + g1->yOffset;
            const int32_t from = std::max(left, bounds.Left), to = std::min(left + g1->width, bounds.Right);
            const int32_t fromY = std::max(top, bounds.Top), toY = std::min(top + g1->height, bounds.Bottom);
            if (from >= to || fromY >= toY)
                return;
            const AtlasEntry* entry = Lookup(image.Image, image.ColourImage, image.IsMasked, *g1);
            if (entry == nullptr || !entry->visible)
                return;

            // The plane from the view position, the same for every column's card of an image, so that they meet exactly
            const Plane plane = Place(*image.Struct);
            const double origin = DepthOn(plane, viewX, viewY);
            SceneCard card{};
            card.flags = column << kCardColumnShift;
            card.view[0] = static_cast<float>(from - viewX);
            card.view[1] = static_cast<float>(fromY - viewY);
            card.depth = static_cast<float>(origin - depthOrigin);
            card.depthStep[0] = static_cast<float>(DepthOn(plane, viewX + 1, viewY) - origin);
            card.depthStep[1] = static_cast<float>(DepthOn(plane, viewX, viewY + 1) - origin);
            card.atlas[0] = static_cast<uint16_t>(entry->x + (from - left));
            card.atlas[1] = static_cast<uint16_t>(entry->y + (fromY - top));
            card.atlas[2] = static_cast<uint16_t>(to - from);
            card.atlas[3] = static_cast<uint16_t>(toY - fromY);
            if (entry->blended)
            {
                card.flags |= kCardBlended | (entry->blendSource ? kCardBlendSource : 0);
                card.remap = entry->remap;
                card.remapSize = entry->remapSize;
            }
            cards.push_back(card);
        }

        bool Record(const Viewport& viewport, const PaintRecordedColumn* columns, size_t columnCount, Scene& scene)
        {
            recording++;
            rotation = viewport.rotation;
            viewX = viewport.viewPos.x;
            viewY = viewport.viewPos.y;
            // The screen's surface: the ground under the bottom of the view, as it was followed until now
            depthOrigin = GroundDepth(groundHeight, viewY + viewport.ViewHeight());
            cards.clear();
            terrainHeights.clear();
            // Column by column, each in its own order: the columns never overlap, so this is the frame's own order
            // at every pixel
            for (size_t c = 0; c < columnCount; c++)
            {
                for (const PaintRecordedImage& image : columns[c].Images)
                {
                    Emit(image, static_cast<uint32_t>(c), columns[c]);
                    if (full)
                        return false;
                }
            }

            scene.cards.swap(cards);
            scene.viewX = static_cast<float>(viewX);
            scene.viewY = static_cast<float>(viewY);
            if (remapsChanged || remaps == nullptr)
            {
                remaps = std::make_shared<const std::vector<uint8_t>>(remapBytes);
                remapsChanged = false;
            }
            scene.remaps = remaps;

            // The ground follows the land under the view, smoothly
            if (!terrainHeights.empty())
            {
                auto middle = terrainHeights.begin() + terrainHeights.size() / 2;
                std::nth_element(terrainHeights.begin(), middle, terrainHeights.end());
                groundHeight = haveGroundHeight ? groundHeight + (*middle - groundHeight) * 0.1 : *middle;
                haveGroundHeight = true;
            }
            return true;
        }

        // The money text the columns drew after their images, each into its own part of the view as it did
        void RecordText(const Viewport& viewport, const PaintRecordedColumn* columns, size_t columnCount, Scene& scene)
        {
            const bool any = std::any_of(
                columns, columns + columnCount, [](const PaintRecordedColumn& column) { return column.Strings != nullptr; });
            if (!any || viewport.width <= 0 || viewport.height <= 0)
                return;

            const auto width = static_cast<uint32_t>(viewport.width), height = static_cast<uint32_t>(viewport.height);
            const size_t size = static_cast<size_t>(width) * height;
            constexpr auto kLow = static_cast<PaletteIndex>(0), kHigh = static_cast<PaletteIndex>(255);
            textLow.assign(size, kLow);
            textHigh.assign(size, kHigh);
            // The column targets' pixels are the viewport's, from its view position (ViewportPaint)
            const int32_t originX = viewport.zoom.ApplyInversedTo(viewport.viewPos.x);
            const int32_t originY = viewport.zoom.ApplyInversedTo(viewport.viewPos.y);

            const CanvasDrawing drawing;
            for (size_t c = 0; c < columnCount; c++)
            {
                const PaintRecordedColumn& column = columns[c];
                const int32_t x = column.RT.x - originX, y = column.RT.y - originY;
                if (column.Strings == nullptr || x < 0 || y < 0 || column.RT.width <= 0 || column.RT.height <= 0
                    || x + column.RT.width > viewport.width || y + column.RT.height > viewport.height)
                    continue;
                for (auto* canvas : { &textLow, &textHigh })
                {
                    RenderTarget rt = column.RT;
                    rt.bits = canvas->data() + static_cast<size_t>(y) * width + x;
                    rt.pitch = viewport.width - rt.width;
                    rt.DrawingEngine = drawing.Engine();
                    PaintDrawMoneyStructs(rt, const_cast<PaintStringStruct*>(column.Strings));
                }
            }

            // A pixel is drawn where either canvas changed (InterfaceMask)
            scene.text.resize(size);
            for (size_t i = 0; i < size; i++)
            {
                const PaletteIndex low = textLow[i], high = textHigh[i];
                scene.text[i] = EnumValue(low != kLow ? low : high != kHigh ? high : kLow);
            }
            scene.textX = viewport.pos.x;
            scene.textY = viewport.pos.y;
            scene.textWidth = width;
            scene.textHeight = height;
        }
    };

    SceneRecorder::SceneRecorder(bool (*isActive)())
        : _impl(std::make_unique<Impl>())
    {
        _impl->isActive = isActive;
    }

    SceneRecorder::~SceneRecorder() = default;

    void SceneRecorder::ResetAtlas()
    {
        // What was recorded into the lost atlas goes with it
        _impl->resetPending = true;
        _impl->newest.reset();
        _impl->uploads.clear();
        _impl->uploadBytes.clear();
    }

    void SceneRecorder::InvalidateImage(ImageIndex image)
    {
        // Scrolling text changes every frame and is compared as it is drawn (Lookup)
        if (!IsRedrawn(image) && _impl->cachedIndices.contains(image))
            _impl->resetPending = true;
    }

    std::shared_ptr<const Scene> SceneRecorder::Take(
        std::vector<AtlasUpload>& uploads, std::vector<uint8_t>& uploadBytes, uint32_t& generation)
    {
        Impl& impl = *_impl;
        generation = impl.generation;
        uploads.swap(impl.uploads);
        uploadBytes.swap(impl.uploadBytes);
        impl.uploads.clear();
        impl.uploadBytes.clear();
        return std::exchange(impl.newest, nullptr);
    }

    const Viewport* SceneRecorder::GetRecordedViewport() const
    {
        if (_impl->isActive == nullptr || !_impl->isActive())
            return nullptr;
        const WindowBase* main = WindowGetMain();
        return main != nullptr ? main->viewport : nullptr;
    }

    ScreenCoordsXY SceneRecorder::GetOverscan() const
    {
        const Viewport* viewport = GetRecordedViewport();
        if (viewport == nullptr)
            return {};
        return { static_cast<int32_t>(viewport->width * kOverscanX), static_cast<int32_t>(viewport->height * kOverscanY) };
    }

    void SceneRecorder::OnViewportPainted(
        const Viewport& viewport, const PaintRecordedColumn* columns, size_t columnCount, FilterPaletteID gloom)
    {
        Impl& impl = *_impl;

        auto scene = std::make_shared<Scene>();
        // A full atlas starts over, and the recording is placed again into the new one
        for (int attempt = 0; attempt < 2; attempt++)
        {
            if (impl.resetPending)
                impl.Reset();
            impl.full = false;
            if (impl.Record(viewport, columns, columnCount, *scene))
                break;
            impl.resetPending = true;
        }
        if (impl.full)
        {
            // More sprites than the atlas holds: nothing new to show, and the next recording starts it over
            impl.resetPending = true;
            return;
        }
        scene->atlasGeneration = impl.generation;

        for (size_t i = 0; i < scene->gloom.size(); i++)
            scene->gloom[i] = static_cast<uint8_t>(i);
        if (gloom != FilterPaletteID::paletteNull)
        {
            if (auto map = GetPaletteMapForColour(gloom))
            {
                for (size_t i = 0; i < scene->gloom.size(); i++)
                    scene->gloom[i] = EnumValue((*map)[i]);
            }
        }
        impl.RecordText(viewport, columns, columnCount, *scene);
        impl.newest = std::move(scene);
    }
} // namespace OpenRCT2::Ui::Spatial

#endif
