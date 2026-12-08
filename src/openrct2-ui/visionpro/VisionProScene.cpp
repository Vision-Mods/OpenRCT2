/*****************************************************************************
 * Copyright (c) 2014-2026 OpenRCT2 developers
 *
 * For a complete list of all authors, please refer to contributors.md
 * Interested in contributing? Visit https://github.com/OpenRCT2/OpenRCT2
 *
 * OpenRCT2 is licensed under the GNU General Public License version 3.
 *****************************************************************************/

#ifdef ENABLE_VISIONPRO

    #include "VisionProScene.h"

    #include <algorithm>
    #include <cmath>
    #include <cstring>
    #include <limits>
    #include <openrct2/drawing/Drawing.Sprite.h>
    #include <openrct2/drawing/Drawing.h>
    #include <openrct2/drawing/Palette.h>
    #include <openrct2/drawing/RenderTarget.h>
    #include <openrct2/interface/Viewport.h>
    #include <openrct2/interface/Window.h>
    #include <openrct2/interface/WindowBase.h>
    #include <openrct2/paint/Paint.Entity.h>
    #include <openrct2/paint/Paint.h>
    #include <openrct2/paint/tile_element/Paint.TileElement.h>
    #include <openrct2/world/Map.h>
    #include <openrct2/world/tile_element/SurfaceElement.h>
    #include <openrct2/world/tile_element/TileElement.h>
    #include <unordered_map>

namespace OpenRCT2::Ui::VisionPro
{
    using namespace OpenRCT2::Drawing;

    namespace
    {
        // The widest part of the main view shown, in screen pixels at zoom 1:1 (about 70 tiles across)
        constexpr int32_t kMaxViewWidth = 3200;
        // Cards painted later on a tile move this far towards the camera, so coplanar ones keep the game's order
        constexpr double kRankBias = 0.25;
        // Transparent pixels around each sprite in the atlas, so its mipmaps do not bleed into its neighbours
        constexpr uint32_t kAtlasPadding = 4;
        constexpr int32_t kMaxSpriteSize = 1024;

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
        // ground, where a unit of height is sqrt(2/3) of a unit across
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

        // The inverse across the ground: the map position under x and z
        void GroundToWorld(double x3, double z3, uint8_t rotation, double& x, double& y)
        {
            x = (z3 - x3) * kInvSqrt2;
            y = (z3 + x3) * kInvSqrt2;
            Rotate(x, y, (4 - rotation) & 3);
        }

        // The point a screen position's view ray passes through in the plane of the screen
        constexpr Vec3 RayBase(double sx, double sy)
        {
            return { sx * kInvSqrt2, -sy * kInvSqrt2 * kCos30, sy * kInvSqrt2 * kSin30 };
        }

        struct Plane
        {
            Vec3 normal;
            double distance;
        };

        Vec3 OnPlane(const Plane& plane, double sx, double sy)
        {
            const Vec3 base = RayBase(sx, sy);
            const double t = (plane.distance - Dot(plane.normal, base)) / Dot(plane.normal, kTowardsCamera);
            return base + kTowardsCamera * t;
        }

        float Linear(uint8_t channel)
        {
            const float c = channel / 255.0f;
            return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }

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
            bool translucent = false;
            float tintAdd[3]{};
            float tintMultiply[3]{};
        };

        uint64_t Bits(ImageId image)
        {
            uint64_t bits;
            static_assert(sizeof(bits) == sizeof(image));
            std::memcpy(&bits, &image, sizeof(bits));
            return bits;
        }
    } // namespace

    struct SceneBuilder::Impl
    {
        std::unordered_map<AtlasKey, AtlasEntry, AtlasKeyHash> entries;
        uint32_t shelfX = 0, shelfY = 0, shelfHeight = 0;
        uint32_t generation = 0;
        bool resetPending = true;
        bool full = false;

        double groundHeight = 0; // game units: the diorama's ground, followed smoothly
        bool haveGroundHeight = false;

        // One build's state
        uint8_t rotation = 0;
        ViewportFlags viewFlags{};
        Vec3 origin{};
        double halfExtent = 0;
        std::vector<AtlasUpload>* uploads = nullptr;
        std::vector<uint8_t>* uploadBytes = nullptr;
        std::vector<SceneCard> opaque;
        std::vector<std::pair<double, SceneCard>> translucent;
        std::vector<double> terrainHeights;
        std::vector<PaletteIndex> scratch;
        std::vector<PaintStruct*> tileStructs;

        void Reset(std::vector<AtlasUpload>& outUploads, std::vector<uint8_t>& outBytes)
        {
            entries.clear();
            shelfX = shelfY = shelfHeight = 0;
            generation++;
            resetPending = false;
            outUploads.clear();
            outBytes.clear();
        }

        // ---------- The atlas ----------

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

        // A blended image filters what is behind it through a palette: fitted as colour * multiply + add, from
        // what it makes of each colour behind its most common pixel
        void FitTint(AtlasEntry& entry, ImageId image, const G1Element& g1, const PaletteIndex* mask)
        {
            const size_t pixels = static_cast<size_t>(g1.width) * g1.height;
            size_t counts[256]{};
            for (size_t i = 0; i < pixels; i++)
                counts[EnumValue(mask[i])]++;
            const auto common = std::max_element(std::begin(counts) + 1, std::end(counts)) - std::begin(counts);
            if (counts[common] == 0)
            {
                entry.visible = false;
                return;
            }
            const size_t probe = std::find(mask, mask + pixels, static_cast<PaletteIndex>(common)) - mask;

            double sums[3][4]{}; // per channel: behind, result, behind², behind × result
            int samples = 0;
            scratch.resize(pixels);
            for (int behind = 10; behind < 246; behind += 2)
            {
                std::fill(scratch.begin(), scratch.end(), static_cast<PaletteIndex>(behind));
                RenderTarget rt = SpriteTarget(scratch.data(), g1);
                GfxDrawSpriteSoftware(rt, image, { 0, 0 });
                const auto& from = gPalette[behind];
                const auto& to = gPalette[EnumValue(scratch[probe])];
                const float d[3] = { Linear(from.red), Linear(from.green), Linear(from.blue) };
                const float r[3] = { Linear(to.red), Linear(to.green), Linear(to.blue) };
                for (int c = 0; c < 3; c++)
                {
                    sums[c][0] += d[c];
                    sums[c][1] += r[c];
                    sums[c][2] += d[c] * d[c];
                    sums[c][3] += d[c] * r[c];
                }
                samples++;
            }
            for (int c = 0; c < 3; c++)
            {
                const double meanD = sums[c][0] / samples, meanR = sums[c][1] / samples;
                const double variance = sums[c][2] / samples - meanD * meanD;
                const double covariance = sums[c][3] / samples - meanD * meanR;
                const double multiply = variance > 1e-6 ? std::clamp(covariance / variance, 0.0, 1.0) : 0.0;
                entry.tintMultiply[c] = static_cast<float>(multiply);
                entry.tintAdd[c] = static_cast<float>(std::clamp(meanR - multiply * meanD, 0.0, 1.0));
            }
        }

        // The image's place in the atlas, drawn into it the first time; nullptr when the atlas is full
        const AtlasEntry* Lookup(ImageId image, ImageId colour, bool masked, const G1Element& g1)
        {
            const AtlasKey key{ Bits(image), masked ? Bits(colour) : 0 };
            if (auto it = entries.find(key); it != entries.end())
                return &it->second;

            AtlasEntry entry;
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
            shelfX += width;
            shelfHeight = std::max(shelfHeight, height);

            const size_t offset = uploadBytes->size();
            uploadBytes->resize(offset + static_cast<size_t>(g1.width) * g1.height, 0);
            auto* bits = reinterpret_cast<PaletteIndex*>(uploadBytes->data() + offset);
            RenderTarget rt = SpriteTarget(bits, g1);
            if (masked)
            {
                GfxDrawSpriteRawMaskedSoftware(rt, { 0, 0 }, image, colour);
            }
            else if (image.IsBlended())
            {
                // The atlas holds where it covers; the card filters what is behind it
                GfxDrawSpriteSoftware(rt, ImageId(image.GetIndex()), { 0, 0 });
                entry.translucent = true;
                FitTint(entry, image, g1, bits);
            }
            else
            {
                GfxDrawSpriteSoftware(rt, image, { 0, 0 });
            }
            uploads->push_back({ entry.x, entry.y, entry.width, entry.height, offset });
            return &entries.emplace(key, entry).first->second;
        }

        // ---------- Cards ----------

        struct Placement
        {
            Plane plane;
            bool clip;
        };

        // The plane a paint struct's images lie on; false when it is outside the diorama
        bool Place(const PaintStruct& ps, Placement& placement)
        {
            const auto& b = ps.Bounds;
            const double x0 = std::min(b.x, b.x_end), x1 = std::max(b.x, b.x_end);
            const double y0 = std::min(b.y, b.y_end), y1 = std::max(b.y, b.y_end);
            const double z0 = std::min(b.z, b.z_end), z1 = std::max(b.z, b.z_end);
            const Vec3 centre = WorldTo3D((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, rotation);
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
                const Vec3 middle = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25;
                placement = { { normal, Dot(normal, middle) }, true };
                terrainHeights.push_back(baseZ);
                return true;
            }

            // Flat things lie flat
            if (flat && (x1 - x0 >= 8 || y1 - y0 >= 8))
            {
                placement = { { { 0, 1, 0 }, z1 * kHeightScale }, true };
                return true;
            }

            // Everything else: by the middle of its bounding box
            if (std::abs(centre.x - origin.x) > halfExtent || std::abs(centre.z - origin.z) > halfExtent)
                return false;

            // Walls stand along their side
            if (x1 - x0 <= 2 && y1 - y0 >= 8)
            {
                const Vec3 normal = WorldTo3D(1, 0, 0, rotation);
                placement = { { normal, Dot(normal, centre) }, false };
            }
            else if (y1 - y0 <= 2 && x1 - x0 >= 8)
            {
                const Vec3 normal = WorldTo3D(0, 1, 0, rotation);
                placement = { { normal, Dot(normal, centre) }, false };
            }
            else
            {
                placement = { { kTowardsCamera, Dot(kTowardsCamera, centre) }, false };
            }
            return true;
        }

        void EmitImage(
            ImageId image, ImageId colour, bool masked, ScreenCoordsXY screenPos, const Placement& placement, int& rank)
        {
            if (!image.HasValue())
                return;
            const auto* g1 = GfxGetG1Element(image);
            if (g1 == nullptr)
                return;
            const AtlasEntry* entry = Lookup(image, colour, masked, *g1);
            if (entry == nullptr || !entry->visible)
                return;

            const double left = screenPos.x + g1->xOffset, top = screenPos.y + g1->yOffset;
            const Vec3 topLeft = OnPlane(placement.plane, left, top);
            const Vec3 topRight = OnPlane(placement.plane, left + entry->width, top);
            const Vec3 bottomLeft = OnPlane(placement.plane, left, top + entry->height);
            const Vec3 corner = topLeft - origin + kTowardsCamera * (rank++ * kRankBias);
            const Vec3 right = (topRight - topLeft) * (1.0 / entry->width);
            const Vec3 down = (bottomLeft - topLeft) * (1.0 / entry->height);

            SceneCard card{};
            card.origin[0] = static_cast<float>(corner.x);
            card.origin[1] = static_cast<float>(corner.y);
            card.origin[2] = static_cast<float>(corner.z);
            card.right[0] = static_cast<float>(right.x);
            card.right[1] = static_cast<float>(right.y);
            card.right[2] = static_cast<float>(right.z);
            card.down[0] = static_cast<float>(down.x);
            card.down[1] = static_cast<float>(down.y);
            card.down[2] = static_cast<float>(down.z);
            card.atlas[0] = entry->x;
            card.atlas[1] = entry->y;
            card.atlas[2] = entry->width;
            card.atlas[3] = entry->height;
            card.flags = placement.clip ? kCardClipToDiorama : 0;
            if (entry->translucent)
            {
                std::copy(std::begin(entry->tintAdd), std::end(entry->tintAdd), card.tintAdd);
                std::copy(std::begin(entry->tintMultiply), std::end(entry->tintMultiply), card.tintMultiply);
                const Vec3 middle = corner + right * (entry->width / 2.0) + down * (entry->height / 2.0);
                translucent.emplace_back(middle.z, card);
            }
            else
            {
                opaque.push_back(card);
            }
        }

        ImageId Colourify(const PaintStruct& ps, ImageId image) const
        {
            switch (GetPaintStructVisibility(&ps, viewFlags))
            {
                case VisibilityKind::partial:
                    return image.WithTransparency(FilterPaletteID::paletteDarken1);
                case VisibilityKind::hidden:
                    return ImageId();
                default:
                    return image;
            }
        }

        // As PaintDrawStruct draws it: the image, then its children or else its attached images
        void EmitStruct(const PaintStruct& ps, int& rank)
        {
            Placement placement;
            if (!Place(ps, placement))
                return;
            EmitImage(Colourify(ps, ps.image_id), {}, false, ps.ScreenPos, placement, rank);
            if (ps.Children != nullptr)
            {
                EmitStruct(*ps.Children, rank);
                return;
            }
            for (const auto* attached = ps.Attached; attached != nullptr; attached = attached->NextEntry)
            {
                EmitImage(
                    Colourify(ps, attached->image_id), attached->ColourImageId, attached->IsMasked,
                    ps.ScreenPos + attached->RelativePos, placement, rank);
            }
        }

        void Paint(const Viewport& viewport, Scene& scene)
        {
            rotation = viewport.rotation;
            viewFlags = viewport.flags;
            opaque.clear();
            translucent.clear();
            terrainHeights.clear();

            // The diorama: a square on the ground under the middle of the main view, as wide as the view
            const int32_t viewWidth = std::min(viewport.ViewWidth(), kMaxViewWidth);
            halfExtent = viewWidth * kInvSqrt2 / 2;
            const double centreX = viewport.viewPos.x + viewport.ViewWidth() / 2.0;
            const double centreY = viewport.viewPos.y + viewport.ViewHeight() / 2.0;
            const Vec3 base = RayBase(centreX, centreY);
            origin = base + kTowardsCamera * ((groundHeight * kHeightScale - base.y) / kTowardsCamera.y);

            // Its tiles, from the bounding box of the square on the map
            const double reach = halfExtent + kCoordsXYStep;
            double minX = std::numeric_limits<double>::max(), minY = minX, maxX = -minX, maxY = -minX;
            for (int i = 0; i < 4; i++)
            {
                double x, y;
                GroundToWorld(origin.x + (i & 1 ? reach : -reach), origin.z + (i & 2 ? reach : -reach), rotation, x, y);
                minX = std::min(minX, x);
                maxX = std::max(maxX, x);
                minY = std::min(minY, y);
                maxY = std::max(maxY, y);
            }
            const auto mapSize = GetMapSizeUnits();
            const int32_t tileX0 = std::max(0, static_cast<int32_t>(std::floor(minX / kCoordsXYStep)));
            const int32_t tileY0 = std::max(0, static_cast<int32_t>(std::floor(minY / kCoordsXYStep)));
            const int32_t tileX1 = std::min(
                mapSize.x / kCoordsXYStep, static_cast<int32_t>(std::ceil(maxX / kCoordsXYStep)));
            const int32_t tileY1 = std::min(
                mapSize.y / kCoordsXYStep, static_cast<int32_t>(std::ceil(maxY / kCoordsXYStep)));

            // Nothing culled by the screen: the tiles choose what is painted
            constexpr int32_t kEverywhere = 1 << 28;
            RenderTarget rt{};
            rt.x = rt.y = rt.cullingX = rt.cullingY = -kEverywhere;
            rt.width = rt.height = rt.cullingWidth = rt.cullingHeight = kEverywhere * 2;
            rt.zoom_level = ZoomLevel{ 0 };
            PaintSession* session = PaintSessionAlloc(rt, viewFlags, rotation);

            const double tileReach = halfExtent + kCoordsXYStep * 0.75;
            for (int32_t ty = tileY0; ty <= tileY1; ty++)
            {
                for (int32_t tx = tileX0; tx <= tileX1; tx++)
                {
                    const CoordsXY tile{ tx * kCoordsXYStep, ty * kCoordsXYStep };
                    const Vec3 middle = WorldTo3D(tile.x + 16, tile.y + 16, 0, rotation);
                    if (std::abs(middle.x - origin.x) > tileReach || std::abs(middle.z - origin.z) > tileReach)
                        continue;

                    // One tile at a time, so each card knows its order on its tile
                    session->QuadrantBackIndex = std::numeric_limits<uint32_t>::max();
                    session->QuadrantFrontIndex = 0;
                    TileElementPaintSetup(*session, tile);
                    EntityPaintSetup(*session, tile);
                    if (session->QuadrantBackIndex > session->QuadrantFrontIndex)
                        continue;

                    // Each quadrant lists its structs newest first
                    tileStructs.clear();
                    for (uint32_t q = session->QuadrantBackIndex; q <= session->QuadrantFrontIndex; q++)
                    {
                        const size_t first = tileStructs.size();
                        for (PaintStruct* ps = session->Quadrants[q]; ps != nullptr; ps = ps->NextQuadrantEntry)
                            tileStructs.push_back(ps);
                        std::reverse(tileStructs.begin() + first, tileStructs.end());
                        session->Quadrants[q] = nullptr;
                    }
                    int rank = 0;
                    for (const PaintStruct* ps : tileStructs)
                        EmitStruct(*ps, rank);
                    if (full)
                    {
                        PaintSessionFree(session);
                        return;
                    }
                }
            }
            // Leave the session's quadrants empty, as its next user expects
            session->QuadrantBackIndex = std::numeric_limits<uint32_t>::max();
            session->QuadrantFrontIndex = 0;
            PaintSessionFree(session);

            // Translucent cards blend over what is behind them: far to near
            std::stable_sort(translucent.begin(), translucent.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            scene.cards.clear();
            scene.cards.reserve(opaque.size() + translucent.size());
            scene.cards.insert(scene.cards.end(), opaque.begin(), opaque.end());
            for (const auto& [depth, card] : translucent)
                scene.cards.push_back(card);
            scene.opaqueCount = static_cast<uint32_t>(opaque.size());
            scene.halfExtent = static_cast<float>(halfExtent);

            // The ground follows the land under the view, smoothly
            if (!terrainHeights.empty())
            {
                auto middle = terrainHeights.begin() + terrainHeights.size() / 2;
                std::nth_element(terrainHeights.begin(), middle, terrainHeights.end());
                groundHeight = haveGroundHeight ? groundHeight + (*middle - groundHeight) * 0.1 : *middle;
                haveGroundHeight = true;
            }
        }
    };

    SceneBuilder::SceneBuilder()
        : _impl(std::make_unique<Impl>())
    {
    }

    SceneBuilder::~SceneBuilder() = default;

    void SceneBuilder::ResetAtlas()
    {
        _impl->resetPending = true;
    }

    bool SceneBuilder::Build(Scene& scene, std::vector<AtlasUpload>& uploads, std::vector<uint8_t>& uploadBytes)
    {
        const auto* window = WindowGetMain();
        if (window == nullptr || window->viewport == nullptr)
            return false;

        Impl& impl = *_impl;
        impl.uploads = &uploads;
        impl.uploadBytes = &uploadBytes;
        // A full atlas starts over, and the scene is painted again into the new one
        for (int attempt = 0; attempt < 2; attempt++)
        {
            if (impl.resetPending)
                impl.Reset(uploads, uploadBytes);
            impl.full = false;
            impl.Paint(*window->viewport, scene);
            if (!impl.full)
                break;
            impl.resetPending = true;
        }
        if (impl.full)
            return false;
        scene.atlasGeneration = impl.generation;
        scene.palette = gPalette;
        return true;
    }
} // namespace OpenRCT2::Ui::VisionPro

#endif
