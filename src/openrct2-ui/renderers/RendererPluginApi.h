/*
 * RendererPluginApi.h: the C API between OpenRCT2 and a renderer plugin, a shared library that draws the main view
 * in the game's stead. Plugins are found in the "renderers" folder of the user directory and chosen in Options ›
 * Rendering › Renderer.
 *
 * Each frame the game paints the main view as usual and, when the plugin wants the view, hands over every painted
 * image, column by column in the order drawn, with the box it was sorted by. The plugin draws palette indices from
 * them, using the host's calls for the sprites. The game then draws the weather's
 * gloom and floating text over it. The plugin can also hold a rotation back to animate it. Only the software drawing
 * engines offer the view to plugins.
 *
 * A plugin exports one function, openrct2_renderer_plugin. Everything runs on the game's main thread, and a plugin
 * calls the host only from within the game's calls to it. Structs carry their size, so fields can be added at the
 * end; OPENRCT2_RENDERER_API_VERSION changes for anything else.
 *
 * This header alone is under the MIT licence, so that plugins under any licence can implement it:
 *
 * Copyright (c) 2026 OpenRCT2 developers
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this file, to deal in it without
 * restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of it, and to permit persons to whom it is furnished to do so, subject to the following
 * conditions: the above copyright notice and this permission notice shall be included in all copies or substantial
 * portions of it. THE FILE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
 * LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
 * SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
 * CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE FILE OR THE USE OR OTHER DEALINGS IN IT.
 */
#ifndef OPENRCT2_RENDERER_PLUGIN_API_H
#define OPENRCT2_RENDERER_PLUGIN_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OPENRCT2_RENDERER_API_VERSION 1u
#define OPENRCT2_RENDERER_PLUGIN_SYMBOL "openrct2_renderer_plugin"

/* ---- The host ------------------------------------------------------------------------------------------------- */

/* A blended image (glass, water) remaps what is behind it: the index behind becomes blend_maps[index behind], or
 * with BLEND_SOURCE blend_maps[(the image's index - 1) * 256 + index behind]. A remap to 0 leaves it as it was. */
#define OPENRCT2_RENDERER_IMAGE_BLENDED 0x1u
#define OPENRCT2_RENDERER_IMAGE_BLEND_SOURCE 0x2u
/* Its pixels change from frame to frame (scrolling text): draw it again each frame it is painted */
#define OPENRCT2_RENDERER_IMAGE_CHANGES 0x4u

typedef struct OpenRCT2RendererImageInfo
{
    int16_t width, height;      /* in pixels */
    int16_t x_offset, y_offset; /* from the image's position to its top-left */
    uint32_t flags;             /* BLENDED, BLEND_SOURCE, CHANGES */
    const uint8_t* blend_maps;  /* BLENDED: 256 indices a map, valid until image_generation changes; or NULL */
    uint32_t blend_maps_size;   /* in bytes */
} OpenRCT2RendererImageInfo;

typedef struct OpenRCT2RendererHost
{
    uint32_t struct_size;
    /* An image (with its colours) and, if it is a mask, the image drawn through it (else 0). Nonzero when it has pixels. Zoom 0 is full size
     * (x, y ignored); zoom 1 to 3 is the image as a zoomed-out frame draws it at view position x, y, in that zoom's
     * pixels, offsets from pixel (x >> zoom, y >> zoom). */
    uint32_t (*get_image)(uint64_t image, uint64_t masked, uint32_t zoom, int32_t x, int32_t y, OpenRCT2RendererImageInfo* info);
    /* Draws it as get_image describes (palette indices, 0 transparent) into zeroed pixels, pitch bytes a row */
    void (*draw_image)(uint64_t image, uint64_t masked, uint32_t zoom, int32_t x, int32_t y, uint8_t* pixels, uint32_t pitch);
    /* The land's height at a world position */
    int32_t (*get_land_height)(int32_t x, int32_t y);
    /* The player's choice for one of the plugin's options (an index into its choices), else its default */
    uint32_t (*get_option_choice)(const char* option_id);
    /* The palette as shown now, animation included: 256 r, g, b, a colours (1024 bytes) */
    void (*get_palette)(uint8_t* rgba);
} OpenRCT2RendererHost;

/* ---- What the game painted ------------------------------------------------------------------------------------ */

/* World x and y across the map, z up (screen x = rotated y - x, screen y = (rotated x + y) / 2 - z); view
 * coordinates are pixels at full zoom. */

#define OPENRCT2_RENDERER_PAINTED_SURFACE 0x1u /* the ground of its tile */

typedef struct OpenRCT2RendererPaintedImage
{
    uint64_t image;         /* as get_image takes it */
    uint64_t masked;        /* the image drawn through it as a mask, or 0 */
    int32_t x, y;           /* its position in view coordinates */
    int32_t bounds_min[3];  /* the world box it was sorted by */
    int32_t bounds_max[3];
    uint32_t flags;         /* SURFACE */
    int32_t tile_x, tile_y; /* SURFACE: its tile, in world coordinates */
    int32_t base_height;    /* SURFACE: the tile's base height */
} OpenRCT2RendererPaintedImage;

/* Each column sorts on its own: an image across several is in each, drawn only within each one's bounds */
typedef struct OpenRCT2RendererColumn
{
    int32_t left, top, right, bottom;           /* view coordinates */
    const OpenRCT2RendererPaintedImage* images; /* in the order drawn */
    uint32_t image_count;
} OpenRCT2RendererColumn;

/* Where the main view is */
typedef struct OpenRCT2RendererView
{
    uint32_t struct_size;
    uint32_t rotation;      /* 0 to 3 */
    int32_t zoom;           /* a pixel spans 2^zoom view units: -3 (zoomed in) to 3 */
    int32_t view_x, view_y; /* the view coordinates of its top-left pixel */
    uint32_t width, height; /* in pixels */
} OpenRCT2RendererView;

typedef struct OpenRCT2RendererFrame
{
    uint32_t struct_size;
    const OpenRCT2RendererView* view;
    const OpenRCT2RendererColumn* columns; /* the view's, then those past its edges (get_overscan) */
    uint32_t column_count;
    int32_t viewport_x, viewport_y;        /* the view's top-left in the game's frame */
    uint32_t frame_width, frame_height;    /* the game's frame */
    uint32_t image_generation;             /* changes when images are reloaded: drawn ones are stale */
    uint32_t backing;                      /* the index where nothing is */
} OpenRCT2RendererFrame;

/* ---- Options -------------------------------------------------------------------------------------------------- */

/* An option shown under the plugin in Options: a short list of choices (two for on/off). UTF-8, valid while loaded. */
typedef struct OpenRCT2RendererOption
{
    const char* id;             /* stable, for the settings */
    const char* name;
    const char* tooltip;        /* or NULL */
    const char* const* choices;
    uint32_t choice_count;      /* at least 2 */
    uint32_t default_choice;
} OpenRCT2RendererOption;

/* ---- The plugin ----------------------------------------------------------------------------------------------- */

typedef struct OpenRCT2RendererPlugin
{
    uint32_t struct_size;
    const char* id;   /* stable and unique, reverse-DNS style */
    const char* name; /* UTF-8, short, for Options */
    const OpenRCT2RendererOption* options;
    uint32_t option_count;

    /* A renderer, or NULL. The host stays valid while the plugin is loaded. */
    void* (*create)(const OpenRCT2RendererHost* host);
    /* Returns a rotation it held back, which the game makes at once */
    int32_t (*destroy)(void* renderer);
    /* Once a frame, before input, with the main view (NULL without one): a rotation it held back to make now, or 0 */
    int32_t (*update)(void* renderer, const OpenRCT2RendererView* view, double now);
    /* The player rotates the main view (+1 clockwise, -1 anticlockwise): nonzero to hold it back for update */
    uint32_t (*begin_rotation)(void* renderer, int32_t direction, double now);
    /* Nonzero to draw the main view: asked after update and begin_rotation */
    uint32_t (*wants_viewport)(void* renderer);
    /* How far past the view's edges to paint, in pixels */
    void (*get_overscan)(void* renderer, uint32_t width, uint32_t height, int32_t* x, int32_t* y);
    /* Draws the view into pixels (height rows of width, pitch bytes apart). Zero when it couldn't: the game draws
     * the view itself and logs last_error. */
    uint32_t (*draw_viewport)(void* renderer, const OpenRCT2RendererFrame* frame, uint8_t* pixels, uint32_t pitch, double now);
    /* UTF-8: why the last call failed, valid until the next call */
    const char* (*last_error)(void* renderer);
} OpenRCT2RendererPlugin;

/* NULL when the plugin can't serve api_version (OPENRCT2_RENDERER_API_VERSION as the game was built) */
typedef const OpenRCT2RendererPlugin* (*OpenRCT2RendererPluginFn)(uint32_t api_version);

#ifdef __cplusplus
}
#endif

#endif /* OPENRCT2_RENDERER_PLUGIN_API_H */
