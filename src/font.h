#pragma once

#include <hb.h>
#include <ft2build.h>
#include FT_FREETYPE_H

#include "lib.h"
#include "outline.h"

#define HY_MAX_FACES 10
#define HY_VERTICAL_FROM 0x02f1

enum {
    DECO_UNDERLINE = 1,
    DECO_STRIKE = 2,
    DECO_ROTATE = 4,
};

struct hy_metric {
    int32_t adv_x, adv_y;
    int32_t bear_x, bear_y;
    int32_t vbear_x, vbear_y;
    int32_t width, height;
    int8_t state;
};

struct hy_sized {
    struct hy_face *face;
    double size;
    FT_Size_Metrics ft;
    hb_font_t *hb;
    struct hy_metric *metrics;
};

struct hy_face {
    FT_Face ft;
    hb_font_t *hb;
    int uid;
    double cur_size;
    bool vertical;
    bool fake_italic, fake_bold;
    struct hy_sized **sized;
    int n_sized;
};

struct hy_font {
    char *family;
    unsigned bold, italic;
    bool vertical;
    struct hy_face *faces[HY_MAX_FACES];
    int n_faces;
};

struct hy_fonts;

struct hy_fonts *hy_fonts_create(ASS_Library *lib, FT_Library ft, const char *family,
                                 const char *path, const char *config, int provider);
void hy_fonts_update(struct hy_fonts *fonts);
void hy_fonts_free(struct hy_fonts *fonts);

struct hy_font *hy_font_get(struct hy_fonts *fonts, const char *family, size_t len,
                            unsigned bold, unsigned italic);
int hy_font_glyph(struct hy_fonts *fonts, struct hy_font *font, uint32_t cp, int *face);
struct hy_sized *hy_face_sized(struct hy_fonts *fonts, struct hy_face *face, double size);
bool hy_glyph_outline(struct hy_sized *sized, int glyph, int hinting, int deco,
                      struct hy_outline *out, int32_t *advance);
