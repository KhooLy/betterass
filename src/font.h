#pragma once

#include <pthread.h>
#include <hb.h>
#include <ft2build.h>
#include FT_FREETYPE_H

#include "lib.h"
#include "outline.h"

#define BA_MAX_FACES 10
#define BA_VERTICAL_FROM 0x02f1

enum {
    DECO_UNDERLINE = 1,
    DECO_STRIKE = 2,
    DECO_ROTATE = 4,
};

struct ba_metric {
    int32_t adv_x, adv_y;
    int32_t bear_x, bear_y;
    int32_t vbear_x, vbear_y;
    int32_t width, height;
    int8_t state;
};

struct ba_sized {
    struct ba_face *face;
    double size;
    FT_Size_Metrics ft;
    hb_font_t *hb;
    struct ba_metric *metrics;
    struct ba_sized *next;
};

struct ba_face {
    pthread_mutex_t lock;
    FT_Face ft;
    hb_font_t *hb;
    int uid;
    double cur_size;
    bool vertical;
    bool fake_italic, fake_bold;
    struct ba_sized *sized;
};

struct ba_font {
    char *family;
    unsigned bold, italic;
    bool vertical;
    struct ba_face *faces[BA_MAX_FACES];
    int n_faces;
};

struct ba_fonts;

struct ba_fonts *ba_fonts_create(ASS_Library *lib, FT_Library ft, const char *family,
                                 const char *path, const char *config, int provider);
void ba_fonts_lock(struct ba_fonts *fonts);
void ba_fonts_unlock(struct ba_fonts *fonts);
void ba_fonts_update(struct ba_fonts *fonts);
void ba_fonts_free(struct ba_fonts *fonts);

struct ba_font *ba_font_get(struct ba_fonts *fonts, const char *family, size_t len,
                            unsigned bold, unsigned italic);
int ba_font_glyph(struct ba_fonts *fonts, struct ba_font *font, uint32_t cp, int *face);
struct ba_sized *ba_face_sized(struct ba_fonts *fonts, struct ba_face *face, double size);
bool ba_glyph_outline(struct ba_sized *sized, int glyph, int hinting, int deco,
                      struct ba_outline *out, int32_t *advance);
