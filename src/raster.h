#pragma once

#include "outline.h"

struct ba_bitmap {
    uint8_t *px;
    int x, y, w, h, stride;
};

bool ba_bitmap_alloc(struct ba_bitmap *b, int x, int y, int w, int h);
void ba_bitmap_free(struct ba_bitmap *b);
bool ba_raster(struct ba_bitmap *b, const struct ba_lines *lines, struct ba_rect crop);
void ba_bitmap_max(struct ba_bitmap *dst, const struct ba_bitmap *src);
void ba_bitmap_cut(struct ba_bitmap *dst, const struct ba_bitmap *hole);
bool ba_bitmap_shift(struct ba_bitmap *out, const struct ba_bitmap *src, double dx, double dy);
bool ba_bitmap_mul(struct ba_bitmap *out, const struct ba_bitmap *a,
                   const struct ba_bitmap *clip, int dx, int dy, bool inverse);
bool ba_bitmap_blur(struct ba_bitmap *b, double var_x, double var_y, int be);
