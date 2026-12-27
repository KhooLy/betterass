#pragma once

#include "outline.h"

struct ba_sketch;

struct ba_bitmap {
    uint8_t *px;
    int x, y, w, h, stride;
    size_t room;
    struct ba_sketch *sketch;
    int part;
};

struct ba_path {
    float *x, *y;
    int *end;
    int n, cap, n_ends, cap_ends;
};

struct ba_soft {
    double var_x, var_y;
    int level_x, level_y, passes;
    bool on;
};

struct ba_plane {
    uint16_t *px;
    size_t size;
    int w, h, stride;
};

struct ba_scratch {
    struct ba_path path;
    float *acc;
    uint8_t *hit;
    size_t n_acc, n_hit;
    struct ba_plane planes[2];
    uint16_t *blank;
    size_t n_blank;
    uint16_t *ring;
    float *pts;
    int cap_pts;
};

void ba_path_free(struct ba_path *p);
bool ba_path_room(struct ba_path *p, int points, int ends);
bool ba_path_simplify(struct ba_path *out, const struct ba_outline *o, double scale);
bool ba_path_add(struct ba_path *out, const struct ba_path *p, double m[3][3]);
void ba_scratch_free(struct ba_scratch *s);

static inline bool ba_bitmap_empty(const struct ba_bitmap *b)
{
    return !b->px && !b->sketch;
}

bool ba_bitmap_alloc(struct ba_bitmap *b, int x, int y, int w, int h);
void ba_bitmap_free(struct ba_bitmap *b);
struct ba_soft ba_soft(double var_x, double var_y, int be);
struct ba_rect ba_soft_crop(struct ba_rect crop, const struct ba_soft *soft);
bool ba_raster_soft(struct ba_scratch *s, struct ba_bitmap *b, struct ba_rect crop,
                    const struct ba_soft *soft);
void ba_path_bounds(const struct ba_path *p, float box[4]);
bool ba_raster(struct ba_scratch *s, struct ba_bitmap *b, struct ba_rect crop);
bool ba_bitmap_within(const struct ba_bitmap *a, const struct ba_bitmap *b, int slack);
void ba_bitmap_max(struct ba_bitmap *dst, const struct ba_bitmap *src);
bool ba_bitmap_join(struct ba_bitmap *a, struct ba_bitmap *b);
void ba_bitmap_cut(struct ba_bitmap *dst, const struct ba_bitmap *hole);
bool ba_bitmap_shift(struct ba_bitmap *out, const struct ba_bitmap *src, double dx, double dy);
bool ba_bitmap_mul(struct ba_bitmap *out, const struct ba_bitmap *a,
                   const struct ba_bitmap *clip, int dx, int dy, bool inverse);
bool ba_bitmap_blur(struct ba_scratch *s, struct ba_bitmap *b, const struct ba_soft *soft);
