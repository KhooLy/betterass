#pragma once

#include <ass/ass.h>

#include "raster.h"

enum { SKETCH_FILL, SKETCH_BORDER, SKETCH_SHADOW, SKETCH_PARTS };

#define SKETCH_BREAK 1e9f
#define SKETCH_TILE 8

struct ba_point {
    float x, y;
};

struct ba_grid {
    int w, h, pad_x, pad_y, stride, rows;
};

struct ba_list {
    uint32_t *v;
    int n;
};

struct ba_tile_run {
    int x, y, n;
    int16_t turns[2];
};

struct ba_tiles {
    int across, down;
    struct ba_list first, last;
    struct ba_tile_run *runs;
    int n_runs;
    uint8_t *known;
};

struct ba_cut {
    int x0, y0, x1, y1;
    bool solid;
};

struct ba_layer {
    struct ba_point *pts[2];
    int n[2];
    int w, h;
    int pad_x, pad_y, step_x, step_y, soften;
    double var_x, var_y;
    struct ba_tiles *tiles;
};

struct ba_part {
    int w, h;
    int layer, hole;
    int off_x, off_y, hole_x, hole_y;
    float shift_x, shift_y;
    int margin;
    uint8_t *look;
    struct ba_cut *cuts;
    int n_cuts;
};

struct ba_print {
    struct ba_sketch *letter;
    float m[3][3];
    bool last;
};

struct ba_sketch {
    int refs;
    uint64_t id;
    size_t size;
    struct ba_layer layers[2];
    struct ba_part parts[SKETCH_PARTS];

    struct ba_sketch *src, *clip;
    struct ba_print *prints;
    int n_prints;
    int src_part, src_x, src_y, clip_x, clip_y;
    bool inverse;
};

struct ass_scene {
    int refs;
    int n;
    ASS_ScenePart *parts;
    struct ba_sketch **sketches;
};

struct ba_sketch *ba_sketch_new(void);
struct ba_sketch *ba_sketch_ref(struct ba_sketch *s);
void ba_sketch_unref(struct ba_sketch *s);
bool ba_sketch_path(struct ba_sketch *s, int layer, int side, struct ba_scratch *scratch,
                    const struct ba_rect *box);
bool ba_sketch_bounds(const struct ba_path *p, struct ba_rect crop, struct ba_rect *box);
struct ba_grid ba_grid_of(const struct ba_layer *l);
void ba_sketch_tiles(struct ba_sketch *s);
void ba_tiles_free(struct ba_tiles *t);
void ba_sketch_blur(struct ba_layer *l, double var_x, double var_y, int be);
