#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <ft2build.h>
#include FT_OUTLINE_H

#define BA_COORD_MAX ((1 << 28) - 1)

enum {
    SEG_LINE = 1,
    SEG_QUAD = 2,
    SEG_CUBIC = 3,
    SEG_COUNT = 3,
    SEG_END = 4,
};

struct ba_vec {
    int32_t x, y;
};

struct ba_dvec {
    double x, y;
};

struct ba_rect {
    int32_t x0, y0, x1, y1;
};

struct ba_outline {
    struct ba_vec *pts;
    uint8_t *segs;
    int n_pts, n_segs;
    int cap_pts, cap_segs;
};

struct ba_line {
    float x0, y0, x1, y1;
};

struct ba_lines {
    struct ba_line *v;
    int n, cap;
};

bool ba_outline_point(struct ba_outline *o, struct ba_vec p);
bool ba_outline_seg(struct ba_outline *o, uint8_t seg);
bool ba_outline_rect(struct ba_outline *o, int x0, int y0, int x1, int y1);
bool ba_outline_from_ft(struct ba_outline *o, const FT_Outline *src);
bool ba_outline_from_drawing(struct ba_outline *o, struct ba_rect *box,
                             const char *text, size_t len);
bool ba_outline_rotate90(struct ba_outline *o, int32_t dx, int32_t dy);
struct ba_rect ba_outline_cbox(const struct ba_outline *o);
void ba_outline_free(struct ba_outline *o);

bool ba_line_add(struct ba_lines *l, double x0, double y0, double x1, double y1);
bool ba_flatten(struct ba_lines *l, const struct ba_outline *o,
                double m[3][3], double tol);
bool ba_stroke(struct ba_outline out[2], const struct ba_outline *src,
               double sx, double sy, double bx, double by, double tol);
