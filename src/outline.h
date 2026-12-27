#pragma once

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <ft2build.h>
#include FT_OUTLINE_H

#define HY_COORD_MAX ((1 << 28) - 1)

enum {
    SEG_LINE = 1,
    SEG_QUAD = 2,
    SEG_CUBIC = 3,
    SEG_COUNT = 3,
    SEG_END = 4,
};

struct hy_vec {
    int32_t x, y;
};

struct hy_dvec {
    double x, y;
};

struct hy_rect {
    int32_t x0, y0, x1, y1;
};

struct hy_outline {
    struct hy_vec *pts;
    uint8_t *segs;
    int n_pts, n_segs;
    int cap_pts, cap_segs;
};

struct hy_line {
    float x0, y0, x1, y1;
};

struct hy_lines {
    struct hy_line *v;
    int n, cap;
};

bool hy_outline_point(struct hy_outline *o, struct hy_vec p);
bool hy_outline_seg(struct hy_outline *o, uint8_t seg);
bool hy_outline_rect(struct hy_outline *o, int x0, int y0, int x1, int y1);
bool hy_outline_from_ft(struct hy_outline *o, const FT_Outline *src);
bool hy_outline_from_drawing(struct hy_outline *o, struct hy_rect *box,
                             const char *text, size_t len);
bool hy_outline_rotate90(struct hy_outline *o, int32_t dx, int32_t dy);
struct hy_rect hy_outline_cbox(const struct hy_outline *o);
void hy_outline_free(struct hy_outline *o);

bool hy_line_add(struct hy_lines *l, double x0, double y0, double x1, double y1);
bool hy_flatten(struct hy_lines *l, const struct hy_outline *o,
                double m[3][3], double tol);
bool hy_stroke(struct hy_outline out[2], const struct hy_outline *src,
               double sx, double sy, double bx, double by, double tol);
