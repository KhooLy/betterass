#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "raster.h"

#define DETAIL 0.06

#if defined(__x86_64__) && defined(__GLIBC__)
#define SIMD __attribute__((target_clones("avx2,fma", "default")))
#else
#define SIMD
#endif

void ba_path_free(struct ba_path *p)
{
    free(p->x);
    free(p->y);
    free(p->end);
    *p = (struct ba_path) {0};
}

bool ba_path_room(struct ba_path *p, int points, int ends)
{
    if (points > p->cap) {
        int cap = p->cap * 2 > points ? p->cap * 2 : points;
        float *x = realloc(p->x, cap * sizeof(*x));
        p->x = x ? x : p->x;
        float *y = realloc(p->y, cap * sizeof(*y));
        p->y = y ? y : p->y;
        if (!x || !y)
            return false;
        p->cap = cap;
    }
    if (ends > p->cap_ends) {
        int cap = p->cap_ends * 2 > ends ? p->cap_ends * 2 : ends;
        int *end = realloc(p->end, cap * sizeof(*end));
        if (!end)
            return false;
        p->end = end;
        p->cap_ends = cap;
    }
    return true;
}

static int farthest(const struct ba_line *v, int a, int b, double *worst)
{
    double dx = v[b].x0 - v[a].x0, dy = v[b].y0 - v[a].y0, len = dx * dx + dy * dy;
    int best = -1;
    *worst = 0;
    for (int i = a + 1; i < b; i++) {
        double px = v[i].x0 - v[a].x0, py = v[i].y0 - v[a].y0;
        double t = len > 0 ? (px * dx + py * dy) / len : 0;
        t = t < 0 ? 0 : t > 1 ? 1 : t;
        px -= t * dx;
        py -= t * dy;
        double d = px * px + py * py;
        if (d > *worst) {
            *worst = d;
            best = i;
        }
    }
    return best;
}

struct range {
    int a, b;
};

static void thin(const struct ba_line *v, int n, double tol, uint8_t *keep, struct range *stack)
{
    int far = 0, depth = 0;
    double reach = 0, worst;
    for (int i = 1; i < n; i++) {
        double dx = v[i].x0 - v[0].x0, dy = v[i].y0 - v[0].y0;
        if (dx * dx + dy * dy > reach) {
            reach = dx * dx + dy * dy;
            far = i;
        }
    }
    keep[0] = keep[far] = keep[n] = 1;
    stack[depth++] = (struct range) {0, far};
    stack[depth++] = (struct range) {far, n};
    while (depth) {
        struct range s = stack[--depth];
        int mid = farthest(v, s.a, s.b, &worst);
        if (mid < 0 || worst <= tol * tol)
            continue;
        keep[mid] = 1;
        stack[depth++] = (struct range) {s.a, mid};
        stack[depth++] = (struct range) {mid, s.b};
    }
}

static bool add_contour(struct ba_path *out, struct ba_line *v, int n, double tol,
                        uint8_t *keep, struct range *stack)
{
    memset(keep, 0, n + 1);
    thin(v, n, tol, keep, stack);
    int kept = 0;
    for (int i = 0; i < n; i++)
        kept += keep[i];
    if (kept < 3)
        memset(keep, 1, n);
    if (!ba_path_room(out, out->n + (kept < 3 ? n : kept), out->n_ends + 1))
        return false;
    for (int i = 0; i < n; i++) {
        if (!keep[i])
            continue;
        out->x[out->n] = v[i].x0;
        out->y[out->n++] = v[i].y0;
    }
    out->end[out->n_ends++] = out->n;
    return true;
}

bool ba_path_simplify(struct ba_path *out, const struct ba_outline *o, double scale)
{
    double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double tol = DETAIL / scale;
    struct ba_lines l = {0};
    bool ok = ba_flatten(&l, o, m, tol / 2);
    uint8_t *keep = malloc(l.n + 2);
    struct range *stack = malloc((l.n + 4) * sizeof(*stack));
    struct ba_line *v = realloc(l.v, (l.n + 1) * sizeof(*v));
    if (v)
        l.v = v;
    ok = ok && keep && stack && v;
    for (int i = 0, from = 0; ok && i < l.n; i++) {
        if (i + 1 < l.n && v[i].x1 == v[i + 1].x0 && v[i].y1 == v[i + 1].y0 &&
            (v[i].x1 != v[from].x0 || v[i].y1 != v[from].y0))
            continue;
        struct ba_line saved = v[i + 1];
        v[i + 1] = (struct ba_line) {.x0 = v[i].x1, .y0 = v[i].y1};
        ok = add_contour(out, v + from, i + 1 - from, tol, keep, stack);
        v[i + 1] = saved;
        from = i + 1;
    }
    free(l.v);
    free(keep);
    free(stack);
    return ok;
}

SIMD static void affine(float *restrict ox, float *restrict oy, const float *restrict x,
                        const float *restrict y, const float *m, int n)
{
    float a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5];
    for (int i = 0; i < n; i++) {
        ox[i] = a * x[i] + b * y[i] + c;
        oy[i] = d * x[i] + e * y[i] + f;
    }
}

bool ba_path_add(struct ba_path *out, const struct ba_path *p, double m[3][3])
{
    if (!ba_path_room(out, out->n + p->n, out->n_ends + p->n_ends))
        return false;
    float *ox = out->x + out->n, *oy = out->y + out->n;
    if (m[2][0] == 0 && m[2][1] == 0) {
        float k[6];
        for (int i = 0; i < 6; i++)
            k[i] = m[i / 3][i % 3] / m[2][2];
        affine(ox, oy, p->x, p->y, k, p->n);
    } else {
        for (int i = 0; i < p->n; i++) {
            double x = p->x[i], y = p->y[i];
            double z = m[2][0] * x + m[2][1] * y + m[2][2];
            double w = 1 / (z > 0.0625 ? z : 0.0625);
            ox[i] = (m[0][0] * x + m[0][1] * y + m[0][2]) * w;
            oy[i] = (m[1][0] * x + m[1][1] * y + m[1][2]) * w;
        }
    }
    for (int i = 0; i < p->n_ends; i++)
        out->end[out->n_ends + i] = out->n + p->end[i];
    out->n += p->n;
    out->n_ends += p->n_ends;
    return true;
}
